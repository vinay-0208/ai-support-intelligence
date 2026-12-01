"""Track A Classical ML Pipeline: TF-IDF (1–2 n-grams) + class-balanced Logistic Regression + Temperature Scaling."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.config import TICKET_CATEGORIES
from app.schemas import MLPrediction


def combine_ticket_text(subject: str, body: str) -> str:
    """Merge ticket subject and body into a normalized single input string."""
    return f"{subject.strip()} {body.strip()}".strip()


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_ece(
    y_true: Sequence[str],
    probs: np.ndarray,
    classes: Sequence[str],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over predicted max-class confidences."""
    class_list = list(classes)
    confidences = np.max(probs, axis=1)
    pred_indices = np.argmax(probs, axis=1)
    accuracies = np.array(
        [1.0 if class_list[idx] == truth else 0.0 for idx, truth in zip(pred_indices, y_true)],
        dtype=np.float64,
    )

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(y_true))
    if total == 0.0:
        return 0.0
    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > low) & (confidences <= high) if low > 0.0 else (confidences >= low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / total) * abs(avg_acc - avg_conf)
    return round(float(ece), 4)


class BaselineTicketClassifier:
    """TF-IDF (1–2 n-grams) + class-balanced Logistic Regression with post-hoc temperature scaling."""

    def __init__(
        self,
        max_features: int = 10000,
        c_value: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
        calibration_temperature: float = 1.0,
    ) -> None:
        self.pipeline: Pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=max_features,
                        sublinear_tf=True,
                        strip_accents="unicode",
                        lowercase=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c_value,
                        max_iter=max_iter,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.calibration_temperature: float = float(calibration_temperature)
        self.is_fitted: bool = False

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "BaselineTicketClassifier":
        """Train the TF-IDF + Logistic Regression pipeline."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if len(texts) == 0:
            raise ValueError("Cannot train classifier on empty dataset")
        self.pipeline.fit(list(texts), list(labels))
        self.is_fitted = True
        return self

    def calibrate_temperature(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        bounds: Tuple[float, float] = (0.35, 3.0),
    ) -> float:
        """Fit a post-hoc temperature scalar T via NLL minimization on a calibration split."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calibration")
        logits = self.pipeline.decision_function(list(texts))
        classes = list(self.pipeline.classes_)
        label_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([label_to_idx[lbl] for lbl in labels], dtype=np.int64)

        def _nll(temp: float) -> float:
            probs = _softmax(logits / temp)
            return float(log_loss(y_idx, probs, labels=list(range(len(classes)))))

        opt = minimize_scalar(_nll, bounds=bounds, method="bounded")
        self.calibration_temperature = round(float(opt.x), 4)
        return self.calibration_temperature

    def _predict_proba_array(self, texts: Sequence[str]) -> np.ndarray:
        text_list = list(texts)
        if abs(self.calibration_temperature - 1.0) < 1e-6:
            return self.pipeline.predict_proba(text_list)
        logits = self.pipeline.decision_function(text_list)
        return _softmax(logits / self.calibration_temperature)

    def predict_one(self, subject: str, body: str) -> MLPrediction:
        """Predict a single ticket's category, calibrated probabilities, and latency (ms)."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted or loaded before inference")

        text = combine_ticket_text(subject, body)
        start = time.perf_counter()
        probs = self._predict_proba_array([text])[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        classes: List[str] = list(self.pipeline.classes_)
        best_idx = int(np.argmax(probs))
        prob_map = {label: round(float(p), 6) for label, p in zip(classes, probs)}

        return MLPrediction(
            category=classes[best_idx],
            confidence=round(float(probs[best_idx]), 6),
            probabilities=prob_map,
            latency_ms=round(elapsed_ms, 4),
        )

    def predict_batch(self, texts: Iterable[str]) -> Tuple[List[str], np.ndarray]:
        """Predict labels and probability matrix for a batch of combined ticket texts."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted or loaded before inference")
        text_list = list(texts)
        probs = self._predict_proba_array(text_list)
        classes = self.pipeline.classes_
        preds = [str(classes[int(np.argmax(row))]) for row in probs]
        return preds, probs

    def evaluate(
        self,
        texts: Sequence[str],
        true_labels: Sequence[str],
        categories: Sequence[str] = TICKET_CATEGORIES,
    ) -> Dict[str, Any]:
        """Compute precision, recall, F1, ECE, 6x6 confusion matrix, and latency stats."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted or loaded before evaluation")

        text_list = list(texts)
        y_true = list(true_labels)
        y_pred, probs = self.predict_batch(text_list)

        latencies_ms: List[float] = []
        for item in text_list:
            t0 = time.perf_counter()
            self._predict_proba_array([item])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        label_list = list(categories)
        p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
            y_true, y_pred, labels=label_list, zero_division=0
        )
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=label_list, average="macro", zero_division=0
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=label_list, average="weighted", zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=label_list)
        report_txt = classification_report(
            y_true, y_pred, labels=label_list, digits=4, zero_division=0
        )
        ece = compute_ece(y_true, probs, list(self.pipeline.classes_))

        per_class = {
            label: {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f1), 4),
                "support": int(sup),
            }
            for label, p, r, f1, sup in zip(label_list, p_cls, r_cls, f1_cls, sup_cls)
        }

        return {
            "num_samples": len(y_true),
            "labels": label_list,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "ece": ece,
            "calibration_temperature": self.calibration_temperature,
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "latency_ms": {
                "mean": round(float(np.mean(latencies_ms)), 4),
                "p50": round(float(np.percentile(latencies_ms, 50)), 4),
                "p95": round(float(np.percentile(latencies_ms, 95)), 4),
            },
            "classification_report": report_txt,
        }

    def save(self, path: Path) -> Path:
        """Serialize the fitted pipeline and calibration temperature via joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted classifier")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "calibration_temperature": self.calibration_temperature,
        }
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaselineTicketClassifier":
        """Load a serialized joblib artifact (supports both calibrated dict and raw Pipeline)."""
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        loaded = joblib.load(path)
        instance = cls()
        if isinstance(loaded, dict) and "pipeline" in loaded:
            instance.pipeline = loaded["pipeline"]
            instance.calibration_temperature = float(loaded.get("calibration_temperature", 1.0))
        else:
            instance.pipeline = loaded
            instance.calibration_temperature = 1.0
        instance.is_fitted = True
        return instance


def benchmark_stratified_split(
    texts: Sequence[str],
    labels: Sequence[str],
    test_size: float = 0.20,
    random_state: int = 42,
    calibrate: bool = False,
) -> Tuple[BaselineTicketClassifier, Dict[str, Any]]:
    """Train on stratified train split (with optional post-hoc calibration) and evaluate on held-out test split."""
    x_train, x_test, y_train, y_test = train_test_split(
        list(texts),
        list(labels),
        test_size=test_size,
        random_state=random_state,
        stratify=list(labels),
    )
    model = BaselineTicketClassifier(random_state=random_state)
    if calibrate and len(x_train) >= 60:
        x_fit, x_cal, y_fit, y_cal = train_test_split(
            x_train, y_train, test_size=0.15, random_state=random_state, stratify=y_train
        )
        model.fit(x_fit, y_fit)
        model.calibrate_temperature(x_cal, y_cal)
    else:
        model.fit(x_train, y_train)
    metrics = model.evaluate(x_test, y_test)
    metrics["train_size"] = len(x_train)
    metrics["test_size"] = len(x_test)
    metrics["split_strategy"] = f"stratified_{int((1 - test_size) * 100)}_{int(test_size * 100)}"
    return model, metrics
