"""Track A Classical ML Pipeline: TF-IDF (1–2 n-grams) + class-balanced Logistic Regression."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.config import TICKET_CATEGORIES
from app.schemas import MLPrediction


def combine_ticket_text(subject: str, body: str) -> str:
    """Merge ticket subject and body into a normalized single input string."""
    return f"{subject.strip()} {body.strip()}".strip()


class BaselineTicketClassifier:
    """TF-IDF (1–2 n-grams) + class-balanced Logistic Regression ticket triage model."""

    def __init__(
        self,
        max_features: int = 10000,
        c_value: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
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

    def predict_one(self, subject: str, body: str) -> MLPrediction:
        """Predict a single ticket's category, calibrated probabilities, and latency (ms)."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted or loaded before inference")

        text = combine_ticket_text(subject, body)
        start = time.perf_counter()
        probs = self.pipeline.predict_proba([text])[0]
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
        probs = self.pipeline.predict_proba(text_list)
        classes = self.pipeline.classes_
        preds = [str(classes[int(np.argmax(row))]) for row in probs]
        return preds, probs

    def evaluate(
        self,
        texts: Sequence[str],
        true_labels: Sequence[str],
        categories: Sequence[str] = TICKET_CATEGORIES,
    ) -> Dict[str, Any]:
        """Compute precision, recall, F1, 6x6 confusion matrix, and single-item latency stats."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted or loaded before evaluation")

        text_list = list(texts)
        y_true = list(true_labels)
        y_pred, _ = self.predict_batch(text_list)

        # Measure per-ticket single-call inference latency (ms) to benchmark Track A SLA
        latencies_ms: List[float] = []
        for item in text_list:
            t0 = time.perf_counter()
            self.pipeline.predict_proba([item])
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
        """Serialize the fitted pipeline via joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted classifier")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "BaselineTicketClassifier":
        """Load a serialized joblib pipeline."""
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        instance = cls()
        instance.pipeline = joblib.load(path)
        instance.is_fitted = True
        return instance


def benchmark_stratified_split(
    texts: Sequence[str],
    labels: Sequence[str],
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[BaselineTicketClassifier, Dict[str, Any]]:
    """Train on stratified train split and evaluate on held-out test split."""
    x_train, x_test, y_train, y_test = train_test_split(
        list(texts),
        list(labels),
        test_size=test_size,
        random_state=random_state,
        stratify=list(labels),
    )
    model = BaselineTicketClassifier(random_state=random_state)
    model.fit(x_train, y_train)
    metrics = model.evaluate(x_test, y_test)
    metrics["train_size"] = len(x_train)
    metrics["test_size"] = len(x_test)
    metrics["split_strategy"] = f"stratified_{int((1 - test_size) * 100)}_{int(test_size * 100)}"
    return model, metrics
