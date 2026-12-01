"""Train, serialize, and benchmark the Milestone 1 TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from app.config import TICKET_CATEGORIES, get_settings
from services.data_generator import generate_synthetic_dataset
from services.ml_classifier import (
    BaselineTicketClassifier,
    benchmark_stratified_split,
    combine_ticket_text,
)


def format_confusion_matrix(labels: List[str], matrix: List[List[int]]) -> str:
    """Format a 6x6 confusion matrix as a readable Markdown/ASCII table."""
    short_names = [lbl.split(" ")[0][:8] for lbl in labels]
    header = "| True \\ Pred | " + " | ".join(short_names) + " |"
    sep = "|---|" + "|".join(["---:" for _ in short_names]) + "|"
    rows = [header, sep]
    for label, row in zip(labels, matrix):
        rows.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(rows)


def run_milestone1_benchmark(
    synthetic_csv: Path = Path("data/tickets_synthetic.csv"),
    golden_json: Path = Path("data/golden_eval.json"),
    model_output: Path | None = None,
    metrics_output: Path = Path("data/baseline_metrics.json"),
) -> Dict[str, Any]:
    """Execute full Milestone 1 baseline training, serialization, and evaluation."""
    settings = get_settings()
    artifact_path = model_output or settings.ml_model_path

    if not synthetic_csv.exists():
        generate_synthetic_dataset(synthetic_csv, n_per_class=250, seed=42)

    df = pd.read_csv(synthetic_csv)
    synth_texts = [
        combine_ticket_text(str(row["subject"]), str(row["body"]))
        for _, row in df.iterrows()
    ]
    synth_labels = [str(c) for c in df["category"].tolist()]

    # 1. Primary benchmark: Stratified 80/20 split with post-hoc temperature calibration (leak-free)
    model, stratified_metrics = benchmark_stratified_split(
        synth_texts, synth_labels, test_size=0.20, random_state=42, calibrate=True
    )
    model.save(artifact_path)

    # 2. Out-of-sample evaluation on locked 60-ticket golden set (zero data leakage)
    golden_records = json.loads(golden_json.read_text(encoding="utf-8"))
    golden_texts = [
        combine_ticket_text(rec["subject"], rec["body"]) for rec in golden_records
    ]
    golden_labels = [rec["category"] for rec in golden_records]
    golden_oos_metrics = model.evaluate(golden_texts, golden_labels, categories=TICKET_CATEGORIES)

    # Compare pre-calibration (T=1.0) vs calibrated ECE and >=0.80 fast-track precision on golden set
    cal_temp = model.calibration_temperature
    model.calibration_temperature = 1.0
    uncal_golden = model.evaluate(golden_texts, golden_labels, categories=TICKET_CATEGORIES)
    model.calibration_temperature = cal_temp

    cal_preds = [model.predict_one(r["subject"], r["body"]) for r in golden_records]
    fast_idx = [i for i, p in enumerate(cal_preds) if p.confidence >= settings.ml_confidence_threshold]
    fast_precision = (
        round(
            sum(1 for i in fast_idx if cal_preds[i].category == golden_labels[i]) / len(fast_idx),
            4,
        )
        if fast_idx
        else 0.0
    )
    calibration_comparison = {
        "temperature": cal_temp,
        "uncalibrated_ece": uncal_golden["ece"],
        "calibrated_ece": golden_oos_metrics["ece"],
        "cascade_threshold": settings.ml_confidence_threshold,
        "fast_tracked_count_at_threshold": len(fast_idx),
        "fast_tracked_rate_at_threshold": round(len(fast_idx) / len(golden_records), 4),
        "fast_tracked_precision_at_threshold": fast_precision,
    }

    # 3. Direct stratified 70/30 split on golden_eval.json (secondary reference)
    _, golden_stratified_metrics = benchmark_stratified_split(
        golden_texts, golden_labels, test_size=0.30, random_state=42
    )

    summary = {
        "model_spec": {
            "vectorizer": "TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)",
            "classifier": "LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=42)",
            "calibration_temperature": cal_temp,
            "artifact_path": artifact_path.as_posix(),
        },
        "calibration_comparison": calibration_comparison,
        "stratified_synthetic_80_20": stratified_metrics,
        "golden_eval_out_of_sample": golden_oos_metrics,
        "golden_eval_stratified_70_30": golden_stratified_metrics,
    }

    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    results = run_milestone1_benchmark()
    for section_key, title in [
        ("stratified_synthetic_80_20", "Stratified 80/20 Split (Synthetic 1,500 Tickets: 1,200 Train / 300 Test)"),
        ("golden_eval_out_of_sample", "Out-of-Sample Evaluation on Locked 60-Ticket Golden Set (Zero Leakage)"),
        ("golden_eval_stratified_70_30", "Direct Stratified 70/30 Split on 60-Ticket Golden Set (42 Train / 18 Test)"),
    ]:
        m = results[section_key]
        print(f"\n=== {title} ===")
        print(
            f"Accuracy: {m['accuracy']:.4f} | Macro P: {m['macro_precision']:.4f} | "
            f"Macro R: {m['macro_recall']:.4f} | Macro F1: {m['macro_f1']:.4f}"
        )
        print(
            f"Latency (ms): mean={m['latency_ms']['mean']:.3f}, "
            f"p50={m['latency_ms']['p50']:.3f}, p95={m['latency_ms']['p95']:.3f}"
        )
        print("\n" + m["classification_report"])
        print(format_confusion_matrix(m["labels"], m["confusion_matrix"]))
