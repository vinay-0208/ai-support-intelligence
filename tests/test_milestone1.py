"""Milestone 1 verification suite: scaffold, policy corpus, golden eval, and ML baseline."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from app.config import ESTIMATED_TIME_SAVED_LABEL, TICKET_CATEGORIES
from app.schemas import GoldenEvalTicket
from services.ml_classifier import (
    BaselineTicketClassifier,
    benchmark_stratified_split,
    combine_ticket_text,
)
from services.policy_loader import load_policy_corpus

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = REPO_ROOT / "data" / "policies"
GOLDEN_EVAL_PATH = REPO_ROOT / "data" / "golden_eval.json"
SYNTHETIC_CSV_PATH = REPO_ROOT / "data" / "tickets_synthetic.csv"
MODEL_ARTIFACT_PATH = REPO_ROOT / "models" / "baseline_tfidf_lr.joblib"
METRICS_JSON_PATH = REPO_ROOT / "data" / "baseline_metrics.json"


class TestMilestone1Scaffold:
    def test_required_directories_and_files_exist(self) -> None:
        required_dirs = [
            "app",
            "services",
            "routers",
            "models",
            "data",
            "data/policies",
            "tests",
            "notebooks",
        ]
        for rel in required_dirs:
            assert (REPO_ROOT / rel).is_dir(), f"Missing directory: {rel}"

        required_files = [
            "requirements.txt",
            ".env.example",
            "task_plan.md",
            "progress.md",
            "findings.md",
        ]
        for rel in required_files:
            assert (REPO_ROOT / rel).is_file(), f"Missing file: {rel}"

    def test_env_example_contains_no_real_secrets(self) -> None:
        content = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        secret_regex = re.compile(
            r"(ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,}|sk-[A-Za-z0-9]{20,}"
            r"|sk-ant-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}"
            r"|-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----)"
        )
        assert not secret_regex.search(content), ".env.example must not contain secret-like tokens"
        for required_key in ("DATABASE_URL=", "ML_MODEL_PATH=", "LLM_API_KEY=", "POLICIES_DIR="):
            assert required_key in content

    def test_canonical_domain_constants(self) -> None:
        assert len(TICKET_CATEGORIES) == 6
        assert "Pending Live Production Study" in ESTIMATED_TIME_SAVED_LABEL


class TestPolicyCorpus:
    def test_policy_file_count_and_unique_clause_codes(self) -> None:
        md_files = sorted(POLICIES_DIR.glob("*.md"))
        assert 15 <= len(md_files) <= 20, f"Expected 15–20 policy docs, found {len(md_files)}"

        clauses = load_policy_corpus(POLICIES_DIR)
        assert len(clauses) >= 45
        codes = [c.policy_code for c in clauses]
        assert len(codes) == len(set(codes)), "Duplicate policy codes detected"

        domains = {c.domain for c in clauses}
        for category in TICKET_CATEGORIES:
            assert category in domains, f"Policy corpus missing domain coverage for: {category}"

    def test_duplicate_policy_code_rejected(self, tmp_path: Path) -> None:
        doc_a = tmp_path / "a.md"
        doc_b = tmp_path / "b.md"
        doc_a.write_text(
            "# Policy A\n\n**Domain:** Refund Request\n\n## [POL-TST-01] Rule A\nValid policy rule text here.\n",
            encoding="utf-8",
        )
        doc_b.write_text(
            "# Policy B\n\n**Domain:** Refund Request\n\n## [POL-TST-01] Duplicate Rule\nDuplicate policy rule text here.\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Duplicate policy code"):
            load_policy_corpus(tmp_path)


class TestGoldenEvalDataset:
    def test_golden_eval_schema_balance_and_policy_integrity(self) -> None:
        raw = json.loads(GOLDEN_EVAL_PATH.read_text(encoding="utf-8"))
        assert len(raw) == 60, f"Expected 60 golden tickets, found {len(raw)}"

        tickets = [GoldenEvalTicket.model_validate(item) for item in raw]
        ids = [t.ticket_id for t in tickets]
        assert len(ids) == len(set(ids)), "Duplicate golden ticket IDs"

        counts = Counter(t.category for t in tickets)
        for cat in TICKET_CATEGORIES:
            assert counts[cat] == 10, f"Expected 10 golden tickets for {cat}, got {counts[cat]}"

        valid_policy_codes = {c.policy_code for c in load_policy_corpus(POLICIES_DIR)}
        insufficient_count = 0
        urgency_5_count = 0

        for ticket in tickets:
            if ticket.urgency_score == 5:
                urgency_5_count += 1
            if ticket.insufficient_context:
                insufficient_count += 1
                assert ticket.expected_policy_codes == [], (
                    f"{ticket.ticket_id} marked insufficient_context=True must have empty expected_policy_codes"
                )
            else:
                assert len(ticket.expected_policy_codes) >= 1, (
                    f"{ticket.ticket_id} must reference at least one valid policy code"
                )
                for code in ticket.expected_policy_codes:
                    assert code in valid_policy_codes, (
                        f"{ticket.ticket_id} references unknown policy code: {code}"
                    )

        assert insufficient_count >= 3, "Golden eval must include out-of-policy insufficient_context edge cases"
        assert urgency_5_count >= 4, "Golden eval must include Urgency 5 escalation edge cases"


class TestBaselineClassifier:
    def test_model_hyperparameters_match_spec(self) -> None:
        clf = BaselineTicketClassifier()
        tfidf = clf.pipeline.named_steps["tfidf"]
        lr = clf.pipeline.named_steps["clf"]

        assert tfidf.ngram_range == (1, 2)
        assert tfidf.max_features == 10000
        assert tfidf.sublinear_tf is True
        assert lr.C == 1.0
        assert lr.max_iter == 1000
        assert lr.class_weight == "balanced"

    def test_unfitted_classifier_guards(self, tmp_path: Path) -> None:
        clf = BaselineTicketClassifier()
        with pytest.raises(RuntimeError):
            clf.predict_one("Subject", "Body text for unfitted guard check")
        with pytest.raises(RuntimeError):
            clf.save(tmp_path / "should_fail.joblib")

    def test_stratified_split_and_golden_oos_benchmark(self) -> None:
        assert SYNTHETIC_CSV_PATH.is_file(), "Synthetic training CSV missing"
        df = pd.read_csv(SYNTHETIC_CSV_PATH)
        assert len(df) == 1500
        assert set(df["category"].unique()) == set(TICKET_CATEGORIES)

        texts = [combine_ticket_text(str(r["subject"]), str(r["body"])) for _, r in df.iterrows()]
        labels = [str(c) for c in df["category"].tolist()]

        model, split_metrics = benchmark_stratified_split(texts, labels, test_size=0.20, random_state=42)
        assert split_metrics["train_size"] == 1200
        assert split_metrics["test_size"] == 300
        assert split_metrics["macro_f1"] >= 0.90
        assert split_metrics["latency_ms"]["mean"] < 5.0

        cm = split_metrics["confusion_matrix"]
        assert len(cm) == 6 and all(len(row) == 6 for row in cm)
        assert sum(sum(row) for row in cm) == 300

        # Out-of-sample generalization on locked 60-ticket golden set (zero leakage)
        golden_raw = json.loads(GOLDEN_EVAL_PATH.read_text(encoding="utf-8"))
        golden_texts = [combine_ticket_text(g["subject"], g["body"]) for g in golden_raw]
        golden_labels = [g["category"] for g in golden_raw]

        # Confirm zero verbatim text leakage between synthetic corpus and golden eval
        assert set(texts).isdisjoint(set(golden_texts)), "Leakage detected between synthetic and golden sets"

        golden_metrics = model.evaluate(golden_texts, golden_labels)
        assert golden_metrics["macro_f1"] >= 0.85
        assert golden_metrics["accuracy"] >= 0.85
        assert sum(sum(row) for row in golden_metrics["confusion_matrix"]) == 60

    def test_serialization_roundtrip_and_metrics_artifact(self, tmp_path: Path) -> None:
        assert MODEL_ARTIFACT_PATH.is_file(), "Serialized baseline_tfidf_lr.joblib missing"
        assert METRICS_JSON_PATH.is_file(), "Baseline metrics JSON missing"

        loaded = BaselineTicketClassifier.load(MODEL_ARTIFACT_PATH)
        pred = loaded.predict_one(
            "Ceramic plates arrived shattered in crushed UPS box",
            "My ceramic dinnerware set arrived 2 hours ago in a smashed box and three plates are broken.",
        )
        assert pred.category == "Damaged Product"
        assert 0.0 <= pred.confidence <= 1.0
        assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-4

        # Verify round-trip save/load fidelity
        copy_path = tmp_path / "copy.joblib"
        loaded.save(copy_path)
        reloaded = BaselineTicketClassifier.load(copy_path)
        pred2 = reloaded.predict_one(
            "Ceramic plates arrived shattered in crushed UPS box",
            "My ceramic dinnerware set arrived 2 hours ago in a smashed box and three plates are broken.",
        )
        assert pred2.category == pred.category
        assert pred2.confidence == pred.confidence

        saved_metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        for key in ("stratified_synthetic_80_20", "golden_eval_out_of_sample", "golden_eval_stratified_70_30"):
            assert key in saved_metrics
            assert len(saved_metrics[key]["confusion_matrix"]) == 6
