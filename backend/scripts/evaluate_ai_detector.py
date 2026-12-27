"""Evaluate TextLens AI scores against a labelled CSV benchmark.

CSV format: text,label where label is "human" or "ai".
Example:
  python scripts/evaluate_ai_detector.py benchmark.csv --score-column classifier_ai_score

Use author/source-separated held-out data. Do not tune thresholds on the test set.
This reports diagnostic metrics; it does not claim the detector is accurate absent
representative, independently labelled evaluation data.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    brier_score_loss,
)

from app.ai_detector import analyze_text
from app.ai_classifier import AIClassifierError, classify_ai_text


def load_rows(path: Path) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"text", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain text,label columns.")
        for line_number, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip().lower()
            if label not in {"human", "ai"}:
                raise ValueError(f"Line {line_number}: label must be human or ai.")
            text = (row.get("text") or "").strip()
            if text:
                rows.append((text, 1 if label == "ai" else 0))
    return rows


def expected_calibration_error(y_true: list[int], scores: list[float], bins: int = 10) -> float:
    """Compute equal-width expected calibration error for 0-100 AI scores."""
    normalized = [max(0.0, min(1.0, score / 100.0)) for score in scores]
    total = len(y_true)
    error = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [
            (label, score)
            for label, score in zip(y_true, normalized)
            if lower <= score < upper or (index == bins - 1 and score == 1.0)
        ]
        if members:
            confidence = sum(score for _, score in members) / len(members)
            observed = sum(label for label, _ in members) / len(members)
            error += len(members) / total * abs(confidence - observed)
    return error


def metrics_at_threshold(y_true: list[int], scores: list[float], threshold: float) -> dict:
    predictions = [1 if score >= threshold else 0 for score in scores]
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision_ai": precision_score(y_true, predictions, zero_division=0),
        "recall_ai": recall_score(y_true, predictions, zero_division=0),
        "specificity_human": specificity,
        "f1_ai": f1_score(y_true, predictions, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "confusion_matrix": {
            "true_human": int(tn), "false_ai": int(fp),
            "missed_ai": int(fn), "true_ai": int(tp),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--score-column",
        choices=("classifier_ai_score", "ai_likelihood"),
        default="classifier_ai_score",
    )
    parser.add_argument("--threshold", type=float, default=50.0)
    args = parser.parse_args()

    if not 0 <= args.threshold <= 100:
        parser.error("--threshold must be between 0 and 100.")

    try:
        rows = load_rows(args.csv_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not rows:
        parser.error("No labelled text rows found.")

    y_true: list[int] = []
    y_score: list[float] = []
    skipped = 0
    for text, label in rows:
        try:
            if args.score_column == "classifier_ai_score":
                result = classify_ai_text(text)
                score = result.get("ai_score") if result else None
            else:
                result = analyze_text(text)
                score = result.get("ai_likelihood")
        except AIClassifierError as exc:
            parser.error(str(exc))

        if (isinstance(result, dict) and result.get("error")) or score is None:
            skipped += 1
            continue
        score = float(score)
        if not 0.0 <= score <= 100.0:
            parser.error(f"Detector returned out-of-range score {score}; expected 0–100.")
        y_true.append(label)
        y_score.append(score)

    if not y_true:
        parser.error("No rows could be scored. Check minimum text length and classifier configuration.")
    if len(set(y_true)) < 2:
        parser.error("Benchmark needs both human and AI examples.")

    report = {
        "scored": len(y_true),
        "skipped": skipped,
        "score_column": args.score_column,
        "score_range": {"min": min(y_score), "max": max(y_score)},
        "score_mean": sum(y_score) / len(y_score),
        **metrics_at_threshold(y_true, y_score, args.threshold),
        "roc_auc": roc_auc_score(y_true, y_score),
        "brier_score": brier_score_loss(
            y_true, [max(0.0, min(1.0, score / 100.0)) for score in y_score]
        ),
        "expected_calibration_error_10_bins": expected_calibration_error(y_true, y_score),
        "interpretation": (
            "Metrics describe this dataset only. They do not establish general accuracy; "
            "use author/source-separated representative held-out data."
        ),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
