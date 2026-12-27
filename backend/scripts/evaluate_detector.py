"""Evaluate the configured TextLens neural classifier on a labeled CSV.

Expected columns default to RAID's `generation` and `model`. Rows whose model
label contains a human marker are treated as human; all other labels are AI.
The dataset is evaluated as-is (no training or threshold tuning on this split).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ai_classifier import classify_ai_text  # noqa: E402

HUMAN_MARKERS = ("human", "written_by_human", "real")


def to_binary_label(value: object, human_label: str | None = None) -> int:
    """Map dataset label to 0=human, 1=AI, with explicit override supported."""
    normalized = str(value).strip().lower()
    if human_label is not None:
        return 0 if normalized == human_label.strip().lower() else 1
    return 0 if any(marker in normalized for marker in HUMAN_MARKERS) else 1


def evaluate(labels: list[int], scores: list[float], threshold: float = 50.0) -> dict:
    """Return binary metrics. Scores and threshold use percentage units."""
    if len(labels) != len(scores) or not labels:
        raise ValueError("Labels and scores must be non-empty and have equal length.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("Threshold must be finite and between 0 and 100.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Labels must contain only 0 (human) or 1 (AI).")
    if any(not math.isfinite(score) or score < 0 or score > 100 for score in scores):
        raise ValueError("Every score must be finite and between 0 and 100.")

    probabilities = [score / 100.0 for score in scores]
    predictions = [int(score >= threshold) for score in scores]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    specificity = tn / (tn + fp) if (tn + fp) else None
    result = {
        "sample_count": len(labels),
        "threshold_percent": threshold,
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "precision_ai": precision_score(labels, predictions, zero_division=0),
        "recall_ai": recall_score(labels, predictions, zero_division=0),
        "f1_ai": f1_score(labels, predictions, zero_division=0),
        "specificity_human": specificity,
        "false_positive_rate_human": (fp / (tn + fp)) if (tn + fp) else None,
        "brier_score": brier_score_loss(labels, probabilities),
        "score_percentiles": {
            "min": min(scores),
            "median": float(pd.Series(scores).median()),
            "mean": sum(scores) / len(scores),
            "max": max(scores),
        },
        "confusion_matrix": {
            "true_human_predicted_human": tn,
            "human_false_positives": fp,
            "ai_false_negatives": fn,
            "true_ai_predicted_ai": tp,
            "rows_actual_human_ai": matrix.tolist(),
            "columns_predicted_human_ai": ["human", "ai"],
        },
    }
    result["roc_auc"] = roc_auc_score(labels, probabilities) if len(set(labels)) == 2 else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Path to labeled CSV (download dataset separately).")
    parser.add_argument("--text-column", default="generation")
    parser.add_argument("--label-column", default="model")
    parser.add_argument("--human-label", default=None, help="Exact human label; otherwise human markers are inferred.")
    parser.add_argument("--threshold", type=float, default=50.0, help="AI threshold in percent; default 50.")
    parser.add_argument("--limit", type=int, default=None, help="Optional positive row limit for smoke tests.")
    parser.add_argument("--output", default="evaluation-report.json")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive integer.")
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 100:
        raise SystemExit("--threshold must be between 0 and 100.")

    frame = pd.read_csv(args.csv)
    for column in (args.text_column, args.label_column):
        if column not in frame.columns:
            raise SystemExit(f"Missing column {column!r}. Available: {list(frame.columns)}")
    frame = frame[[args.text_column, args.label_column]].dropna()
    if args.limit is not None:
        frame = frame.head(args.limit)
    frame = frame[frame[args.text_column].astype(str).str.strip().ne("")]
    if frame.empty:
        raise SystemExit("No non-empty labeled rows found.")

    labels: list[int] = []
    scores: list[float] = []
    model_name: str | None = None
    for index, row in enumerate(frame.itertuples(index=False, name=None), start=1):
        text, raw_label = row
        result = classify_ai_text(str(text))
        if result is None:
            raise SystemExit("Classifier is disabled. Configure TEXTLENS_AI_CLASSIFIER_MODEL.")
        score = float(result["ai_score"])
        if not math.isfinite(score) or not 0 <= score <= 100:
            raise SystemExit(f"Classifier returned an invalid score at retained row {index}.")
        labels.append(to_binary_label(raw_label, args.human_label))
        scores.append(score)
        model_name = str(result["model"])
        if index % 25 == 0:
            print(f"Scored {index}/{len(frame)} rows...", file=sys.stderr)

    report = evaluate(labels, scores, threshold=args.threshold)
    report.update({
        "model": model_name,
        "label_mapping": "0=human, 1=AI",
        "dataset_path": str(Path(args.csv)),
        "caveat": "Metrics apply only to this dataset/split. Do not tune thresholds on the final held-out test set.",
    })
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report saved to {output_path}")


if __name__ == "__main__":
    main()
