#!/usr/bin/env python3
"""Compare StreamGuard candidate rates across model contamination settings."""

import argparse
import json
from pathlib import Path

import pandas as pd
import sklearn

from streamguard_detect import detect
from streamguard_model import MODEL_FEATURES, score_features

DEFAULT_CONTAMINATIONS = (0.01, 0.02, 0.05)


def compare_flags(rule_flags, model_flags, contamination):
    """Summarize overlap between two unlabeled candidate sets."""
    if len(rule_flags) != len(model_flags):
        raise ValueError("Rule and model flags must have the same number of rows.")

    rule_set = {index for index, flagged in enumerate(rule_flags) if flagged}
    model_set = {index for index, flagged in enumerate(model_flags) if flagged}
    union = rule_set | model_set
    intersection = rule_set & model_set
    return {
        "contamination": contamination,
        "model_candidates": len(model_set),
        "model_candidate_rate": round(len(model_set) / len(model_flags), 4) if model_flags else 0,
        "rule_candidates": len(rule_set),
        "overlap_candidates": len(intersection),
        "rules_only": len(rule_set - model_set),
        "model_only": len(model_set - rule_set),
        "jaccard_overlap": round(len(intersection) / len(union), 4) if union else 1.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Measure rule/model candidate overlap and contamination sensitivity."
    )
    parser.add_argument("--data-dir", default="data", help="Path to the StreamGuard data directory")
    parser.add_argument(
        "--contaminations",
        nargs="+",
        type=float,
        default=list(DEFAULT_CONTAMINATIONS),
        help="One or more expected outlier proportions (default: 0.01 0.02 0.05)",
    )
    args = parser.parse_args()

    invalid = [value for value in args.contaminations if not 0 < value <= 0.5]
    if invalid:
        parser.error("each contamination value must be greater than 0 and at most 0.5")

    input_file = Path(args.data_dir) / "features" / "account_activity_5min.csv"
    if not input_file.is_file():
        raise FileNotFoundError(
            f"Feature file not found: {input_file}. Run streamguard_features.py first."
        )

    features = pd.read_csv(input_file)
    if len(features) < 10:
        raise ValueError("At least 10 account-window rows are required for evaluation.")
    rule_flags = [
        bool(detect(row)[0]) for row in features.to_dict(orient="records")
    ]

    sensitivity = []
    for contamination in dict.fromkeys(args.contaminations):
        scores = score_features(features, contamination=contamination)
        model_flags = scores["is_anomaly"].tolist()
        comparison = compare_flags(rule_flags, model_flags, contamination)
        sensitivity.append(comparison)

    summary = {
        "feature_rows_evaluated": len(features),
        "model_features": list(MODEL_FEATURES),
        "random_state": 42,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "sensitivity": sensitivity,
        "ground_truth_available": False,
        "interpretation": (
            "Candidate-volume and method-overlap analysis only. Without ground-truth labels, "
            "these results do not measure spam-detection accuracy."
        ),
        "account_identifiers_exported": False,
    }
    output_dir = Path(args.data_dir) / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "evaluation_summary.json"
    output_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STREAMGUARD EXPLORATORY EVALUATION ===")
    print(f"Feature rows: {len(features):,}")
    print("Contamination | Model candidates | Rule/model overlap | Jaccard")
    for result in sensitivity:
        print(
            f"{result['contamination']:>12.1%} | "
            f"{result['model_candidates']:>16,} | "
            f"{result['overlap_candidates']:>18,} | "
            f"{result['jaccard_overlap']:.3f}"
        )
    print("\nNo ground-truth labels: these are not accuracy metrics.")
    print(f"Aggregate evaluation saved to: {output_file}")


if __name__ == "__main__":
    main()
