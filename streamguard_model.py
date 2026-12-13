#!/usr/bin/env python3
"""Fit an exploratory Isolation Forest to account-window activity features."""

import argparse
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from streamguard_detect import detect

BASE_FEATURES = (
    "posts_created",
    "delete_count",
    "links_count",
    "avg_text_length",
)

# The enriched set adds text-shape, language, reply, and link-diversity
# signals on top of the four activity counts. It is experimental until the
# ablation in streamguard_ablation.py satisfies the promotion rule.
ENRICHED_FEATURES = BASE_FEATURES + (
    "lang_count",
    "non_english_share",
    "reply_share",
    "hashtag_count",
    "mention_count",
    "text_length_max",
    "text_length_std",
    "duplicate_text_share",
    "short_post_share",
    "link_density",
    "unique_link_hosts",
)

FEATURE_SETS = {
    "base": BASE_FEATURES,
    "enriched": ENRICHED_FEATURES,
}
DEFAULT_FEATURE_SET = "base"

# Backwards-compatible alias for callers that imported the original tuple.
MODEL_FEATURES = BASE_FEATURES


def model_features(feature_set=DEFAULT_FEATURE_SET):
    """Return the ordered feature columns for a named feature set."""
    try:
        return FEATURE_SETS[feature_set]
    except KeyError as exc:
        options = ", ".join(sorted(FEATURE_SETS))
        raise ValueError(
            f"Unknown feature set {feature_set!r}; choose one of: {options}"
        ) from exc


def score_features(
    features,
    contamination=0.02,
    random_state=42,
    feature_set=DEFAULT_FEATURE_SET,
):
    """Return scores and candidate flags while preserving the input row order."""
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5")
    columns = model_features(feature_set)
    required_columns = ["window_start", *columns]
    missing = [column for column in required_columns if column not in features.columns]
    if missing:
        raise ValueError(f"Feature file is missing required columns: {', '.join(missing)}")
    if len(features) < 10:
        raise ValueError("At least 10 account-window rows are required for Isolation Forest.")

    values = features.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    if values.isna().all(axis=0).any():
        empty_columns = values.columns[values.isna().all(axis=0)].tolist()
        raise ValueError(f"Model features contain no numeric values: {', '.join(empty_columns)}")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        ),
    )
    model.fit(values)
    estimator = model.named_steps["isolationforest"]
    imputed_values = model.named_steps["simpleimputer"].transform(values)

    output = features.loc[:, ["window_start", *columns]].copy()
    output["is_rule_alert"] = [
        bool(detect(row)[0]) for row in features.to_dict(orient="records")
    ]
    output["anomaly_score"] = -estimator.decision_function(imputed_values)
    output["is_anomaly"] = estimator.predict(imputed_values) == -1
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Score five-minute account activity windows with Isolation Forest."
    )
    parser.add_argument("--data-dir", default="data", help="Path to the StreamGuard data directory")
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.02,
        help="Expected outlier proportion used by the model (default: 0.02)",
    )
    parser.add_argument(
        "--feature-set",
        choices=tuple(FEATURE_SETS),
        default=DEFAULT_FEATURE_SET,
        help=f"Named model feature set (default: {DEFAULT_FEATURE_SET})",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    input_file = data_dir / "features" / "account_activity_5min.csv"
    output_dir = data_dir / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_file = output_dir / "model_scores.csv"
    summary_file = output_dir / "model_summary.json"

    if not input_file.exists():
        raise FileNotFoundError(f"Feature file not found: {input_file}. Run streamguard_features.py first.")

    features = pd.read_csv(input_file)
    scores = score_features(
        features,
        contamination=args.contamination,
        feature_set=args.feature_set,
    )
    scores.to_csv(scores_file, index=False)

    summary = {
        "feature_rows_evaluated": len(scores),
        "anomaly_candidates": int(scores["is_anomaly"].sum()),
        "rule_candidates": int(scores["is_rule_alert"].sum()),
        "overlap_candidates": int((scores["is_rule_alert"] & scores["is_anomaly"]).sum()),
        "candidate_rate": round(float(scores["is_anomaly"].mean()), 4),
        "contamination": args.contamination,
        "random_state": 42,
        "features": list(model_features(args.feature_set)),
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "score_definition": "Higher anomaly_score means easier to isolate and more unusual.",
        "evaluation_note": (
            "Exploratory, unlabeled anomaly candidates; not validated spam or bot classifications."
        ),
        "identifiers_exported": False,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STREAMGUARD ISOLATION FOREST ===")
    print(f"Feature rows evaluated: {len(scores):,}")
    print(f"Anomaly candidates: {summary['anomaly_candidates']:,}")
    print(f"Candidate rate: {summary['candidate_rate']:.1%}")
    print(f"Scores: {scores_file}")
    print(f"Summary: {summary_file}")
    print("Interpretation: candidates are unusual activity windows, not proof of malicious intent.")


if __name__ == "__main__":
    main()
