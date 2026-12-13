#!/usr/bin/env python3
"""Expanding-window cross-validation for the StreamGuard benchmark.

Each fold trains on every one-hour block up to a cut-off, selects a single score
threshold on the next block, and scores the following block once. Keeping the
time order intact avoids the leakage of random k-fold splits and mirrors the
headline benchmark protocol on several earlier cut-offs.

Fold metrics are a robustness check, not human-labeled accuracy: they measure
recovery of planted synthetic anomalies, exactly like the single held-out test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import streamguard_style as style
from streamguard_benchmark import (
    DEFAULT_ANOMALY_FRACTION,
    DEFAULT_CONTAMINATION,
    RANDOM_STATE,
    binary_metrics,
    fit_model,
    fit_robust_z,
    inject_anomalies,
    load_features,
    per_pattern_recall,
    robust_z_scores,
    rule_flags_for,
    score_frame,
    select_threshold,
)
from streamguard_model import DEFAULT_FEATURE_SET, FEATURE_SETS, model_features

style.apply_matplotlib_style()

MIN_TRAIN_ROWS = 5000
MIN_EVAL_ROWS = 2000
MAX_FOLDS = 8
MIN_INJECTED = 20


def _hour_blocks(features: pd.DataFrame) -> pd.Series:
    """Return the feature rows' UTC one-hour block labels."""
    if "window_start" not in features.columns:
        raise ValueError("features must contain a window_start column")
    window = pd.to_datetime(features["window_start"], utc=True, errors="coerce")
    return window.dt.floor("1h")


def rolling_origin_folds(
    features: pd.DataFrame,
    min_train_rows: int = MIN_TRAIN_ROWS,
    min_eval_rows: int = MIN_EVAL_ROWS,
) -> list[dict]:
    """Build expanding-window folds over whole one-hour blocks.

    Fold ``k`` trains on ``blocks[0..k]``, validates on ``blocks[k+1]`` and
    tests on ``blocks[k+2]``. Folds that leave too few training or evaluation
    rows are skipped so a tiny partial hour cannot dominate the summary.
    """
    hour_blocks = _hour_blocks(features)
    blocks = np.sort(hour_blocks.dropna().unique())
    folds = []
    for k in range(len(blocks) - 2):
        train_blocks = list(blocks[: k + 1])
        validation_block = blocks[k + 1]
        test_block = blocks[k + 2]
        train_rows = int(hour_blocks.isin(train_blocks).sum())
        validation_rows = int((hour_blocks == validation_block).sum())
        test_rows = int((hour_blocks == test_block).sum())
        if train_rows < min_train_rows:
            continue
        if validation_rows < min_eval_rows or test_rows < min_eval_rows:
            continue
        folds.append(
            {
                "train_blocks": train_blocks,
                "validation_block": validation_block,
                "test_block": test_block,
                "train_rows": train_rows,
                "validation_rows": validation_rows,
                "test_rows": test_rows,
            }
        )
    return folds


def select_folds(folds: list[dict], max_folds: int | None = MAX_FOLDS) -> list[dict]:
    """Take evenly spaced folds, always keeping the final (largest-train) fold."""
    if not folds:
        return []
    if max_folds is None or max_folds <= 0 or len(folds) <= max_folds:
        return list(folds)
    indices = np.linspace(0, len(folds) - 1, num=max_folds)
    unique = sorted({int(round(index)) for index in indices})
    return [folds[index] for index in unique]


def _aggregate(values) -> dict | None:
    """Mean, population std, range and count for a metric across folds."""
    numbers = [
        float(value)
        for value in values
        if value is not None and not pd.isna(value)
    ]
    if not numbers:
        return None
    array = np.asarray(numbers, dtype=float)
    return {
        "mean": round(float(array.mean()), 4),
        "std": round(float(array.std(ddof=0)), 4),
        "min": round(float(array.min()), 4),
        "max": round(float(array.max()), 4),
        "n": int(array.size),
    }


def summarize(folds: list[dict]) -> dict:
    """Aggregate each method's fold metrics."""
    summary = {}
    for method in ("isolation_forest", "robust_z", "rules"):
        summary[method] = {}
        for metric in ("pr_auc", "roc_auc", "precision", "recall", "f1"):
            aggregate = _aggregate(fold[method].get(metric) for fold in folds)
            if aggregate is not None:
                summary[method][metric] = aggregate
    return summary


def evaluate_fold(
    features: pd.DataFrame,
    fold: dict,
    *,
    feature_set: str = DEFAULT_FEATURE_SET,
    anomaly_fraction: float = DEFAULT_ANOMALY_FRACTION,
    contamination: float = DEFAULT_CONTAMINATION,
    seed: int = RANDOM_STATE,
) -> dict:
    """Fit on the fold's training blocks and evaluate once on its test block."""
    hour_blocks = _hour_blocks(features)
    train_blocks = pd.to_datetime(list(fold["train_blocks"]), utc=True)
    validation_block = pd.Timestamp(fold["validation_block"])
    test_block = pd.Timestamp(fold["test_block"])
    if validation_block.tzinfo is None:
        validation_block = validation_block.tz_localize("UTC")
    if test_block.tzinfo is None:
        test_block = test_block.tz_localize("UTC")

    train = features.loc[hour_blocks.isin(train_blocks)].copy()
    validation = features.loc[hour_blocks == validation_block].copy()
    test = features.loc[hour_blocks == test_block].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("fold produced an empty train, validation or test split")

    validation_count = max(MIN_INJECTED, int(round(anomaly_fraction * len(validation))))
    test_count = max(MIN_INJECTED, int(round(anomaly_fraction * len(test))))
    validation_benchmark, validation_injected = inject_anomalies(
        validation, validation_count, np.random.default_rng(seed + 1)
    )
    benchmark, injected = inject_anomalies(
        test, test_count, np.random.default_rng(seed)
    )

    validation_labels = validation_benchmark["label"].to_numpy(dtype=int)
    labels = benchmark["label"].to_numpy(dtype=int)
    rule_flags = rule_flags_for(benchmark)

    model = fit_model(train, contamination, feature_set=feature_set)
    validation_scores, _ = score_frame(
        model, validation_benchmark, feature_set=feature_set
    )
    scores, _ = score_frame(model, benchmark, feature_set=feature_set)
    threshold = select_threshold(validation_labels, validation_scores)
    deployed_flags = scores >= threshold["threshold"]

    z_stats = fit_robust_z(train, feature_set=feature_set)
    validation_z = robust_z_scores(
        z_stats, validation_benchmark, feature_set=feature_set
    )
    z_scores = robust_z_scores(z_stats, benchmark, feature_set=feature_set)
    z_threshold = select_threshold(validation_labels, validation_z)
    z_flags = z_scores >= z_threshold["threshold"]

    isolation = binary_metrics(labels, deployed_flags)
    isolation.update(
        {
            "pr_auc": round(float(average_precision_score(labels, scores)), 4),
            "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
            "threshold": threshold["threshold"],
        }
    )
    robust_z = binary_metrics(labels, z_flags)
    robust_z.update(
        {
            "pr_auc": round(float(average_precision_score(labels, z_scores)), 4),
            "roc_auc": round(float(roc_auc_score(labels, z_scores)), 4),
            "threshold": z_threshold["threshold"],
        }
    )
    rules = binary_metrics(labels, rule_flags)

    return {
        "train_blocks": [
            pd.Timestamp(block).isoformat() for block in train_blocks
        ],
        "validation_block": validation_block.isoformat(),
        "test_block": test_block.isoformat(),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "validation_injected": int(validation_injected),
        "test_injected": int(injected),
        "validation_anomaly_rate": round(
            validation_injected / len(validation_benchmark), 4
        ),
        "test_anomaly_rate": round(injected / len(benchmark), 4),
        "isolation_forest": isolation,
        "robust_z": robust_z,
        "rules": rules,
        "per_pattern_recall": {
            "isolation_forest": per_pattern_recall(benchmark, deployed_flags),
            "rules": per_pattern_recall(benchmark, rule_flags),
        },
    }


def plot_cv(folds: list[dict], output: Path) -> None:
    """Write the fold-by-fold stability figure."""
    output = Path(output)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    positions = np.arange(1, len(folds) + 1)
    series = (
        ("isolation_forest", "Isolation Forest", style.PALETTE["model"]),
        ("robust_z", "Robust z-score", style.PALETTE["sky"]),
        ("rules", "Rules", style.PALETTE["rules"]),
    )
    panels = (
        (axes[0], "pr_auc", "Threshold-free PR-AUC"),
        (axes[1], "f1", "F1 at validation-selected threshold"),
    )
    for axis, metric, title in panels:
        for method, label, color in series:
            values = [fold[method].get(metric, np.nan) for fold in folds]
            if all(pd.isna(value) for value in values):
                continue
            axis.plot(positions, values, marker="o", linewidth=2, label=label, color=color)
            axis.axhline(
                float(np.nanmean(values)),
                color=color,
                linestyle=":",
                linewidth=1,
                alpha=0.75,
            )
        axis.set_title(title)
        axis.set_xlabel("Expanding-window fold")
        axis.set_ylabel("PR-AUC" if metric == "pr_auc" else "F1")
        axis.set_ylim(0, 1.02)
        axis.set_xticks(positions)
        axis.grid(axis="y", color=style.PALETTE["border"], linewidth=0.8)
        axis.legend(frameon=False, fontsize=8)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    figure.suptitle("Time-ordered cross-validation: fold-by-fold stability", fontsize=12)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="StreamGuard data directory")
    parser.add_argument(
        "--feature-set",
        choices=tuple(FEATURE_SETS),
        default=DEFAULT_FEATURE_SET,
        help=f"Named model feature set (default: {DEFAULT_FEATURE_SET})",
    )
    parser.add_argument("--anomaly-fraction", type=float, default=DEFAULT_ANOMALY_FRACTION)
    parser.add_argument("--contamination", type=float, default=DEFAULT_CONTAMINATION)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--min-train-rows", type=int, default=MIN_TRAIN_ROWS)
    parser.add_argument("--min-eval-rows", type=int, default=MIN_EVAL_ROWS)
    parser.add_argument("--max-folds", type=int, default=MAX_FOLDS)
    args = parser.parse_args()

    if not 0 < args.anomaly_fraction < 0.5:
        parser.error("--anomaly-fraction must be between 0 and 0.5")
    if not 0 < args.contamination <= 0.5:
        parser.error("--contamination must be greater than 0 and at most 0.5")
    if args.min_train_rows < 1 or args.min_eval_rows < 1:
        parser.error("--min-train-rows and --min-eval-rows must be positive")

    data_dir = Path(args.data_dir)
    features_path = data_dir / "features" / "account_activity_5min.csv"
    reports_dir = data_dir / "reports"
    plots_dir = Path(__file__).resolve().parent / "plots"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    features = load_features(features_path, feature_set=args.feature_set)
    hour_blocks = _hour_blocks(features)
    available = rolling_origin_folds(
        features, args.min_train_rows, args.min_eval_rows
    )
    if not available:
        raise ValueError(
            "Cross-validation needs at least three one-hour blocks with enough "
            "rows; collect more data or lower --min-train-rows/--min-eval-rows."
        )
    selected = select_folds(available, args.max_folds)

    folds = []
    for index, fold in enumerate(selected, start=1):
        result = evaluate_fold(
            features,
            fold,
            feature_set=args.feature_set,
            anomaly_fraction=args.anomaly_fraction,
            contamination=args.contamination,
            seed=args.seed,
        )
        result = {"fold": index, **result}
        folds.append(result)
        print(
            f"Fold {index}: test {result['test_block']} | "
            f"IF F1 {result['isolation_forest']['f1']:.3f} | "
            f"z F1 {result['robust_z']['f1']:.3f} | "
            f"rules F1 {result['rules']['f1']:.3f}"
        )

    summary = summarize(folds)
    payload = {
        "method": "expanding-window rolling-origin over one-hour blocks",
        "config": {
            "feature_set": args.feature_set,
            "features": list(model_features(args.feature_set)),
            "contamination": args.contamination,
            "anomaly_fraction": args.anomaly_fraction,
            "seed": args.seed,
            "min_train_rows": args.min_train_rows,
            "min_eval_rows": args.min_eval_rows,
            "max_folds": args.max_folds,
            "blocks_total": int(hour_blocks.nunique()),
            "folds_available": len(available),
            "folds_used": len(folds),
        },
        "folds": folds,
        "summary": summary,
        "caveat": (
            "Each fold is a separate time-ordered split; the final fold mirrors "
            "the headline benchmark. Fold metrics measure recovery of planted "
            "synthetic anomalies, not human-labeled accuracy."
        ),
        "identifiers_exported": False,
    }

    summary_path = reports_dir / "evaluation_cv.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    figure_path = plots_dir / "15_cv_folds.png"
    plot_cv(folds, figure_path)

    print("\n=== STREAMGUARD CROSS-VALIDATION ===")
    print(
        f"Blocks: {payload['config']['blocks_total']} | "
        f"folds available: {len(available)} | used: {len(folds)}"
    )
    print(
        "| Fold | Test block | Train rows | Test rows | "
        "IF PR-AUC | IF F1 | Z PR-AUC | Z F1 | Rules F1 |"
    )
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fold in folds:
        isolation = fold["isolation_forest"]
        robust_z = fold["robust_z"]
        print(
            f"| {fold['fold']} | {fold['test_block']} | {fold['train_rows']:,} | "
            f"{fold['test_rows']:,} | {isolation['pr_auc']:.3f} | "
            f"{isolation['f1']:.3f} | {robust_z['pr_auc']:.3f} | "
            f"{robust_z['f1']:.3f} | {fold['rules']['f1']:.3f} |"
        )

    for method, label in (
        ("isolation_forest", "Isolation Forest"),
        ("robust_z", "Robust z-score"),
        ("rules", "Rules"),
    ):
        metrics = summary.get(method, {})
        for metric in ("pr_auc", "f1"):
            aggregate = metrics.get(metric)
            if aggregate:
                print(
                    f"{label} {metric}: {aggregate['mean']:.3f} "
                    f"± {aggregate['std']:.3f} "
                    f"(min {aggregate['min']:.3f}, max {aggregate['max']:.3f}, "
                    f"n={aggregate['n']})"
                )
    print(f"\nSummary: {summary_path}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()
