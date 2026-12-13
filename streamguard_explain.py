#!/usr/bin/env python3
"""Explain the benchmark Isolation Forest.

Three complementary views:

* global permutation importance - how much validation PR-AUC drops when a
  feature is shuffled;
* split usage - which features the trees actually split on, raw and
  depth-weighted;
* per-candidate local explanations - robust z-scores against the training
  distribution, mean isolation depth, and the feature that most often isolates
  the window.

The benchmark model is fitted on the clean training blocks. Labels come from
planted synthetic anomalies, so these explanations describe recovery of the
known patterns rather than real-world spam semantics. No identifiers or post
text are exported.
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
    fit_model,
    fit_robust_z,
    inject_anomalies,
    load_features,
    select_threshold,
    split_three_way,
)
from streamguard_model import DEFAULT_FEATURE_SET, FEATURE_SETS, model_features

style.apply_matplotlib_style()

PERMUTATION_REPEATS = 10
LOCAL_LIMIT = 300
DEPTH_SAMPLE = 2000
MIN_INJECTED = 200


def _parts(model):
    """Return the fitted imputer and Isolation Forest estimator."""
    return (
        model.named_steps["simpleimputer"],
        model.named_steps["isolationforest"],
    )


def _imputed_frame(model, frame, columns):
    """Impute a frame with the model's training medians."""
    imputer, _ = _parts(model)
    values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return imputer.transform(values)


def _scores_and_flags(model, frame, feature_set):
    """Score a frame and return (anomaly score, contamination flag)."""
    imputer, estimator = _parts(model)
    imputed = _imputed_frame(model, frame, model_features(feature_set))
    return -estimator.decision_function(imputed), estimator.predict(imputed) == -1


def permutation_importance(
    model,
    frame,
    labels,
    feature_names,
    *,
    repeats=PERMUTATION_REPEATS,
    seed=RANDOM_STATE,
):
    """Drop in validation PR-AUC when each feature is shuffled."""
    labels = np.asarray(labels, dtype=int)
    imputed = _imputed_frame(model, frame, feature_names)
    _, estimator = _parts(model)
    baseline_scores = -estimator.decision_function(imputed)
    baseline = float(average_precision_score(labels, baseline_scores))
    rng = np.random.default_rng(seed)

    rows = []
    for index, feature in enumerate(feature_names):
        drops = []
        for _ in range(repeats):
            shuffled = imputed.copy()
            shuffled[:, index] = rng.permutation(shuffled[:, index])
            scores = -estimator.decision_function(shuffled)
            drops.append(baseline - float(average_precision_score(labels, scores)))
        rows.append(
            {
                "feature": feature,
                "mean_drop": round(float(np.mean(drops)), 4),
                "std_drop": round(float(np.std(drops)), 4),
            }
        )
    rows.sort(key=lambda item: item["mean_drop"], reverse=True)
    return {
        "baseline_pr_auc": round(baseline, 4),
        "repeats": int(repeats),
        "features": rows,
    }


def split_importance(model, feature_names):
    """Share of tree splits per feature, raw and depth-weighted."""
    _, estimator = _parts(model)
    counts = np.zeros(len(feature_names), dtype=float)
    weighted = np.zeros(len(feature_names), dtype=float)
    for tree in estimator.estimators_:
        tree_ = tree.tree_
        feature = tree_.feature
        left = tree_.children_left
        right = tree_.children_right
        stack = [(0, 0)]
        while stack:
            node, depth = stack.pop()
            if left[node] == -1:
                continue
            index = int(feature[node])
            counts[index] += 1
            weighted[index] += 2.0 ** (-depth)
            stack.append((int(left[node]), depth + 1))
            stack.append((int(right[node]), depth + 1))

    total = counts.sum()
    weighted_total = weighted.sum()
    rows = []
    for index, name in enumerate(feature_names):
        rows.append(
            {
                "feature": name,
                "splits": int(counts[index]),
                "share": round(float(counts[index] / total), 4) if total else 0.0,
                "depth_weighted_share": (
                    round(float(weighted[index] / weighted_total), 4)
                    if weighted_total
                    else 0.0
                ),
            }
        )
    rows.sort(key=lambda item: item["share"], reverse=True)
    return rows


def hyperparameter_sweep(
    train,
    validation_frame,
    labels,
    *,
    feature_set,
    seed,
    contamination,
    n_estimators_options=(50, 100, 200, 400),
    sample_options=(128, 256, 512),
    contamination_options=(0.01, 0.02, 0.05),
):
    """Score a small grid of Isolation Forest settings on the validation block."""
    labels = np.asarray(labels, dtype=int)
    configs = []
    for value in n_estimators_options:
        configs.append(
            {
                "parameter": "n_estimators",
                "value": int(value),
                "n_estimators": int(value),
                "max_samples": "auto",
                "contamination": contamination,
                "default": int(value) == 200,
            }
        )
    available_samples = [
        value for value in sample_options if int(value) <= len(train)
    ]
    for value in ["auto", *available_samples]:
        configs.append(
            {
                "parameter": "max_samples",
                "value": value,
                "n_estimators": 200,
                "max_samples": value,
                "contamination": contamination,
                "default": value == "auto",
            }
        )
    for value in contamination_options:
        configs.append(
            {
                "parameter": "contamination",
                "value": float(value),
                "n_estimators": 200,
                "max_samples": "auto",
                "contamination": float(value),
                "default": abs(float(value) - contamination) < 1e-12,
            }
        )

    rows = []
    for config in configs:
        model = fit_model(
            train,
            config["contamination"],
            feature_set=feature_set,
            n_estimators=config["n_estimators"],
            max_samples=config["max_samples"],
            random_state=seed,
        )
        scores, flags = _scores_and_flags(model, validation_frame, feature_set)
        rows.append(
            {
                **config,
                "pr_auc": round(float(average_precision_score(labels, scores)), 4),
                "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
                "flagged_rate": round(float(flags.mean()), 4),
            }
        )
    return rows


def isolation_depths(estimator, imputed, tree_limit=None):
    """Mean isolation depth and per-feature isolating counts for each row."""
    trees = estimator.estimators_
    if tree_limit is not None:
        trees = trees[:tree_limit]
    n_rows, n_features = imputed.shape
    depths = np.zeros(n_rows, dtype=float)
    isolating = np.zeros((n_rows, n_features), dtype=float)
    for tree in trees:
        tree_ = tree.tree_
        feature = tree_.feature
        threshold = tree_.threshold
        left = tree_.children_left
        right = tree_.children_right
        for row in range(n_rows):
            node = 0
            depth = 0
            last_feature = -1
            while left[node] != -1:
                index = int(feature[node])
                last_feature = index
                if imputed[row, index] <= threshold[node]:
                    node = int(left[node])
                else:
                    node = int(right[node])
                depth += 1
            depths[row] += depth
            if last_feature >= 0:
                isolating[row, last_feature] += 1
    count = max(len(trees), 1)
    return depths / count, isolating / count


def local_explanations(
    benchmark,
    scores,
    model,
    train,
    *,
    feature_set,
    threshold,
    limit=LOCAL_LIMIT,
    depth_sample=DEPTH_SAMPLE,
    seed=RANDOM_STATE,
):
    """Explain the highest-scoring test windows and every planted anomaly."""
    feature_names = list(model_features(feature_set))
    _, estimator = _parts(model)
    imputed = _imputed_frame(model, benchmark, feature_names)
    labels = benchmark["label"].to_numpy(dtype=int)
    patterns = benchmark["pattern"].astype(str).to_numpy()
    scores = np.asarray(scores, dtype=float)

    stats = fit_robust_z(train, feature_set=feature_set)
    median = np.asarray(stats["median"], dtype=float)
    scale = np.asarray(stats["scale"], dtype=float)
    deviations = np.abs((imputed - median) / scale)
    top_index = deviations.argmax(axis=1)
    top_value = deviations.max(axis=1)

    train_imputed = _imputed_frame(model, train, feature_names)
    rng = np.random.default_rng(seed)
    if len(train_imputed) > depth_sample:
        sample = rng.choice(len(train_imputed), size=depth_sample, replace=False)
        train_imputed = train_imputed[sample]
    train_depths, _ = isolation_depths(estimator, train_imputed)

    injected = np.where(labels == 1)[0]
    top_rows = np.argsort(-scores)[: max(int(limit), 1)]
    selected = np.unique(np.concatenate([injected, top_rows]))
    if len(selected) == 0:
        return []

    selected_imputed = imputed[selected]
    depths, isolating = isolation_depths(estimator, selected_imputed)
    records = []
    for position, row_index in enumerate(selected):
        isolating_index = int(isolating[position].argmax())
        record = {
            "window_start": pd.Timestamp(
                benchmark.iloc[row_index]["window_start"]
            ).isoformat(),
            **{
                feature: round(float(selected_imputed[position, column]), 4)
                for column, feature in enumerate(feature_names)
            },
            "anomaly_score": round(float(scores[row_index]), 6),
            "is_flagged": bool(scores[row_index] >= threshold),
            "label": int(labels[row_index]),
            "pattern": patterns[row_index],
            "isolation_depth_mean": round(float(depths[position]), 4),
            "depth_percentile": round(
                float((train_depths <= depths[position]).mean()), 4
            ),
            "isolating_feature": feature_names[isolating_index],
            "top_deviating_feature": feature_names[int(top_index[row_index])],
            "top_deviation_z": round(float(top_value[row_index]), 4),
        }
        for column, feature in enumerate(feature_names):
            record[f"z_{feature}"] = round(
                float(deviations[row_index, column]), 4
            )
        records.append(record)
    records.sort(key=lambda item: item["anomaly_score"], reverse=True)
    return records


def _depth_summary(depths):
    values = np.asarray(depths, dtype=float)
    return {
        "mean": round(float(values.mean()), 4),
        "median": round(float(np.median(values)), 4),
        "p10": round(float(np.percentile(values, 10)), 4),
        "p90": round(float(np.percentile(values, 90)), 4),
        "n": int(values.size),
    }


def plot_importance(payload, output):
    """Write the permutation + split importance figure."""
    permutation = payload["global"]["permutation_importance"]["features"]
    split = payload["global"]["split_importance"]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    labels = [item["feature"] for item in permutation][::-1]
    means = [item["mean_drop"] for item in permutation][::-1]
    errors = [item["std_drop"] for item in permutation][::-1]
    axes[0].barh(
        labels,
        means,
        xerr=errors,
        color=style.PALETTE["model"],
        alpha=0.88,
        capsize=3,
    )
    axes[0].set_title("Permutation importance")
    axes[0].set_xlabel("Validation PR-AUC drop when shuffled")
    axes[0].axvline(0, color=style.PALETTE["border"], linewidth=1)

    ordered = sorted(split, key=lambda item: item["share"])
    positions = np.arange(len(ordered))
    axes[1].barh(
        positions - 0.2,
        [item["share"] for item in ordered],
        height=0.4,
        color=style.PALETTE["model"],
        label="Split share",
    )
    axes[1].barh(
        positions + 0.2,
        [item["depth_weighted_share"] for item in ordered],
        height=0.4,
        color=style.PALETTE["sky"],
        label="Depth-weighted",
    )
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels([item["feature"] for item in ordered])
    axes[1].set_title("Where the trees split")
    axes[1].set_xlabel("Share of splits")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")

    for axis in axes:
        axis.grid(axis="x", color=style.PALETTE["border"], linewidth=0.8)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    figure.suptitle("Why the Isolation Forest flags a window", fontsize=12)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_hyperparameters(rows, output):
    """Write the parameter-sensitivity figure."""
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    panels = (
        ("n_estimators", "pr_auc", "Trees", "Validation PR-AUC"),
        ("max_samples", "pr_auc", "Max samples", "Validation PR-AUC"),
        ("contamination", "flagged_rate", "Contamination", "Flagged rate"),
    )
    for axis, (parameter, metric, xlabel, ylabel) in zip(axes, panels):
        series = [row for row in rows if row["parameter"] == parameter]
        positions = np.arange(len(series))
        values = [row[metric] for row in series]
        axis.plot(
            positions,
            values,
            marker="o",
            linewidth=2,
            color=style.PALETTE["model"],
        )
        axis.set_xticks(positions)
        axis.set_xticklabels([str(row["value"]) for row in series])
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        for position, row in zip(positions, series):
            if row.get("default"):
                axis.axvline(
                    position,
                    color=style.PALETTE["rules"],
                    linestyle=":",
                    linewidth=1,
                )
        axis.grid(axis="y", color=style.PALETTE["border"], linewidth=0.8)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    figure.suptitle("Parameter sensitivity on the validation block", fontsize=12)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--feature-set",
        choices=tuple(FEATURE_SETS),
        default=DEFAULT_FEATURE_SET,
    )
    parser.add_argument("--anomaly-fraction", type=float, default=DEFAULT_ANOMALY_FRACTION)
    parser.add_argument("--contamination", type=float, default=DEFAULT_CONTAMINATION)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--permutation-repeats", type=int, default=PERMUTATION_REPEATS)
    parser.add_argument("--local-limit", type=int, default=LOCAL_LIMIT)
    parser.add_argument("--depth-sample", type=int, default=DEPTH_SAMPLE)
    args = parser.parse_args()

    if args.permutation_repeats < 1:
        parser.error("--permutation-repeats must be at least 1")
    if args.local_limit < 1 or args.depth_sample < 1:
        parser.error("--local-limit and --depth-sample must be positive")

    data_dir = Path(args.data_dir)
    features_path = data_dir / "features" / "account_activity_5min.csv"
    reports_dir = data_dir / "reports"
    plots_dir = Path(__file__).resolve().parent / "plots"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    features = load_features(features_path, feature_set=args.feature_set)
    train, validation, test = split_three_way(features)
    feature_names = list(model_features(args.feature_set))

    validation_count = max(
        MIN_INJECTED, int(round(args.anomaly_fraction * len(validation)))
    )
    test_count = max(MIN_INJECTED, int(round(args.anomaly_fraction * len(test))))
    validation_benchmark, _ = inject_anomalies(
        validation, validation_count, np.random.default_rng(args.seed + 1)
    )
    benchmark, _ = inject_anomalies(
        test, test_count, np.random.default_rng(args.seed)
    )
    validation_labels = validation_benchmark["label"].to_numpy(dtype=int)

    model = fit_model(train, args.contamination, feature_set=args.feature_set)
    validation_scores, _ = _scores_and_flags(
        model, validation_benchmark, args.feature_set
    )
    threshold = select_threshold(validation_labels, validation_scores)
    test_scores, _ = _scores_and_flags(model, benchmark, args.feature_set)

    permutation = permutation_importance(
        model,
        validation_benchmark,
        validation_labels,
        feature_names,
        repeats=args.permutation_repeats,
        seed=args.seed,
    )
    split = split_importance(model, feature_names)
    sweep = hyperparameter_sweep(
        train,
        validation_benchmark,
        validation_labels,
        feature_set=args.feature_set,
        seed=args.seed,
        contamination=args.contamination,
    )
    local = local_explanations(
        benchmark,
        test_scores,
        model,
        train,
        feature_set=args.feature_set,
        threshold=threshold["threshold"],
        limit=args.local_limit,
        depth_sample=args.depth_sample,
        seed=args.seed,
    )

    _, estimator = _parts(model)
    train_imputed = _imputed_frame(model, train, feature_names)
    test_imputed = _imputed_frame(model, benchmark, feature_names)
    rng = np.random.default_rng(args.seed)
    if len(train_imputed) > args.depth_sample:
        train_imputed = train_imputed[
            rng.choice(len(train_imputed), size=args.depth_sample, replace=False)
        ]
    if len(test_imputed) > args.depth_sample:
        test_imputed = test_imputed[
            rng.choice(len(test_imputed), size=args.depth_sample, replace=False)
        ]
    train_depths, _ = isolation_depths(estimator, train_imputed)
    test_depths, _ = isolation_depths(estimator, test_imputed)

    payload = {
        "method": (
            "benchmark Isolation Forest fitted on the clean training blocks; "
            "explanations use planted anomalies for labels"
        ),
        "config": {
            "feature_set": args.feature_set,
            "features": feature_names,
            "contamination": args.contamination,
            "anomaly_fraction": args.anomaly_fraction,
            "seed": args.seed,
            "permutation_repeats": args.permutation_repeats,
            "local_limit": args.local_limit,
            "depth_sample": args.depth_sample,
            "threshold": threshold["threshold"],
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
        },
        "validation": {
            "pr_auc": permutation["baseline_pr_auc"],
            "roc_auc": round(
                float(roc_auc_score(validation_labels, validation_scores)), 4
            ),
            "threshold": threshold["threshold"],
        },
        "global": {
            "permutation_importance": permutation,
            "split_importance": split,
            "isolation_depth": {
                "train": _depth_summary(train_depths),
                "test": _depth_summary(test_depths),
            },
        },
        "hyperparameters": sweep,
        "caveat": (
            "Labels are planted synthetic anomalies. Importance and explanations "
            "describe recovery of those patterns, not real-world spam semantics."
        ),
        "identifiers_exported": False,
    }

    global_path = reports_dir / "explain_global.json"
    global_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    local_path = reports_dir / "explain_local.csv"
    pd.DataFrame(local).to_csv(local_path, index=False)
    plot_importance(payload, plots_dir / "12_feature_importance.png")
    plot_hyperparameters(sweep, plots_dir / "16_hyperparameter_sensitivity.png")

    print("\n=== STREAMGUARD EXPLAINABILITY ===")
    print(f"Validation PR-AUC: {payload['validation']['pr_auc']:.3f}")
    print("Permutation importance (validation PR-AUC drop):")
    for row in permutation["features"]:
        print(
            f"  {row['feature']}: {row['mean_drop']:+.4f} "
            f"± {row['std_drop']:.4f}"
        )
    print("Tree split share:")
    for row in split:
        print(f"  {row['feature']}: {row['share']:.3f}")
    print(
        f"Isolation depth (train mean {payload['global']['isolation_depth']['train']['mean']:.2f}, "
        f"test mean {payload['global']['isolation_depth']['test']['mean']:.2f})"
    )
    print(f"Local explanations: {len(local)} rows")
    print(f"Summary: {global_path}")
    print(f"Local rows: {local_path}")
    print(f"Figures: {plots_dir / '12_feature_importance.png'}, "
          f"{plots_dir / '16_hyperparameter_sensitivity.png'}")


if __name__ == "__main__":
    main()
