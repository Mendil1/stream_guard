#!/usr/bin/env python3
"""Planted-anomaly benchmark and labeled evaluation for StreamGuard.

The real dataset has no ground-truth labels. This script creates a controlled
benchmark by injecting known synthetic anomaly windows into a held-out (later)
time period, then evaluates the explainable rules and Isolation Forest with
standard classification metrics.

Important: non-injected rows are treated as normal. This measures detection of
known synthetic patterns, not the real-world prevalence of spam or bots.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline

from streamguard_detect import detect
from streamguard_model import DEFAULT_FEATURE_SET, FEATURE_SETS, model_features
import streamguard_style as style

style.apply_matplotlib_style()

RANDOM_STATE = 42
DEFAULT_CONTAMINATION = 0.02
DEFAULT_ANOMALY_FRACTION = 0.01
DEFAULT_BOOTSTRAP = 300
MIN_BLOCK_SHARE = 0.25

PATTERNS = ("BURST_SPAM", "LINK_FARM", "DELETE_REPOST", "COORDINATED_CLUSTER")


def load_features(path, feature_set=DEFAULT_FEATURE_SET):
    """Load and validate the account/window feature table."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature file not found: {path}. Run streamguard_features.py first."
        )

    features = pd.read_csv(path)
    columns = model_features(feature_set)
    required = ["did", "window_start", *columns]
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(f"Feature file is missing required columns: {', '.join(missing)}")

    features["window_start"] = pd.to_datetime(
        features["window_start"], utc=True, errors="coerce"
    )
    features = (
        features.dropna(subset=["window_start"])
        .sort_values("window_start")
        .reset_index(drop=True)
    )
    if len(features) < 20:
        raise ValueError("At least 20 account-window rows are required for the benchmark.")
    return features


def split_three_way(features):
    """Split into train/validation/test using whole one-hour blocks.

    The earliest hour blocks form the training period, the penultimate block is
    validation, and the final block is the untouched test period. This keeps a
    strict time order and never splits a five-minute window across sets.

    A block with fewer than ``MIN_BLOCK_SHARE`` of the median block's rows is
    treated as partial (for example, the first or last few minutes of a spaced
    collection session) and cannot define validation or test. This prevents a
    one-minute tail from becoming the headline test set; such a block is
    excluded when it falls after validation and otherwise stays in training.
    """
    hour_blocks = features["window_start"].dt.floor("1h")
    blocks = np.sort(hour_blocks.unique())
    if len(blocks) < 3:
        raise ValueError("At least three distinct one-hour blocks are required.")

    counts = hour_blocks.value_counts()
    median_rows = float(np.median(counts.to_numpy()))
    min_rows = max(10.0, MIN_BLOCK_SHARE * median_rows)
    usable = [
        block for block in blocks if counts.get(block, 0) >= min_rows
    ]
    if len(usable) < 3:
        raise ValueError(
            "Too few non-partial one-hour blocks for a train/validation/test split."
        )

    validation_block = usable[-2]
    test_block = usable[-1]
    train_blocks = [block for block in blocks if block < validation_block]

    train = features.loc[hour_blocks.isin(train_blocks)].copy()
    validation = features.loc[hour_blocks == validation_block].copy()
    test = features.loc[hour_blocks == test_block].copy()

    if min(len(train), len(validation), len(test)) < 10:
        raise ValueError(
            "Hour-block split leaves too few rows in train, validation, or test."
        )
    return train, validation, test


def enriched_pattern_values(pattern, posts, links, text, rng):
    """Coherent enriched-feature values for one injected anomaly window.

    The values follow each pattern's story (for example, a link farm has many
    distinct link hosts and a high link density) instead of being independent
    noise, so an enriched model is not rewarded for incoherent rows.
    """
    link_density = round(links / posts, 4) if posts else 0.0
    if pattern == "BURST_SPAM":
        values = {
            "lang_count": int(rng.integers(1, 3)),
            "non_english_share": round(float(rng.uniform(0.0, 0.2)), 4),
            "reply_share": 0.0,
            "hashtag_count": int(rng.integers(0, 4)),
            "mention_count": int(rng.integers(0, 3)),
            "text_length_max": round(text + float(rng.uniform(0, 30)), 2),
            "text_length_std": round(float(rng.uniform(0, 12)), 2),
            "duplicate_text_share": round(float(rng.uniform(0.3, 0.9)), 4),
            "short_post_share": round(float(rng.uniform(0.5, 1.0)), 4),
            "link_density": link_density,
            "unique_link_hosts": (
                int(min(links, rng.integers(1, 3))) if links else 0
            ),
        }
    elif pattern == "LINK_FARM":
        values = {
            "lang_count": int(rng.integers(1, 4)),
            "non_english_share": round(float(rng.uniform(0.0, 0.3)), 4),
            "reply_share": round(float(rng.uniform(0.0, 0.05)), 4),
            "hashtag_count": int(rng.integers(0, 3)),
            "mention_count": int(rng.integers(0, 3)),
            "text_length_max": round(text + float(rng.uniform(10, 50)), 2),
            "text_length_std": round(float(rng.uniform(0, 15)), 2),
            "duplicate_text_share": round(float(rng.uniform(0.05, 0.4)), 4),
            "short_post_share": round(float(rng.uniform(0.1, 0.5)), 4),
            "link_density": link_density,
            "unique_link_hosts": (
                int(min(links, rng.integers(2, 9))) if links else 0
            ),
        }
    elif pattern == "DELETE_REPOST":
        values = {
            "lang_count": int(rng.integers(1, 3)),
            "non_english_share": round(float(rng.uniform(0.0, 0.2)), 4),
            "reply_share": round(float(rng.uniform(0.1, 0.4)), 4),
            "hashtag_count": int(rng.integers(0, 3)),
            "mention_count": int(rng.integers(0, 3)),
            "text_length_max": round(text + float(rng.uniform(0, 25)), 2),
            "text_length_std": round(float(rng.uniform(0, 12)), 2),
            "duplicate_text_share": round(float(rng.uniform(0.4, 0.9)), 4),
            "short_post_share": round(float(rng.uniform(0.2, 0.6)), 4),
            "link_density": link_density,
            "unique_link_hosts": (
                int(min(links, rng.integers(0, 4))) if links else 0
            ),
        }
    elif pattern == "COORDINATED_CLUSTER":
        values = {
            "lang_count": int(rng.integers(2, 5)),
            "non_english_share": round(float(rng.uniform(0.2, 0.7)), 4),
            "reply_share": round(float(rng.uniform(0.0, 0.05)), 4),
            "hashtag_count": int(rng.integers(1, 5)),
            "mention_count": int(rng.integers(1, 5)),
            "text_length_max": round(text + float(rng.uniform(10, 60)), 2),
            "text_length_std": round(float(rng.uniform(0, 15)), 2),
            "duplicate_text_share": round(float(rng.uniform(0.0, 0.3)), 4),
            "short_post_share": round(float(rng.uniform(0.0, 0.3)), 4),
            "link_density": link_density,
            "unique_link_hosts": (
                int(min(links, rng.integers(2, 6))) if links else 0
            ),
        }
    else:
        raise ValueError(f"Unknown anomaly pattern: {pattern}")
    return values


def make_anomaly_row(pattern, window_start, index, rng):
    """Create one synthetic anomaly window for a named pattern."""
    if pattern == "BURST_SPAM":
        posts = int(rng.integers(15, 41))
        deletes = int(rng.integers(0, 3))
        links = int(rng.integers(1, 4))
        text = float(rng.uniform(10, 60))
    elif pattern == "LINK_FARM":
        posts = int(rng.integers(5, 11))
        deletes = int(rng.integers(0, 2))
        links = int(rng.integers(5, 16))
        text = float(rng.uniform(20, 120))
    elif pattern == "DELETE_REPOST":
        posts = int(rng.integers(10, 21))
        deletes = int(rng.integers(5, 16))
        links = int(rng.integers(0, 6))
        text = float(rng.uniform(20, 100))
    elif pattern == "COORDINATED_CLUSTER":
        posts = int(rng.integers(3, 9))
        deletes = int(rng.integers(0, 2))
        links = int(rng.integers(8, 21))
        text = float(rng.uniform(30, 150))
    else:
        raise ValueError(f"Unknown anomaly pattern: {pattern}")

    return {
        "did": f"did:example:injected-{pattern.lower()}-{index:06d}",
        "window_start": window_start,
        "posts_created": posts,
        "delete_count": deletes,
        "links_count": links,
        "avg_text_length": round(text, 2),
        "posts_per_minute": round(posts / 5.0, 2),
        **enriched_pattern_values(
            pattern,
            posts,
            links,
            text,
            np.random.default_rng(
                1_000_003 + index * 97 + sum(ord(char) for char in pattern)
            ),
        ),
        "label": 1,
        "pattern": pattern,
    }


def inject_anomalies(test, anomaly_count, rng):
    """Return a copy of the test period with synthetic anomaly rows appended."""
    test = test.copy()
    test["label"] = 0
    test["pattern"] = "real"

    windows = np.sort(test["window_start"].dropna().unique())
    if len(windows) == 0:
        raise ValueError("Test period has no valid window timestamps.")

    # Coordinated clusters share a small pool of windows so groups look coordinated.
    cluster_pool = rng.choice(windows, size=min(10, len(windows)), replace=False)

    weights = (0.25, 0.25, 0.20, 0.30)
    counts = [int(round(anomaly_count * weight)) for weight in weights]
    counts[0] += anomaly_count - sum(counts)

    rows = []
    injected_index = 0
    for pattern, count in zip(PATTERNS, counts):
        for _ in range(count):
            if pattern == "COORDINATED_CLUSTER":
                window_start = cluster_pool[int(rng.integers(0, len(cluster_pool)))]
            else:
                window_start = windows[int(rng.integers(0, len(windows)))]
            rows.append(make_anomaly_row(pattern, window_start, injected_index, rng))
            injected_index += 1

    injected = pd.DataFrame(rows)
    return pd.concat([test, injected], ignore_index=True), len(injected)


def rule_flags_for(features):
    """Apply the existing explainable rule detector row by row."""
    return np.array(
        [bool(detect(row)[0]) for row in features.to_dict(orient="records")],
        dtype=bool,
    )


def fit_model(
    train,
    contamination,
    feature_set=DEFAULT_FEATURE_SET,
    *,
    n_estimators=200,
    max_samples="auto",
    random_state=RANDOM_STATE,
):
    """Fit an Isolation Forest on the clean training period."""
    columns = model_features(feature_set)
    train_values = train.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        ),
    )
    model.fit(train_values)
    return model


def score_frame(model, frame, feature_set=DEFAULT_FEATURE_SET):
    """Score a feature frame with an already-fitted model."""
    values = frame.loc[:, model_features(feature_set)].apply(
        pd.to_numeric, errors="coerce"
    )
    estimator = model.named_steps["isolationforest"]
    imputer = model.named_steps["simpleimputer"]
    imputed = imputer.transform(values)

    scores = -estimator.decision_function(imputed)
    flags = estimator.predict(imputed) == -1
    return scores, flags


def fit_robust_z(train, feature_set=DEFAULT_FEATURE_SET):
    """Fit per-feature median and robust scale (1.4826 * MAD) on the train period."""
    values = train.loc[:, model_features(feature_set)].apply(
        pd.to_numeric, errors="coerce"
    )
    median = values.median().to_numpy(dtype=float)
    mad = (values - median).abs().median().to_numpy(dtype=float)
    scale = 1.4826 * mad
    fallback = values.std(ddof=0).to_numpy(dtype=float)
    scale = np.where(scale > 0, scale, np.where(fallback > 0, fallback, 1.0))
    return {"median": median, "scale": scale}


def robust_z_scores(stats, frame, feature_set=DEFAULT_FEATURE_SET):
    """Score rows by the largest absolute robust z-score across the model features."""
    values = frame.loc[:, model_features(feature_set)].apply(
        pd.to_numeric, errors="coerce"
    )
    matrix = values.to_numpy(dtype=float)
    matrix = np.where(np.isnan(matrix), stats["median"], matrix)
    z_scores = np.abs((matrix - stats["median"]) / stats["scale"])
    return z_scores.max(axis=1)


def binary_metrics(labels, flags):
    """Precision, recall, F1 and flagged volume for a binary detector."""
    return {
        "flagged": int(np.sum(flags)),
        "precision": round(float(precision_score(labels, flags, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, flags, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, flags, zero_division=0)), 4),
    }


def per_pattern_recall(frame, flags):
    """Detection rate for each planted anomaly pattern at a fixed threshold."""
    labels = frame["label"].to_numpy(dtype=int)
    patterns = frame["pattern"].to_numpy()
    injected = labels == 1
    result = {}
    for name in PATTERNS:
        mask = injected & (patterns == name)
        total = int(mask.sum())
        detected = int(np.sum(flags[mask]))
        result[name] = {
            "injected": total,
            "detected": detected,
            "recall": round(detected / total, 4) if total else None,
        }
    return result


def precision_at_k(labels, scores, k):
    """Precision and recall among the top-k highest-scoring rows."""
    k = min(k, len(labels))
    order = np.argsort(-scores, kind="stable")[:k]
    hits = int(np.sum(labels[order]))
    positives = int(np.sum(labels))
    return {
        "k": int(k),
        "precision": round(hits / k, 4) if k else 0.0,
        "recall": round(hits / positives, 4) if positives else 0.0,
    }


def bootstrap_ci(labels, scores, metric, iterations, rng):
    """Percentile bootstrap confidence interval for a score-based metric."""
    values = []
    n = len(labels)
    for _ in range(iterations):
        indices = rng.integers(0, n, n)
        sample_labels = labels[indices]
        if sample_labels.sum() == 0 or sample_labels.sum() == n:
            continue
        values.append(metric(sample_labels, scores[indices]))
    if not values:
        return [None, None]
    return [
        round(float(np.percentile(values, 2.5)), 4),
        round(float(np.percentile(values, 97.5)), 4),
    ]


def select_threshold(labels, scores):
    """Select a single score threshold using validation labels only."""
    precision_curve, recall_curve, thresholds = precision_recall_curve(labels, scores)
    if len(thresholds) == 0:
        threshold = float(np.min(scores)) - 1e-9
    else:
        f1_curve = 2 * precision_curve * recall_curve / (
            precision_curve + recall_curve + 1e-12
        )
        best_index = int(np.argmax(f1_curve[:-1]))
        threshold = float(thresholds[best_index])

    flags = scores >= threshold
    return {
        "method": "maximize F1 on validation",
        "threshold": round(threshold, 6),
        "flagged": int(np.sum(flags)),
        "precision": round(float(precision_score(labels, flags, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, flags, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, flags, zero_division=0)), 4),
    }


def score_metrics(labels, scores, flags, bootstrap, rng):
    """Threshold-free and threshold-based metrics for a score-based detector."""
    return {
        "pr_auc": round(float(average_precision_score(labels, scores)), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "pr_auc_95ci": bootstrap_ci(
            labels, scores, average_precision_score, bootstrap, rng
        ),
        "roc_auc_95ci": bootstrap_ci(labels, scores, roc_auc_score, bootstrap, rng),
        "precision_at_100": precision_at_k(labels, scores, 100),
        "precision_at_200": precision_at_k(labels, scores, 200),
        "at_selected_threshold": binary_metrics(labels, flags),
    }


def model_metrics(labels, scores, flags, deployed_flags, threshold, bootstrap, rng):
    """Full score-based evaluation for the Isolation Forest.

    ``deployed_flags`` are the flags produced by the threshold selected on the
    validation block; they are the operating point reported as the headline
    result. The contamination-threshold flags are kept only for reference.
    """
    precision_curve, recall_curve, thresholds = precision_recall_curve(labels, scores)
    f1_curve = 2 * precision_curve * recall_curve / (
        precision_curve + recall_curve + 1e-12
    )
    best_index = int(np.argmax(f1_curve[:-1])) if len(thresholds) else 0
    best_threshold = float(thresholds[best_index]) if len(thresholds) else None
    best_f1 = float(f1_curve[best_index]) if len(thresholds) else 0.0

    at_flag = binary_metrics(labels, flags)
    return {
        "pr_auc": round(float(average_precision_score(labels, scores)), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "pr_auc_95ci": bootstrap_ci(
            labels, scores, average_precision_score, bootstrap, rng
        ),
        "roc_auc_95ci": bootstrap_ci(labels, scores, roc_auc_score, bootstrap, rng),
        "precision_at_100": precision_at_k(labels, scores, 100),
        "precision_at_200": precision_at_k(labels, scores, 200),
        "selected_threshold": round(float(threshold), 6),
        "at_selected_threshold": binary_metrics(labels, deployed_flags),
        "at_contamination_threshold": at_flag,
        "best_f1": round(best_f1, 4),
        "best_f1_threshold": round(best_threshold, 6) if best_threshold is not None else None,
        "best_f1_note": (
            "Oracle upper bound: the threshold is selected on the test labels, so it is "
            "not a deployable threshold and is reported only for reference."
        ),
    }


def plot_pr_curve(labels, model_scores, baseline_scores, output):
    model_precision, model_recall, _ = precision_recall_curve(labels, model_scores)
    base_precision, base_recall, _ = precision_recall_curve(labels, baseline_scores)
    model_ap = average_precision_score(labels, model_scores)
    base_ap = average_precision_score(labels, baseline_scores)

    plt.figure(figsize=(7, 5))
    plt.plot(
        model_recall,
        model_precision,
        color=style.PALETTE["model"],
        linewidth=2,
        label=f"Isolation Forest (AP={model_ap:.3f})",
    )
    plt.plot(
        base_recall,
        base_precision,
        color=style.PALETTE["rules"],
        linewidth=2,
        linestyle="--",
        label=f"Robust z-score (AP={base_ap:.3f})",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall on the planted-anomaly test block")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def plot_confusion(labels, flags, output):
    matrix = confusion_matrix(labels, flags, labels=[0, 1])
    cmap = LinearSegmentedColormap.from_list(
        "streamguard_indigo",
        [style.PALETTE["primary_soft"], style.PALETTE["primary"]],
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap=cmap)
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color=(
                    style.PALETTE["surface"]
                    if matrix[row, column] > matrix.max() / 2
                    else style.PALETTE["ink"]
                ),
                fontsize=12,
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Anomaly"])
    ax.set_yticklabels(["Normal", "Anomaly"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual (planted label)")
    ax.set_title("Confusion matrix at validation-selected threshold")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def plot_scores(labels, scores, output, threshold=None):
    plt.figure(figsize=(7, 5))
    plt.hist(
        scores[labels == 0],
        bins=60,
        alpha=0.6,
        label="Normal (real rows)",
        color=style.PALETTE["muted"],
    )
    plt.hist(
        scores[labels == 1],
        bins=60,
        alpha=0.7,
        label="Injected anomaly",
        color=style.PALETTE["anomaly"],
    )
    if threshold is not None:
        plt.axvline(
            threshold,
            color=style.PALETTE["ink"],
            linestyle="--",
            linewidth=1.5,
            label=f"Selected threshold ({threshold:.4f})",
        )
    plt.xlabel("Anomaly score (higher = more unusual)")
    plt.ylabel("Account windows (log scale)")
    plt.yscale("log")
    plt.title("Anomaly score distribution: normal vs planted anomaly")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="StreamGuard data directory")
    parser.add_argument("--anomaly-fraction", type=float, default=DEFAULT_ANOMALY_FRACTION)
    parser.add_argument("--contamination", type=float, default=DEFAULT_CONTAMINATION)
    parser.add_argument(
        "--feature-set",
        choices=tuple(FEATURE_SETS),
        default=DEFAULT_FEATURE_SET,
        help=f"Named model feature set (default: {DEFAULT_FEATURE_SET})",
    )
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    if not 0 < args.anomaly_fraction < 0.5:
        parser.error("--anomaly-fraction must be between 0 and 0.5")
    if not 0 < args.contamination <= 0.5:
        parser.error("--contamination must be greater than 0 and at most 0.5")
    if args.bootstrap < 1:
        parser.error("--bootstrap must be at least 1")

    data_dir = Path(args.data_dir)
    features_path = data_dir / "features" / "account_activity_5min.csv"
    reports_dir = data_dir / "reports"
    plots_dir = Path(__file__).resolve().parent / "plots"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    features = load_features(features_path, feature_set=args.feature_set)
    train, validation, test = split_three_way(features)

    # Independent RNG streams keep validation injection, test injection, and
    # bootstrap resampling reproducible even when one of them changes.
    validation_rng = np.random.default_rng(args.seed + 1)
    test_rng = np.random.default_rng(args.seed)
    bootstrap_rng = np.random.default_rng(args.seed + 2)

    validation_count = max(200, int(round(args.anomaly_fraction * len(validation))))
    validation_benchmark, validation_injected = inject_anomalies(
        validation, validation_count, validation_rng
    )

    anomaly_count = max(200, int(round(args.anomaly_fraction * len(test))))
    benchmark, injected = inject_anomalies(test, anomaly_count, test_rng)

    validation_labels = validation_benchmark["label"].to_numpy(dtype=int)
    labels = benchmark["label"].to_numpy(dtype=int)
    rule_flags = rule_flags_for(benchmark)

    # Fit once on the clean train period, then score both held-out periods with
    # the same model so a threshold learned on validation transfers to test.
    fitted_model = fit_model(
        train, args.contamination, feature_set=args.feature_set
    )
    validation_scores, validation_flags = score_frame(
        fitted_model, validation_benchmark, feature_set=args.feature_set
    )
    scores, model_flags = score_frame(
        fitted_model, benchmark, feature_set=args.feature_set
    )
    threshold_selection = select_threshold(validation_labels, validation_scores)
    deployed_flags = scores >= threshold_selection["threshold"]

    # Robust z-score baseline: a simple, interpretable detector evaluated with
    # exactly the same protocol (fit on train, threshold from validation, test
    # reported once).
    z_stats = fit_robust_z(train, feature_set=args.feature_set)
    validation_z_scores = robust_z_scores(
        z_stats, validation_benchmark, feature_set=args.feature_set
    )
    z_scores = robust_z_scores(z_stats, benchmark, feature_set=args.feature_set)
    z_threshold = select_threshold(validation_labels, validation_z_scores)
    z_flags = z_scores >= z_threshold["threshold"]
    baseline = {
        "name": "robust_z_score",
        "features": list(model_features(args.feature_set)),
        "fit_data": "clean train period (per-feature median and 1.4826*MAD)",
        "row_score": "max absolute robust z-score across the model features",
        "validation": {
            "pr_auc": round(
                float(average_precision_score(validation_labels, validation_z_scores)), 4
            ),
            "roc_auc": round(
                float(roc_auc_score(validation_labels, validation_z_scores)), 4
            ),
        },
        "threshold_selection": z_threshold,
        **score_metrics(
            labels, z_scores, z_flags, args.bootstrap, np.random.default_rng(args.seed + 3)
        ),
    }

    rules = binary_metrics(labels, rule_flags)
    per_pattern = {
        "isolation_forest": per_pattern_recall(benchmark, deployed_flags),
        "rules": per_pattern_recall(benchmark, rule_flags),
    }
    model = model_metrics(
        labels,
        scores,
        model_flags,
        deployed_flags,
        threshold_selection["threshold"],
        args.bootstrap,
        bootstrap_rng,
    )

    summary = {
        "benchmark": "planted synthetic anomalies in a held-out later hour block",
        "dataset": {
            "feature_rows": int(len(features)),
            "unique_windows_total": int(features["window_start"].nunique()),
            "unique_windows_train": int(train["window_start"].nunique()),
            "unique_windows_validation": int(validation["window_start"].nunique()),
            "unique_windows_test": int(test["window_start"].nunique()),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "validation_rows_with_injected": int(len(validation_benchmark)),
            "validation_injected_anomalies": int(validation_injected),
            "validation_anomaly_rate": round(
                validation_injected / len(validation_benchmark), 4
            ),
            "test_rows_with_injected": int(len(benchmark)),
            "injected_anomalies": int(injected),
            "anomaly_rate_in_test": round(injected / len(benchmark), 4),
        },
        "split": {
            "method": "hour-block holdout: earliest blocks train, penultimate validation, final test",
            "train_end": train["window_start"].max().isoformat(),
            "validation_start": validation["window_start"].min().isoformat(),
            "validation_end": validation["window_start"].max().isoformat(),
            "test_start": test["window_start"].min().isoformat(),
            "test_end": test["window_start"].max().isoformat(),
            "note": (
                f"The historical feature table spans "
                f"{features['window_start'].min():%Y-%m-%d %H:%M} to "
                f"{features['window_start'].max():%Y-%m-%d %H:%M} UTC across "
                f"{int(features['window_start'].dt.floor('1h').nunique())} "
                "one-hour blocks of five-minute windows. Training is clean; "
                "validation and test each receive planted anomalies for "
                "threshold selection and final evaluation."
            ),
        },
        "anomaly_patterns": list(PATTERNS),
        "model": {
            "name": "IsolationForest",
            "features": list(model_features(args.feature_set)),
            "n_estimators": 200,
            "contamination": args.contamination,
            "random_state": args.seed,
            "fit_data": "clean train period",
            "scored_splits": ["validation", "test"],
            "decision_threshold": threshold_selection["threshold"],
            "threshold_source": (
                "validation block only (threshold maximizing validation F1); applied "
                "unchanged to the untouched test block"
            ),
        },
        "validation": {
            "rows": int(len(validation_benchmark)),
            "injected_anomalies": int(validation_injected),
            "pr_auc": round(
                float(average_precision_score(validation_labels, validation_scores)), 4
            ),
            "roc_auc": round(
                float(roc_auc_score(validation_labels, validation_scores)), 4
            ),
        },
        "threshold_selection": threshold_selection,
        "rules": rules,
        "isolation_forest": model,
        "robust_z": baseline,
        "per_pattern_recall": per_pattern,
        "bootstrap_iterations": args.bootstrap,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "caveat": (
            "Anomalies are synthetic and non-injected rows are assumed normal, so these "
            "metrics measure detection of known planted patterns, not real-world spam "
            "prevalence or accuracy on human-verified labels."
        ),
        "identifiers_exported": False,
        "plots": {
            "pr_curve": "plots/09_pr_curve.png",
            "confusion_matrix": "plots/10_confusion_matrix.png",
            "score_distribution": "plots/11_score_distribution.png",
        },
    }

    summary_path = reports_dir / "evaluation_labeled.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    scores_path = reports_dir / "benchmark_test_scores.csv"
    output = benchmark.drop(columns=["did"]).copy()
    output["window_start"] = output["window_start"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    output["anomaly_score"] = scores
    output["model_flag"] = deployed_flags
    output["rule_flag"] = rule_flags
    output.to_csv(scores_path, index=False)

    plot_pr_curve(labels, scores, z_scores, plots_dir / "09_pr_curve.png")
    plot_confusion(labels, deployed_flags, plots_dir / "10_confusion_matrix.png")
    plot_scores(
        labels,
        scores,
        plots_dir / "11_score_distribution.png",
        threshold=model["selected_threshold"],
    )

    print("\n=== STREAMGUARD LABELED BENCHMARK ===")
    print(f"Train rows (clean): {len(train):,}")
    print(f"Validation rows: {len(validation):,} (+{validation_injected:,} injected)")
    print(f"Test rows: {len(test):,} (+{injected:,} injected)")
    print(
        f"Validation period: {summary['split']['validation_start']} -> "
        f"{summary['split']['validation_end']}"
    )
    print(f"Test period: {summary['split']['test_start']} -> {summary['split']['test_end']}")
    print(
        f"Validation PR-AUC: {summary['validation']['pr_auc']:.3f} | "
        f"ROC-AUC: {summary['validation']['roc_auc']:.3f}"
    )
    print(
        f"Selected threshold (validation): {threshold_selection['threshold']} | "
        f"P={threshold_selection['precision']:.3f} "
        f"R={threshold_selection['recall']:.3f} "
        f"F1={threshold_selection['f1']:.3f}"
    )
    print("\nTest metrics at each method's validation-selected threshold:")
    print(
        f"  Isolation Forest: {model['selected_threshold']} | "
        f"robust z-score: {baseline['threshold_selection']['threshold']}"
    )
    print("\n| Method | Flagged | Precision | Recall | F1 | PR-AUC | ROC-AUC | P@100 | P@200 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| Rules | {rules['flagged']:,} | {rules['precision']:.3f} | "
        f"{rules['recall']:.3f} | {rules['f1']:.3f} | - | - | - | - |"
    )
    selected = model["at_selected_threshold"]
    print(
        f"| Isolation Forest | {selected['flagged']:,} | "
        f"{selected['precision']:.3f} | {selected['recall']:.3f} | "
        f"{selected['f1']:.3f} | "
        f"{model['pr_auc']:.3f} | {model['roc_auc']:.3f} | "
        f"{model['precision_at_100']['precision']:.3f} | "
        f"{model['precision_at_200']['precision']:.3f} |"
    )
    z_selected = baseline["at_selected_threshold"]
    print(
        f"| Robust z-score | {z_selected['flagged']:,} | "
        f"{z_selected['precision']:.3f} | {z_selected['recall']:.3f} | "
        f"{z_selected['f1']:.3f} | "
        f"{baseline['pr_auc']:.3f} | {baseline['roc_auc']:.3f} | "
        f"{baseline['precision_at_100']['precision']:.3f} | "
        f"{baseline['precision_at_200']['precision']:.3f} |"
    )
    print(
        f"\nPR-AUC 95% CI: {model['pr_auc_95ci']} | "
        f"ROC-AUC 95% CI: {model['roc_auc_95ci']}"
    )
    contamination = model["at_contamination_threshold"]
    print(
        f"Reference (contamination {args.contamination:.2%}): "
        f"flagged {contamination['flagged']:,}, P={contamination['precision']:.3f}, "
        f"R={contamination['recall']:.3f}, F1={contamination['f1']:.3f}"
    )
    print(
        f"Oracle upper bound (threshold tuned on test, not deployable): "
        f"F1 {model['best_f1']:.3f} at threshold {model['best_f1_threshold']}"
    )
    print("\nPer-pattern recall at the selected threshold:")
    print("| Pattern | Injected | IF detected | IF recall | Rules recall |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name in PATTERNS:
        row = per_pattern["isolation_forest"][name]
        rule_recall = per_pattern["rules"][name]["recall"]
        recall_text = f"{row['recall']:.3f}" if row["recall"] is not None else "-"
        rule_text = f"{rule_recall:.3f}" if rule_recall is not None else "-"
        print(
            f"| {name} | {row['injected']:,} | {row['detected']:,} | "
            f"{recall_text} | {rule_text} |"
        )
    print(f"\nSummary: {summary_path}")
    print(f"Test scores: {scores_path}")
    print(f"Plots: {plots_dir / '09_pr_curve.png'}, "
          f"{plots_dir / '10_confusion_matrix.png'}, "
          f"{plots_dir / '11_score_distribution.png'}")


if __name__ == "__main__":
    main()
