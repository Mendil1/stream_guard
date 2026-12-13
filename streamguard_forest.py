#!/usr/bin/env python3
"""Make the benchmark Isolation Forest visually inspectable.

Three views of the same fitted forest:

* an anomaly-score surface over two chosen features, with other features held
  at their training medians and the flagged region outlined;
* isolation paths for one representative window per planted pattern, showing
  the exact splits that led each row to a leaf;
* a depth-limited diagram of one tree, plus per-feature provenance cards.

The forest is fitted on the clean training blocks. Planted synthetic anomalies
provide the labeled examples. No identifiers or post text are exported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import streamguard_style as style
from streamguard_benchmark import (
    DEFAULT_ANOMALY_FRACTION,
    DEFAULT_CONTAMINATION,
    PATTERNS,
    RANDOM_STATE,
    fit_model,
    inject_anomalies,
    load_features,
    select_threshold,
    split_three_way,
)
from streamguard_model import DEFAULT_FEATURE_SET, FEATURE_SETS, model_features

style.apply_matplotlib_style()

SURFACE_GRID = 40
SCATTER_SAMPLE = 400
TREE_MAX_DEPTH = 4
MIN_INJECTED = 200

PATTERN_COLORS = {
    "BURST_SPAM": style.PALETTE["anomaly"],
    "LINK_FARM": style.PALETTE["rules"],
    "DELETE_REPOST": style.PALETTE["sky"],
    "COORDINATED_CLUSTER": style.PALETTE["both"],
}

FEATURE_PROVENANCE = {
    "posts_created": (
        "Count of post-create commits for the account in the 5-minute window, "
        "after per-event de-duplication by (account, record key, operation, cursor)."
    ),
    "delete_count": (
        "Count of post-delete commits for the account in the same 5-minute window. "
        "Deletes do not carry text or links in the source feed."
    ),
    "links_count": (
        "Sum of embedded link facets across the account's created posts in the "
        "window; 0 when no post carries a link."
    ),
    "avg_text_length": (
        "Mean character length of the account's created posts in the window, "
        "ignoring posts without text. Post text itself is never exported."
    ),
    "posts_per_minute": (
        "posts_created divided by 5, an interpretable rate that mirrors the "
        "window length."
    ),
}

SURFACE_CMAP = LinearSegmentedColormap.from_list(
    "streamguard_surface",
    [
        style.PALETTE["primary_soft"],
        "#93C5FD",
        style.PALETTE["model"],
        style.PALETTE["anomaly"],
    ],
)


def _parts(model):
    """Return the fitted imputer and Isolation Forest estimator."""
    return (
        model.named_steps["simpleimputer"],
        model.named_steps["isolationforest"],
    )


def _impute(model, frame, columns):
    """Impute a frame with the model's training medians."""
    imputer, _ = _parts(model)
    values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return imputer.transform(values)


def score_surface(
    model,
    train,
    benchmark,
    *,
    feature_set,
    x_feature,
    y_feature,
    grid_size=SURFACE_GRID,
    threshold=None,
):
    """Score a two-feature grid with all other features held at train medians."""
    columns = list(model_features(feature_set))
    for axis_feature in (x_feature, y_feature):
        if axis_feature not in columns:
            raise ValueError(f"Unknown surface feature: {axis_feature}")
    if x_feature == y_feature:
        raise ValueError("Surface axes must be two different features")
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")

    imputer, estimator = _parts(model)
    center = np.asarray(imputer.statistics_, dtype=float)
    x_index = columns.index(x_feature)
    y_index = columns.index(y_feature)

    train_values = train.loc[:, columns].apply(pd.to_numeric, errors="coerce")

    if "label" in benchmark.columns:
        injected_mask = benchmark["label"].to_numpy(dtype=int) == 1
    else:
        injected_mask = np.zeros(len(benchmark), dtype=bool)

    def axis_range(feature):
        """Cover the real bulk plus every planted anomaly, ignoring rare extremes."""
        real = train_values[feature].to_numpy(dtype=float)
        low = np.nanmin(real)
        high = np.nanpercentile(real, 99.9)
        if injected_mask.any():
            planted = benchmark.loc[injected_mask, feature].to_numpy(dtype=float)
            high = max(high, np.nanmax(planted))
        low = max(0.0, low)
        if high <= low:
            high = low + 1.0
        padding = max((high - low) * 0.04, 1e-6)
        return max(0.0, low - padding), high + padding

    x_low, x_high = axis_range(x_feature)
    y_low, y_high = axis_range(y_feature)
    xs = np.linspace(x_low, x_high, grid_size)
    ys = np.linspace(y_low, y_high, grid_size)

    mesh = np.tile(center, (grid_size * grid_size, 1))
    mesh[:, x_index] = np.tile(xs, grid_size)
    mesh[:, y_index] = np.repeat(ys, grid_size)
    scores = -estimator.decision_function(mesh)
    surface = scores.reshape(grid_size, grid_size)

    return {
        "x_feature": x_feature,
        "y_feature": y_feature,
        "x": xs,
        "y": ys,
        "scores": surface,
        "x_index": x_index,
        "y_index": y_index,
        "threshold": threshold,
        "center": center,
    }


def plot_surface(surface, benchmark, model, output, *, feature_set, threshold):
    """Draw the anomaly-score landscape with observed windows overlaid."""
    columns = list(model_features(feature_set))
    x_feature = surface["x_feature"]
    y_feature = surface["y_feature"]
    imputed = _impute(model, benchmark, columns)
    labels = benchmark["label"].to_numpy(dtype=int)
    patterns = benchmark["pattern"].astype(str).to_numpy()

    figure, axis = plt.subplots(figsize=(8.4, 6.2))
    mesh = axis.pcolormesh(
        surface["x"],
        surface["y"],
        surface["scores"],
        shading="nearest",
        cmap=SURFACE_CMAP,
    )
    colorbar = figure.colorbar(mesh, ax=axis, pad=0.02)
    colorbar.set_label("Isolation Forest anomaly score", color=style.PALETTE["muted"])
    colorbar.outline.set_edgecolor(style.PALETTE["border"])

    contours = axis.contour(
        surface["x"],
        surface["y"],
        surface["scores"],
        levels=[threshold],
        colors=[style.PALETTE["ink"]],
        linewidths=1.4,
        linestyles="--",
    )
    axis.clabel(contours, fmt={threshold: "flag threshold"}, fontsize=8)

    rng = np.random.default_rng(0)
    normal_rows = np.where(labels == 0)[0]
    if len(normal_rows) > SCATTER_SAMPLE:
        normal_rows = rng.choice(normal_rows, size=SCATTER_SAMPLE, replace=False)
    axis.scatter(
        imputed[normal_rows, surface["x_index"]],
        imputed[normal_rows, surface["y_index"]],
        s=10,
        color=style.PALETTE["muted"],
        alpha=0.35,
        linewidths=0,
        label="Real windows (sample)",
        zorder=3,
    )

    for pattern in PATTERNS:
        rows = np.where((labels == 1) & (patterns == pattern))[0]
        if len(rows) == 0:
            continue
        axis.scatter(
            imputed[rows, surface["x_index"]],
            imputed[rows, surface["y_index"]],
            s=38,
            color=PATTERN_COLORS[pattern],
            edgecolors=style.PALETTE["surface"],
            linewidths=0.6,
            alpha=0.95,
            label=pattern.replace("_", " ").title(),
            zorder=4,
        )

    axis.set_xlabel(x_feature)
    axis.set_ylabel(y_feature)
    axis.set_xlim(float(surface["x"][0]), float(surface["x"][-1]))
    axis.set_ylim(float(surface["y"][0]), float(surface["y"][-1]))
    axis.set_title(
        "Anomaly-score surface (other features held at training medians)"
    )
    axis.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=5,
        markerscale=1.0,
    )
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def export_tree(estimator, feature_names, tree_index=0, max_depth=TREE_MAX_DEPTH):
    """Export one tree's top levels as plain JSON records."""
    tree = estimator.estimators_[tree_index].tree_
    feature = tree.feature
    threshold = tree.threshold
    left = tree.children_left
    right = tree.children_right
    samples = tree.n_node_samples
    nodes = {}

    def visit(node_id, depth, parent):
        is_leaf = left[node_id] == -1
        record = {
            "id": int(node_id),
            "parent": parent,
            "depth": int(depth),
            "samples": int(samples[node_id]),
            "leaf": bool(is_leaf),
            "truncated": False,
            "feature": None,
            "threshold": None,
            "left": None,
            "right": None,
        }
        if not is_leaf:
            record["feature"] = feature_names[int(feature[node_id])]
            record["threshold"] = round(float(threshold[node_id]), 4)
        if is_leaf:
            nodes[node_id] = record
            return
        if depth >= max_depth:
            record["truncated"] = True
            nodes[node_id] = record
            return
        nodes[node_id] = record
        record["left"] = int(left[node_id])
        record["right"] = int(right[node_id])
        visit(int(left[node_id]), depth + 1, int(node_id))
        visit(int(right[node_id]), depth + 1, int(node_id))

    visit(0, 0, None)
    return {
        "tree_index": int(tree_index),
        "max_depth": int(max_depth),
        "nodes": sorted(nodes.values(), key=lambda item: item["id"]),
    }


def isolation_paths(
    estimator, imputed, meta, feature_names, tree_index=0, max_steps=40
):
    """Record the split decisions that isolate each selected row."""
    tree = estimator.estimators_[tree_index].tree_
    feature = tree.feature
    threshold = tree.threshold
    left = tree.children_left
    right = tree.children_right

    results = []
    for row, info in zip(imputed, meta):
        node = 0
        depth = 0
        steps = []
        while left[node] != -1 and depth < max_steps:
            feature_index = int(feature[node])
            value = float(row[feature_index])
            cutoff = float(threshold[node])
            direction = "left" if value <= cutoff else "right"
            steps.append(
                {
                    "depth": int(depth),
                    "feature": feature_names[feature_index],
                    "value": round(value, 4),
                    "threshold": round(cutoff, 4),
                    "direction": direction,
                }
            )
            node = int(left[node]) if direction == "left" else int(right[node])
            depth += 1
        results.append(
            {
                **info,
                "tree_index": int(tree_index),
                "leaf_id": int(node),
                "path_depth": int(depth),
                "steps": steps,
            }
        )
    return results


def representative_rows(benchmark, scores):
    """Pick the highest-scoring planted window of each pattern."""
    labels = benchmark["label"].to_numpy(dtype=int)
    patterns = benchmark["pattern"].astype(str).to_numpy()
    scores = np.asarray(scores, dtype=float)
    picked = []
    for pattern in PATTERNS:
        rows = np.where((labels == 1) & (patterns == pattern))[0]
        if len(rows) == 0:
            continue
        row = int(rows[np.argmax(scores[rows])])
        picked.append(
            {
                "pattern": pattern,
                "window_start": pd.Timestamp(
                    benchmark.iloc[row]["window_start"]
                ).isoformat(),
                "anomaly_score": round(float(scores[row]), 6),
                "row_index": row,
            }
        )
    return picked


def plot_paths(paths, output):
    """Draw one isolation-path card per planted pattern."""
    count = len(paths)
    columns = min(2, max(count, 1))
    rows = int(np.ceil(count / columns)) if count else 1
    figure, axes = plt.subplots(rows, columns, figsize=(12.6, 1.7 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")

    for axis, path in zip(axes.flat, paths):
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_title(
            f"{path['pattern'].replace('_', ' ').title()}  |  "
            f"score {path['anomaly_score']:.3f}  |  depth {path['path_depth']}",
            fontsize=9.5,
            color=PATTERN_COLORS.get(path["pattern"], style.PALETTE["ink"]),
            loc="left",
        )
        lines = [f"{path['window_start']}"]
        for step in path["steps"]:
            comparator = "≤" if step["direction"] == "left" else ">"
            lines.append(
                f"d{step['depth']}  {step['feature']:<15} "
                f"{step['value']:>8.2f} {comparator} {step['threshold']:>8.2f}"
            )
        lines.append(f"→ leaf {path['leaf_id']} after {path['path_depth']} splits")
        axis.text(
            0.0,
            1.0,
            "\n".join(lines),
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            family="DejaVu Sans Mono",
            color=style.PALETTE["ink"],
        )

    if count < len(axes.flat):
        for axis in list(axes.flat)[count:]:
            axis.set_visible(False)
    figure.suptitle(
        "Isolation paths: the splits that isolate one window per pattern",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _tree_layout(nodes):
    """Assign a y position to every node, leaves in order."""
    by_id = {node["id"]: node for node in nodes}
    positions = {}
    counter = [0]

    def place(node_id):
        node = by_id[node_id]
        is_leaf = node["leaf"] or node["truncated"]
        if is_leaf:
            y = float(counter[0])
            counter[0] += 1
        else:
            left_y = place(node["left"])
            right_y = place(node["right"])
            y = (left_y + right_y) / 2.0
        positions[node_id] = y
        return y

    place(nodes[0]["id"])
    return positions


def plot_tree(tree, output):
    """Draw the exported shallow tree as boxes and arrows."""
    nodes = tree["nodes"]
    by_id = {node["id"]: node for node in nodes}
    positions = _tree_layout(nodes)

    figure, axis = plt.subplots(figsize=(13.0, 6.8))
    axis.axis("off")

    box_width = 0.86
    box_height = 0.34
    x_scale = 1.35

    for node in nodes:
        parent = node["parent"]
        if parent is None:
            continue
        x0 = by_id[parent]["depth"] * x_scale
        y0 = positions[parent]
        x1 = node["depth"] * x_scale
        y1 = positions[node["id"]]
        axis.plot(
            [x0, x1],
            [y0, y1],
            color=style.PALETTE["border"],
            linewidth=1.2,
            zorder=1,
        )

    for node in nodes:
        x = node["depth"] * x_scale
        y = positions[node["id"]]
        if node["leaf"]:
            label = f"leaf\nn={node['samples']}"
            face = style.PALETTE["primary_soft"]
            edge = style.PALETTE["sky"]
        elif node["truncated"]:
            label = f"{node['feature']}\n≤ {node['threshold']:.2f}\n(cut)"
            face = style.PALETTE["canvas"]
            edge = style.PALETTE["muted"]
        else:
            label = f"{node['feature']}\n≤ {node['threshold']:.2f}"
            face = style.PALETTE["surface"]
            edge = style.PALETTE["model"]
        axis.add_patch(
            Rectangle(
                (x - box_width / 2, y - box_height / 2),
                box_width,
                box_height,
                facecolor=face,
                edgecolor=edge,
                linewidth=1.1,
                zorder=2,
            )
        )
        axis.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=7.0,
            color=style.PALETTE["ink"],
            zorder=3,
        )

    axis.set_xlim(-0.8, tree["max_depth"] * x_scale + 0.8)
    axis.set_ylim(-1.0, max(positions.values()) + 1.0)
    axis.set_title(
        f"Isolation tree {tree['tree_index']} (depth ≤ {tree['max_depth']}); "
        "each box is a split, leaves are isolates",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def surface_rows(surface, threshold):
    """Flatten the score surface into exportable rows."""
    rows = []
    for y_index, y_value in enumerate(surface["y"]):
        for x_index, x_value in enumerate(surface["x"]):
            score = float(surface["scores"][y_index, x_index])
            rows.append(
                {
                    surface["x_feature"]: round(float(x_value), 4),
                    surface["y_feature"]: round(float(y_value), 4),
                    "anomaly_score": round(score, 6),
                    "above_threshold": bool(score >= threshold),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--feature-set",
        choices=tuple(FEATURE_SETS),
        default=DEFAULT_FEATURE_SET,
    )
    parser.add_argument("--x-feature", default="posts_created")
    parser.add_argument("--y-feature", default="links_count")
    parser.add_argument("--grid-size", type=int, default=SURFACE_GRID)
    parser.add_argument("--tree-depth", type=int, default=TREE_MAX_DEPTH)
    parser.add_argument("--anomaly-fraction", type=float, default=DEFAULT_ANOMALY_FRACTION)
    parser.add_argument("--contamination", type=float, default=DEFAULT_CONTAMINATION)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    if args.grid_size < 2:
        parser.error("--grid-size must be at least 2")
    if not 0 <= args.tree_depth <= 6:
        parser.error("--tree-depth must be between 0 and 6")

    data_dir = Path(args.data_dir)
    features_path = data_dir / "features" / "account_activity_5min.csv"
    reports_dir = data_dir / "reports"
    plots_dir = Path(__file__).resolve().parent / "plots"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    features = load_features(features_path, feature_set=args.feature_set)
    train, validation, test = split_three_way(features)
    columns = list(model_features(args.feature_set))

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

    model = fit_model(train, args.contamination, feature_set=args.feature_set)
    _, estimator = _parts(model)
    imputer, _ = _parts(model)
    validation_imputed = imputer.transform(
        validation_benchmark.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    )
    validation_scores = -estimator.decision_function(validation_imputed)
    threshold = select_threshold(
        validation_benchmark["label"].to_numpy(dtype=int), validation_scores
    )["threshold"]

    benchmark_imputed = _impute(model, benchmark, columns)
    test_scores = -estimator.decision_function(benchmark_imputed)

    surface = score_surface(
        model,
        train,
        benchmark,
        feature_set=args.feature_set,
        x_feature=args.x_feature,
        y_feature=args.y_feature,
        grid_size=args.grid_size,
        threshold=threshold,
    )
    tree = export_tree(estimator, columns, max_depth=args.tree_depth)
    meta = representative_rows(benchmark, test_scores)
    paths = isolation_paths(
        estimator,
        benchmark_imputed[[item["row_index"] for item in meta]],
        meta,
        columns,
    )

    payload = {
        "method": (
            "visual inspection of the benchmark Isolation Forest fitted on the "
            "clean training blocks"
        ),
        "config": {
            "feature_set": args.feature_set,
            "features": columns,
            "contamination": args.contamination,
            "anomaly_fraction": args.anomaly_fraction,
            "seed": args.seed,
            "grid_size": args.grid_size,
            "tree_depth": args.tree_depth,
            "threshold": threshold,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
        },
        "provenance": [
            {
                "feature": feature,
                "source": "data/staging/events_normalized.jsonl",
                "definition": FEATURE_PROVENANCE.get(
                    feature, "Derived from post create/delete events."
                ),
                "window": "5 minutes",
            }
            for feature in columns
        ],
        "surface": {
            "x_feature": args.x_feature,
            "y_feature": args.y_feature,
            "grid_size": args.grid_size,
            "x_range": [
                round(float(surface["x"][0]), 4),
                round(float(surface["x"][-1]), 4),
            ],
            "y_range": [
                round(float(surface["y"][0]), 4),
                round(float(surface["y"][-1]), 4),
            ],
            "threshold": threshold,
            "score_min": round(float(surface["scores"].min()), 6),
            "score_max": round(float(surface["scores"].max()), 6),
            "other_features": "held at training medians",
        },
        "tree": tree,
        "paths": paths,
        "caveat": (
            "The forest is fitted on real windows but explained against planted "
            "synthetic anomalies. The surface holds every other feature at its "
            "training median, so it shows the model's shape rather than a density "
            "estimate of real traffic."
        ),
        "identifiers_exported": False,
    }

    tree_path = reports_dir / "forest_tree.json"
    surface_path = reports_dir / "forest_surface.csv"
    tree_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(surface_rows(surface, threshold)).to_csv(surface_path, index=False)

    plot_surface(
        surface,
        benchmark,
        model,
        plots_dir / "13_forest_surface.png",
        feature_set=args.feature_set,
        threshold=threshold,
    )
    plot_paths(paths, plots_dir / "14_isolation_paths.png")
    plot_tree(tree, plots_dir / "17_tree_structure.png")

    print("\n=== STREAMGUARD FOREST VIEWS ===")
    print(
        f"Threshold {threshold:.4f} | score range "
        f"{payload['surface']['score_min']:.3f}..{payload['surface']['score_max']:.3f}"
    )
    print(f"Surface: {args.x_feature} x {args.y_feature} ({args.grid_size}×{args.grid_size})")
    print(f"Tree {tree['tree_index']} exported to depth {tree['max_depth']}")
    for path in paths:
        print(
            f"  {path['pattern']}: score {path['anomaly_score']:.3f}, "
            f"depth {path['path_depth']}, leaf {path['leaf_id']}"
        )
    print(f"\nSummary: {tree_path}")
    print(f"Surface rows: {surface_path}")
    print(
        f"Figures: {plots_dir / '13_forest_surface.png'}, "
        f"{plots_dir / '14_isolation_paths.png'}, "
        f"{plots_dir / '17_tree_structure.png'}"
    )


if __name__ == "__main__":
    main()
