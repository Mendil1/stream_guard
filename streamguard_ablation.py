#!/usr/bin/env python3
"""Base-vs-enriched feature ablation for the StreamGuard benchmark.

The enriched feature set adds text-shape, language, reply, and link-diversity
signals. This script fits both sets on the same clean training blocks, selects
each threshold on the same validation block, and scores the same test block.

The promotion rule was fixed before looking at the result: the enriched set
becomes primary only if

1. validation PR-AUC improves by at least 0.01,
2. the two validation bootstrap confidence intervals do not overlap, and
3. no planted-pattern recall drops by more than 0.05 on the test block.

Labels are planted synthetic anomalies, so this measures pattern recovery, not
real-world moderation accuracy.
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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

import streamguard_style as style
from streamguard_benchmark import (
    DEFAULT_ANOMALY_FRACTION,
    DEFAULT_BOOTSTRAP,
    DEFAULT_CONTAMINATION,
    PATTERNS,
    RANDOM_STATE,
    binary_metrics,
    bootstrap_ci,
    fit_model,
    inject_anomalies,
    load_features,
    per_pattern_recall,
    score_frame,
    select_threshold,
    split_three_way,
)
from streamguard_model import BASE_FEATURES, FEATURE_SETS, model_features

style.apply_matplotlib_style()

MIN_INJECTED = 200
MIN_IMPROVEMENT = 0.01
MAX_PATTERN_DROP = 0.05
METHOD_COLORS = {
    "base": style.PALETTE["muted"],
    "enriched": style.PALETTE["model"],
}
METHOD_LABELS = {
    "base": "Base features",
    "enriched": "Enriched features",
}


def evaluate_feature_set(
    train,
    validation_benchmark,
    benchmark,
    *,
    feature_set,
    contamination,
    bootstrap=DEFAULT_BOOTSTRAP,
    seed=RANDOM_STATE,
):
    """Fit one feature set and score validation/test at a validation threshold."""
    model = fit_model(train, contamination, feature_set=feature_set)
    validation_scores, _ = score_frame(
        model, validation_benchmark, feature_set=feature_set
    )
    validation_labels = validation_benchmark["label"].to_numpy(dtype=int)
    threshold = select_threshold(validation_labels, validation_scores)

    scores, _ = score_frame(model, benchmark, feature_set=feature_set)
    labels = benchmark["label"].to_numpy(dtype=int)
    flags = scores >= threshold["threshold"]

    rng = np.random.default_rng(seed)
    precision, recall, _ = precision_recall_curve(validation_labels, validation_scores)
    return {
        "threshold": threshold["threshold"],
        "validation": {
            "pr_auc": round(
                float(average_precision_score(validation_labels, validation_scores)), 4
            ),
            "roc_auc": round(
                float(roc_auc_score(validation_labels, validation_scores)), 4
            ),
            "pr_auc_95ci": bootstrap_ci(
                validation_labels,
                validation_scores,
                average_precision_score,
                bootstrap,
                rng,
            ),
            "flagged": threshold["flagged"],
            "precision": threshold["precision"],
            "recall": threshold["recall"],
            "f1": threshold["f1"],
        },
        "test": {
            "pr_auc": round(float(average_precision_score(labels, scores)), 4),
            "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
            "pr_auc_95ci": bootstrap_ci(
                labels,
                scores,
                average_precision_score,
                bootstrap,
                np.random.default_rng(seed + 7),
            ),
            **binary_metrics(labels, flags),
        },
        "per_pattern_recall": per_pattern_recall(benchmark, flags),
        "_scores": scores,
        "_validation_scores": validation_scores,
        "_pr_curve": (precision, recall),
    }


def decide_promotion(
    base_validation,
    enriched_validation,
    base_recall,
    enriched_recall,
    *,
    min_improvement=MIN_IMPROVEMENT,
    max_pattern_drop=MAX_PATTERN_DROP,
):
    """Apply the pre-registered promotion rule and explain the outcome."""
    delta = float(enriched_validation["pr_auc"]) - float(
        base_validation["pr_auc"]
    )
    base_ci = base_validation.get("pr_auc_95ci") or [None, None]
    enriched_ci = enriched_validation.get("pr_auc_95ci") or [None, None]
    ci_separated = bool(
        enriched_ci[0] is not None
        and base_ci[1] is not None
        and float(enriched_ci[0]) > float(base_ci[1])
    )

    drops = {}
    for pattern in PATTERNS:
        base = (base_recall.get(pattern) or {}).get("recall")
        enriched = (enriched_recall.get(pattern) or {}).get("recall")
        if base is None or enriched is None:
            continue
        drops[pattern] = round(float(base) - float(enriched), 4)
    max_drop = max(drops.values(), default=0.0)

    improvement_met = delta >= min_improvement
    pattern_rule_met = max_drop <= max_pattern_drop
    promote = improvement_met and ci_separated and pattern_rule_met

    reasons = []
    reasons.append(
        f"Validation PR-AUC delta {delta:+.4f} "
        f"({'meets' if improvement_met else 'misses'} the +{min_improvement:.2f} bar)"
    )
    reasons.append(
        "Validation bootstrap intervals "
        f"{'do not overlap' if ci_separated else 'overlap'}"
    )
    reasons.append(
        f"Largest planted-pattern recall drop {max_drop:.4f} "
        f"({'within' if pattern_rule_met else 'exceeds'} the "
        f"{max_pattern_drop:.2f} limit)"
    )

    return {
        "rule": {
            "min_validation_pr_auc_improvement": min_improvement,
            "require_disjoint_bootstrap_ci": True,
            "max_per_pattern_recall_drop": max_pattern_drop,
        },
        "promote_enriched": bool(promote),
        "delta_pr_auc": round(delta, 4),
        "improvement_met": bool(improvement_met),
        "ci_separated": ci_separated,
        "max_pattern_recall_drop": round(float(max_drop), 4),
        "pattern_recall_drops": drops,
        "reasons": reasons,
    }


def plot_ablation(result, decision, output):
    """Write the ablation figure: validation PR curves and pattern recall."""
    base = result["sets"]["base"]
    enriched = result["sets"]["enriched"]

    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for name, payload in (("base", base), ("enriched", enriched)):
        precision, recall = payload["_pr_curve"]
        axes[0].plot(
            recall,
            precision,
            linewidth=2,
            color=METHOD_COLORS[name],
            label=(
                f"{METHOD_LABELS[name]} "
                f"(PR-AUC {payload['validation']['pr_auc']:.3f})"
            ),
        )
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("Validation precision-recall")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].grid(color=style.PALETTE["border"], linewidth=0.8)

    positions = np.arange(len(PATTERNS))
    width = 0.38
    base_values = [
        (base["per_pattern_recall"].get(pattern) or {}).get("recall") or 0.0
        for pattern in PATTERNS
    ]
    enriched_values = [
        (enriched["per_pattern_recall"].get(pattern) or {}).get("recall") or 0.0
        for pattern in PATTERNS
    ]
    axes[1].bar(
        positions - width / 2,
        base_values,
        width,
        color=METHOD_COLORS["base"],
        label="Base",
    )
    axes[1].bar(
        positions + width / 2,
        enriched_values,
        width,
        color=METHOD_COLORS["enriched"],
        label="Enriched",
    )
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(
        [pattern.replace("_", " ").title() for pattern in PATTERNS],
        rotation=15,
        ha="right",
    )
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Recall at selected threshold")
    axes[1].set_title("Planted-pattern recall on test")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].grid(axis="y", color=style.PALETTE["border"], linewidth=0.8)

    verdict = "promote enriched" if decision["promote_enriched"] else "keep base"
    for axis in axes:
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    figure.suptitle(f"Feature ablation: {verdict}", fontsize=12)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _public(payload):
    return {
        key: value for key, value in payload.items() if not key.startswith("_")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--anomaly-fraction", type=float, default=DEFAULT_ANOMALY_FRACTION)
    parser.add_argument("--contamination", type=float, default=DEFAULT_CONTAMINATION)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--min-improvement", type=float, default=MIN_IMPROVEMENT)
    parser.add_argument("--max-pattern-drop", type=float, default=MAX_PATTERN_DROP)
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

    features = load_features(features_path, feature_set="enriched")
    train, validation, test = split_three_way(features)

    validation_count = max(
        MIN_INJECTED, int(round(args.anomaly_fraction * len(validation)))
    )
    test_count = max(MIN_INJECTED, int(round(args.anomaly_fraction * len(test))))
    validation_benchmark, validation_injected = inject_anomalies(
        validation, validation_count, np.random.default_rng(args.seed + 1)
    )
    benchmark, injected = inject_anomalies(
        test, test_count, np.random.default_rng(args.seed)
    )

    sets = {}
    for feature_set in ("base", "enriched"):
        sets[feature_set] = evaluate_feature_set(
            train,
            validation_benchmark,
            benchmark,
            feature_set=feature_set,
            contamination=args.contamination,
            bootstrap=args.bootstrap,
            seed=args.seed,
        )

    decision = decide_promotion(
        sets["base"]["validation"],
        sets["enriched"]["validation"],
        sets["base"]["per_pattern_recall"],
        sets["enriched"]["per_pattern_recall"],
        min_improvement=args.min_improvement,
        max_pattern_drop=args.max_pattern_drop,
    )

    payload = {
        "method": (
            "same clean training blocks, same validation-selected thresholds, "
            "same planted anomalies; base versus enriched feature sets"
        ),
        "config": {
            "base_features": list(BASE_FEATURES),
            "enriched_features": list(model_features("enriched")),
            "contamination": args.contamination,
            "anomaly_fraction": args.anomaly_fraction,
            "bootstrap": args.bootstrap,
            "seed": args.seed,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "validation_injected": int(validation_injected),
            "test_injected": int(injected),
        },
        "sets": {
            name: {
                **_public(payload),
                "features": list(model_features(name)),
            }
            for name, payload in sets.items()
        },
        "decision": decision,
        "caveat": (
            "Labels are planted synthetic anomalies. A positive ablation means "
            "the enriched set recovers those patterns better, not that it "
            "detects real-world spam or bots better."
        ),
        "identifiers_exported": False,
    }

    report_path = reports_dir / "evaluation_ablation.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    figure_path = plots_dir / "18_feature_ablation.png"
    plot_ablation(
        {"sets": sets},
        decision,
        figure_path,
    )

    print("\n=== STREAMGUARD FEATURE ABLATION ===")
    print(
        f"Base validation PR-AUC: "
        f"{sets['base']['validation']['pr_auc']:.4f} "
        f"{sets['base']['validation']['pr_auc_95ci']}"
    )
    print(
        f"Enriched validation PR-AUC: "
        f"{sets['enriched']['validation']['pr_auc']:.4f} "
        f"{sets['enriched']['validation']['pr_auc_95ci']}"
    )
    print(
        f"Base test F1: {sets['base']['test']['f1']:.4f} | "
        f"Enriched test F1: {sets['enriched']['test']['f1']:.4f}"
    )
    print(f"Decision: {'PROMOTE ENRICHED' if decision['promote_enriched'] else 'KEEP BASE'}")
    for reason in decision["reasons"]:
        print(f"  - {reason}")
    print(f"\nSummary: {report_path}")
    print(f"Figure: {figure_path}")


if __name__ == "__main__":
    main()
