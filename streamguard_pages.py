#!/usr/bin/env python3
"""Dashboard pages for StreamGuard.

Each ``render_*`` function is registered with ``st.navigation`` by
``streamguard_app.py``. Pages receive the shared :class:`AppContext` and the
filtered :class:`Selection`, and display aggregates only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import streamguard_charts as charts
import streamguard_data as data
import streamguard_style as style
import streamguard_ui as ui
from streamguard_data import AppContext, Selection
from streamguard_model import DEFAULT_FEATURE_SET, model_features


def _as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else []


def render_overview(
    context: AppContext,
    selection: Selection,
    benchmark_page=None,
) -> None:
    """Landing page: snapshot, activity, candidate mix, benchmark teaser."""
    windows = len(selection.features)
    unique_windows = (
        selection.features["window_start"].nunique() if windows else 0
    )
    window_word = "window" if unique_windows == 1 else "windows"
    block_word = "block" if len(selection.blocks) == 1 else "blocks"

    rule_rate = selection.rule_count / windows if windows else 0.0
    model_rate = selection.model_count / windows if windows else 0.0

    severity_counts = {}
    if not selection.alerts.empty and "severity" in selection.alerts.columns:
        counts = (
            selection.alerts["severity"]
            .astype(str)
            .str.strip()
            .str.upper()
            .value_counts()
        )
        severity_counts = {
            level: int(counts.get(level, 0)) for level in ("HIGH", "MEDIUM")
        }
    severity_text = " \u00b7 ".join(
        f"{level} {count:,}"
        for level, count in severity_counts.items()
        if count
    )

    if selection.rule_count:
        rule_sub = f"{style.fmt_pct(rule_rate, 2)} of windows"
        if severity_text:
            rule_sub += f" \u00b7 {severity_text}"
    else:
        rule_sub = "No rule candidates in this slice"

    model_sub = (
        f"{style.fmt_pct(model_rate, 2)} of windows"
        if selection.model_count
        else "No model candidates in this slice"
    )
    both_sub = (
        f"Jaccard {style.fmt_float(selection.jaccard)} \u00b7 "
        f"{style.fmt_int(selection.union_count)} by either"
        if selection.union_count
        else "No candidates in this slice"
    )

    if context.has_benchmark:
        metrics = context.benchmark.get("isolation_forest", {})
        pr_auc = metrics.get("pr_auc")
        f1 = metrics.get("at_selected_threshold", {}).get("f1")
        benchmark_value = style.fmt_float(pr_auc)
        benchmark_sub = (
            f"F1 {style.fmt_float(f1)} \u00b7 held-out test block"
        )
        benchmark_accent = style.PALETTE["both"]
    else:
        benchmark_value = "\u2014"
        benchmark_sub = "No labeled benchmark in this data directory"
        benchmark_accent = style.PALETTE["muted"]

    ui.render_section(
        "Snapshot",
        "Aggregate counts for the selected hour blocks.",
        eyebrow="Overview",
    )
    ui.render_kpis(
        [
            {
                "label": "Account windows",
                "value": style.fmt_int(windows),
                "sub": (
                    f"{unique_windows:,} five-minute {window_word} \u00b7 "
                    f"{len(selection.blocks)} hour {block_word}"
                ),
                "accent": style.PALETTE["model"],
            },
            {
                "label": "Rule candidates",
                "value": style.fmt_int(selection.rule_count),
                "sub": rule_sub,
                "accent": style.PALETTE["rules"],
            },
            {
                "label": "Model candidates",
                "value": style.fmt_int(selection.model_count),
                "sub": model_sub,
                "accent": style.PALETTE["model"],
            },
            {
                "label": "Flagged by both",
                "value": style.fmt_int(selection.both_count),
                "sub": both_sub,
                "accent": style.PALETTE["both"],
            },
            {
                "label": "Benchmark PR-AUC",
                "value": benchmark_value,
                "sub": benchmark_sub,
                "accent": benchmark_accent,
            },
        ]
    )

    summary = data.block_summary(
        selection.features, selection.alerts, selection.model_scores
    )
    ui.render_section(
        "Activity by hour block",
        "Account windows in each UTC hour block. Hover for candidate counts.",
        eyebrow="Activity",
    )
    activity = charts.activity_chart(summary)
    if activity is None:
        ui.render_empty_state(
            "No activity in this slice",
            "Select at least one hour block with feature rows.",
        )
    else:
        st.altair_chart(activity, width="stretch", theme=None)

    ui.render_section(
        "Candidate mix",
        "Where rules and the model agree, per hour block.",
        eyebrow="Comparison",
    )
    if selection.severity_filtered:
        ui.render_callout(
            "Rule severity filter is active",
            "The rule KPI reflects the selected severities. The candidate mix "
            "and Jaccard still use all rule severities because severity is not "
            "linkable to an account window without identifiers.",
            tone="warn",
        )
    mix = charts.block_mix_chart(selection.model_scores)
    if mix is None:
        ui.render_empty_state(
            "Method comparison unavailable",
            "Run streamguard_model.py to score the current feature snapshot, "
            "then reload the dashboard.",
            "python streamguard_model.py",
        )
    else:
        st.altair_chart(mix, width="stretch", theme=None)
    st.caption(
        f"Rules only {style.fmt_int(selection.rules_only_count)} \u00b7 "
        f"Both {style.fmt_int(selection.both_count)} \u00b7 "
        f"Model only {style.fmt_int(selection.model_only_count)} \u00b7 "
        f"Union {style.fmt_int(selection.union_count)}. "
        "Jaccard is intersection over union; it measures agreement between "
        "methods, not accuracy."
    )

    ui.render_section(
        "How StreamGuard works",
        "Public events in, aggregate review candidates out.",
        eyebrow="Pipeline",
    )
    ui.render_steps(
        [
            (
                "Collect",
                "Public Jetstream post events are appended to local staging "
                "files. Nothing is published back to Bluesky.",
            ),
            (
                "Detect",
                "Rules and an Isolation Forest flag unusual five-minute "
                "account windows from volume, deletion, and link features.",
            ),
            (
                "Review",
                "The dashboard shows aggregate candidates and trigger "
                "patterns, never account identifiers or post text.",
            ),
        ]
    )

    ui.render_section(
        "Held-out benchmark",
        "An independent check on labeled data.",
        eyebrow="Evidence",
    )
    with st.container(border=True):
        if context.has_benchmark:
            dataset = context.benchmark.get("dataset", {})
            injected = int(dataset.get("injected_anomalies", 0) or 0)
            st.markdown(
                f"**PR-AUC {style.fmt_float(pr_auc)} \u00b7 "
                f"F1 {style.fmt_float(f1)}** on {injected:,} planted anomalies "
                "in the held-out test block."
            )
            st.caption(
                "The threshold was selected on the validation block and "
                "applied unchanged to the test block. Labels are synthetic."
            )
        else:
            st.markdown("**No labeled benchmark report is available.**")
            st.caption(
                "The candidate views still work. Run "
                "`python streamguard_benchmark.py` to add held-out metrics."
            )
        if benchmark_page is not None:
            st.page_link(
                benchmark_page,
                label="Open the benchmark",
                icon=":material/arrow_forward:",
            )


def render_candidates(context: AppContext, selection: Selection) -> None:
    """Candidate review page: method mix, rule triggers, sensitivity."""
    windows = len(selection.features)
    block_word = "block" if len(selection.blocks) == 1 else "blocks"
    rule_rate = selection.rule_count / windows if windows else 0.0
    model_rate = selection.model_count / windows if windows else 0.0
    union_rate = selection.union_count / windows if windows else 0.0
    neither = max(windows - selection.union_count, 0)
    neither_rate = neither / windows if windows else 0.0

    severity_counts = {}
    if not selection.alerts.empty and "severity" in selection.alerts.columns:
        counts = (
            selection.alerts["severity"]
            .astype(str)
            .str.strip()
            .str.upper()
            .value_counts()
        )
        severity_counts = {
            level: int(counts.get(level, 0)) for level in ("HIGH", "MEDIUM")
        }
    severity_text = " \u00b7 ".join(
        f"{level} {count:,}"
        for level, count in severity_counts.items()
        if count
    )

    if selection.severity_filtered:
        ui.render_callout(
            "Rule severity filter is active",
            "Severity changes the rule candidate count and the trigger tables. "
            "The overlap cards and Jaccard still use all rule severities because "
            "the exported score table carries no severity or account key.",
            tone="warn",
        )

    ui.render_section(
        "Review queue",
        f"Candidate counts for the selected hour {block_word}.",
        eyebrow="Candidates",
    )
    rule_sub = f"{style.fmt_pct(rule_rate, 2)} of windows"
    if severity_text:
        rule_sub += f" \u00b7 {severity_text}"
    if not selection.rule_count:
        rule_sub = "No rule candidates in this slice"

    model_sub = (
        f"{style.fmt_pct(model_rate, 2)} of windows"
        if selection.model_count
        else "No model candidates in this slice"
    )
    rules_only_sub = (
        f"{style.fmt_pct(selection.rules_only_count / selection.union_count, 1)} "
        "of union"
        if selection.union_count
        else "No candidates in this slice"
    )
    model_only_sub = (
        f"{style.fmt_pct(selection.model_only_count / selection.union_count, 1)} "
        "of union"
        if selection.union_count
        else "No candidates in this slice"
    )

    ui.render_kpis(
        [
            {
                "label": "Rule candidates",
                "value": style.fmt_int(selection.rule_count),
                "sub": rule_sub,
                "accent": style.PALETTE["rules"],
            },
            {
                "label": "Model candidates",
                "value": style.fmt_int(selection.model_count),
                "sub": model_sub,
                "accent": style.PALETTE["model"],
            },
            {
                "label": "Flagged by both",
                "value": style.fmt_int(selection.both_count),
                "sub": f"Jaccard {style.fmt_float(selection.jaccard)}",
                "accent": style.PALETTE["both"],
            },
            {
                "label": "Rules only",
                "value": style.fmt_int(selection.rules_only_count),
                "sub": rules_only_sub,
                "accent": style.PALETTE["rules"],
            },
            {
                "label": "Model only",
                "value": style.fmt_int(selection.model_only_count),
                "sub": model_only_sub,
                "accent": style.PALETTE["model"],
            },
        ]
    )
    if selection.has_overlap_data:
        st.caption(
            f"Union {style.fmt_int(selection.union_count)} windows "
            f"({style.fmt_pct(union_rate, 2)}) \u00b7 "
            f"{style.fmt_int(neither)} windows "
            f"({style.fmt_pct(neither_rate, 2)}) were flagged by neither method."
        )
    else:
        st.caption(
            "Method overlap requires the exported model scores. Run "
            "`python streamguard_model.py` to add them."
        )

    ui.render_section(
        "Method agreement",
        "How the rule baseline and the Isolation Forest overlap on this slice.",
        eyebrow="Comparison",
    )
    if not selection.has_overlap_data:
        ui.render_empty_state(
            "Method comparison unavailable",
            "The model score table is missing or lacks the columns needed to "
            "compare methods.",
            "python streamguard_model.py",
        )
    elif not selection.union_count:
        ui.render_empty_state(
            "No candidates in this slice",
            "Select another hour block or add a rule severity.",
        )
    else:
        mix_chart = charts.method_mix_chart(
            selection.rules_only_count,
            selection.both_count,
            selection.model_only_count,
        )
        if mix_chart is not None:
            st.altair_chart(mix_chart, width="stretch", theme=None)
        mix_frame = charts.method_mix_frame(
            selection.rules_only_count,
            selection.both_count,
            selection.model_only_count,
        )
        ui.render_table(
            ["Segment", "Windows", "Share of union"],
            [
                [
                    row.Segment,
                    style.fmt_int(row.Count),
                    style.fmt_pct(row.Share, 1),
                ]
                for row in mix_frame.itertuples()
            ],
            numeric=(1, 2),
            caption="Composition of the union of rule and model candidates.",
        )
        st.caption(
            "Jaccard is intersection over union. It measures how much the two "
            "methods agree, not how accurate either one is."
        )

    ui.render_section(
        "Rule triggers",
        "Which explainable rules fired, and in what combinations.",
        eyebrow="Rules",
    )
    if selection.alerts.empty:
        ui.render_empty_state(
            "No rule candidates in this slice",
            "Widen the hour-block or severity selection to see rule triggers.",
        )
    else:
        trigger_frame = data.rule_trigger_counts(selection.alerts)
        combination_frame = data.rule_combination_counts(selection.alerts)
        trigger_chart = charts.rule_trigger_chart(trigger_frame)
        if trigger_chart is not None:
            st.altair_chart(trigger_chart, width="stretch", theme=None)
        if not trigger_frame.empty:
            ui.render_table(
                ["Rule", "Rule alerts", "Share of candidates"],
                [
                    [
                        row.Rule,
                        style.fmt_int(row.Count),
                        style.fmt_pct(row.Share, 1),
                    ]
                    for row in trigger_frame.itertuples()
                ],
                numeric=(1, 2),
                caption=(
                    "A window can trigger more than one rule, so these shares "
                    "can sum above 100%."
                ),
            )
        st.markdown("**Trigger combinations**")
        if combination_frame.empty:
            ui.render_empty_state(
                "No trigger combinations",
                "The selected alerts do not contain parseable rule names.",
            )
        else:
            ui.render_table(
                ["Combination", "Severity", "Windows", "Share"],
                [
                    [
                        row.Combination,
                        row.Severity,
                        style.fmt_int(row.Count),
                        style.fmt_pct(row.Share, 1),
                    ]
                    for row in combination_frame.itertuples()
                ],
                numeric=(2, 3),
                caption=(
                    "Severity follows the trigger count: two or more rules are "
                    "HIGH, one rule is MEDIUM."
                ),
            )
        st.caption(
            "Rule names map to the thresholds in streamguard_detect.py: post "
            "volume, link volume, and delete volume."
        )

    ui.render_section(
        "Contamination sensitivity",
        "Full snapshot, independent of the current hour-block and severity "
        "filters.",
        eyebrow="Sensitivity",
    )
    evaluation = _as_dict(context.evaluation)
    sensitivity = _as_list(evaluation.get("sensitivity"))
    if not sensitivity:
        ui.render_empty_state(
            "Sensitivity report unavailable",
            "The candidate-volume analysis is missing from this data directory.",
            "python streamguard_evaluate.py",
        )
    else:
        volume_chart = charts.sensitivity_volume_chart(sensitivity)
        jaccard_chart = charts.sensitivity_jaccard_chart(sensitivity)
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Model candidate volume**")
            if volume_chart is not None:
                st.altair_chart(volume_chart, width="stretch", theme=None)
        with right:
            st.markdown("**Rule/model agreement**")
            if jaccard_chart is not None:
                st.altair_chart(jaccard_chart, width="stretch", theme=None)

        sensitivity_data = charts.sensitivity_frame(sensitivity)
        rows = []
        for _, row in sensitivity_data.iterrows():
            label = row["Label"]
            contamination = row["Contamination"]
            if (
                contamination is not None
                and abs(float(contamination) - 0.02) < 1e-9
            ):
                label = f"{label} (current)"
            rows.append(
                [
                    label,
                    style.fmt_int(row["Model candidates"]),
                    style.fmt_int(row["Overlap"]),
                    style.fmt_int(row["Rules only"]),
                    style.fmt_int(row["Model only"]),
                    style.fmt_float(row["Jaccard"]),
                ]
            )
        ui.render_table(
            [
                "Contamination",
                "Model candidates",
                "Overlap",
                "Rules only",
                "Model only",
                "Jaccard",
            ],
            rows,
            numeric=(1, 2, 3, 4, 5),
            caption=(
                "Candidate volume and overlap as the model's contamination "
                "parameter changes. The dashboard snapshot uses 0.02."
            ),
        )
        st.caption(
            str(
                evaluation.get("interpretation")
                or "Without ground-truth labels, these results do not measure "
                "spam-detection accuracy."
            )
        )

    ui.render_callout(
        "Aggregates only",
        "The exported alert table carries no account identifiers, so this page "
        "cannot show which account triggered a rule or which post caused a "
        "flag. That is intentional: the dashboard is a review aid, not an "
        "enforcement tool.",
        tone="info",
    )


def _ci_text(pair, digits: int = 3) -> str:
    if isinstance(pair, (list, tuple)) and len(pair) == 2:
        return (
            f"95% CI {style.fmt_float(pair[0], digits)}"
            f"\u2013{style.fmt_float(pair[1], digits)}"
        )
    return "95% CI not reported"


def _clock(value) -> str:
    text = str(value or "").strip()
    if "T" in text:
        return text.split("T", 1)[1][:5]
    return text or "\u2014"


def _plot_path(relative, project_dir: Path) -> Path | None:
    if not relative:
        return None
    path = Path(str(relative))
    if not path.is_absolute():
        path = project_dir / path
    return path if path.is_file() else None


def render_benchmark(context: AppContext, selection: Selection) -> None:
    """Labeled evaluation page: held-out test metrics and protocol."""
    benchmark = context.benchmark
    if not benchmark:
        ui.render_empty_state(
            "No labeled evaluation yet",
            "The benchmark report is not present in this data directory, so "
            "held-out metrics cannot be shown. The rest of the dashboard still "
            "works on the unlabeled snapshot.",
            "python streamguard_benchmark.py",
        )
        return

    dataset = _as_dict(benchmark.get("dataset"))
    split = _as_dict(benchmark.get("split"))
    validation = _as_dict(benchmark.get("validation"))
    threshold = _as_dict(benchmark.get("threshold_selection"))
    rules = _as_dict(benchmark.get("rules"))
    model = _as_dict(benchmark.get("isolation_forest"))
    robust = _as_dict(benchmark.get("robust_z"))
    at_threshold = _as_dict(model.get("at_selected_threshold"))
    at_contamination = _as_dict(model.get("at_contamination_threshold"))
    robust_at = _as_dict(robust.get("at_selected_threshold"))
    per_pattern = _as_dict(benchmark.get("per_pattern_recall"))

    ui.render_callout(
        "Fixed held-out evaluation",
        "These metrics are computed once on the fixed validation and test "
        "blocks described below. The sidebar hour-block and severity filters "
        "do not change them.",
    )

    ui.render_section(
        "Headline metrics",
        "Isolation Forest on the held-out test block at the "
        "validation-selected threshold.",
        eyebrow="Test block",
    )
    ui.render_kpis(
        [
            {
                "label": "PR-AUC",
                "value": style.fmt_float(model.get("pr_auc"), 3),
                "sub": _ci_text(model.get("pr_auc_95ci")),
                "accent": style.PALETTE["both"],
            },
            {
                "label": "F1",
                "value": style.fmt_float(at_threshold.get("f1"), 3),
                "sub": (
                    "Threshold "
                    f"{style.fmt_float(model.get('selected_threshold'), 6)}"
                ),
                "accent": style.PALETTE["model"],
            },
            {
                "label": "Precision",
                "value": style.fmt_float(at_threshold.get("precision"), 3),
                "sub": f"{style.fmt_int(at_threshold.get('flagged'))} flagged",
                "accent": style.PALETTE["model"],
            },
            {
                "label": "Recall",
                "value": style.fmt_float(at_threshold.get("recall"), 3),
                "sub": (
                    f"{style.fmt_int(dataset.get('injected_anomalies'))} "
                    "planted anomalies"
                ),
                "accent": style.PALETTE["rules"],
            },
            {
                "label": "ROC-AUC",
                "value": style.fmt_float(model.get("roc_auc"), 3),
                "sub": _ci_text(model.get("roc_auc_95ci")),
                "accent": style.PALETTE["sky"],
            },
        ]
    )

    ui.render_section(
        "Method comparison",
        "Rules, Isolation Forest, and a robust z-score baseline on the same "
        "test block.",
        eyebrow="Comparison",
    )
    comparison_rows = [
        [
            "Rules",
            style.fmt_int(rules.get("flagged")),
            style.fmt_float(rules.get("precision")),
            style.fmt_float(rules.get("recall")),
            style.fmt_float(rules.get("f1")),
            "\u2014",
        ],
        [
            "Isolation Forest",
            style.fmt_int(at_threshold.get("flagged")),
            style.fmt_float(at_threshold.get("precision")),
            style.fmt_float(at_threshold.get("recall")),
            style.fmt_float(at_threshold.get("f1")),
            style.fmt_float(model.get("pr_auc")),
        ],
        [
            "Robust z-score",
            style.fmt_int(robust_at.get("flagged")),
            style.fmt_float(robust_at.get("precision")),
            style.fmt_float(robust_at.get("recall")),
            style.fmt_float(robust_at.get("f1")),
            style.fmt_float(robust.get("pr_auc")),
        ],
    ]
    ui.render_table(
        ["Method", "Flagged", "Precision", "Recall", "F1", "PR-AUC"],
        comparison_rows,
        numeric=(1, 2, 3, 4, 5),
        caption="All three methods are scored on the same held-out test block.",
    )
    st.caption(
        "Rules flag any window that triggers a rule, so recall of 1.000 is "
        "expected by construction; precision is the informative number for "
        "rules. PR-AUC needs a ranked score, so the rule row reports a dash."
    )

    ui.render_section(
        "Threshold sensitivity",
        "Why the validation-selected threshold is the headline number.",
        eyebrow="Protocol",
    )
    sensitivity_rows = [
        [
            "Validation at selected threshold",
            style.fmt_int(threshold.get("flagged")),
            style.fmt_float(threshold.get("precision")),
            style.fmt_float(threshold.get("recall")),
            style.fmt_float(threshold.get("f1")),
        ],
        [
            "Test at selected threshold",
            style.fmt_int(at_threshold.get("flagged")),
            style.fmt_float(at_threshold.get("precision")),
            style.fmt_float(at_threshold.get("recall")),
            style.fmt_float(at_threshold.get("f1")),
        ],
        [
            "Test at contamination 0.02",
            style.fmt_int(at_contamination.get("flagged")),
            style.fmt_float(at_contamination.get("precision")),
            style.fmt_float(at_contamination.get("recall")),
            style.fmt_float(at_contamination.get("f1")),
        ],
        [
            "Test best-F1 oracle (not deployable)",
            "\u2014",
            "\u2014",
            "\u2014",
            style.fmt_float(model.get("best_f1")),
        ],
    ]
    ui.render_table(
        ["Setting", "Flagged", "Precision", "Recall", "F1"],
        sensitivity_rows,
        numeric=(1, 2, 3, 4),
        caption=(
            "Validation and test rows use the same threshold, chosen on "
            "validation only."
        ),
    )
    st.caption(
        "The contamination threshold is the library default, shown for "
        "contrast. The oracle row picks a threshold using the test labels "
        "themselves, so it is an upper bound rather than a deployable result. "
        f"Validation PR-AUC was {style.fmt_float(validation.get('pr_auc'))}."
    )

    if context.has_cv:
        cv_summary = _as_dict(context.cv.get("summary"))
        cv_config = _as_dict(context.cv.get("config"))
        ui.render_section(
            "Cross-validation stability",
            "Expanding-window folds over one-hour blocks. Each fold trains on "
            "every earlier block, selects a threshold on the next block, and "
            "scores the following block once.",
            eyebrow="Robustness",
        )

        def _aggregate_text(aggregate):
            aggregate = _as_dict(aggregate)
            if not aggregate:
                return "\u2014"
            return (
                f"{style.fmt_float(aggregate.get('mean'), 3)} "
                f"\u00b1 {style.fmt_float(aggregate.get('std'), 3)}"
            )

        cv_rows = []
        for method, label in (
            ("isolation_forest", "Isolation Forest"),
            ("robust_z", "Robust z-score"),
            ("rules", "Rules"),
        ):
            metrics = _as_dict(cv_summary.get(method))
            cv_rows.append(
                [
                    label,
                    _aggregate_text(metrics.get("pr_auc")),
                    _aggregate_text(metrics.get("f1")),
                    style.fmt_int(
                        _as_dict(metrics.get("pr_auc")).get("n")
                    ),
                ]
            )
        ui.render_table(
            ["Method", "PR-AUC mean \u00b1 std", "F1 mean \u00b1 std", "Folds"],
            cv_rows,
            numeric=(1, 2, 3),
            caption="Fold metrics are computed on each fold's test block.",
        )
        cv_plot = _plot_path(
            "plots/15_cv_folds.png", Path(__file__).resolve().parent
        )
        if cv_plot is not None:
            st.image(
                str(cv_plot),
                caption=(
                    "Per-fold PR-AUC and F1. Dotted lines mark each method's "
                    "mean; the final fold mirrors the headline split."
                ),
                alt="Cross-validation fold stability",
                width="stretch",
            )
        st.caption(
            f"{style.fmt_int(cv_config.get('folds_used'))} folds over "
            f"{style.fmt_int(cv_config.get('blocks_total'))} hour blocks. "
            "Fold metrics use the same planted-anomaly benchmark, so they are "
            "a stability check rather than human-labeled accuracy."
        )

    ui.render_section(
        "Recall by planted pattern",
        "How well each method recovers each synthetic anomaly type.",
        eyebrow="Diagnostics",
    )
    pattern_frame = charts.pattern_recall_frame(per_pattern)
    if pattern_frame.empty:
        ui.render_empty_state(
            "Per-pattern recall unavailable",
            "The benchmark report does not include per-pattern counts.",
        )
    else:
        pattern_chart = charts.pattern_recall_chart(per_pattern)
        if pattern_chart is not None:
            st.altair_chart(pattern_chart, width="stretch", theme=None)

        pattern_rows = []
        for code in dict.fromkeys(pattern_frame["Code"]):
            subset = pattern_frame[pattern_frame["Code"] == code]
            label = subset["Pattern"].iloc[0]
            injected = int(subset["Injected"].max())
            if_row = subset[subset["Method"] == "Isolation Forest"]
            rule_row = subset[subset["Method"] == "Rules"]
            detected = int(if_row["Detected"].iloc[0]) if not if_row.empty else None
            if_recall = float(if_row["Recall"].iloc[0]) if not if_row.empty else None
            rule_recall = (
                float(rule_row["Recall"].iloc[0]) if not rule_row.empty else None
            )
            pattern_rows.append(
                [
                    label,
                    style.fmt_int(injected),
                    style.fmt_int(detected),
                    style.fmt_float(if_recall),
                    style.fmt_float(rule_recall),
                ]
            )
        ui.render_table(
            [
                "Pattern",
                "Planted",
                "Isolation Forest detected",
                "Isolation Forest recall",
                "Rule recall",
            ],
            pattern_rows,
            numeric=(1, 2, 3, 4),
            caption=(
                "Counts are planted windows in the test block. Rules are "
                "designed around the same behaviours, so their recall is 1.000 "
                "by construction; the model is the independent check."
            ),
        )
        st.caption(
            "The model's weakest patterns are burst spam and coordinated "
            "clusters, where normal-looking volume can overlap with the "
            "clean training distribution."
        )

    ui.render_section(
        "Figures",
        "Precision-recall curve, confusion matrix, and score separation on "
        "the test block.",
        eyebrow="Evidence",
    )
    project_dir = Path(__file__).resolve().parent
    plots = _as_dict(benchmark.get("plots"))
    figure_specs = (
        (
            "pr_curve",
            "plots/09_pr_curve.png",
            "Precision-recall curve. The Isolation Forest is compared with the "
            "robust z-score baseline; higher area is better.",
        ),
        (
            "confusion_matrix",
            "plots/10_confusion_matrix.png",
            "Confusion matrix at the validation-selected threshold, counted on "
            "the test block.",
        ),
        (
            "score_distribution",
            "plots/11_score_distribution.png",
            "Anomaly score separation between planted anomalies and assumed "
            "normal rows in the test block.",
        ),
    )
    resolved = [
        (caption, _plot_path(plots.get(key) or fallback, project_dir))
        for key, fallback, caption in figure_specs
    ]
    available = [(caption, path) for caption, path in resolved if path is not None]
    if not available:
        ui.render_empty_state(
            "Benchmark figures unavailable",
            "The report is present but its figure files are missing. Re-run "
            "the benchmark to regenerate them.",
            "python streamguard_benchmark.py",
        )
    else:
        top_left, top_right = st.columns(2, gap="large")
        columns = (top_left, top_right)
        for index, (caption, path) in enumerate(available):
            with columns[index % 2]:
                st.image(str(path), caption=caption, alt=caption, width="stretch")
        st.caption(
            "Scores are ranked, so precision at a fixed review budget is "
            "often more useful than a single threshold."
        )

    with st.expander("Evaluation protocol and data splits", expanded=False):
        st.markdown(
            f"**Split method.** {split.get('method', 'Hour-block holdout.')} "
            f"{split.get('note', '')}".strip()
        )
        train_rows = dataset.get("train_rows")
        validation_rows = dataset.get("validation_rows")
        test_rows = dataset.get("test_rows")
        ui.render_table(
            [
                "Split",
                "Feature rows",
                "Planted anomalies",
                "Rows with anomalies",
                "Window span (UTC)",
            ],
            [
                [
                    "Train (clean)",
                    style.fmt_int(train_rows),
                    "0",
                    style.fmt_int(train_rows),
                    f"ends {_clock(split.get('train_end'))}",
                ],
                [
                    "Validation",
                    style.fmt_int(validation_rows),
                    style.fmt_int(dataset.get("validation_injected_anomalies")),
                    style.fmt_int(dataset.get("validation_rows_with_injected")),
                    f"{_clock(split.get('validation_start'))}"
                    f"\u2013{_clock(split.get('validation_end'))}",
                ],
                [
                    "Test",
                    style.fmt_int(test_rows),
                    style.fmt_int(dataset.get("injected_anomalies")),
                    style.fmt_int(dataset.get("test_rows_with_injected")),
                    f"{_clock(split.get('test_start'))}"
                    f"\u2013{_clock(split.get('test_end'))}",
                ],
            ],
            numeric=(1, 2, 3),
            caption=(
                "Rows with anomalies = feature rows plus planted synthetic "
                "windows. The train block is clean; validation selects the "
                "threshold; test is evaluated once."
            ),
        )
        features = model.get("features") or []
        ui.render_facts(
            [
                ("Model", str(model.get("name", "Isolation Forest"))),
                (
                    "Estimators",
                    style.fmt_int(model.get("n_estimators")),
                ),
                (
                    "Features",
                    ", ".join(str(name) for name in features) or "\u2014",
                ),
                ("Training data", str(model.get("fit_data", "\u2014"))),
                (
                    "Contamination",
                    style.fmt_float(model.get("contamination"), 3),
                ),
                (
                    "Threshold source",
                    str(threshold.get("method", "maximize F1 on validation")),
                ),
                (
                    "Bootstrap iterations",
                    style.fmt_int(benchmark.get("bootstrap_iterations")),
                ),
                (
                    "Identifiers exported",
                    "No" if benchmark.get("identifiers_exported") is False else "Check report",
                ),
            ]
        )

    caveat = benchmark.get("caveat")
    if caveat:
        ui.render_callout(
            "Synthetic labels, not human moderation",
            str(caveat),
            tone="warn",
        )


def _model_step_copy() -> str:
    """Describe the deployed feature set without hard-coding the count."""
    deployed = len(model_features(DEFAULT_FEATURE_SET))
    if DEFAULT_FEATURE_SET == "enriched":
        return (
            f"An Isolation Forest scores {deployed} activity features from the "
            "promoted enriched set, with median imputation and a fixed random "
            "seed."
        )
    enriched = len(model_features("enriched"))
    return (
        f"An Isolation Forest scores {deployed} activity features, with median "
        "imputation and a fixed random seed. A pre-registered ablation compares "
        f"this base set with a {enriched}-feature enriched variant."
    )


def render_methods(context: AppContext, selection: Selection) -> None:
    """Methods and limitations page."""
    snapshot = context.snapshot
    if snapshot["windows"] and snapshot["start"] is not None:
        start = snapshot["start"].strftime("%Y-%m-%d")
        end = snapshot["end"].strftime("%Y-%m-%d")
        span = start if start == end else f"{start} to {end}"
        scope = (
            f"{style.fmt_int(snapshot['windows'])} account windows across "
            f"{style.fmt_int(snapshot['unique_windows'])} five-minute windows "
            f"in {style.fmt_int(snapshot['blocks'])} UTC hour blocks "
            f"({span})."
        )
    else:
        scope = "No feature snapshot is loaded in this data directory."
    ui.render_callout(
        "Current snapshot",
        f"{scope} This page describes how the pipeline works and does not "
        "change with the sidebar filters; the other pages show the resulting "
        "aggregates.",
    )

    ui.render_section(
        "Pipeline",
        "Public events in, aggregate review candidates out.",
        eyebrow="Methods",
    )
    ui.render_steps(
        [
            (
                "Collect",
                "Public Jetstream commit events for app.bsky.feed.post are "
                "appended to local staging files. Nothing is published back "
                "to Bluesky.",
            ),
            (
                "Report",
                "The data-understanding pass checks missing fields, duplicate "
                "keys, text coverage, and link summaries before modelling.",
            ),
            (
                "Feature",
                "DuckDB aggregates events into aligned five-minute UTC "
                "account windows with volume, deletion, link, text-shape, "
                "language, and reply statistics.",
            ),
            (
                "Detect",
                "Three transparent rules flag high post, link, and delete "
                "volume; two or more triggers raise a window to HIGH.",
            ),
            (
                "Model",
                _model_step_copy(),
            ),
            (
                "Evaluate",
                "A time-ordered hour-block benchmark compares rules, the "
                "model, and a robust z-score baseline on planted anomalies.",
            ),
        ]
    )

    ui.render_section(
        "Feature table",
        "One row is one account in one aligned five-minute UTC window.",
        eyebrow="Data",
    )
    ui.render_table(
        ["Feature", "Definition", "Model input"],
        [
            [
                "posts_created",
                "Created posts in the five-minute window.",
                "Yes",
            ],
            [
                "delete_count",
                "Delete operations in the window.",
                "Yes",
            ],
            [
                "links_count",
                "Links extracted from created posts in the window.",
                "Yes",
            ],
            [
                "avg_text_length",
                "Mean available text length of created posts.",
                "Yes",
            ],
            [
                "posts_per_minute",
                "Created posts divided by five.",
                "No \u2014 descriptive only",
            ],
        ],
        caption=(
            "Account identifiers stay in the local feature file for "
            "aggregation and are not exported by either detector. "
            "posts_per_minute is excluded from the model so posting volume is "
            "not double-weighted."
        ),
    )

    ui.render_section(
        "Explainable baseline",
        "Three provisional rules with an explicit severity policy.",
        eyebrow="Detection",
    )
    ui.render_table(
        ["Rule", "Condition", "Trigger weight"],
        [
            [
                "HIGH_POST_VOLUME",
                "At least 10 created posts in five minutes.",
                "1",
            ],
            [
                "HIGH_LINK_VOLUME",
                "At least 3 created posts and 5 extracted links.",
                "1",
            ],
            [
                "HIGH_DELETE_VOLUME",
                "At least 3 delete operations.",
                "1",
            ],
        ],
        numeric=(2,),
        caption=(
            "One triggered rule is MEDIUM; two or more are HIGH. These are "
            "provisional thresholds for a small sample, not validated "
            "moderation policy."
        ),
    )

    ui.render_section(
        "Isolation Forest",
        f"Unsupervised scoring over {len(model_features(DEFAULT_FEATURE_SET))} "
        f"activity features ({DEFAULT_FEATURE_SET} set).",
        eyebrow="Model",
    )
    benchmark = _as_dict(context.benchmark)
    model = _as_dict(benchmark.get("isolation_forest"))
    threshold_selection = _as_dict(benchmark.get("threshold_selection"))
    ui.render_facts(
        [
            ("Algorithm", "Isolation Forest (scikit-learn)"),
            ("Estimators", style.fmt_int(model.get("n_estimators") or 200)),
            (
                "Contamination",
                style.fmt_float(model.get("contamination") or 0.02, 3),
            ),
            ("Random state", style.fmt_int(model.get("random_state") or 42)),
            (
                "Inputs",
                f"{len(model_features(DEFAULT_FEATURE_SET))} activity "
                f"features ({DEFAULT_FEATURE_SET} set)",
            ),
            ("Preprocessing", "Median imputation"),
            ("Score", "Negative decision function (larger = more unusual)"),
            (
                "Benchmark threshold",
                style.fmt_float(
                    model.get("selected_threshold")
                    or threshold_selection.get("threshold"),
                    6,
                ),
            ),
        ]
    )
    ui.render_callout(
        "Two model fits, on purpose",
        "The dashboard's candidate scores come from a full-snapshot fit with "
        "contamination 0.02. The benchmark re-fits on the clean training block "
        "and applies a threshold chosen on validation data, so its metrics do "
        "not describe the dashboard's exported flags. Keeping the fits "
        "separate prevents test leakage.",
        tone="warn",
    )

    ui.render_section(
        "Evaluation protocol",
        "A time-ordered holdout with synthetic planted anomalies.",
        eyebrow="Evaluation",
    )
    dataset = _as_dict(benchmark.get("dataset"))
    split = _as_dict(benchmark.get("split"))
    if benchmark:
        ui.render_table(
            [
                "Split",
                "Feature rows",
                "Planted anomalies",
                "Rows with anomalies",
                "Window span (UTC)",
            ],
            [
                [
                    "Train (clean)",
                    style.fmt_int(dataset.get("train_rows")),
                    "0",
                    style.fmt_int(dataset.get("train_rows")),
                    f"ends {_clock(split.get('train_end'))}",
                ],
                [
                    "Validation",
                    style.fmt_int(dataset.get("validation_rows")),
                    style.fmt_int(dataset.get("validation_injected_anomalies")),
                    style.fmt_int(dataset.get("validation_rows_with_injected")),
                    f"{_clock(split.get('validation_start'))}"
                    f"\u2013{_clock(split.get('validation_end'))}",
                ],
                [
                    "Test",
                    style.fmt_int(dataset.get("test_rows")),
                    style.fmt_int(dataset.get("injected_anomalies")),
                    style.fmt_int(dataset.get("test_rows_with_injected")),
                    f"{_clock(split.get('test_start'))}"
                    f"\u2013{_clock(split.get('test_end'))}",
                ],
            ],
            numeric=(1, 2, 3),
            caption=(
                "Earliest hour blocks train, the penultimate block validates, "
                "and the final block is evaluated once. The train block is "
                "clean; validation and test receive planted anomalies."
            ),
        )
    else:
        ui.render_empty_state(
            "Split numbers unavailable",
            "The labeled benchmark report is not present in this data "
            "directory, so exact split counts cannot be shown. The protocol "
            "is still time-ordered: earliest blocks train, the penultimate "
            "block validates, and the final block is evaluated once.",
            "python streamguard_benchmark.py",
        )
    ui.render_table(
        ["Protocol choice", "Setting"],
        [
            ["Threshold selection", "Maximize F1 on validation only"],
            [
                "Test usage",
                "Evaluated once; the threshold is never re-tuned on test",
            ],
            ["Primary metric", "PR-AUC, because anomalies are rare"],
            [
                "Secondary metrics",
                "ROC-AUC, precision, recall, F1, precision@100/200, "
                "per-pattern recall",
            ],
            ["Baselines", "Rules and a robust z-score (median/MAD) model"],
            [
                "Robustness",
                "Expanding-window cross-validation over hour blocks",
            ],
            [
                "Feature ablation",
                "Pre-registered promotion rule for the enriched feature set",
            ],
            ["Confidence intervals", "300 bootstrap iterations"],
            [
                "Labels",
                "Planted synthetic anomalies; non-injected rows assumed normal",
            ],
        ],
        caption=(
            "The benchmark measures recovery of known planted patterns, not "
            "real-world spam prevalence or human-verified accuracy."
        ),
    )

    ui.render_section(
        "Privacy boundaries",
        "Identifiers stay local; the dashboard displays aggregates.",
        eyebrow="Privacy",
    )
    ui.render_table(
        ["Layer", "What it contains", "Shown in the dashboard"],
        [
            [
                "Raw and normalized events",
                "Public events, DIDs, and post text where available",
                "No",
            ],
            [
                "Feature table",
                "DID plus five-minute activity features",
                "Aggregates only",
            ],
            [
                "Alert and score exports",
                "No DID or post text; row-level windows and features",
                "Aggregates only",
            ],
            [
                "Dashboard and submission",
                "Aggregate counts; a synthetic sample fixture",
                "Yes",
            ],
        ],
        caption=(
            "Removing DIDs does not make row-level timestamps and feature "
            "vectors anonymous; they can still be linkable to public activity. "
            "The dashboard therefore avoids row-level candidate views."
        ),
    )

    ui.render_section(
        "Limitations",
        "What this prototype can and cannot support.",
        eyebrow="Caveats",
    )
    if snapshot["windows"] and snapshot["start"] is not None:
        start = snapshot["start"].strftime("%Y-%m-%d")
        end = snapshot["end"].strftime("%Y-%m-%d")
        span = start if start == end else f"{start} to {end}"
        coverage_limit = (
            f"Short, gapped sample: {style.fmt_int(snapshot['blocks'])} hour "
            f"blocks ({span})"
        )
    else:
        coverage_limit = "Short, gapped sample"
    ui.render_table(
        ["Limitation", "Consequence"],
        [
            [
                coverage_limit,
                "Sessions cover short intervals separated by breaks, so fast "
                "bursts between sessions are missed; the sample is not "
                "representative of Bluesky or of normal weekly variation.",
            ],
            [
                "Synthetic labels",
                "Metrics measure detection of planted patterns, not real spam "
                "or human moderation judgments.",
            ],
            [
                "Unsupervised model",
                "No supervised training on verified labels; scores are "
                "relative, not calibrated probabilities.",
            ],
            [
                "Provisional rules",
                "Thresholds are chosen for a small sample and are not "
                "validated policy.",
            ],
            [
                "Separate model fits",
                "Dashboard candidates and benchmark metrics come from "
                "different fits; benchmark numbers do not describe the "
                "exported flags.",
            ],
            [
                "Extreme bulk imports",
                "An account can declare thousands of posts with the same "
                "timestamp. Those windows are real but extreme, so they are "
                "kept and can dominate aggregate averages.",
            ],
            [
                "No account linkage in exports",
                "Severity cannot be joined to model rows, so method overlap is "
                "always all-severity.",
            ],
            [
                "Candidate is not a verdict",
                "An unusual window is a review signal, not proof of spam, "
                "automation, or coordination.",
            ],
            [
                "No fairness or drift analysis",
                "The prototype does not evaluate demographic fairness, "
                "calibration, or temporal drift.",
            ],
        ],
        caption=(
            "These limits are part of the result, not footnotes. The "
            "dashboard is a review aid for a small academic prototype."
        ),
    )

    ui.render_section(
        "Reproduce",
        "Commands run from the project directory.",
        eyebrow="Reproducibility",
    )
    st.code(
        "\n".join(
            [
                "# Optional: collect a fresh public snapshot",
                "python streamguard_ingest.py --duration-seconds 900 --max-events 5000",
                "",
                "# Build features, run rules and the model, then evaluate",
                "python streamguard_report.py",
                "python streamguard_features.py",
                "python streamguard_detect.py",
                "python streamguard_model.py",
                "python streamguard_evaluate.py",
                "python streamguard_benchmark.py",
                "",
                "# Launch the dashboard and run the tests",
                "python -m streamlit run streamguard_app.py",
                "python -m unittest discover -s tests -v",
            ]
        ),
        language="bash",
    )
    st.caption(
        "The dashboard reads only the aggregate exports. It never reads raw "
        "events, feature files, or account identifiers."
    )

    ui.render_section(
        "References",
        "Methods and tools cited by the prototype.",
        eyebrow="Sources",
    )
    st.markdown(
        "- Bluesky Protocol Services. "
        "[Jetstream](https://bsky.network/docs/jetstream/).\n"
        "- Liu, Fei Tony, Kai Ming Ting, and Zhi-Hua Zhou. "
        "[Isolation Forest](https://doi.org/10.1109/ICDM.2008.17), "
        "ICDM 2008.\n"
        "- scikit-learn developers. "
        "[IsolationForest](https://scikit-learn.org/stable/modules/generated/"
        "sklearn.ensemble.IsolationForest.html)."
    )


def render_explain(context: AppContext, selection: Selection) -> None:
    """Explainability page: importance, isolation paths, and forest views."""
    explain = context.explain
    forest = context.forest
    if not explain and not forest:
        ui.render_empty_state(
            "No explanations yet",
            "The explainability reports are not present in this data "
            "directory. Run the explanation and forest-view steps, then "
            "reload this page.",
            "python streamguard_explain.py",
        )
        return

    config = _as_dict(explain.get("config"))
    validation = _as_dict(explain.get("validation"))
    global_block = _as_dict(explain.get("global"))
    permutation = _as_dict(global_block.get("permutation_importance"))
    importance = _as_list(permutation.get("features"))
    splits = _as_list(global_block.get("split_importance"))
    depths = _as_dict(global_block.get("isolation_depth"))
    train_depth = _as_dict(depths.get("train"))
    test_depth = _as_dict(depths.get("test"))
    sweep = _as_list(explain.get("hyperparameters"))
    local = context.explain_local
    provenance = _as_list(forest.get("provenance"))
    paths = _as_list(forest.get("paths"))
    surface = _as_dict(forest.get("surface"))
    tree = _as_dict(forest.get("tree"))

    ui.render_callout(
        "Explanations, not verdicts",
        "Importance, paths, and local deviations describe how the model "
        "recovered planted synthetic patterns. They are not human moderation "
        "labels, and no explanation identifies the account behind a window.",
        tone="info",
    )

    top = importance[0] if importance else {}
    ui.render_section(
        "Explainability at a glance",
        "Validation-block diagnostics for the benchmark Isolation Forest.",
        eyebrow="Summary",
    )
    ui.render_kpis(
        [
            {
                "label": "Validation PR-AUC",
                "value": style.fmt_float(validation.get("pr_auc"), 3),
                "sub": "Threshold-free ranking",
                "accent": style.PALETTE["both"],
            },
            {
                "label": "Top shuffled feature",
                "value": str(top.get("feature", "\u2014")).replace("_", " "),
                "sub": (
                    f"\u2212{style.fmt_float(top.get('mean_drop'), 3)} PR-AUC "
                    "when permuted"
                ),
                "accent": style.PALETTE["model"],
            },
            {
                "label": "Mean isolation depth",
                "value": style.fmt_float(train_depth.get("mean"), 2),
                "sub": f"Test block {style.fmt_float(test_depth.get('mean'), 2)}",
                "accent": style.PALETTE["sky"],
            },
            {
                "label": "Explained windows",
                "value": style.fmt_int(len(local)),
                "sub": "Unlinked from accounts",
                "accent": style.PALETTE["rules"],
            },
        ]
    )

    ui.render_section(
        "Global importance",
        "Permutation importance asks how much validation PR-AUC falls when a "
        "feature is shuffled. Split usage shows where the trees actually "
        "branch, raw and depth-weighted.",
        eyebrow="Global",
    )
    project_dir = Path(__file__).resolve().parent
    importance_plot = _plot_path(
        "plots/12_feature_importance.png", project_dir
    )
    if importance_plot is not None:
        st.image(
            str(importance_plot),
            caption=(
                "Left: validation PR-AUC drop when each feature is shuffled, "
                "with one standard deviation across repeats. Right: share of "
                "tree splits, raw and depth-weighted."
            ),
            alt="Feature importance and tree split shares",
            width="stretch",
        )
    if importance:
        ui.render_table(
            ["Feature", "PR-AUC drop when shuffled", "Std"],
            [
                [
                    row.get("feature"),
                    style.fmt_float(row.get("mean_drop"), 4),
                    style.fmt_float(row.get("std_drop"), 4),
                ]
                for row in importance
            ],
            numeric=(1, 2),
            caption="Permutation importance on the validation block",
        )
    if splits:
        with st.expander("Where the trees split", expanded=False):
            ui.render_table(
                ["Feature", "Split share", "Depth-weighted share", "Splits"],
                [
                    [
                        row.get("feature"),
                        style.fmt_float(row.get("share"), 3),
                        style.fmt_float(row.get("depth_weighted_share"), 3),
                        style.fmt_int(row.get("splits")),
                    ]
                    for row in splits
                ],
                numeric=(1, 2, 3),
                caption="Share of all tree splits by feature",
            )
            st.caption(
                "Deep splits count less: isolating a window near the root is "
                "more consequential than a split near a leaf."
            )

    if sweep:
        ui.render_section(
            "Parameter sensitivity",
            "A small grid around the deployed settings, scored once on the "
            "validation block.",
            eyebrow="Robustness",
        )
        sweep_plot = _plot_path(
            "plots/16_hyperparameter_sensitivity.png", project_dir
        )
        if sweep_plot is not None:
            st.image(
                str(sweep_plot),
                caption=(
                    "Validation PR-AUC against tree count and sample cap; "
                    "flagged rate against contamination. Dotted lines mark the "
                    "deployed defaults."
                ),
                alt="Hyperparameter sensitivity charts",
                width="stretch",
            )
        best = max(
            sweep,
            key=lambda row: float(row.get("pr_auc") or -1.0),
        )
        default_row = next(
            (
                row
                for row in sweep
                if row.get("parameter") == "n_estimators"
                and int(row.get("value") or 0) == 200
            ),
            None,
        )
        if default_row and best.get("pr_auc") is not None:
            gap = abs(
                float(default_row.get("pr_auc", 0.0))
                - float(best.get("pr_auc", 0.0))
            )
            st.caption(
                f"The default 200-tree forest scores "
                f"{style.fmt_float(default_row.get('pr_auc'), 3)}; the sweep "
                f"peak is {style.fmt_float(best.get('pr_auc'), 3)} at "
                f"{str(best.get('parameter')).replace('_', ' ')} = "
                f"{best.get('value')} (gap {gap:.3f}). Defaults are kept so "
                "the headline benchmark stays fixed."
            )

    ui.render_section(
        "How a window is isolated",
        "Each card follows one representative planted window through a single "
        "tree, split by split, until it reaches a leaf.",
        eyebrow="Local",
    )
    path_plot = _plot_path("plots/14_isolation_paths.png", project_dir)
    if path_plot is not None:
        st.image(
            str(path_plot),
            caption=(
                "One highest-scoring window per planted pattern. A shallower "
                "path means the window was isolated after fewer splits."
            ),
            alt="Isolation paths for one window per pattern",
            width="stretch",
        )
    if paths:
        ui.render_table(
            ["Pattern", "Anomaly score", "Path depth", "Leaf node"],
            [
                [
                    str(row.get("pattern", "")).replace("_", " ").title(),
                    style.fmt_float(row.get("anomaly_score"), 3),
                    style.fmt_int(row.get("path_depth")),
                    style.fmt_int(row.get("leaf_id")),
                ]
                for row in paths
            ],
            numeric=(1, 2, 3),
            caption="Representative isolation paths",
        )

    ui.render_section(
        "Forest landscape",
        "The score surface and a shallow tree make the model's shape visible "
        "without opening a notebook.",
        eyebrow="Geometry",
    )
    left, right = st.columns(2, gap="large")
    surface_plot = _plot_path("plots/13_forest_surface.png", project_dir)
    tree_plot = _plot_path("plots/17_tree_structure.png", project_dir)
    with left:
        if surface_plot is not None:
            st.image(
                str(surface_plot),
                caption=(
                    "Anomaly score over two features, with every other "
                    "feature held at its training median. Points are observed "
                    "test windows; the dashed line is the deployed threshold. "
                    "Axes are clipped at the 99.9th percentile, so extreme "
                    "bulk-import windows can fall outside the frame."
                ),
                alt="Two-dimensional anomaly score surface",
                width="stretch",
            )
    with right:
        if tree_plot is not None:
            st.image(
                str(tree_plot),
                caption=(
                    f"Tree {tree.get('tree_index', 0)} to depth "
                    f"{tree.get('max_depth', 4)}. Boxes are splits; blue "
                    "leaves are isolates."
                ),
                alt="Shallow isolation tree diagram",
                width="stretch",
            )
    if surface:
        ui.render_facts(
            [
                ("Surface axes", f"{surface.get('x_feature')} \u00d7 {surface.get('y_feature')}"),
                ("Grid", f"{surface.get('grid_size')} \u00d7 {surface.get('grid_size')}"),
                ("Threshold", style.fmt_float(surface.get("threshold"), 4)),
                ("Other features", surface.get("other_features", "\u2014")),
            ]
        )

    if provenance:
        ui.render_section(
            "Feature provenance",
            "What each model input means and where it comes from.",
            eyebrow="Data",
        )
        st.markdown(
            "\n".join(
                f"- **{row.get('feature')}** \u2014 {row.get('definition')} "
                f"({row.get('window', '5 minutes')} window)"
                for row in provenance
            )
        )
        st.caption(
            "Features are built from de-duplicated post create/delete "
            "commits. Post text, links, and account identifiers are never "
            "exported to the model table."
        )

    ui.render_section(
        "Local explanations",
        "The highest-scoring test windows, with the feature that deviated "
        "most from the training median and the feature that isolated the row.",
        eyebrow="Examples",
    )
    if local.empty:
        ui.render_empty_state(
            "No local explanations",
            "The local explanation table is missing from this data directory.",
            "python streamguard_explain.py",
        )
    else:
        display = local.sort_values(
            "anomaly_score", ascending=False
        ).head(10)
        ui.render_table(
            [
                "Window (UTC)",
                "Score",
                "Flagged",
                "Label",
                "Pattern",
                "Depth",
                "Depth pct",
                "Isolating feature",
                "Top deviation",
            ],
            [
                [
                    pd.Timestamp(row.window_start).strftime("%Y-%m-%d %H:%M"),
                    style.fmt_float(row.anomaly_score, 3),
                    "Yes" if bool(row.is_flagged) else "No",
                    "Planted" if int(row.label) == 1 else "Assumed normal",
                    str(row.pattern).replace("_", " ").title(),
                    style.fmt_float(row.isolation_depth_mean, 2),
                    style.fmt_float(row.depth_percentile, 3),
                    str(row.isolating_feature).replace("_", " "),
                    str(row.top_deviating_feature).replace("_", " "),
                ]
                for row in display.itertuples(index=False)
            ],
            numeric=(1, 5, 6),
            caption="Top ten local explanations by anomaly score",
        )
        st.download_button(
            "Download local explanations",
            local.to_csv(index=False).encode("utf-8"),
            file_name="streamguard_explain_local.csv",
            mime="text/csv",
            icon=":material/download:",
            help=(
                "Window-level scores and deviations only. No account "
                "identifiers, post text, or URLs."
            ),
            key="sg_download_explain_local",
        )
        st.caption(
            "Each row is a five-minute window unlinked from its account. "
            "Labels come from the planted benchmark, not human review."
        )

    if config:
        with st.expander("Explainability configuration", expanded=False):
            ui.render_facts(
                [
                    ("Feature set", config.get("feature_set", "\u2014")),
                    ("Contamination", config.get("contamination")),
                    ("Anomaly fraction", config.get("anomaly_fraction")),
                    ("Permutation repeats", config.get("permutation_repeats")),
                    ("Random seed", config.get("seed")),
                    ("Training rows", style.fmt_int(config.get("train_rows"))),
                    ("Validation rows", style.fmt_int(config.get("validation_rows"))),
                    ("Test rows", style.fmt_int(config.get("test_rows"))),
                ]
            )
            st.caption(
                "The benchmark model is fitted on the clean training blocks. "
                "Explanations use the planted anomalies as labels."
            )

