#!/usr/bin/env python3
"""Altair chart builders for the StreamGuard dashboard.

Charts are aggregate-only: they consume per-block counts or the stripped score
table and never display account identifiers or post text.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from streamguard_data import flag_mask
from streamguard_style import PALETTE

FONT = "Segoe UI, system-ui, -apple-system, sans-serif"
MIX_ORDER = ("Rules only", "Both", "Model only")
MIX_COLORS = (PALETTE["rules"], PALETTE["both"], PALETTE["model"])
PATTERN_LABELS = {
    "BURST_SPAM": "Burst spam",
    "LINK_FARM": "Link farm",
    "DELETE_REPOST": "Delete & repost",
    "COORDINATED_CLUSTER": "Coordinated cluster",
}
PATTERN_ORDER = tuple(PATTERN_LABELS)
RECALL_METHODS = (("isolation_forest", "Isolation Forest"), ("rules", "Rules"))


def activity_frame(summary: pd.DataFrame) -> pd.DataFrame:
    """Reduce the block summary to the columns the activity chart needs."""
    frame = summary.copy()
    frame["Hour"] = frame["Hour block (UTC)"].str.slice(11, 16)
    return frame[
        ["Hour", "Account windows", "Rule candidates", "Model candidates"]
    ]


def block_mix_frame(model_scores: pd.DataFrame) -> pd.DataFrame:
    """Count rules-only, both, and model-only candidates per hour block."""
    columns = ["Hour", "Segment", "Count", "Order"]
    if (
        model_scores.empty
        or "window_start" not in model_scores.columns
        or "is_rule_alert" not in model_scores.columns
        or "is_anomaly" not in model_scores.columns
    ):
        return pd.DataFrame(columns=columns)

    frame = model_scores[["window_start", "is_rule_alert", "is_anomaly"]].copy()
    rule = flag_mask(frame["is_rule_alert"])
    model = flag_mask(frame["is_anomaly"])
    frame = frame.loc[rule | model].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)

    segment = pd.Series("Rules only", index=frame.index, dtype=object)
    segment.loc[model & ~rule] = "Model only"
    segment.loc[model & rule] = "Both"
    frame["Segment"] = segment
    frame["Hour"] = frame["window_start"].dt.floor("1h").dt.strftime("%H:%M")

    grouped = (
        frame.groupby(["Hour", "Segment"], sort=False)
        .size()
        .reset_index(name="Count")
    )
    hours = sorted(grouped["Hour"].unique())
    grouped["Hour"] = pd.Categorical(grouped["Hour"], categories=hours, ordered=True)
    grouped = grouped.sort_values(["Hour", "Segment"]).reset_index(drop=True)
    grouped["Hour"] = grouped["Hour"].astype(str)
    grouped["Order"] = grouped["Segment"].map(
        {segment: index for index, segment in enumerate(MIX_ORDER)}
    )
    return grouped[columns]


def pattern_label(code) -> str:
    """Human-readable label for a planted-anomaly pattern code."""
    text = str(code)
    return PATTERN_LABELS.get(text, text.replace("_", " ").title())


def pattern_recall_frame(per_pattern) -> pd.DataFrame:
    """Long-form per-pattern recall for both methods.

    ``per_pattern`` is the ``per_pattern_recall`` mapping from the labeled
    evaluation report. Missing or malformed entries are skipped rather than
    raising, so a partial report still renders.
    """
    columns = ["Pattern", "Code", "Method", "Recall", "Detected", "Injected"]
    if not isinstance(per_pattern, dict) or not per_pattern:
        return pd.DataFrame(columns=columns)

    codes: list[str] = []
    for key, _ in RECALL_METHODS:
        block = per_pattern.get(key)
        if isinstance(block, dict):
            for code in block:
                if code not in codes:
                    codes.append(code)
    preferred = [code for code in PATTERN_ORDER if code in codes]
    codes = preferred + [code for code in codes if code not in preferred]

    rows = []
    for code in codes:
        for key, method in RECALL_METHODS:
            block = per_pattern.get(key)
            entry = block.get(code) if isinstance(block, dict) else None
            if not isinstance(entry, dict):
                continue
            try:
                injected = int(entry.get("injected") or 0)
            except (TypeError, ValueError):
                injected = 0
            try:
                detected = int(entry.get("detected") or 0)
            except (TypeError, ValueError):
                detected = 0
            recall = entry.get("recall")
            try:
                recall = float(recall)
            except (TypeError, ValueError):
                recall = detected / injected if injected else 0.0
            rows.append(
                {
                    "Pattern": pattern_label(code),
                    "Code": str(code),
                    "Method": method,
                    "Recall": recall,
                    "Detected": detected,
                    "Injected": injected,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def pattern_recall_chart(per_pattern):
    """Grouped horizontal bars comparing per-pattern recall."""
    frame = pattern_recall_frame(per_pattern)
    if frame.empty:
        return None

    order = list(dict.fromkeys(frame["Pattern"]))
    height = max(170, 46 * len(order) + 44)
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3, size=13)
        .encode(
            y=alt.Y("Pattern:N", title=None, sort=order),
            yOffset=alt.YOffset("Method:N", sort=["Isolation Forest", "Rules"]),
            x=alt.X(
                "Recall:Q",
                title="Recall",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%"),
            ),
            color=alt.Color(
                "Method:N",
                title=None,
                scale=alt.Scale(
                    domain=["Isolation Forest", "Rules"],
                    range=[PALETTE["model"], PALETTE["rules"]],
                ),
                legend=alt.Legend(
                    orient="bottom",
                    direction="horizontal",
                    symbolType="square",
                    symbolSize=100,
                ),
            ),
            tooltip=[
                alt.Tooltip("Pattern:N", title="Pattern"),
                alt.Tooltip("Method:N", title="Method"),
                alt.Tooltip("Recall:Q", title="Recall", format=".1%"),
                alt.Tooltip("Detected:Q", title="Detected", format=","),
                alt.Tooltip("Injected:Q", title="Planted", format=","),
            ],
        )
        .properties(
            height=height,
            description=(
                "Grouped horizontal bar chart comparing per-pattern recall "
                "for the Isolation Forest and the rule baseline."
            ),
        )
    )
    return _styled(chart)


def method_mix_frame(rules_only, both, model_only) -> pd.DataFrame:
    """Composition of the candidate union for a single stacked bar."""
    counts = [int(rules_only or 0), int(both or 0), int(model_only or 0)]
    total = sum(counts)
    return pd.DataFrame(
        {
            "Segment": list(MIX_ORDER),
            "Count": counts,
            "Order": [0, 1, 2],
            "Share": [count / total if total else 0.0 for count in counts],
        }
    )


def method_mix_chart(rules_only, both, model_only):
    """One stacked bar showing rules-only, both, and model-only candidates."""
    frame = method_mix_frame(rules_only, both, model_only)
    if int(frame["Count"].sum()) == 0:
        return None
    frame["Row"] = "All candidates"
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            y=alt.Y("Row:N", title=None, axis=None),
            x=alt.X(
                "Count:Q",
                title="Candidate windows",
                stack="zero",
                axis=alt.Axis(format="~s"),
            ),
            color=alt.Color(
                "Segment:N",
                title=None,
                scale=alt.Scale(
                    domain=list(MIX_ORDER),
                    range=list(MIX_COLORS),
                ),
                legend=alt.Legend(
                    orient="bottom",
                    direction="horizontal",
                    symbolType="square",
                    symbolSize=100,
                ),
            ),
            order=alt.Order("Order:Q"),
            tooltip=[
                alt.Tooltip("Segment:N", title="Segment"),
                alt.Tooltip("Count:Q", title="Candidates", format=","),
                alt.Tooltip("Share:Q", title="Share of union", format=".1%"),
            ],
        )
        .properties(
            height=84,
            description=(
                "Stacked bar showing candidate windows flagged by rules only, "
                "both methods, and the model only."
            ),
        )
    )
    return _styled(chart)


def rule_trigger_chart(trigger_frame: pd.DataFrame):
    """Horizontal bars of individual rule-alert counts."""
    if trigger_frame is None or trigger_frame.empty:
        return None
    if "Rule" not in trigger_frame.columns or "Count" not in trigger_frame.columns:
        return None

    frame = trigger_frame.copy()
    order = frame.sort_values("Count")["Rule"].tolist()
    top = float(frame["Count"].max() or 0)
    x_scale = alt.Scale(domain=[0, top * 1.22]) if top else alt.Scale()
    base = alt.Chart(frame).encode(
        y=alt.Y("Rule:N", title=None, sort=order),
        x=alt.X(
            "Count:Q",
            title="Rule alerts",
            axis=alt.Axis(format="~s"),
            scale=x_scale,
        ),
        tooltip=[
            alt.Tooltip("Rule:N", title="Rule"),
            alt.Tooltip("Count:Q", title="Rule alerts", format=","),
            alt.Tooltip("Share:Q", title="Share of candidates", format=".1%"),
        ],
    )
    bars = base.mark_bar(cornerRadius=3, color=PALETTE["rules"], size=20)
    labels = base.mark_text(
        align="left", dx=4, color=PALETTE["ink"], fontSize=10, fontWeight=600
    ).encode(text=alt.Text("Count:Q", format=","))
    return _styled(
        (bars + labels).properties(
            height=max(150, 42 * len(frame) + 30),
            description=(
                "Horizontal bar chart of how often each explainable rule fired."
            ),
        )
    )


def sensitivity_frame(sensitivity) -> pd.DataFrame:
    """Normalise the contamination-sensitivity list for charts and tables."""
    columns = [
        "Contamination",
        "Label",
        "Model candidates",
        "Overlap",
        "Rules only",
        "Model only",
        "Jaccard",
    ]
    if not isinstance(sensitivity, (list, tuple)):
        return pd.DataFrame(columns=columns)

    rows = []
    for item in sensitivity:
        if not isinstance(item, dict):
            continue
        try:
            contamination = float(item.get("contamination"))
        except (TypeError, ValueError):
            contamination = None
        rows.append(
            {
                "Contamination": contamination,
                "Label": (
                    f"{contamination * 100:.0f}%"
                    if contamination is not None
                    else "\u2014"
                ),
                "Model candidates": item.get("model_candidates"),
                "Overlap": item.get("overlap_candidates"),
                "Rules only": item.get("rules_only"),
                "Model only": item.get("model_only"),
                "Jaccard": item.get("jaccard_overlap"),
            }
        )
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        frame = frame.sort_values("Contamination").reset_index(drop=True)
    return frame


def sensitivity_volume_chart(sensitivity):
    """Model candidate volume as contamination rises."""
    frame = sensitivity_frame(sensitivity)
    if frame.empty:
        return None
    order = frame["Label"].tolist()
    values = pd.to_numeric(frame["Model candidates"], errors="coerce").dropna()
    top = float(values.max()) if not values.empty else 0.0
    y_scale = alt.Scale(domain=[0, top * 1.18]) if top else alt.Scale()
    base = alt.Chart(frame).encode(
        x=alt.X("Label:N", title="Contamination", sort=order),
        y=alt.Y(
            "Model candidates:Q",
            title="Model candidates",
            axis=alt.Axis(format="~s"),
            scale=y_scale,
        ),
        tooltip=[
            alt.Tooltip("Label:N", title="Contamination"),
            alt.Tooltip("Model candidates:Q", title="Model candidates", format=","),
            alt.Tooltip("Overlap:Q", title="Overlap with rules", format=","),
        ],
    )
    bars = base.mark_bar(color=PALETTE["model"], cornerRadius=3, size=46)
    labels = base.mark_text(
        dy=-8, color=PALETTE["ink"], fontSize=10, fontWeight=600
    ).encode(text=alt.Text("Model candidates:Q", format=","))
    return _styled(
        (bars + labels).properties(
            height=230,
            description=(
                "Column chart of model candidate volume at each contamination "
                "setting."
            ),
        )
    )


def sensitivity_jaccard_chart(sensitivity):
    """Jaccard agreement between rules and the model as contamination rises."""
    frame = sensitivity_frame(sensitivity)
    if frame.empty:
        return None
    order = frame["Label"].tolist()
    base = alt.Chart(frame).encode(
        x=alt.X("Label:N", title="Contamination", sort=order),
        y=alt.Y(
            "Jaccard:Q",
            title="Jaccard overlap",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".1f"),
        ),
        tooltip=[
            alt.Tooltip("Label:N", title="Contamination"),
            alt.Tooltip("Jaccard:Q", title="Jaccard", format=".3f"),
            alt.Tooltip("Model candidates:Q", title="Model candidates", format=","),
        ],
    )
    line = base.mark_line(color=PALETTE["both"], strokeWidth=2)
    points = base.mark_circle(size=70, color=PALETTE["both"])
    labels = base.mark_text(
        dy=-11, color=PALETTE["ink"], fontSize=10, fontWeight=600
    ).encode(text=alt.Text("Jaccard:Q", format=".2f"))
    return _styled(
        (line + points + labels).properties(
            height=230,
            description=(
                "Line chart of Jaccard overlap between rules and the model as "
                "contamination changes."
            ),
        )
    )


def _styled(chart):
    """Apply the dashboard palette to an Altair chart."""
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=PALETTE["border"],
            gridDash=[3, 3],
            domain=False,
            tickColor=PALETTE["border"],
            labelColor=PALETTE["muted"],
            titleColor=PALETTE["muted"],
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight="normal",
        )
        .configure_legend(
            labelColor=PALETTE["ink"],
            labelFontSize=11,
            titleColor=PALETTE["muted"],
            symbolStrokeWidth=0,
        )
        .configure(background="transparent", font=FONT)
    )


def activity_chart(summary: pd.DataFrame):
    """Vertical bars of account windows per UTC hour block."""
    frame = activity_frame(summary)
    if frame.empty:
        return None

    top = float(frame["Account windows"].max() or 0)
    y_scale = alt.Scale(domain=[0, top * 1.18]) if top else alt.Scale()
    base = alt.Chart(frame).encode(
        x=alt.X("Hour:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(
            "Account windows:Q",
            title="Account windows",
            axis=alt.Axis(format="~s"),
            scale=y_scale,
        ),
        tooltip=[
            alt.Tooltip("Hour:N", title="Hour block (UTC)"),
            alt.Tooltip("Account windows:Q", title="Account windows", format=","),
            alt.Tooltip("Rule candidates:Q", title="Rule candidates", format=","),
            alt.Tooltip("Model candidates:Q", title="Model candidates", format=","),
        ],
    )
    bars = base.mark_bar(color=PALETTE["model"], cornerRadius=6)
    labels = base.mark_text(
        dy=-8, color=PALETTE["ink"], fontSize=10, fontWeight=600
    ).encode(text=alt.Text("Account windows:Q", format=",.0f"))
    return _styled(
        (bars + labels).properties(
            height=250,
            description=(
                "Column chart of account windows per UTC hour block, with rule "
                "and model candidate counts in the tooltip."
            ),
        )
    )


def block_mix_chart(model_scores: pd.DataFrame):
    """Stacked bars of rules-only, both, and model-only candidates per block."""
    frame = block_mix_frame(model_scores)
    if frame.empty:
        return None

    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("Hour:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "Count:Q",
                title="Candidate windows",
                stack="zero",
                axis=alt.Axis(format="~s"),
            ),
            color=alt.Color(
                "Segment:N",
                title=None,
                scale=alt.Scale(
                    domain=list(MIX_ORDER),
                    range=list(MIX_COLORS),
                ),
                legend=alt.Legend(
                    orient="bottom",
                    direction="horizontal",
                    symbolType="square",
                    symbolSize=100,
                ),
            ),
            order=alt.Order("Order:Q"),
            tooltip=[
                alt.Tooltip("Hour:N", title="Hour block (UTC)"),
                alt.Tooltip("Segment:N", title="Segment"),
                alt.Tooltip("Count:Q", title="Candidates", format=","),
            ],
        )
        .properties(
            height=240,
            description=(
                "Stacked column chart of rules-only, both, and model-only "
                "candidates per UTC hour block."
            ),
        )
    )
    return _styled(chart)
