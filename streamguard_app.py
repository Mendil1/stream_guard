#!/usr/bin/env python3
"""StreamGuard dashboard entry point.

The app is a five-page Streamlit dashboard (Overview, Candidates, Benchmark,
Explain, Methods & limits) built on the cached data layer. Sidebar widgets hold
the shared filters so the selection survives page changes.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import streamguard_data as data
import streamguard_pages as pages
import streamguard_style as style
import streamguard_ui as ui

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "streamguard_logo.svg"
MARK_PATH = BASE_DIR / "assets" / "streamguard_mark.svg"
BLOCK_KEY = "sg_hour_blocks"
SEVERITY_KEY = "sg_severity"

PAGE_ICONS = {
    "Overview": ":material/dashboard:",
    "Candidates": ":material/fact_check:",
    "Benchmark": ":material/science:",
    "Explain": ":material/insights:",
    "Methods & limits": ":material/menu_book:",
}

PAGE_COPY = {
    "Overview": (
        "Bluesky anomaly review",
        "Detection review for unusual public Bluesky activity. The dashboard "
        "surfaces aggregate review candidates, not account verdicts.",
    ),
    "Candidates": (
        "Review queue",
        "Rule and model candidates for the selected hour blocks. Counts and "
        "trigger combinations only; no account identifiers or post text.",
    ),
    "Benchmark": (
        "Labeled evaluation",
        "Held-out performance, cross-validation stability, and a feature "
        "ablation, all on planted-anomaly benchmarks.",
    ),
    "Explain": (
        "Why the model flags",
        "Permutation importance, isolation paths, and forest views for the "
        "benchmark model. Synthetic labels; no account identifiers.",
    ),
    "Methods & limits": (
        "How it works",
        "Collection, feature construction, detection, evaluation protocol, "
        "privacy boundaries, and the limits of this prototype.",
    ),
}

st.set_page_config(
    page_title="StreamGuard",
    page_icon="\U0001f6e1\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.logo(
    str(LOGO_PATH),
    size="large",
    icon_image=str(MARK_PATH),
    icon_size="large",
    link=None,
)
ui.inject_styles()

DATA_DIR = data.data_dir_from_environment(BASE_DIR / "data")
context = data.load_context(DATA_DIR)


def _sync_widget_state(key: str, valid_options: list[str], fallback: list[str]) -> None:
    """Drop stale selections (for example after a pipeline refresh)."""
    if key not in st.session_state:
        return
    current = st.session_state[key]
    if isinstance(current, str):
        current = [current]
    if not isinstance(current, (list, tuple)):
        st.session_state[key] = list(fallback)
        return
    kept = [value for value in current if value in valid_options]
    if list(current) != kept:
        st.session_state[key] = kept or list(fallback)


def _reset_filters(block_labels: list[str], severity_options: list[str]) -> None:
    st.session_state[BLOCK_KEY] = list(block_labels)
    if severity_options:
        st.session_state[SEVERITY_KEY] = list(severity_options)


def _enforce_nonempty(key: str, fallback: list[str]) -> None:
    """Multi-select pills can be cleared; keep at least one option active."""
    if not st.session_state.get(key):
        st.session_state[key] = list(fallback)


if not context.has_features:
    ui.render_hero(
        "StreamGuard",
        "No feature data was found in the configured data directory.",
        eyebrow="Setup required",
        pills=["No feature data", "Setup required"],
    )
    ui.render_empty_state(
        "Run the pipeline first",
        "StreamGuard needs five-minute account activity features before the "
        "dashboard can render. Collect public events, normalize them, and "
        "build the feature table, then reload this page.",
        "python streamguard_features.py",
    )
    st.caption(
        f"Data directory: {DATA_DIR} \u00b7 after the feature table exists, "
        "run streamguard_detect.py and streamguard_model.py to populate the "
        "candidate views."
    )
    ui.render_footer(
        "StreamGuard \u00b7 academic prototype \u00b7 UTC timestamps"
    )
    st.stop()


snapshot = context.snapshot
block_values = data.hour_blocks(context.features)
block_labels = [data.block_label(block) for block in block_values]
label_to_block = dict(zip(block_labels, block_values))
severity_options = data.severity_levels(context.alerts)

with st.sidebar:
    ui.render_facts(
        [
            ("Account windows", style.fmt_int(snapshot["windows"])),
            ("Five-minute windows", style.fmt_int(snapshot["unique_windows"])),
            (
                "Snapshot end",
                snapshot["end"].strftime("%Y-%m-%d %H:%M UTC"),
            ),
        ]
    )

    if not context.has_alerts:
        ui.render_sidebar_note(
            "Rule alerts are missing. Run streamguard_detect.py to generate them."
        )
    if not context.has_model_scores:
        ui.render_sidebar_note(
            "Model scores are missing. Run streamguard_model.py to generate them."
        )
    if context.has_model_scores and not context.model_aligned:
        ui.render_sidebar_note(
            "Model scores do not match this feature snapshot. Rerun "
            "streamguard_model.py before comparing methods."
        )

    st.markdown("##### Filters")
    _sync_widget_state(BLOCK_KEY, block_labels, block_labels)
    selected_labels = st.pills(
        "Hour blocks (UTC)",
        block_labels,
        selection_mode="multi",
        default=block_labels,
        key=BLOCK_KEY,
        help="Five-minute windows are grouped into the UTC hours present in "
        "the snapshot. Every summary respects this selection.",
        on_change=_enforce_nonempty,
        args=(BLOCK_KEY, block_labels),
    )

    selected_severities = []
    if severity_options:
        _sync_widget_state(SEVERITY_KEY, severity_options, severity_options)
        selected_severities = st.pills(
            "Rule severity",
            severity_options,
            selection_mode="multi",
            default=severity_options,
            key=SEVERITY_KEY,
            help="Severity filters rule candidates. Method overlap is always "
            "computed over all rule severities because the exported score "
            "table carries no severity or account key.",
            on_change=_enforce_nonempty,
            args=(SEVERITY_KEY, severity_options),
        )

    st.button(
        "Reset filters",
        icon=":material/restart_alt:",
        on_click=_reset_filters,
        args=(block_labels, severity_options),
        width="stretch",
    )

selection = data.select(
    context,
    [label_to_block[label] for label in (selected_labels or block_labels)],
    selected_severities or severity_options,
)

with st.sidebar:
    ui.render_sidebar_note(
        f"{len(selection.blocks)} of {len(block_labels)} hour blocks selected"
        + (
            f" \u00b7 {len(selection.severities)} of {len(severity_options)} severities"
            if severity_options
            else ""
        )
    )
    if selection.severity_filtered:
        ui.render_sidebar_note(
            "Severity affects rule counts and the rule table only. Method "
            "overlap continues to use all rule severities."
        )

    summary = data.block_summary(
        selection.features, selection.alerts, selection.model_scores
    )
    st.download_button(
        "Download block summary",
        summary.to_csv(index=False).encode("utf-8"),
        file_name="streamguard_block_summary.csv",
        mime="text/csv",
        icon=":material/download:",
        help="Aggregate counts per hour block. No row-level records.",
        disabled=summary.empty,
        width="stretch",
        key="sg_download_blocks",
    )

    with st.expander("About & limitations"):
        st.markdown(
            "**Scope.** A historical snapshot of public Bluesky activity, "
            "collected in short spaced sessions and reviewed as aggregate "
            "candidates.\n\n"
            "**Privacy.** DIDs, handles, post text, and row-level account "
            "histories are not displayed or exported by the dashboard.\n\n"
            "**Benchmark.** Planted anomalies create synthetic labels for a "
            "held-out test block; they are not human moderation judgments.\n\n"
            "**Not a verdict.** An unusual window is a review candidate, not "
            "proof of spam, automation, or coordination."
        )


def _bind(render, **extra):
    def _page() -> None:
        render(context, selection, **extra)

    return _page


benchmark_page = st.Page(
    _bind(pages.render_benchmark),
    title="Benchmark",
    icon=PAGE_ICONS["Benchmark"],
    url_path="benchmark",
)
overview_page = st.Page(
    _bind(pages.render_overview, benchmark_page=benchmark_page),
    title="Overview",
    icon=PAGE_ICONS["Overview"],
    url_path="overview",
    default=True,
)
candidates_page = st.Page(
    _bind(pages.render_candidates),
    title="Candidates",
    icon=PAGE_ICONS["Candidates"],
    url_path="candidates",
)
explain_page = st.Page(
    _bind(pages.render_explain),
    title="Explain",
    icon=PAGE_ICONS["Explain"],
    url_path="explain",
)
methods_page = st.Page(
    _bind(pages.render_methods),
    title="Methods & limits",
    icon=PAGE_ICONS["Methods & limits"],
    url_path="methods",
)

navigation = st.navigation(
    [overview_page, candidates_page, benchmark_page, explain_page, methods_page],
    position="sidebar",
    expanded=True,
)

page_title = navigation.title
eyebrow, subtitle = PAGE_COPY.get(page_title, ("StreamGuard", ""))
pills = []
if page_title == "Overview":
    pills = [
        f"{style.fmt_int(snapshot['windows'])} account windows",
        f"{snapshot['blocks']} hour blocks",
        f"As of {snapshot['end'].strftime('%Y-%m-%d')} UTC",
    ]
elif page_title == "Candidates":
    pills = [
        f"{style.fmt_int(selection.rule_count)} rule candidates",
        f"{style.fmt_int(selection.model_count)} model candidates",
        f"{len(selection.blocks)}/{len(block_labels)} hour blocks",
    ]
elif page_title == "Benchmark":
    if context.has_benchmark:
        picks = context.benchmark.get("isolation_forest", {})
        pills = [
            f"PR-AUC {style.fmt_float(picks.get('pr_auc'))}",
            "Test block evaluated once",
            "Synthetic labels",
        ]
    else:
        pills = ["No benchmark report in this data directory"]
elif page_title == "Explain":
    if context.has_explain or context.has_forest:
        pills = [
            f"{style.fmt_int(len(context.explain_local))} explained windows",
            "Synthetic labels",
            "No identifiers",
        ]
    else:
        pills = ["No explainability reports in this data directory"]
elif page_title == "Methods & limits":
    pills = ["Rules + Isolation Forest", "Aggregate outputs only"]

ui.render_hero(
    "StreamGuard" if page_title == "Overview" else page_title,
    subtitle,
    pills=pills,
    eyebrow=eyebrow,
    compact=page_title != "Overview",
)
ui.render_callout(
    "Review candidates, not verdicts",
    "An unusual activity window is a signal for human review. It is not proof "
    "of spam, automation, coordination, or malicious intent.",
)

navigation.run()

ui.render_footer(
    "StreamGuard \u00b7 academic prototype \u00b7 UTC timestamps \u00b7 "
    "aggregate outputs only \u00b7 benchmark labels are synthetic"
)
