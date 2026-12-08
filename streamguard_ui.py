#!/usr/bin/env python3
"""Reusable HTML/CSS building blocks for the StreamGuard dashboard.

All markup uses project-owned ``sg-`` classes, so a Streamlit upgrade can
change internal DOM without breaking the visual identity. The HTML builders
are pure functions; the ``render_*`` helpers are thin Streamlit wrappers.
"""

from __future__ import annotations

import html as html_module
from string import Template

import streamlit as st

from streamguard_style import PALETTE

_CSS_TEMPLATE = Template(
    """
:root {
  --sg-primary: $primary;
  --sg-primary-dark: $primary_dark;
  --sg-primary-soft: $primary_soft;
  --sg-ink: $ink;
  --sg-muted: $muted;
  --sg-border: $border;
  --sg-surface: $surface;
  --sg-canvas: $canvas;
  --sg-rules: $rules;
  --sg-model: $model;
  --sg-both: $both;
  --sg-anomaly: $anomaly;
}

/* Page frame */
.block-container {
  padding-top: 2.2rem;
  padding-bottom: 3rem;
  padding-left: 2rem;
  padding-right: 2rem;
  max-width: 1280px;
}
@media (min-width: 1500px) {
  .block-container {
    padding-left: 3rem;
    padding-right: 3rem;
  }
}
[data-testid="stToolbar"] {
  visibility: hidden;
  height: 0;
}
[data-testid="stDecoration"] {
  display: none;
}
footer {
  visibility: hidden;
}
[data-testid="stSidebar"] {
  background: var(--sg-surface);
}
a:focus-visible,
button:focus-visible,
[role="button"]:focus-visible,
summary:focus-visible,
.sg-table-wrap:focus-visible {
  outline: 3px solid rgba(79, 70, 229, 0.55);
  outline-offset: 2px;
  border-radius: 6px;
}

/* Hero */
.sg-hero {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  padding: 34px 36px;
  color: #ffffff;
  background:
    radial-gradient(1200px 400px at 85% -20%, rgba(255, 255, 255, 0.22), transparent 60%),
    linear-gradient(120deg, #4338CA 0%, #4F46E5 48%, #2563EB 100%);
  box-shadow: 0 18px 40px -24px rgba(67, 56, 202, 0.65);
  margin-bottom: 18px;
}
.sg-hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(255, 255, 255, 0.08) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, 0.08) 1px, transparent 1px);
  background-size: 34px 34px;
  -webkit-mask-image: linear-gradient(to bottom right, rgba(0, 0, 0, 0.55), transparent 70%);
  mask-image: linear-gradient(to bottom right, rgba(0, 0, 0, 0.55), transparent 70%);
  pointer-events: none;
}
.sg-eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  font-weight: 700;
  color: rgba(255, 255, 255, 0.72);
  margin-bottom: 10px;
}
.sg-hero-title {
  font-size: 2.15rem;
  line-height: 1.1;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: #ffffff;
  margin: 0 0 8px 0;
}
.sg-hero-sub {
  font-size: 1rem;
  line-height: 1.55;
  color: rgba(255, 255, 255, 0.88);
  max-width: 64ch;
  margin: 0;
}
.sg-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 18px;
}
.sg-pill {
  font-size: 0.75rem;
  font-weight: 600;
  padding: 5px 11px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.22);
  color: #ffffff;
  white-space: nowrap;
}

/* KPI cards */
.sg-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 12px;
  margin: 6px 0 10px 0;
}
.sg-kpi {
  background: var(--sg-surface);
  border: 1px solid var(--sg-border);
  border-top: 3px solid var(--sg-accent, var(--sg-primary));
  border-radius: 14px;
  padding: 14px 16px 13px 16px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.sg-kpi-label {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  font-weight: 700;
  color: var(--sg-muted);
}
.sg-kpi-value {
  font-size: 1.65rem;
  font-weight: 800;
  color: var(--sg-ink);
  line-height: 1.2;
  margin-top: 4px;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
}
.sg-kpi-sub {
  font-size: 0.74rem;
  color: var(--sg-muted);
  margin-top: 3px;
  min-height: 1em;
  line-height: 1.4;
}

/* Callouts */
.sg-callout {
  display: flex;
  gap: 12px;
  background: var(--sg-surface);
  border: 1px solid var(--sg-border);
  border-left: 4px solid var(--sg-primary);
  border-radius: 12px;
  padding: 12px 16px;
  margin: 4px 0 18px 0;
}
.sg-callout--warn {
  border-left-color: var(--sg-rules);
}
.sg-callout--ok {
  border-left-color: var(--sg-both);
}
.sg-callout-title {
  font-weight: 700;
  font-size: 0.85rem;
  color: var(--sg-ink);
}
.sg-callout-body {
  font-size: 0.83rem;
  color: #475569;
  line-height: 1.55;
  margin-top: 2px;
}

/* Section headers */
.sg-section {
  margin: 26px 0 8px 0;
}
.sg-section-eyebrow {
  font-size: 0.68rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  font-weight: 700;
  color: var(--sg-primary);
  margin-bottom: 4px;
}
.sg-section-title {
  font-size: 1.18rem;
  font-weight: 750;
  letter-spacing: -0.01em;
  color: var(--sg-ink);
  margin: 0;
}
.sg-section-sub {
  font-size: 0.85rem;
  color: var(--sg-muted);
  margin-top: 3px;
  line-height: 1.5;
}

/* Steps */
.sg-steps {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 12px;
  margin: 10px 0 4px 0;
}
.sg-step {
  background: var(--sg-surface);
  border: 1px solid var(--sg-border);
  border-radius: 14px;
  padding: 14px 16px;
}
.sg-step-n {
  width: 26px;
  height: 26px;
  border-radius: 999px;
  background: var(--sg-primary-soft);
  color: var(--sg-primary);
  font-weight: 800;
  font-size: 0.78rem;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 8px;
}
.sg-step-title {
  font-weight: 700;
  font-size: 0.9rem;
  color: var(--sg-ink);
}
.sg-step-text {
  font-size: 0.8rem;
  color: var(--sg-muted);
  line-height: 1.45;
  margin-top: 2px;
}

/* Tables */
.sg-table-wrap {
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  scrollbar-width: thin;
  border: 1px solid var(--sg-border);
  border-radius: 14px;
  background: var(--sg-surface);
  margin: 8px 0 14px 0;
}
.sg-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86rem;
}
.sg-table caption {
  text-align: left;
  padding: 12px 16px 0 16px;
  font-size: 0.74rem;
  color: var(--sg-muted);
}
.sg-table th {
  text-align: left;
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--sg-muted);
  padding: 11px 16px;
  border-bottom: 1px solid var(--sg-border);
  background: #FBFCFE;
  white-space: nowrap;
}
.sg-table td {
  padding: 10px 16px;
  border-bottom: 1px solid #F1F5F9;
  color: var(--sg-ink);
  font-variant-numeric: tabular-nums;
}
.sg-table tr:last-child td {
  border-bottom: none;
}
.sg-table tbody tr:hover td {
  background: #F8FAFC;
}
.sg-table .num {
  text-align: right;
}

/* Footer */
.sg-footer {
  margin-top: 34px;
  padding-top: 14px;
  border-top: 1px solid var(--sg-border);
  font-size: 0.72rem;
  color: var(--sg-muted);
  line-height: 1.6;
}

.sg-hero--compact {
  padding: 22px 26px;
  margin-bottom: 14px;
  border-radius: 16px;
}
.sg-hero--compact .sg-hero-title {
  font-size: 1.55rem;
}
.sg-hero--compact .sg-hero-sub {
  font-size: 0.9rem;
  max-width: 78ch;
}
.sg-hero--compact .sg-pills {
  margin-top: 12px;
}

/* Sidebar snapshot */
.sg-facts {
  display: grid;
  gap: 2px;
  background: var(--sg-canvas);
  border: 1px solid var(--sg-border);
  border-radius: 12px;
  padding: 10px 12px;
  margin: 2px 0 12px 0;
}
.sg-fact {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  font-size: 0.78rem;
  padding: 2px 0;
}
.sg-fact-label {
  color: var(--sg-muted);
}
.sg-fact-value {
  color: var(--sg-ink);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  text-align: right;
  min-width: 0;
  overflow-wrap: anywhere;
}
.sg-sidebar-note {
  font-size: 0.72rem;
  line-height: 1.5;
  color: var(--sg-muted);
  margin: 4px 0 10px 0;
}

/* Empty / setup states */
.sg-empty {
  background: var(--sg-surface);
  border: 1px dashed #CBD5E1;
  border-radius: 16px;
  padding: 26px 28px;
  margin: 10px 0 18px 0;
}
.sg-empty-title {
  font-size: 1.05rem;
  font-weight: 750;
  color: var(--sg-ink);
  margin-bottom: 6px;
}
.sg-empty-body {
  font-size: 0.88rem;
  line-height: 1.6;
  color: #475569;
}
.sg-empty-hint {
  margin-top: 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.78rem;
  color: var(--sg-primary-dark);
  background: var(--sg-primary-soft);
  border-radius: 8px;
  padding: 8px 11px;
  display: inline-block;
}

@media (max-width: 760px) {
  .block-container {
    padding-top: 1.4rem;
    padding-left: 1rem;
    padding-right: 1rem;
  }
  .sg-hero {
    padding: 26px 22px;
    border-radius: 16px;
  }
  .sg-hero-title {
    font-size: 1.7rem;
  }
  .sg-hero--compact {
    padding: 20px 18px;
  }
  .sg-kpi-grid {
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  }
  .sg-steps {
    grid-template-columns: 1fr;
  }
  .sg-callout {
    padding: 11px 13px;
  }
  .sg-table {
    font-size: 0.8rem;
  }
  .sg-table th,
  .sg-table td {
    padding-left: 12px;
    padding-right: 12px;
  }
}
@media (prefers-contrast: more) {
  :root {
    --sg-muted: #334155;
    --sg-border: #94A3B8;
  }
  .sg-callout-body,
  .sg-empty-body {
    color: #1E293B;
  }
}
@media (forced-colors: active) {
  .sg-hero,
  .sg-kpi,
  .sg-step,
  .sg-callout,
  .sg-table-wrap,
  .sg-empty,
  .sg-facts,
  .sg-pill {
    border: 1px solid CanvasText;
  }
  .sg-kpi {
    border-top-width: 3px;
  }
}
@media (prefers-reduced-motion: reduce) {
  .sg-hero,
  .sg-kpi,
  .sg-step {
    transition: none !important;
  }
}
"""
)

CSS = _CSS_TEMPLATE.substitute(**PALETTE)


def escape(text) -> str:
    """Escape untrusted text for safe inclusion in HTML."""
    return html_module.escape(str(text), quote=True)


def logo_svg(size: int = 34) -> str:
    """Inline StreamGuard shield, sized for the sidebar and hero use."""
    return (
        f'<svg width="{int(size)}" height="{int(size)}" viewBox="0 0 48 48" '
        'fill="none" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="StreamGuard shield">'
        "<defs>"
        '<linearGradient id="sgLogoGradient" x1="8" y1="4" x2="40" y2="44" '
        'gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#6366F1"/>'
        '<stop offset="1" stop-color="#4338CA"/>'
        "</linearGradient>"
        "</defs>"
        '<path d="M24 3.5 40.5 9v12.2c0 9.4-6.6 17.6-16.5 20.3C14.1 38.8 7.5 '
        '30.6 7.5 21.2V9L24 3.5Z" fill="url(#sgLogoGradient)"/>'
        '<path d="M16.5 23.8l5.1 5.2 10-10.6" stroke="white" stroke-width="3" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )


def hero_html(
    title: str,
    subtitle: str,
    pills=(),
    eyebrow: str | None = None,
    compact: bool = False,
) -> str:
    """Full-width gradient masthead, optionally in a slimmer page variant."""
    eyebrow_html = (
        f'<div class="sg-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    )
    pills_html = ""
    if pills:
        items = "".join(f'<span class="sg-pill">{escape(p)}</span>' for p in pills)
        pills_html = f'<div class="sg-pills">{items}</div>'
    modifier = " sg-hero--compact" if compact else ""
    return (
        f'<div class="sg-hero{modifier}">'
        f"{eyebrow_html}"
        f'<div class="sg-hero-title" role="heading" aria-level="1">{escape(title)}</div>'
        f'<p class="sg-hero-sub">{escape(subtitle)}</p>'
        f"{pills_html}"
        "</div>"
    )


def kpi_html(
    label: str,
    value,
    sub: str = "",
    accent: str | None = None,
) -> str:
    """One KPI card. ``accent`` sets the top border color."""
    style = f' style="--sg-accent:{escape(accent)};"' if accent else ""
    sub_html = f'<div class="sg-kpi-sub">{escape(sub)}</div>' if sub else ""
    return (
        f'<div class="sg-kpi" role="group" aria-label="{escape(label)}"{style}>'
        f'<div class="sg-kpi-label">{escape(label)}</div>'
        f'<div class="sg-kpi-value">{escape(value)}</div>'
        f"{sub_html}"
        "</div>"
    )


def kpi_grid_html(cards) -> str:
    """Responsive grid of KPI cards.

    ``cards`` is a sequence of mappings with ``label``, ``value`` and optional
    ``sub`` and ``accent`` keys.
    """
    items = "".join(
        kpi_html(
            card["label"],
            card["value"],
            card.get("sub", ""),
            card.get("accent"),
        )
        for card in cards
    )
    return f'<div class="sg-kpi-grid">{items}</div>'


def callout_html(title: str, body: str, tone: str = "info") -> str:
    """Slim explanatory callout. ``tone`` is one of info, warn, ok."""
    tone_class = {"warn": " sg-callout--warn", "ok": " sg-callout--ok"}.get(tone, "")
    return (
        f'<div class="sg-callout{tone_class}" role="note">'
        "<div>"
        f'<div class="sg-callout-title">{escape(title)}</div>'
        f'<div class="sg-callout-body">{escape(body)}</div>'
        "</div>"
        "</div>"
    )


def steps_html(steps) -> str:
    """Numbered process strip. ``steps`` is a sequence of (title, text)."""
    items = []
    for index, (title, text) in enumerate(steps, start=1):
        items.append(
            '<div class="sg-step">'
            f'<div class="sg-step-n">{index}</div>'
            f'<div class="sg-step-title">{escape(title)}</div>'
            f'<div class="sg-step-text">{escape(text)}</div>'
            "</div>"
        )
    return f'<div class="sg-steps">{"".join(items)}</div>'


def section_html(
    title: str,
    subtitle: str | None = None,
    eyebrow: str | None = None,
) -> str:
    """Section heading with an optional eyebrow and subtitle."""
    eyebrow_html = (
        f'<div class="sg-section-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    )
    subtitle_html = (
        f'<p class="sg-section-sub">{escape(subtitle)}</p>' if subtitle else ""
    )
    return (
        f'<div class="sg-section">{eyebrow_html}'
        f'<div class="sg-section-title" role="heading" aria-level="2">{escape(title)}</div>'
        f"{subtitle_html}</div>"
    )


def _cell(value) -> str:
    if value is None:
        return "—"
    return escape(value)


def table_html(
    headers,
    rows,
    numeric=(),
    caption: str | None = None,
) -> str:
    """Accessible HTML table with right-aligned numeric columns."""
    numeric_columns = set(numeric)
    head_cells = []
    for index, header in enumerate(headers):
        class_attr = ' class="num"' if index in numeric_columns else ""
        head_cells.append(f'<th scope="col"{class_attr}>{escape(header)}</th>')
    head = "".join(head_cells)
    body_rows = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            class_attr = ' class="num"' if index in numeric_columns else ""
            cells.append(f"<td{class_attr}>{_cell(value)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    caption_html = f"<caption>{escape(caption)}</caption>" if caption else ""
    label = caption or "Data table"
    return (
        f'<div class="sg-table-wrap" role="region" '
        f'aria-label="{escape(label)}" tabindex="0">'
        '<table class="sg-table">'
        f"{caption_html}"
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
    )


def facts_html(items) -> str:
    """Compact label/value list for the sidebar snapshot card."""
    rows = []
    for label, value in items:
        rows.append(
            '<div class="sg-fact">'
            f'<span class="sg-fact-label">{escape(label)}</span>'
            f'<span class="sg-fact-value">{escape(value)}</span>'
            "</div>"
        )
    return f'<div class="sg-facts">{"".join(rows)}</div>'


def sidebar_note_html(text: str) -> str:
    return f'<div class="sg-sidebar-note">{escape(text)}</div>'


def empty_state_html(title: str, body: str, hint: str | None = None) -> str:
    """Designed placeholder for missing artifacts or empty selections."""
    hint_html = (
        f'<div class="sg-empty-hint">{escape(hint)}</div>' if hint else ""
    )
    return (
        '<div class="sg-empty">'
        f'<div class="sg-empty-title">{escape(title)}</div>'
        f'<div class="sg-empty-body">{escape(body)}</div>'
        f"{hint_html}"
        "</div>"
    )


def footer_html(text: str) -> str:
    return f'<div class="sg-footer">{escape(text)}</div>'


def inject_styles() -> None:
    """Attach the dashboard stylesheet once per rerun."""
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def render_hero(
    title: str,
    subtitle: str,
    pills=(),
    eyebrow: str | None = None,
    compact: bool = False,
) -> None:
    st.markdown(
        hero_html(title, subtitle, pills, eyebrow, compact),
        unsafe_allow_html=True,
    )


def render_kpis(cards) -> None:
    st.markdown(kpi_grid_html(cards), unsafe_allow_html=True)


def render_callout(title: str, body: str, tone: str = "info") -> None:
    st.markdown(callout_html(title, body, tone), unsafe_allow_html=True)


def render_steps(steps) -> None:
    st.markdown(steps_html(steps), unsafe_allow_html=True)


def render_section(
    title: str,
    subtitle: str | None = None,
    eyebrow: str | None = None,
) -> None:
    st.markdown(section_html(title, subtitle, eyebrow), unsafe_allow_html=True)


def render_table(headers, rows, numeric=(), caption: str | None = None) -> None:
    st.markdown(
        table_html(headers, rows, numeric, caption),
        unsafe_allow_html=True,
    )


def render_facts(items) -> None:
    st.markdown(facts_html(items), unsafe_allow_html=True)


def render_sidebar_note(text: str) -> None:
    st.markdown(sidebar_note_html(text), unsafe_allow_html=True)


def render_empty_state(title: str, body: str, hint: str | None = None) -> None:
    st.markdown(empty_state_html(title, body, hint), unsafe_allow_html=True)


def render_footer(text: str) -> None:
    st.markdown(footer_html(text), unsafe_allow_html=True)
