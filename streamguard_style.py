#!/usr/bin/env python3
"""Shared visual tokens and formatting helpers for StreamGuard.

This module is deliberately free of Streamlit imports so that the plotting
scripts, the dashboard, and the unit tests can all share one palette.
"""

from __future__ import annotations

import math

# Core palette. The same values are used by the Streamlit theme, the dashboard
# CSS, the Altair charts, and the matplotlib report figures.
PALETTE = {
    "primary": "#4F46E5",
    "primary_dark": "#4338CA",
    "primary_soft": "#EEF2FF",
    "blue": "#2563EB",
    "rules": "#D97706",
    "model": "#4F46E5",
    "both": "#059669",
    "anomaly": "#DC2626",
    "sky": "#0EA5E9",
    "ink": "#0F172A",
    "muted": "#5B6678",
    "border": "#E2E8F0",
    "surface": "#FFFFFF",
    "canvas": "#F8FAFC",
}

# Ordered categorical colors for charts (series 1, 2, 3, ...).
CHART_COLORS = (
    PALETTE["model"],
    PALETTE["rules"],
    PALETTE["both"],
    PALETTE["sky"],
    PALETTE["anomaly"],
    PALETTE["muted"],
)


def _is_missing(value) -> bool:
    """True for None and NaN-like values, without requiring NumPy."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(math.isnan(value))
    except (TypeError, ValueError):
        return False


def fmt_int(value) -> str:
    """Format an integer count with thousands separators."""
    if _is_missing(value):
        return "—"
    return f"{int(round(float(value))):,}"


def fmt_float(value, digits: int = 3) -> str:
    """Format a finite metric (for example an F1 score) with fixed digits."""
    if _is_missing(value):
        return "—"
    return f"{float(value):.{digits}f}"


def fmt_pct(fraction, digits: int = 1) -> str:
    """Format a 0-1 fraction as a percentage."""
    if _is_missing(fraction):
        return "—"
    return f"{float(fraction) * 100:.{digits}f}%"


def apply_matplotlib_style() -> None:
    """Apply the StreamGuard palette to matplotlib's global rcParams.

    Imported lazily so that importing this module stays cheap for tests and
    for the dashboard.
    """
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": PALETTE["surface"],
            "savefig.facecolor": PALETTE["surface"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["border"],
            "axes.labelcolor": PALETTE["muted"],
            "axes.titlecolor": PALETTE["ink"],
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": PALETTE["border"],
            "grid.alpha": 0.7,
            "grid.linewidth": 0.8,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": PALETTE["ink"],
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "axes.prop_cycle": mpl.cycler(color=list(CHART_COLORS)),
        }
    )
