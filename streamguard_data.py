#!/usr/bin/env python3
"""Cached, privacy-aware data access for the StreamGuard dashboard.

The loaders read only the columns the dashboard displays and key their cache on
file modification time, so a pipeline refresh is picked up automatically. The
filter helpers are pure functions and unit-tested.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import streamlit as st

FEATURE_COLUMNS = (
    "window_start",
    "posts_created",
    "delete_count",
    "links_count",
    "avg_text_length",
    "posts_per_minute",
)
NUMERIC_FEATURES = (
    "posts_created",
    "delete_count",
    "links_count",
    "avg_text_length",
    "posts_per_minute",
)
ALERT_COLUMNS = ("window_start", "severity", "triggered_rules")
MODEL_COLUMNS = ("window_start", "anomaly_score", "is_anomaly", "is_rule_alert")
SEVERITY_ORDER = ("HIGH", "MEDIUM", "LOW")
RULE_ORDER = ("HIGH_POST_VOLUME", "HIGH_LINK_VOLUME", "HIGH_DELETE_VOLUME")
RULE_LABELS = {
    "HIGH_POST_VOLUME": "Post volume",
    "HIGH_LINK_VOLUME": "Link volume",
    "HIGH_DELETE_VOLUME": "Delete volume",
}
RULE_SHORT_LABELS = {
    "HIGH_POST_VOLUME": "Post",
    "HIGH_LINK_VOLUME": "Link",
    "HIGH_DELETE_VOLUME": "Delete",
}


class DataError(Exception):
    """Raised when a source file exists but cannot be read as expected."""


def data_dir_from_environment(default: Path) -> Path:
    """Resolve the data directory, honouring STREAMGUARD_DATA_DIR."""
    configured = os.environ.get("STREAMGUARD_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(default).resolve()


def artifact_paths(data_dir: Path) -> dict[str, Path]:
    """The dashboard's known input files."""
    data_dir = Path(data_dir)
    return {
        "features": data_dir / "features" / "account_activity_5min.csv",
        "alerts": data_dir / "reports" / "anomaly_alerts.csv",
        "model_scores": data_dir / "reports" / "model_scores.csv",
        "evaluation": data_dir / "reports" / "evaluation_summary.json",
        "benchmark": data_dir / "reports" / "evaluation_labeled.json",
        "cv": data_dir / "reports" / "evaluation_cv.json",
        "explain_global": data_dir / "reports" / "explain_global.json",
        "explain_local": data_dir / "reports" / "explain_local.csv",
        "forest_tree": data_dir / "reports" / "forest_tree.json",
        "forest_surface": data_dir / "reports" / "forest_surface.csv",
    }


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False)
def _read_frame(
    path_text: str,
    mtime: float,
    columns: tuple[str, ...],
    time_column: str | None,
    numeric_columns: tuple[str, ...],
) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path_text, usecols=list(columns))
    except (OSError, pd.errors.ParserError, ValueError, UnicodeDecodeError) as exc:
        raise DataError(f"Could not read {path_text}: {exc}") from exc

    if time_column and time_column in frame.columns:
        frame[time_column] = pd.to_datetime(
            frame[time_column], utc=True, errors="coerce"
        )
        frame = frame.dropna(subset=[time_column]).reset_index(drop=True)

    for column in numeric_columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame


@st.cache_data(show_spinner=False)
def _read_json(path_text: str, mtime: float) -> dict:
    try:
        with open(path_text, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"Could not read {path_text}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataError(f"Expected a JSON object in {path_text}.")
    return payload


def load_features(path: Path) -> pd.DataFrame:
    return _read_frame(
        str(path),
        _mtime(path),
        FEATURE_COLUMNS,
        "window_start",
        NUMERIC_FEATURES,
    )


def load_alerts(path: Path) -> pd.DataFrame:
    return _read_frame(
        str(path),
        _mtime(path),
        ALERT_COLUMNS,
        "window_start",
        (),
    )


def load_model_scores(path: Path) -> pd.DataFrame:
    return _read_frame(
        str(path),
        _mtime(path),
        MODEL_COLUMNS,
        "window_start",
        ("anomaly_score",),
    )


@st.cache_data(show_spinner=False)
def _read_explain_local(path_text: str, mtime: float) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path_text)
    except (OSError, pd.errors.ParserError, ValueError, UnicodeDecodeError) as exc:
        raise DataError(f"Could not read {path_text}: {exc}") from exc
    if "window_start" in frame.columns:
        frame["window_start"] = pd.to_datetime(
            frame["window_start"], utc=True, errors="coerce"
        )
        frame = frame.dropna(subset=["window_start"]).reset_index(drop=True)
    for column in ("anomaly_score", "isolation_depth_mean", "top_deviation_z"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def load_evaluation(path: Path) -> dict:
    return _read_json(str(path), _mtime(path))


def load_benchmark(path: Path) -> dict:
    return _read_json(str(path), _mtime(path))


def load_cv(path: Path) -> dict:
    return _read_json(str(path), _mtime(path))


def load_explain(path: Path) -> dict:
    return _read_json(str(path), _mtime(path))


def load_explain_local(path: Path) -> pd.DataFrame:
    return _read_explain_local(str(path), _mtime(path))


def load_forest(path: Path) -> dict:
    return _read_json(str(path), _mtime(path))


def flag_mask(series: pd.Series) -> pd.Series:
    """Interpret a CSV boolean column case-insensitively."""
    if series.empty:
        return pd.Series(dtype=bool)
    return series.astype(str).str.lower().eq("true")


def hour_blocks(frame: pd.DataFrame) -> list[pd.Timestamp]:
    """Sorted, unique UTC hour blocks present in a window-level frame."""
    if frame.empty or "window_start" not in frame.columns:
        return []
    blocks = frame["window_start"].dt.floor("1h").dropna().unique()
    return sorted(pd.Timestamp(block) for block in blocks)


def block_label(block: pd.Timestamp, multi_day: bool = False) -> str:
    """Short UTC label for an hour block.

    ``HH:MM`` alone is unique within one UTC day. Samples that span several
    days repeat those labels, so the date is added when ``multi_day`` is set.
    """
    block = pd.Timestamp(block)
    if multi_day:
        return block.strftime("%d %b %H:%M")
    return block.strftime("%H:%M")


def block_labels(blocks) -> list[str]:
    """Labels for a block list, date-qualified when the samples span days."""
    blocks = list(blocks or [])
    multi_day = len({pd.Timestamp(block).date() for block in blocks}) > 1
    return [block_label(block, multi_day=multi_day) for block in blocks]


def filter_by_blocks(
    frame: pd.DataFrame, blocks
) -> pd.DataFrame:
    """Keep rows whose window falls inside any selected hour block."""
    blocks = list(blocks or [])
    if frame.empty or not blocks or "window_start" not in frame.columns:
        return frame.iloc[0:0].copy()
    wanted = {pd.Timestamp(block) for block in blocks}
    mask = frame["window_start"].dt.floor("1h").isin(wanted)
    return frame.loc[mask].copy()


def severity_levels(alerts: pd.DataFrame) -> list[str]:
    """Present severities in HIGH/MEDIUM/LOW order, then any extras."""
    if alerts.empty or "severity" not in alerts.columns:
        return []
    present = {str(value).strip().upper() for value in alerts["severity"].dropna()}
    ordered = [level for level in SEVERITY_ORDER if level in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def filter_by_severity(
    alerts: pd.DataFrame, levels
) -> pd.DataFrame:
    """Keep alert rows whose severity is selected (case-insensitive)."""
    levels = list(levels or [])
    if alerts.empty or not levels or "severity" not in alerts.columns:
        return alerts.iloc[0:0].copy()
    wanted = {str(level).strip().upper() for level in levels}
    mask = alerts["severity"].astype(str).str.strip().str.upper().isin(wanted)
    return alerts.loc[mask].copy()


def split_rules(value) -> list[str]:
    """Split a ``triggered_rules`` cell into individual rule codes."""
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    return [part.strip() for part in re.split(r"[;|,]", text) if part.strip()]


def rule_label(code) -> str:
    """Human-readable label for a rule code."""
    text = str(code)
    return RULE_LABELS.get(text, text.replace("_", " ").title())


def _rule_sort_key(code: str):
    if code in RULE_ORDER:
        return (RULE_ORDER.index(code), code)
    return (len(RULE_ORDER), code)


def rule_trigger_counts(alerts: pd.DataFrame) -> pd.DataFrame:
    """Count how often each individual rule fires, aggregate only.

    ``Share`` is the fraction of candidate windows that include the rule, so
    shares can sum above 100% when a window triggers several rules.
    """
    columns = ["Rule", "Code", "Count", "Share"]
    if alerts.empty or "triggered_rules" not in alerts.columns:
        return pd.DataFrame(columns=columns)

    counts: dict[str, int] = {}
    candidates = 0
    for value in alerts["triggered_rules"].dropna():
        rules = split_rules(value)
        if not rules:
            continue
        candidates += 1
        for code in rules:
            counts[code] = counts.get(code, 0) + 1
    if not counts:
        return pd.DataFrame(columns=columns)

    total = candidates
    ordered = sorted(counts, key=_rule_sort_key)
    return pd.DataFrame(
        [
            {
                "Rule": rule_label(code),
                "Code": code,
                "Count": counts[code],
                "Share": counts[code] / total if total else 0.0,
            }
            for code in ordered
        ],
        columns=columns,
    )


def rule_combination_counts(alerts: pd.DataFrame) -> pd.DataFrame:
    """Count trigger combinations and the severity each combination implies.

    Severity follows the detector: two or more triggers are HIGH, a single
    trigger is MEDIUM. ``Share`` is the fraction of candidate windows.
    """
    columns = ["Combination", "Rules", "Severity", "Count", "Share"]
    if alerts.empty or "triggered_rules" not in alerts.columns:
        return pd.DataFrame(columns=columns)

    combinations: dict[tuple[str, ...], int] = {}
    candidates = 0
    for value in alerts["triggered_rules"].dropna():
        rules = tuple(sorted(set(split_rules(value)), key=_rule_sort_key))
        if not rules:
            continue
        candidates += 1
        combinations[rules] = combinations.get(rules, 0) + 1
    if not combinations:
        return pd.DataFrame(columns=columns)

    total = candidates
    rows = []
    for rules, count in sorted(
        combinations.items(), key=lambda item: (-item[1], item[0])
    ):
        rows.append(
            {
                "Combination": " + ".join(
                    RULE_SHORT_LABELS.get(code, code) for code in rules
                ),
                "Rules": ";".join(rules),
                "Severity": "HIGH" if len(rules) >= 2 else "MEDIUM",
                "Count": count,
                "Share": count / total if total else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def block_summary(features: pd.DataFrame, alerts: pd.DataFrame, model_scores: pd.DataFrame) -> pd.DataFrame:
    """Per-hour-block counts for the sidebar download.

    Only aggregate counts leave the dashboard, never row-level records.
    """
    columns = [
        "Hour block (UTC)",
        "Account windows",
        "Rule candidates",
        "Model candidates",
    ]
    if features.empty or "window_start" not in features.columns:
        return pd.DataFrame(columns=columns)

    blocks = features["window_start"].dt.floor("1h")
    summary = (
        blocks.value_counts()
        .sort_index()
        .rename("Account windows")
        .to_frame()
    )

    if not alerts.empty and "window_start" in alerts.columns:
        rule_counts = alerts["window_start"].dt.floor("1h").value_counts()
        summary["Rule candidates"] = rule_counts.reindex(summary.index, fill_value=0)
    else:
        summary["Rule candidates"] = 0

    if (
        not model_scores.empty
        and "window_start" in model_scores.columns
        and "is_anomaly" in model_scores.columns
    ):
        flagged = flag_mask(model_scores["is_anomaly"])
        model_counts = (
            model_scores.loc[flagged, "window_start"]
            .dt.floor("1h")
            .value_counts()
        )
        summary["Model candidates"] = model_counts.reindex(summary.index, fill_value=0)
    else:
        summary["Model candidates"] = 0

    summary = summary.reset_index()
    summary = summary.rename(columns={summary.columns[0]: "Hour block (UTC)"})
    summary["Hour block (UTC)"] = summary["Hour block (UTC)"].map(
        lambda value: pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")
    )
    for column in ("Account windows", "Rule candidates", "Model candidates"):
        summary[column] = summary[column].astype(int)
    return summary[columns]


@dataclass(frozen=True)
class Selection:
    """The block- and severity-filtered view shared by every page.

    ``alerts`` is severity-filtered. ``model_scores`` is only block-filtered,
    because the exported score table deliberately carries no severity or
    account key that could link a model row back to an alert row.
    """

    blocks: tuple[pd.Timestamp, ...]
    severities: tuple[str, ...]
    severity_filtered: bool
    features: pd.DataFrame
    alerts: pd.DataFrame
    model_scores: pd.DataFrame

    @property
    def rule_count(self) -> int:
        return int(len(self.alerts))

    @property
    def model_mask(self) -> pd.Series:
        if self.model_scores.empty or "is_anomaly" not in self.model_scores.columns:
            return pd.Series(dtype=bool)
        return flag_mask(self.model_scores["is_anomaly"])

    @property
    def rule_flag_mask(self) -> pd.Series:
        if self.model_scores.empty or "is_rule_alert" not in self.model_scores.columns:
            return pd.Series(dtype=bool)
        return flag_mask(self.model_scores["is_rule_alert"])

    @property
    def model_count(self) -> int:
        mask = self.model_mask
        return int(mask.sum()) if not mask.empty else 0

    @property
    def both_count(self) -> int:
        model_mask = self.model_mask
        rule_mask = self.rule_flag_mask
        if model_mask.empty or rule_mask.empty:
            return 0
        return int((model_mask & rule_mask).sum())

    @property
    def rules_only_count(self) -> int:
        model_mask = self.model_mask
        rule_mask = self.rule_flag_mask
        if model_mask.empty or rule_mask.empty:
            return 0
        return int((rule_mask & ~model_mask).sum())

    @property
    def model_only_count(self) -> int:
        model_mask = self.model_mask
        rule_mask = self.rule_flag_mask
        if model_mask.empty or rule_mask.empty:
            return 0
        return int((model_mask & ~rule_mask).sum())

    @property
    def union_count(self) -> int:
        return self.both_count + self.rules_only_count + self.model_only_count

    @property
    def jaccard(self) -> float:
        union = self.union_count
        return self.both_count / union if union else 0.0

    @property
    def has_overlap_data(self) -> bool:
        return (
            not self.model_scores.empty
            and "is_anomaly" in self.model_scores.columns
            and "is_rule_alert" in self.model_scores.columns
        )


def select(
    context: AppContext,
    blocks,
    severities,
) -> Selection:
    """Filter the context by hour blocks and rule severities."""
    block_list = tuple(pd.Timestamp(block) for block in (blocks or []))
    severity_list = tuple(dict.fromkeys(str(level).upper() for level in (severities or [])))

    alerts_in_blocks = filter_by_blocks(context.alerts, block_list)
    present = severity_levels(alerts_in_blocks)
    severity_filtered = bool(set(present) - set(severity_list))

    return Selection(
        blocks=block_list,
        severities=severity_list,
        severity_filtered=severity_filtered,
        features=filter_by_blocks(context.features, block_list),
        alerts=filter_by_severity(alerts_in_blocks, severity_list),
        model_scores=filter_by_blocks(context.model_scores, block_list),
    )


def model_matches_features(
    features: pd.DataFrame, model_scores: pd.DataFrame
) -> bool:
    """Cheap but exact alignment check: identical row count and window order."""
    if model_scores.empty or features.empty:
        return False
    if len(model_scores) != len(features):
        return False
    if "window_start" not in model_scores.columns:
        return False
    return (
        model_scores["window_start"].reset_index(drop=True).equals(
            features["window_start"].reset_index(drop=True)
        )
    )


@dataclass(frozen=True)
class AppContext:
    """Everything the dashboard needs, loaded once per rerun."""

    data_dir: Path
    features: pd.DataFrame
    alerts: pd.DataFrame
    model_scores: pd.DataFrame
    evaluation: dict
    benchmark: dict
    missing: tuple[str, ...]
    model_aligned: bool
    cv: dict = field(default_factory=dict)
    explain: dict = field(default_factory=dict)
    explain_local: pd.DataFrame = field(default_factory=pd.DataFrame)
    forest: dict = field(default_factory=dict)

    @property
    def has_features(self) -> bool:
        return not self.features.empty

    @property
    def has_alerts(self) -> bool:
        return not self.alerts.empty

    @property
    def has_model_scores(self) -> bool:
        return not self.model_scores.empty

    @property
    def has_evaluation(self) -> bool:
        return bool(self.evaluation)

    @property
    def has_benchmark(self) -> bool:
        return bool(self.benchmark)

    @property
    def has_cv(self) -> bool:
        return bool(self.cv)

    @property
    def has_explain(self) -> bool:
        return bool(self.explain)

    @property
    def has_forest(self) -> bool:
        return bool(self.forest)

    @property
    def model_candidate_mask(self) -> pd.Series:
        if self.model_scores.empty or "is_anomaly" not in self.model_scores.columns:
            return pd.Series(dtype=bool)
        return flag_mask(self.model_scores["is_anomaly"])

    @property
    def snapshot(self) -> dict:
        """Aggregate facts used by the sidebar and overview cards."""
        if self.features.empty:
            return {
                "windows": 0,
                "unique_windows": 0,
                "blocks": 0,
                "start": None,
                "end": None,
                "rule_candidates": 0,
                "model_candidates": 0,
            }
        return {
            "windows": int(len(self.features)),
            "unique_windows": int(self.features["window_start"].nunique()),
            "blocks": len(hour_blocks(self.features)),
            "start": self.features["window_start"].min(),
            "end": self.features["window_start"].max(),
            "rule_candidates": int(len(self.alerts)),
            "model_candidates": int(self.model_candidate_mask.sum()),
        }


def load_context(data_dir: Path) -> AppContext:
    """Load every available artifact and record what is missing."""
    paths = artifact_paths(data_dir)
    missing = []

    features = pd.DataFrame()
    if paths["features"].is_file():
        features = load_features(paths["features"])
    else:
        missing.append("feature data")

    alerts = pd.DataFrame()
    if paths["alerts"].is_file():
        alerts = load_alerts(paths["alerts"])
    else:
        missing.append("rule alerts")

    model_scores = pd.DataFrame()
    if paths["model_scores"].is_file():
        model_scores = load_model_scores(paths["model_scores"])
    else:
        missing.append("model scores")

    evaluation = {}
    if paths["evaluation"].is_file():
        evaluation = load_evaluation(paths["evaluation"])
    else:
        missing.append("evaluation summary")

    benchmark = {}
    if paths["benchmark"].is_file():
        benchmark = load_benchmark(paths["benchmark"])

    cv = {}
    if paths["cv"].is_file():
        cv = load_cv(paths["cv"])

    explain = {}
    if paths["explain_global"].is_file():
        explain = load_explain(paths["explain_global"])

    explain_local = pd.DataFrame()
    if paths["explain_local"].is_file():
        explain_local = load_explain_local(paths["explain_local"])

    forest = {}
    if paths["forest_tree"].is_file():
        forest = load_forest(paths["forest_tree"])

    return AppContext(
        data_dir=Path(data_dir),
        features=features,
        alerts=alerts,
        model_scores=model_scores,
        evaluation=evaluation,
        benchmark=benchmark,
        missing=tuple(missing),
        model_aligned=model_matches_features(features, model_scores),
        cv=cv,
        explain=explain,
        explain_local=explain_local,
        forest=forest,
    )
