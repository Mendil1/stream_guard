
import json
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Use a non-GUI backend
import matplotlib.pyplot as plt

import streamguard_style as style

style.apply_matplotlib_style()

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

STAGING_FILE = BASE_DIR / "data/staging/events_normalized.jsonl"
FEATURES_FILE = BASE_DIR / "data/features/account_activity_5min.csv"
ALERTS_FILE = BASE_DIR / "data/reports/anomaly_alerts.csv"

PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def save_plot(filename):
    """Save the current Matplotlib figure."""
    output = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Created: {output}")


def read_jsonl(path, columns=None):
    """Read JSON Lines records safely, optionally keeping only selected keys."""
    if not path.exists():
        print(f"WARNING: File not found: {path}")
        return pd.DataFrame()

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL at {path}:{line_number}: {exc.msg}"
                ) from exc
            if columns is not None:
                record = {key: record.get(key) for key in columns}
            records.append(record)

    return pd.DataFrame(records)


def load_csv(path):
    """Read a CSV file if it exists."""
    if not path.exists():
        print(f"WARNING: File not found: {path}")
        return pd.DataFrame()

    return pd.read_csv(path)


def plot_bar(series, title, xlabel, ylabel, filename, colors=None):
    """Generate a simple bar chart using the shared StreamGuard palette."""
    if series.empty:
        print(f"Skipping {filename}: no data.")
        return

    if colors is None:
        colors = [
            style.CHART_COLORS[index % len(style.CHART_COLORS)]
            for index in range(len(series))
        ]

    plt.figure(figsize=(9, 5))
    series.plot(kind="bar", color=colors, edgecolor="none", width=0.72)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    labels = [str(index) for index in series.index]
    rotate = 0 if len(labels) <= 4 and max(len(label) for label in labels) <= 12 else 30
    plt.xticks(rotation=rotate, ha="right" if rotate else "center")

    save_plot(filename)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading StreamGuard data...")

events = read_jsonl(STAGING_FILE, columns=("event_kind", "operation"))
features = load_csv(FEATURES_FILE)
alerts = load_csv(ALERTS_FILE)

print(f"Events loaded: {len(events)}")
print(f"Feature rows loaded: {len(features)}")
print(f"Alert rows loaded: {len(alerts)}")


# ============================================================
# PLOT 1 — EVENT TYPES DISTRIBUTION
# ============================================================

if not events.empty and "event_kind" in events.columns:

    counts = events["event_kind"].fillna("Unknown").value_counts()

    plot_bar(
        counts,
        "Distribution of Event Types",
        "Event Kind",
        "Number of Events",
        "01_event_types.png"
    )

else:
    print("Skipping event kinds: event_kind column not found.")


# ============================================================
# PLOT 2 — COMMIT OPERATIONS DISTRIBUTION
# ============================================================

if not events.empty and "operation" in events.columns:

    operations = events["operation"].fillna("Unknown").value_counts()

    plot_bar(
        operations,
        "Distribution of Repository Operations",
        "Operation",
        "Number of Events",
        "02_operations.png"
    )

else:
    print("Skipping operations: operation column not found.")


# ============================================================
# PLOT 3 — POSTS CREATED PER FIVE-MINUTE WINDOW
# ============================================================

if not features.empty and "posts_created" in features.columns:

    plt.figure(figsize=(9, 5))

    plt.hist(
        features["posts_created"].dropna(),
        bins=20,
        color=style.PALETTE["model"],
        edgecolor=style.PALETTE["surface"],
        alpha=1.0,
    )

    plt.title("Distribution of Posts Created per 5-Minute Window")
    plt.xlabel("Number of Posts")
    plt.ylabel("Number of Account Windows")

    save_plot("03_posts_per_window.png")


# ============================================================
# PLOT 4 — LINKS PER ACCOUNT/TIME WINDOW
# ============================================================

if not features.empty and "links_count" in features.columns:

    plt.figure(figsize=(9, 5))

    plt.hist(
        features["links_count"].dropna(),
        bins=20,
        color=style.PALETTE["model"],
        edgecolor=style.PALETTE["surface"],
        alpha=1.0,
    )

    plt.title("Distribution of Links per Account/Time Window")
    plt.xlabel("Number of Links")
    plt.ylabel("Number of Account Windows")

    save_plot("04_links_distribution.png")


# ============================================================
# PLOT 5 — AVERAGE TEXT LENGTH
# ============================================================

if not features.empty and "avg_text_length" in features.columns:

    values = features["avg_text_length"].dropna()

    if not values.empty:
        plt.figure(figsize=(9, 5))

        plt.hist(
            values,
            bins=20,
            color=style.PALETTE["model"],
            edgecolor=style.PALETTE["surface"],
            alpha=1.0,
        )

        plt.title("Distribution of Average Post Text Length")
        plt.xlabel("Average Text Length (characters)")
        plt.ylabel("Number of Account Windows")

        save_plot("05_text_length.png")


# ============================================================
# PLOT 6 — POSTING RATE DISTRIBUTION
# ============================================================

if not features.empty and "posts_per_minute" in features.columns:

    plt.figure(figsize=(9, 5))

    plt.hist(
        features["posts_per_minute"].dropna(),
        bins=20,
        color=style.PALETTE["model"],
        edgecolor=style.PALETTE["surface"],
        alpha=1.0,
    )

    plt.title("Distribution of Posting Rate")
    plt.xlabel("Posts per Minute")
    plt.ylabel("Number of Account Windows")

    save_plot("06_posting_rate.png")


# ============================================================
# PLOT 7 — ANOMALY DETECTION RESULTS
# ============================================================

if not alerts.empty and "severity" in alerts.columns:

    severity_counts = alerts["severity"].fillna("Unknown").value_counts()
    severity_colors = [
        style.PALETTE["anomaly"]
        if str(label).strip().upper() == "HIGH"
        else style.PALETTE["rules"]
        if str(label).strip().upper() == "MEDIUM"
        else style.PALETTE["muted"]
        for label in severity_counts.index
    ]

    plot_bar(
        severity_counts,
        "Anomaly Detection Results by Severity",
        "Severity",
        "Number of Flagged Windows",
        "07_anomaly_severity.png",
        colors=severity_colors,
    )

elif not alerts.empty:

    print("WARNING: Alert file has no 'severity' column.")

else:

    print("Skipping anomaly severity: no alert rows available.")


# ============================================================
# PLOT 8 — RULE TRIGGER COUNTS
# ============================================================

if not alerts.empty:

    rule_names = [
        "HIGH_POST_VOLUME",
        "HIGH_LINK_VOLUME",
        "HIGH_DELETE_VOLUME"
    ]

    rule_counts = {}

    # Look for rule names in the alert CSV.
    for rule in rule_names:
        count = 0

        for column in alerts.columns:
            values = alerts[column].dropna().astype(str)
            count += values.str.contains(rule, regex=False).sum()

        if count > 0:
            rule_counts[rule] = count

    if rule_counts:
        plot_bar(
            pd.Series(rule_counts),
            "Anomaly Detection Rule Trigger Counts",
            "Detection Rule",
            "Number of Triggers",
            "08_rule_triggers.png",
            colors=[style.PALETTE["rules"]] * len(rule_counts),
        )
    else:
        print(
            "Rule names were not found in the alert CSV. "
            "Skipping rule trigger chart."
        )


# ============================================================
# FINISH
# ============================================================

print("\n===================================")
print("STREAMGUARD PLOT GENERATION FINISHED")
print("===================================")
print(f"Plots saved in: {PLOTS_DIR}")
