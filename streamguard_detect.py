
import argparse
import csv
from pathlib import Path


def detect(row):
    posts = int(row["posts_created"] or 0)
    links = int(row["links_count"] or 0)
    deletes = int(row["delete_count"] or 0)

    rules = []

    if posts >= 10:
        rules.append("HIGH_POST_VOLUME")

    if posts >= 3 and links >= 5:
        rules.append("HIGH_LINK_VOLUME")

    if deletes >= 3:
        rules.append("HIGH_DELETE_VOLUME")

    if len(rules) >= 2:
        severity = "HIGH"
    elif rules:
        severity = "MEDIUM"
    else:
        severity = "NORMAL"

    return rules, severity


def main():
    parser = argparse.ArgumentParser(
        description="Run StreamGuard's explainable baseline detector."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Path to the StreamGuard data directory",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    input_file = data_dir / "features" / "account_activity_5min.csv"
    output_dir = data_dir / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    alerts_file = output_dir / "anomaly_alerts.csv"
    summary_file = output_dir / "detection_summary.txt"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Feature file not found: {input_file}. "
            "Run streamguard_features.py first."
        )

    total_rows = 0
    alert_rows = []
    severity_counts = {"HIGH": 0, "MEDIUM": 0}
    rule_counts = {}

    with input_file.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)

        for row in reader:
            total_rows += 1
            rules, severity = detect(row)

            if not rules:
                continue

            for rule in rules:
                rule_counts[rule] = rule_counts.get(rule, 0) + 1

            severity_counts[severity] += 1

            alert_rows.append({
                "window_start": row["window_start"],
                "posts_created": row["posts_created"],
                "delete_count": row["delete_count"],
                "links_count": row["links_count"],
                "avg_text_length": row["avg_text_length"],
                "posts_per_minute": row["posts_per_minute"],
                "severity": severity,
                "triggered_rules": ";".join(rules),
            })

    fieldnames = [
        "window_start",
        "posts_created",
        "delete_count",
        "links_count",
        "avg_text_length",
        "posts_per_minute",
        "severity",
        "triggered_rules",
    ]

    # Most concerning patterns appear first.
    alert_rows.sort(
        key=lambda row: (
            row["severity"] == "HIGH",
            int(row["posts_created"] or 0),
            int(row["links_count"] or 0),
        ),
        reverse=True,
    )

    with alerts_file.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(alert_rows)

    lines = [
        "STREAMGUARD BASELINE DETECTION SUMMARY",
        f"Feature rows evaluated: {total_rows}",
        f"Rows flagged: {len(alert_rows)}",
        f"HIGH severity: {severity_counts['HIGH']}",
        f"MEDIUM severity: {severity_counts['MEDIUM']}",
        "",
        "Rule trigger counts:",
    ]

    if rule_counts:
        for rule, count in sorted(rule_counts.items()):
            lines.append(f"  {rule}: {count}")
    else:
        lines.append("  No rules triggered.")

    lines.extend([
        "",
        "Interpretation: flags indicate unusual activity patterns,",
        "not proof of spam, automation, or malicious intent.",
    ])

    summary = "\n".join(lines) + "\n"
    summary_file.write_text(summary, encoding="utf-8")

    print("\n" + summary)
    print(f"Alerts CSV: {alerts_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()
