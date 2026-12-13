#!/usr/bin/env python3
"""Create a privacy-safe submission archive without collected user-level data."""

import argparse
from pathlib import Path
import zipfile

SOURCE = Path(__file__).resolve().parent
SUBMISSION_FILES = (
    "README.md",
    "StreamGuard_Report.md",
    "StreamGuard_Presentation.html",
    "StreamGuard_Code_and_Data_Walkthrough.md",
    "StreamGuard_Professor_QA_Guide.md",
    "StreamGuard_Data_and_Model_Explainer.md",
    ".gitignore",
    "requirements.txt",
    ".streamlit/config.toml",
    "streamguard_ingest.py",
    "streamguard_report.py",
    "streamguard_features.py",
    "streamguard_detect.py",
    "streamguard_model.py",
    "streamguard_evaluate.py",
    "streamguard_benchmark.py",
    "streamguard_ablation.py",
    "streamguard_cv.py",
    "streamguard_explain.py",
    "streamguard_forest.py",
    "streamguard_data.py",
    "streamguard_charts.py",
    "streamguard_pages.py",
    "streamguard_style.py",
    "streamguard_ui.py",
    "streamguard_app.py",
    "streamguard_plots.py",
    "make_submission.py",
    "run_demo.cmd",
    "run_sample.cmd",
    "run_collect.cmd",
    "run_refresh.cmd",
    "assets/streamguard_logo.svg",
    "assets/streamguard_mark.svg",
    "plots/01_event_types.png",
    "plots/02_operations.png",
    "plots/03_posts_per_window.png",
    "plots/04_links_distribution.png",
    "plots/05_text_length.png",
    "plots/06_posting_rate.png",
    "plots/07_anomaly_severity.png",
    "plots/08_rule_triggers.png",
    "plots/09_pr_curve.png",
    "plots/10_confusion_matrix.png",
    "plots/11_score_distribution.png",
    "plots/12_feature_importance.png",
    "plots/13_forest_surface.png",
    "plots/14_isolation_paths.png",
    "plots/15_cv_folds.png",
    "plots/16_hyperparameter_sensitivity.png",
    "plots/17_tree_structure.png",
    "plots/18_feature_ablation.png",
    "sample_data/staging/events_normalized.jsonl",
    "sample_data/features/account_activity_5min.csv",
    "sample_data/features/account_activity_5min.parquet",
    "sample_data/reports/anomaly_alerts.csv",
    "sample_data/reports/detection_summary.txt",
    "sample_data/reports/evaluation_summary.json",
    "sample_data/reports/model_scores.csv",
    "sample_data/reports/model_summary.json",
    "sample_data/reports/staging_summary.json",
    "tests/test_streamguard.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="StreamGuard_Submission.zip",
        help="Output ZIP path (default: ./StreamGuard_Submission.zip)",
    )
    args = parser.parse_args()

    missing = [name for name in SUBMISSION_FILES if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Submission files are missing: {', '.join(missing)}")

    output = Path(args.output)
    if not output.is_absolute():
        output = SOURCE / output
    output.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in SUBMISSION_FILES:
            archive.write(SOURCE / name, arcname=name)

    print(f"Submission created: {output}")
    print(f"Files included: {len(SUBMISSION_FILES)}")
    print("Collected user-level data is excluded; only code, aggregate figures, documentation, and the synthetic sample are included.")


if __name__ == "__main__":
    main()
