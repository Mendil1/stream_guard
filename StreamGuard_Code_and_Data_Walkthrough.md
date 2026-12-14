# StreamGuard: Code and Data Walkthrough

This guide is a presentation script for explaining **what each file does**, **what order to show it in**, and **how data moves through the project**. You do not need to explain every line: focus on the input, the transformation, the output, and why that step exists.

## 1. Start with the one-minute overview

> StreamGuard collects public Bluesky post events, stores the original and normalized data, summarizes posts into account-level five-minute windows, and flags unusual windows using rules and Isolation Forest. A five-page dashboard displays aggregate results, and a time-ordered synthetic benchmark plus expanding-window cross-validation report controlled detection metrics. A feature ablation and model explanations document what drives the scores. These are candidates for human review, not confirmed spam or bot detections.

Show the prepared dashboard first with `.\run_demo.cmd`. It uses existing local outputs and **does not collect new data**. The server stays open while the dashboard is running; press **Ctrl+C** in that terminal to stop it.

## 2. Explain the pipeline

```text
Bluesky Jetstream
        |
        v
streamguard_ingest.py
  | raw events                 | normalized events
  v                             v
data/raw/events.jsonl     data/staging/events_normalized.jsonl
                                  |
                  +---------------+----------------+
                  |                                |
                  v                                v
       streamguard_report.py          streamguard_features.py
       staging_summary.json           CSV + Parquet features
                                              |
                                  +-----------+-----------+
                                  |                       |
                                  v                       v
                       streamguard_detect.py    streamguard_model.py
                       rule alerts              model scores
                                  \                       /
                                   \                     /
                                    v                   v
                                 streamguard_evaluate.py
                                  evaluation summary
                                              |
                                              v
                                     streamguard_benchmark.py
                              synthetic labeled benchmark metrics
                                                |
                                                v
                         ablation / cv / explain / forest
                     robustness and explanation artifacts
                                               |
                                               v
                                     streamguard_app.py
                                  five-page aggregate dashboard
```

`streamguard_evaluate.py` compares rules with Isolation Forest at several contamination settings. It calculates its model results from the feature file; it does not simply read the saved `model_scores.csv`. `streamguard_benchmark.py` adds the time-ordered synthetic benchmark: earliest hour blocks train clean, the penultimate block selects the threshold, and the final block is evaluated once.

## 3. Recommended code-file order and what to say

### A. `README.md` — project map

Show the phases, project structure, setup, and demo instructions. Explain that this is a small academic MVP: the exact Bluesky application still needs professor approval, and the historical data has known coverage gaps.

### B. `streamguard_ingest.py` — collection and normalization

Explain that it connects to the public Jetstream v2 WebSocket and filters for post `commit` events. Useful functions to point to:

- `build_url()` sets the endpoint and post/commit filters.
- `unpack_message()` reads the v2 event envelope.
- `normalize_event()` creates consistent fields such as event time, DID, operation, post text length, and link count.
- `persist_event()` writes raw and normalized JSONL, then saves the cursor.
- `run()` manages the connection, reconnects, and run summary.

The raw event is retained for traceability. Because raw and normalized records can contain DIDs and post text, they are local data and should not be opened or projected during the presentation. The historical snapshot was collected with older code and includes account/identity events; the current collector filters those out.

### C. Show a safe example of the staged data

Use `sample_data/staging/events_normalized.jsonl`, which is synthetic, if you want to show a record's structure. Explain that JSONL is one JSON object per line. The real file is `data/staging/events_normalized.jsonl`; it contains potentially identifying information, so show its path/schema rather than its contents.

### D. `streamguard_report.py` — data understanding and quality

This reads the normalized JSONL and writes the aggregate `data/reports/staging_summary.json`: event counts, time range, quality checks, distinct-account count, software versions, and a file hash. It does not print individual posts or account IDs. Malformed saved JSONL causes an explicit error rather than being silently skipped.

### E. `streamguard_features.py` — preparation and feature engineering

This uses DuckDB to filter post `create` and `delete` commits, remove replay duplicates when event keys are available, floor times into five-minute UTC buckets, and group by DID/window. It writes:

- `data/features/account_activity_5min.csv`
- `data/features/account_activity_5min.parquet`

Each row has counts of created posts, deleted posts, link facets, and average available created-post text length. It also stores posts per minute, which is exactly created-post count divided by five. That last value is descriptive and is excluded from the model because it duplicates post count. The local feature files contain DIDs for grouping; do not display individual rows.

### F. `streamguard_detect.py` — explainable rule baseline

Point to `detect()`. It applies three provisional rules: 10 or more posts, at least 3 posts with 5 or more links, or at least 3 deletions in a window. One triggered rule is medium severity; two or more are high. Results go to `data/reports/anomaly_alerts.csv` and `detection_summary.txt`. Explain that these thresholds are understandable examples, not calibrated spam rules.

### G. `streamguard_model.py` — Isolation Forest

Point to `score_features()`. It uses four numeric features: post count, deletion count, link count, and average text length. Missing values are median-imputed; Isolation Forest uses 200 trees, seed 42, and defaults to 2% contamination. Random splits isolate unusual rows quickly; the code negates the decision score so a higher `anomaly_score` means more unusual. Predicted outliers are marked as candidates.

Outputs are `data/reports/model_scores.csv` (row-level scores without DIDs, but still potentially linkable) and `model_summary.json` (aggregate counts and settings). Contamination controls approximate candidate volume; 2% is **not** the estimated spam rate.

### H. `streamguard_evaluate.py` — sensitivity and agreement

Point to `compare_flags()`. It reruns the model at 1%, 2%, and 5% contamination and compares the model candidate set with the rule candidate set. It reports counts and Jaccard overlap in `evaluation_summary.json`. This is an agreement analysis, not an accuracy evaluation; Jaccard measures agreement, not correctness.

### I. `streamguard_benchmark.py` — time-ordered synthetic benchmark

Point to `main()` and the split helpers. The five UTC hour blocks are split in time order: the earliest blocks train a clean Isolation Forest, the penultimate block selects the decision threshold by maximizing F1, and the final block is evaluated once. Validation and test each receive planted anomalies at roughly a 1% rate. The same protocol is applied to a robust z-score baseline (per-feature median and 1.4826 x MAD), and the threshold-free rules are scored on the same test rows.

It writes `data/reports/evaluation_labeled.json`, `data/reports/benchmark_test_scores.csv`, and `plots/09`-`11`. On test, Isolation Forest reached PR-AUC 0.800, F1 0.820, precision 0.732, and recall 0.931. Explain that labels are synthetic and non-injected rows are assumed normal, so these metrics measure recovery of planted patterns, not real-world spam.

### J. `streamguard_ablation.py`, `streamguard_cv.py`, `streamguard_explain.py`, `streamguard_forest.py` — robustness and explanation

`streamguard_ablation.py` compares the base four-feature set with the enriched 15-feature set on identical splits. The promotion rule was fixed before looking at the outcome: validation PR-AUC must improve by at least 0.01, the bootstrap intervals must not overlap, and no planted-pattern recall may drop by more than 0.05. The decision and reasons go to `evaluation_ablation.json`; `plots/18` shows validation PR curves and per-pattern recall. A negative result is reported honestly and the base set stays deployed.

`streamguard_cv.py` adds expanding-window rolling-origin folds over one-hour blocks: train on all earlier blocks, select the threshold on the next block, test on the following block. It writes `evaluation_cv.json` and `plots/15`. With a short snapshot only a few folds exist, so this is a stability check, not a precise confidence bound.

`streamguard_explain.py` adds permutation importance, split-frequency importance, an eleven-row hyperparameter sweep (nine distinct settings), and per-candidate local explanations. Its outputs are `explain_global.json`, `explain_local.csv`, `plots/12`, and `plots/16`. `streamguard_forest.py` adds the two-dimensional anomaly score surface, representative isolation paths, and a depth-limited tree export (`forest_tree.json`, `forest_surface.csv`, `plots/13`, `14`, and `17`). Neither script exports DIDs or post text, and neither should be described as a causal explanation.

### K. `streamguard_app.py` — five-page aggregate dashboard

Explain that the app loads cached, pruned data through `streamguard_data.py` and renders five pages from `streamguard_pages.py`: Overview, Candidates, Benchmark, Explain, and Methods & limits. Charts come from `streamguard_charts.py`; the shared palette and formatting live in `streamguard_style.py`; HTML/CSS components live in `streamguard_ui.py`. Sidebar hour-block and severity filters affect descriptive views, while method-overlap and benchmark results remain global. The app deliberately avoids individual account-window tables because timestamps and features may be linkable to public activity.

### L. Supporting files

- `streamguard_plots.py`: static aggregate charts under `plots/`; uses the same palette as the dashboard.
- `tests/test_streamguard.py`: checks ingestion/cursor behavior, feature aggregation, rules, model/evaluation behavior, benchmark determinism, dashboard helpers, malformed input handling, and privacy/archive expectations.
- `run_demo.cmd`: launches the dashboard from prepared real-data outputs. `--refresh` rebuilds outputs first; do not run it during a short live explanation.
- `run_sample.cmd`: rebuilds and launches the dashboard using synthetic data under `sample_data/`.
- `make_submission.py`: creates the privacy-safe ZIP from an explicit allowlist; real `data/` is excluded.
- `requirements.txt`: lists Python packages used by the project.

## 4. Data files to show—in this order

| Order | File | What to explain |
| --- | --- | --- |
| 1 | `sample_data/staging/events_normalized.jsonl` | Synthetic example of one normalized event; safe for showing structure. |
| 2 | `data/reports/staging_summary.json` | Aggregate snapshot composition and quality; no account-level rows. |
| 3 | `data/features/account_activity_5min.csv` | One row means one account/window; explain column names, but do not reveal DIDs or rows. |
| 4 | `data/reports/detection_summary.txt` and `anomaly_alerts.csv` | Rule totals and what the rule detector exported. The CSV is row-level and can be linkable. |
| 5 | `data/reports/model_summary.json` and `evaluation_summary.json` | Model settings, candidate counts, sensitivity, and rule/model agreement. |
| 6 | `data/reports/evaluation_labeled.json` | Time-ordered synthetic benchmark metrics, per-pattern recall, and plot paths. |
| 7 | `data/reports/evaluation_cv.json`, `evaluation_ablation.json`, `explain_global.json`, `forest_tree.json` | Cross-validation stability, the pre-registered feature-ablation decision, global explanations, and the tree export; all aggregate or synthetic. |
| 8 | Dashboard | Aggregate visual summary of the prepared outputs across five pages. |

Other useful paths: `data/raw/events.jsonl` preserves original messages; `data/state/last_cursor.json` supports collection resumption; `data/logs/` and `data/reports/ingestion_run_*.json` describe collection runs. Treat raw, staging, state, and feature files as local research data. The submission ZIP contains the synthetic fixture, not the real dataset.

## 5. Suggested live walkthrough

1. Open the dashboard and state the research question and its limits.
2. In VS Code, follow the code order above: collector → report/features → rules/model → evaluation → benchmark → robustness/explanation → dashboard.
3. Show the synthetic JSONL record, then aggregate reports and feature **schema**; avoid opening real raw/staging contents.
4. Explain the rule thresholds, then the four deployed model inputs, the enrichment ablation, and the contamination setting.
5. Show candidate counts and sensitivity; then show the benchmark headline metrics and say explicitly that labels are synthetic planted anomalies.
6. Open Benchmark for cross-validation stability and the ablation decision, then Explain for permutation importance, the score surface, isolation paths, and the tree view.
7. Finish with privacy safeguards, collection gaps, and the need for professor approval.

Do not spend demo time on `.venv`, `__pycache__`, or `.history`; they are not part of the current analysis pipeline.
