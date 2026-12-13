# StreamGuard

StreamGuard is an academic data-mining MVP for exploring unusual public Bluesky post activity. It collects public Jetstream events, creates account-level five-minute features, compares transparent rules with Isolation Forest, evaluates a time-ordered synthetic benchmark with cross-validation, explains model behaviour, and visualizes aggregate results in a five-page Streamlit dashboard.

An alert means **an unusual activity window to review**. It does not establish that an account is a bot, spammer, or malicious. The project has no human ground-truth labels; a synthetic planted-anomaly benchmark provides controlled detection metrics, but outputs remain exploratory and must not be used for automated moderation or other consequential decisions.

## Course fit and project phases

The project is a proposed application of **Subject 3: anomaly detection in social networks**. Its application is unusual public posting activity on Bluesky, such as short bursts, link-heavy windows, or elevated deletion activity. This is related to the listed social-network topic, but it is not exactly one of the professor's examples (fake profiles/influencers or fake-news propagation). The team should confirm that this application is acceptable with the supervisor before treating the topic as formally approved.

The course announcement gives evaluation criteria, not a required phase template. This project uses the following explicit work breakdown:

| Phase | Work and code | Status |
| --- | --- | --- |
| 1. Business understanding and topic approval | Define the problem, unit of analysis, intended use, limits, and Bluesky application. | Scope is documented here; supervisor approval of the specific application is still needed. |
| 2. Data collection and understanding | Collect public Jetstream post commits and inspect event composition and data quality. | Current collector uses Jetstream v2 with a commit-kind and post-collection filter. The historical snapshot has documented coverage caveats below. |
| 3. Data preparation | Normalize events, create five-minute account-window features, and export CSV/Parquet. | Implemented in `streamguard_features.py`. |
| 4. Modeling | Apply transparent activity rules and compare them with an unsupervised model. | Implemented in `streamguard_detect.py` and `streamguard_model.py`. |
| 5. Evaluation and visualization | Inspect candidate volumes, contamination sensitivity, method overlap, and evaluate a time-ordered synthetic benchmark. | Exploratory comparison, five-page dashboard, static plots, a synthetic labeled benchmark, expanding-window cross-validation, a feature ablation, and model explanations are implemented. Metrics measure recovery of planted patterns, not real-world spam. |
| 6. Final course deliverables | Submit the report, present/defend the work, obtain topic approval, and participate in course follow-up. | A report and browser-based slide deck are included as drafts. Supervisor approval and any required course template/sign-off remain outstanding. |

The scripts are separated by pipeline responsibility, and this table maps them to project phases. The phases share the same local dataset, so they are not duplicated into separate copies of the code or data.

## What the MVP does

1. Collects public `app.bsky.feed.post` commit events from Bluesky Jetstream.
2. Preserves raw JSONL and writes normalized JSONL staging data.
3. Reports event composition and data-quality counts without printing post text or account identifiers.
4. Builds account / five-minute-window features and exports CSV and Parquet.
5. Scores windows with an explainable rule baseline and an unsupervised Isolation Forest.
6. Evaluates candidate volume, rule/model agreement, and a time-ordered synthetic planted-anomaly benchmark.
7. Displays activity distributions, candidate review, benchmark and cross-validation diagnostics, model explanations, and methods in a five-page aggregate-only local dashboard.

## Dashboard pages

| Page | Focus |
| --- | --- |
| Overview | Snapshot KPIs, activity by UTC hour block, candidate composition, and a benchmark teaser. |
| Candidates | Review queue, method agreement, rule-trigger counts, and contamination sensitivity. |
| Benchmark | Held-out metrics, cross-validation stability, feature ablation, per-pattern recall, diagnostic figures, and the evaluation protocol caveat. |
| Explain | Permutation and split importance, hyperparameter sensitivity, isolation paths, anomaly score surface, and a depth-limited tree view. |
| Methods & limits | Pipeline, feature definitions, rules, model configuration, privacy boundaries, limitations, and reproduction steps. |

## Requirements and setup

Python 3.10 or later and internet access are required for live collection. From the project directory:

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, if PowerShell script execution is restricted, do not activate the environment; prefix Python commands with `.\.venv\Scripts\python.exe`. The `.cmd` demo launchers use that interpreter directly.

## Run the pipeline

Collect a bounded sample (the collector appends to existing files):

```bash
python streamguard_ingest.py --duration-seconds 900 --max-events 5000 --log-every 250
```

To resume from the saved Jetstream cursor:

```bash
python streamguard_ingest.py --duration-seconds 900 --resume
```

Generate the aggregate report, feature files, both detection outputs, the sensitivity analysis, and the evaluation artifacts:

```bash
python streamguard_report.py
python streamguard_features.py
python streamguard_detect.py
python streamguard_model.py
python streamguard_evaluate.py
python streamguard_benchmark.py
python streamguard_ablation.py
python streamguard_cv.py
python streamguard_explain.py
python streamguard_forest.py
```

`streamguard_benchmark.py` writes `data/reports/evaluation_labeled.json`, `data/reports/benchmark_test_scores.csv`, and `plots/09`-`11`. It uses a time-ordered hour-block split: the earliest blocks train clean, the penultimate block selects the threshold, and the final block is evaluated once.

`streamguard_ablation.py` compares the base four-feature set with the enriched 15-feature set on identical splits and applies a promotion rule fixed before the comparison: validation PR-AUC must improve by at least 0.01, the two bootstrap intervals must not overlap, and no planted-pattern recall may drop by more than 0.05. It writes `data/reports/evaluation_ablation.json` and `plots/18`.

`streamguard_cv.py` adds expanding-window folds over hour blocks (`data/reports/evaluation_cv.json`, `plots/15`). `streamguard_explain.py` adds permutation and split importance, a hyperparameter sweep, and local explanations (`explain_global.json`, `explain_local.csv`, `plots/12` and `16`). `streamguard_forest.py` adds the score surface, isolation paths, and a depth-limited tree export (`forest_tree.json`, `forest_surface.csv`, `plots/13`, `14`, and `17`). All of these artifacts are aggregate or synthetic and export no identifiers.

The Isolation Forest contamination setting defaults to 2% of rows. This controls the approximate candidate volume; it is not an empirically measured spam rate:

```bash
python streamguard_model.py --contamination 0.02
```

Launch the local dashboard:

```bash
python -m streamlit run streamguard_app.py
```

### Windows live-demo launcher

With the existing prepared outputs, start the demo without collecting data or rebuilding the models:

```powershell
.\run_demo.cmd
```

To refresh all reports, features, detectors, and sensitivity results from the existing staged events before starting the dashboard:

```powershell
.\run_demo.cmd --refresh
```

The launcher never starts live ingestion. Refreshing reprocesses the local staged dataset and may take longer; do it before the presentation, not while presenting. Stop the dashboard with Ctrl+C in its terminal.

### Rebuild all prepared outputs

```powershell
.\run_refresh.cmd
```

This rebuilds the report, features, detectors, benchmark, ablation, cross-validation, explanations, and forest views from the existing staged events without starting the dashboard. `run_demo.cmd --refresh` runs the same steps and then launches the dashboard.

### Extended collection

```powershell
.\run_collect.cmd 2700
```

One call runs a 45-minute collection session and resumes from the saved cursor. The extended sample used eight sessions spaced 2.5 hours apart (about 23.5 hours in total), so short bursts are observed across a wider time span while boundary events are not duplicated. The collector only appends; run `run_refresh.cmd` after the final session to rebuild every artifact.

### Synthetic sample demo

The submission includes a small, entirely synthetic JSONL fixture for a reproducible pipeline smoke test. It contains no collected account or post data. On Windows, run:

```powershell
.\run_sample.cmd
```

This builds the sample outputs under `sample_data/` and launches the dashboard against them. The real prepared snapshot remains under `data/` and is not included in the submission archive.

### Suggested professor demo

1. Start `.\run_demo.cmd` and open the local dashboard at `http://localhost:8501`.
2. Introduce the research question: which account/time-window activity patterns are unusual enough for review? Clarify that this is not a bot classifier.
3. Open Overview: dataset size, activity by hour block, candidate composition, and the benchmark teaser.
4. Open Candidates: review queue, method agreement, rule-trigger counts, and contamination sensitivity. Explain the transparent thresholds and that individual account-window rows are not displayed.
5. Open Benchmark: PR-AUC 0.800, F1 0.820, precision 0.732, recall 0.931, per-pattern recall, cross-validation stability, and the feature-ablation decision. Explain the time-ordered split and that labels are synthetic planted anomalies.
6. Open Explain: permutation importance, hyperparameter sensitivity, the anomaly score surface, isolation paths, and a depth-limited tree view. Stress that these describe the benchmark forest, not causal explanations.
7. Open Methods & limits: feature table, model configuration, privacy boundaries, and limitations.
8. In VS Code, trace one example through `streamguard_ingest.py` -> `streamguard_features.py` -> `streamguard_detect.py` / `streamguard_model.py` -> `streamguard_app.py`.
9. State that the Bluesky application is proposed under Subject 3 and ask the supervisor to confirm that this specific application is acceptable.

The prepared local snapshot was rebuilt from already collected data on 2 December 2026: 258,041 normalized events and 175,718 account/five-minute windows. Post event times span approximately 10:17-19:15 UTC on 28 October 2026; this is a historical sample, not a continuously updated feed. The four recorded collection runs include 168 reconnects and were all started without cursor resume. The historical client did not resume from its cursor after disconnects, so missed events are possible and coverage cannot be called complete. The current collector fixes reconnect resumption for future captures; it cannot repair this old snapshot. The prepared results are useful for a repeatable demo but must not be presented as complete or current Bluesky activity.

The historical collector used Jetstream v1's collection filter, which did not exclude account and identity event kinds. Accordingly, the old snapshot contains 2,467 account events and 2,058 identity events alongside 253,516 commit events. The feature builder analyzes only post commits. The current collector uses Jetstream v2's explicit `kinds=commit` filter.

Optional aggregate-only static charts:

```bash
python streamguard_plots.py
```

## Outputs and data privacy

| Location | Purpose |
| --- | --- |
| `data/raw/events.jsonl` | Original public stream messages |
| `data/staging/events_normalized.jsonl` | Normalized records, including post text when available |
| `data/features/account_activity_5min.csv` | Account/window features; contains DIDs |
| `data/features/account_activity_5min.parquet` | Same feature dataset in Parquet |
| `data/reports/staging_summary.json` | Aggregate event and quality summary |
| `data/reports/anomaly_alerts.csv` | Row-level rule candidates; no DID or post text, but exact windows/features can be linkable |
| `data/reports/model_scores.csv` | Row-level model scores; no DID or post text, but exact windows/features can be linkable |
| `data/reports/model_summary.json` | Model configuration and candidate counts |
| `data/reports/evaluation_summary.json` | Contamination sensitivity and rule/model overlap (unlabeled) |
| `data/reports/evaluation_labeled.json` | Time-ordered synthetic benchmark metrics, per-pattern recall, and plot paths |
| `data/reports/evaluation_cv.json` | Expanding-window cross-validation fold metrics |
| `data/reports/evaluation_ablation.json` | Base-vs-enriched feature ablation and the promotion decision |
| `data/reports/explain_global.json` | Permutation importance, split importance, sweep, and isolation-depth summaries |
| `data/reports/explain_local.csv` | Local explanations for synthetic validation rows; no DIDs or text |
| `data/reports/forest_tree.json` | Depth-limited tree export for the forest view |
| `data/reports/forest_surface.csv` | Two-feature anomaly score surface |
| `data/reports/benchmark_test_scores.csv` | Row-level test scores with planted labels; no DID or post text, but exact windows/features can be linkable |
| `plots/` | Aggregate static charts |

Raw/staging records, feature files, alerts, and model scores are local research data. Removing DIDs does not make row-level timestamps and feature vectors anonymous; they may be linkable to public activity. The dashboard therefore displays aggregate patterns, not individual candidate rows. The submission archive excludes the real dataset and contains only a clearly synthetic fixture. Keep all local user-level data private and follow applicable course, platform, and institutional requirements.

The collector uses the current Jetstream v2 WebSocket endpoint, requests commit events for the post collection, resumes from the latest sequence after reconnects, and checkpoints the cursor after the raw and normalized writes. Existing v1 timestamp cursors are accepted for migration and replaced by sequence cursors after the next event. Replayed boundary events are deduplicated during feature generation. A damaged cursor is reported explicitly; start without `--resume` to begin a new live capture.

## Methods

### Feature table

One row represents an account (`did`) in an aligned five-minute UTC window. The deployed base features are post creates, deletes, links on created posts, and average available created-post text length; posts per minute is descriptive. An enriched set adds language variety, non-English share, reply share, hashtag and mention counts, maximum and standard deviation of text length, duplicate-text share, short-post share, link density, and distinct link hosts. Post text is used transiently to compute those counts and is never exported to features, reports, or the dashboard. Jetstream exposes language tags but not location, so the prototype makes no geographic claims. Account identifiers are kept in the local feature file for aggregation and are not exported by either detector. `posts_per_minute` is exactly `posts_created / 5`; it is excluded from Isolation Forest inputs so posting volume is not double-weighted.

### Explainable baseline

- `HIGH_POST_VOLUME`: at least 10 created posts in five minutes.
- `HIGH_LINK_VOLUME`: at least 3 created posts and 5 extracted links.
- `HIGH_DELETE_VOLUME`: at least 3 deletes.
- One triggered rule is `MEDIUM`; two or more are `HIGH`.

These are provisional rules for a small sample, not validated moderation thresholds.

### Isolation Forest

The deployed model uses the four base numerical activity features (`posts_created`, `delete_count`, `links_count`, and `avg_text_length`), median-imputes missing values, fixes its random seed, and records dependency versions, the contamination setting, and feature list. An enriched 15-feature variant is evaluated in a separate ablation; it replaces the deployed inputs only if the pre-registered promotion rule is met. The anomaly score is oriented so larger values are more unusual. A row is an anomaly candidate when the model predicts an outlier. The dashboard reports rule/model overlap as descriptive agreement only. A synthetic planted-anomaly benchmark provides controlled precision, recall, F1, and PR-AUC estimates; because labels are synthetic and non-injected rows are assumed normal, these metrics do not measure real-world spam prevalence or human-verified accuracy.

`streamguard_evaluate.py` compares candidate counts and Jaccard overlap across 1%, 2%, and 5% contamination settings. This shows how candidate volume and agreement change with the model setting; it is not an accuracy or fairness evaluation.

### Synthetic labeled benchmark

`streamguard_benchmark.py` splits the five UTC hour blocks in time order: earliest blocks train a clean Isolation Forest, the penultimate block selects the threshold, and the final block is evaluated once. The training split contains 96,878 rows; validation contains 44,144 rows plus 441 planted anomalies; test contains 34,696 rows plus 347 planted anomalies. The same protocol is applied to a robust z-score baseline.

On test, the Isolation Forest reached PR-AUC 0.800, F1 0.820, precision 0.732, and recall 0.931 at threshold 0.076625. The robust z-score reached PR-AUC 0.706 and F1 0.785; the rules reached F1 0.713 with recall 1.000. Rule recall of 1.000 is by construction because planted patterns were designed to trigger the rules. The benchmark measures recovery of known synthetic patterns, not real-world detection performance.

### Cross-validation and feature ablation

`streamguard_cv.py` uses expanding-window rolling-origin folds over one-hour blocks: each fold trains on all earlier blocks, selects a threshold on the next block, and scores the following block once. This checks whether the headline result depends on one particular split. With a short snapshot only a few folds are available; the final fold reproduces the headline benchmark.

`streamguard_ablation.py` fits the base and enriched sets on the same clean training blocks, selects each threshold on the same validation block, and scores the same test block. The promotion rule was fixed before the comparison: the enriched set becomes primary only if validation PR-AUC improves by at least 0.01, the two bootstrap intervals do not overlap, and no planted-pattern recall drops by more than 0.05. The report records the decision and the reasons, including a negative result. This compares recovery of planted patterns, not real-world moderation quality.

### Explainability and forest views

`streamguard_explain.py` reports permutation importance (the validation PR-AUC drop when one feature is shuffled), split-frequency importance, an eleven-point hyperparameter sensitivity sweep, and per-candidate local explanations based on robust z-scores and mean isolation depth. `streamguard_forest.py` renders a two-dimensional anomaly score surface, representative isolation paths, and a depth-limited tree diagram. These views explain how the benchmark forest behaves; they do not establish that a flagged window is spam, and they export no DIDs or post text.

## Quality checks and tests

The report checks missing account/time fields, missing commit collections, empty text on post creates, repeated post-event keys, repeated record-URI references, and created-post text/link summaries. Malformed JSONL now fails explicitly instead of being silently skipped. Feature generation deduplicates replayed post events when their DID, collection, record key, operation, and sequence are present. Repeated URI references are not necessarily duplicate deliveries: the same post URI can occur in legitimate create/update/delete events. Empty text is contextual: it can be valid for non-text posts.

Run the focused tests:

```bash
python -m unittest discover -s tests -v
```

Create a code-only ZIP for sharing:

```bash
python make_submission.py
```

The archive excludes collected raw, normalized, and account-level data. It includes the code, dashboard assets, static aggregate plots, documentation, tests, and a synthetic sample fixture with prebuilt sample outputs.

## References

- Bluesky Protocol Services. “Jetstream.” https://bsky.network/docs/jetstream/ (accessed 2 December 2026).
- Liu, Fei Tony, Kai Ming Ting, and Zhi-Hua Zhou. “Isolation Forest.” *2008 Eighth IEEE International Conference on Data Mining*, 2008. https://doi.org/10.1109/ICDM.2008.17.
- scikit-learn developers. “IsolationForest.” https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html (accessed 2 December 2026).

## Project structure

```text
streamguard_ingest.py       Jetstream collection and normalization
streamguard_report.py       Privacy-preserving data understanding report
streamguard_features.py     DuckDB account/window feature builder
streamguard_detect.py       Explainable rule baseline
streamguard_model.py        Isolation Forest scoring
streamguard_evaluate.py     Unlabeled sensitivity and method-overlap analysis
streamguard_benchmark.py    Time-ordered synthetic labeled benchmark
streamguard_ablation.py     Base-vs-enriched feature ablation
streamguard_cv.py           Expanding-window cross-validation
streamguard_explain.py      Global and local model explanations
streamguard_forest.py       Score surface, isolation paths, and tree view
streamguard_data.py         Cached dashboard data context and filters
streamguard_charts.py       Altair chart builders
streamguard_pages.py        Five dashboard page renderers
streamguard_style.py        Shared palette and formatting helpers
streamguard_ui.py           Dashboard HTML/CSS components
streamguard_app.py          Streamlit app shell and sidebar navigation
streamguard_plots.py        Aggregate static plots
.streamlit/config.toml      Dashboard theme
assets/                     Dashboard logo assets
make_submission.py          Privacy-safe submission archive
run_demo.cmd                Windows demo launcher; no automatic ingestion
run_sample.cmd              Synthetic-data pipeline and dashboard demo
run_collect.cmd             Bounded collection session for extended sampling
run_refresh.cmd             Rebuild all artifacts without launching the dashboard
StreamGuard_Report.md       Current project report
StreamGuard_Presentation.html Browser-based presentation slides
StreamGuard_Code_and_Data_Walkthrough.md  Code walkthrough
StreamGuard_Professor_QA_Guide.md         Q&A preparation guide
sample_data/                Synthetic fixture and prebuilt sample outputs
tests/                      Focused unit tests
data/                       Local generated data (ignored by Git)
plots/                      Aggregate static chart outputs
```
