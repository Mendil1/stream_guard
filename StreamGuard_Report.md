# StreamGuard: Exploratory Anomaly Detection in Bluesky Post Activity

**Course:** Projet de traitement de données  
**Field:** Computer Engineering  
**Team:** MENDIL Mohamed Ali  
**Platform:** Bluesky / AT Protocol  
**Analysis date:** 8 December 2026
**Status:** Academic prototype; synthetic labeled benchmark complete; human-labeled evaluation and supervisor approval remain pending

## Abstract

StreamGuard is a small data-mining prototype for identifying unusual public post activity in account-level, five-minute windows on Bluesky. It collects Jetstream events, normalizes them as JSON Lines, builds UTC account-window features with DuckDB, applies transparent threshold rules and an Isolation Forest, and presents aggregate results in a local Streamlit dashboard with five pages: Overview, Candidates, Benchmark, Explain, and Methods & limits.

The prepared historical snapshot contains 258,041 normalized events and 175,718 account/five-minute windows from 105,401 distinct accounts. The explainable baseline flagged 1,468 windows. The Isolation Forest flagged 3,514 windows at a 2% contamination setting. These are candidate volumes, not verified spam or bot detections.

Because the real snapshot has no human labels, the project adds a time-ordered synthetic benchmark. The earliest hour blocks train a clean Isolation Forest, the penultimate block selects the decision threshold, and the final block is evaluated once. On 34,696 test rows plus 347 planted anomalies, the Isolation Forest reached PR-AUC 0.800, F1 0.820, precision 0.732, and recall 0.931 at threshold 0.076625; a robust z-score baseline reached PR-AUC 0.706 and F1 0.785; the rule baseline reached F1 0.713 with recall 1.000. These metrics measure recovery of known planted patterns, not real-world spam prevalence or human-verified accuracy. Expanding-window cross-validation, a pre-registered base-versus-enriched feature ablation, and global/local model explanations probe the stability and transparency of these results.

There is an important collection limitation: the four historical ingestion runs recorded 168 reconnects and were all started without cursor resume. The event timestamps span approximately 10:17-19:15 UTC on 28 October 2026. Because the historical collector did not resume from its cursor after disconnects, missed events are possible and the sample cannot be described as complete or representative. The collector has since been updated to use Jetstream v2, resume from sequence cursors after reconnects, and deduplicate replayed events in feature generation; those fixes do not repair the historical snapshot.

## 1. Business understanding

### 1.1 Context and problem

Public social networks enable rapid communication but can also host repetitive promotion, spam-like activity, and coordinated campaigns. Reviewing every event manually is impractical. Activity summaries can help prioritize unusual account/time-window patterns for further investigation.

The project asks:

> Can public Bluesky post events be transformed into account-level time-window features that help identify unusually intense activity for further human review?

The unit of analysis is one account in one aligned five-minute UTC window. The project is a data-processing and exploratory anomaly-detection exercise, not a production moderation tool.

### 1.2 Scope and intended use

StreamGuard examines post creation, deletion, link counts, and available text length. It highlights activity patterns for academic inspection. It does not determine intent, identify a person as a bot, or establish that a post is spam. Alerts must not be used for automated moderation or other consequential decisions.

The topic is proposed under **Subject 3: anomaly detection in social networks**. This application is related to the subject but is not exactly one of the professor's listed examples (fake profiles/influencers or fake-news propagation). Supervisor approval remains necessary.

## 2. Data collection

### 2.1 Source and collection design

Bluesky's Jetstream service provides public AT Protocol repository events as JSON over WebSockets. The current collector uses the documented Jetstream v2 endpoint, requests `commit` events for `app.bsky.feed.post`, and stores raw and normalized JSON Lines locally. It supports bounded collection, sequence-cursor resumption, and reconnects. The code does not start collection when the prepared demo is launched.

The historical demonstration snapshot was captured before the current v2 collector update. Its four run summaries report 258,041 events, zero invalid WebSocket JSON messages, and 168 reconnects; all four runs have resume disabled. The saved event receipt times span 28 October 2026, approximately 10:17-19:15 UTC. This is a convenience sample from one short period, not a random sample of Bluesky users or a continuous feed.

The old collector's collection filter did not restrict event kinds. The historical snapshot therefore includes 253,516 commit events, 2,467 account events, and 2,058 identity events. Feature engineering uses only post-collection commit creates and deletes. Future collection uses an explicit commit-kind filter.

### 2.2 Data composition and quality

| Check | Result |
| --- | ---: |
| Normalized events | 258,041 |
| Commit events | 253,516 |
| Account events | 2,467 |
| Identity events | 2,058 |
| Commit operations: create / delete / update | 236,593 / 16,705 / 218 |
| Missing DIDs / event times / commit collections | 0 / 0 / 0 |
| Post events missing record-key or cursor deduplication fields | 0 |
| Repeated post-event keys in this snapshot | 0 |
| Repeated AT URI references | 3,488 |
| Post creates with empty text | 9,518 |
| Mean available created-post text length | 101.76 characters |
| Extracted links on created posts | 37,604 |

Repeated AT URI references are not necessarily duplicate deliveries: a post URI can legitimately occur in create, update, and delete events. Empty text is also contextual; non-text records may be valid. The report and feature builder now fail explicitly on malformed JSONL instead of silently ignoring those lines.

## 3. Data preparation

The preparation pipeline:

1. Reads normalized JSONL with strict parsing.
2. Selects commit events for `app.bsky.feed.post` with `create` or `delete` operations.
3. Removes replayed events with matching DID, collection, record key, operation, and cursor when those fields are available.
4. Floors event timestamps into aligned five-minute UTC windows.
5. Aggregates each account/window and writes CSV and Parquet outputs.

The resulting table contains **175,718 account/window rows** for **105,401 distinct accounts**. The audited output has no duplicate account/window keys. The core descriptive features are:

- number of created posts;
- number of deleted posts;
- extracted link facets on created posts;
- mean available created-post text length; and
- posts per minute, calculated as created posts divided by five.

An enriched candidate block adds language variety, non-English share, reply share, hashtag and mention counts, maximum and standard deviation of text length, duplicate-text share, short-post share, link density, and distinct link hosts. These are experimental inputs for the ablation. Post text is used only transiently to compute counts; no post text, URLs, or account identifiers leave the local feature layer.

The account identifier (DID) remains in the local feature files so the pipeline can group events by account. It is not included in detector exports or the submission archive. The derived posts-per-minute value is excluded from the Isolation Forest inputs because it duplicates the post-count signal.

## 4. Modeling

### 4.1 Explainable rule baseline

The baseline applies provisional rules to each account/window:

- `HIGH_POST_VOLUME`: at least 10 created posts in five minutes;
- `HIGH_LINK_VOLUME`: at least 3 created posts and 5 extracted links;
- `HIGH_DELETE_VOLUME`: at least 3 deletes.

One triggered rule yields `MEDIUM` severity; two or more yield `HIGH`. These thresholds were chosen as interpretable experimental rules, not calibrated against labels or a moderation standard.

### 4.2 Isolation Forest

The unsupervised model uses four numerical inputs: created posts, deleted posts, link count, and average text length. Missing numerical values are median-imputed. The model uses a fixed random seed and records its feature list and library versions. An enriched 15-feature variant is evaluated in the ablation and replaces these inputs only if the pre-registered promotion rule is met. The 2% contamination setting controls the approximate share of windows marked as candidates; it is not an estimate of the prevalence of spam.

### 4.3 Synthetic benchmark protocol

The real snapshot has no verified spam labels, so detection performance is measured on a controlled benchmark with planted anomalies. The five available UTC hour blocks are split in time order: the earliest blocks train, the penultimate block validates, and the final block is tested once. The training block stays clean; validation and test each receive synthetic anomaly windows at roughly a 1% rate.

| Split | Hour blocks | Feature rows | Planted anomalies | Role |
| --- | --- | ---: | ---: | --- |
| Train (clean) | earliest 3 (17 windows) | 96,878 | 0 | Fit the model and baseline |
| Validation | penultimate (5 windows) | 44,144 (+441 planted) | 441 | Select the decision threshold |
| Test | final (4 windows) | 34,696 (+347 planted) | 347 | Evaluate once |

The Isolation Forest is fit once on the clean training block. The decision threshold is chosen on validation by maximizing F1 and is then applied unchanged to the test block. The same protocol is applied to a robust z-score baseline (per-feature median and 1.4826 x MAD). The rule baseline is threshold-free and is evaluated on the same test rows. This design prevents test leakage and keeps the test evaluation single-use.

## 5. Results

### 5.1 Candidate volume and method agreement

| Method / setting | Candidate windows | Rule/model overlap | Jaccard overlap |
| --- | ---: | ---: | ---: |
| Rule baseline | 1,468 | — | — |
| Isolation Forest, 1% contamination | 1,758 | 1,197 | 0.590 |
| Isolation Forest, 2% contamination | 3,514 | 1,449 | 0.410 |
| Isolation Forest, 5% contamination | 8,781 | 1,468 | 0.167 |

The rule baseline classified 171 candidates as high severity and 1,297 as medium. The model's candidate count changes with contamination, as expected. The Jaccard values describe overlap between two candidate sets; they do not measure correctness. At 5%, the model includes all rule candidates in this snapshot, but also produces many additional candidates.

### 5.2 Synthetic labeled benchmark

| Method | Test threshold | Flagged | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | fixed rules | 627 | 0.553 | 1.000 | 0.713 | — | — |
| Isolation Forest | 0.076625 | 441 | 0.732 | 0.931 | 0.820 | 0.800 [0.755–0.848] | 0.9985 |
| Robust z-score | 5.881496 | 473 | 0.681 | 0.928 | 0.785 | 0.706 [0.658–0.766] | 0.9981 |

At the validation-selected threshold, the Isolation Forest flagged 441 test windows with precision 0.732 and recall 0.931. The robust z-score baseline flagged 473 windows with precision 0.681 and recall 0.928. The rule baseline flagged 627 windows with precision 0.553 and recall 1.000. Recall of 1.000 for the rules is expected because the planted patterns were designed to trigger those rules; it is not evidence of real-world rule coverage.

PR-AUC is the primary metric because planted anomalies are rare. The Isolation Forest's PR-AUC was 0.800 (95% bootstrap CI 0.755–0.848) and its ROC-AUC was 0.9985 (0.9982–0.9988). The robust z-score reached PR-AUC 0.706 (0.658–0.766) and ROC-AUC 0.9981. Precision at a fixed review budget was 0.770 at 100 windows and 0.815 at 200 windows for the Isolation Forest.

### 5.3 Robustness, ablation, and explanations

`streamguard_cv.py` performs expanding-window rolling-origin validation over one-hour blocks. Each fold trains on every earlier block, selects a threshold on the next block, and scores the following block once. With the short snapshot only a few folds are available, so estimates remain uncertain; the final fold reproduces the headline split. The fold metrics for the Isolation Forest, robust z-score, and rules are written to `evaluation_cv.json` and `plots/15`.

`streamguard_ablation.py` fits the base four-feature set and the enriched 15-feature set on identical clean training blocks, selects each threshold on the same validation block, and scores the same test block. The promotion rule was fixed before the comparison: validation PR-AUC must improve by at least 0.01, the bootstrap intervals must not overlap, and no planted-pattern recall may drop by more than 0.05. The decision and its reasons are recorded in `evaluation_ablation.json` and `plots/18`; the deployed set remains the base set unless every condition holds.

`streamguard_explain.py` reports permutation importance (the validation PR-AUC drop when one feature is shuffled), split-frequency importance, an eleven-point hyperparameter sweep, and per-candidate local explanations based on robust z-scores and mean isolation depth. `streamguard_forest.py` renders a two-dimensional anomaly score surface, representative isolation paths, and a depth-limited tree diagram. These views describe the benchmark forest, not causal effects, and they export no DIDs or post text.

### 5.4 Per-pattern recall

| Planted pattern | Planted windows | Isolation Forest detected | Isolation Forest recall | Rules recall |
| --- | ---: | ---: | ---: | ---: |
| BURST_SPAM | 87 | 74 | 0.851 | 1.000 |
| LINK_FARM | 87 | 87 | 1.000 | 1.000 |
| DELETE_REPOST | 69 | 69 | 1.000 | 1.000 |
| COORDINATED_CLUSTER | 104 | 93 | 0.894 | 1.000 |

The model detected every planted LINK_FARM and DELETE_REPOST window, and most COORDINATED_CLUSTER and BURST_SPAM windows. The rules detected every planted window by construction.

### 5.5 Dashboard

The Streamlit dashboard has five pages. Overview summarizes the snapshot, activity by hour block, and candidate composition. Candidates shows the review queue, method agreement, rule triggers, and contamination sensitivity. Benchmark reports the held-out metrics, per-pattern recall, cross-validation stability, the feature-ablation decision, and diagnostic figures; its results are fixed and do not change with sidebar filters. Explain shows permutation and split importance, hyperparameter sensitivity, local explanations, the anomaly score surface, isolation paths, and a shallow tree view. Methods & limits documents the pipeline, features, rules, model configuration, evaluation protocol, privacy boundaries, and prototype limitations.

The dashboard displays aggregates only. It does not show DIDs, post text, or row-level candidate tables. Hour-block and severity filters affect the descriptive views; method-overlap and benchmark results remain global. This is a review aid, not an enforcement tool.

### 5.6 What the benchmark establishes

The benchmark provides controlled evidence that the pipeline can recover known planted activity patterns under a time-ordered holdout. It does not establish real-world spam prevalence, human-verified accuracy, fairness, or that any candidate account is malicious. Non-injected rows are assumed normal, the planted patterns are stylized, and the test block covers only four five-minute windows from one short snapshot.

## 6. Privacy, ethics, and operational safeguards

The source events are public, but they can contain personal data, including account identifiers and post text. Raw and normalized records and account-level feature files remain local and are excluded from the submission archive. The ZIP includes only code, documentation, aggregate figures, and a clearly synthetic fixture.

Removing a DID does not make an account/window row anonymous: timestamps and feature combinations may be linkable to public activity. Detector CSVs therefore remain sensitive local files. The dashboard displays aggregate charts, grouped rule-pattern counts, and benchmark summaries rather than individual candidate rows. The benchmark labels are synthetic and do not identify real accounts. The project must not be used to accuse users or automate moderation.

## 7. Limitations and risks

- **No human ground truth:** the benchmark uses planted synthetic anomalies and assumes non-injected rows are normal. Metrics measure recovery of known patterns, not real spam or human-verified accuracy.
- **Small time-ordered test block:** the test block contains four five-minute windows and 34,696 rows from one short snapshot; estimates are sensitive to this sample.
- **Few cross-validation folds:** the short snapshot supports only a few rolling-origin folds, so stability estimates are coarse rather than tight bounds.
- **Short, spaced collection:** sampling sessions are short and separated by breaks, so bursts between sessions are missed and the data is not a continuous feed.
- **Extreme bulk imports:** an account can declare thousands of posts with the same timestamp. Those windows are real but extreme, so they are kept rather than smoothed and can dominate aggregate averages.
- **Synthetic patterns are stylized:** injected bursts, link farms, delete/repost behavior, and coordinated clusters may not match real adversarial behavior.
- **Potential gaps:** 168 reconnects occurred in historical collection runs without cursor resume. The old sample's completeness cannot be repaired retrospectively from the available files.
- **Temporal and platform scope:** data is from one short Bluesky period; results may not generalize to other periods, platforms, languages, or communities.
- **Provisional thresholds:** the baseline rules are not calibrated moderation policy.
- **Model assumptions:** Isolation Forest treats windows as rows and does not model account relationships, coordination networks, post semantics, or temporal sequence.
- **Separate fits:** dashboard candidate scores come from a full-snapshot 2% fit; benchmark metrics come from a clean-train fit with a validation-selected threshold. Benchmark numbers do not describe the dashboard's exported flags.
- **Feature scope:** link counts rely on recognized AT Protocol link facets; updates are not included in the create/delete feature table.
- **Privacy:** row-level local output remains linkable even when DIDs and text are omitted.
- **Course fit:** the proposed Bluesky activity use case still needs supervisor approval.

## 8. Conclusion and next steps

StreamGuard demonstrates an end-to-end ingestion, quality-reporting, feature-engineering, anomaly-candidate, benchmark, and dashboard workflow. Tests and output checks validate the implemented pipeline on the available data. The synthetic benchmark provides controlled evidence that the model recovers planted activity patterns, but it does not prove that any candidate is malicious or that performance generalizes to real spam.

Before making stronger claims, the team should obtain supervisor approval, collect a fresh bounded sample with the updated cursor-aware collector, record its coverage and reconnect metrics, and, only if approved, obtain human-reviewed labels for a sample. A human-labeled evaluation would allow precision, recall, and calibration to be estimated on real activity. Fairness, drift, and coordination-aware features remain future work. If a fresh sample is collected, rerun the benchmark and regenerate the figures before final submission.

## References

1. Bluesky Protocol Services. “Jetstream.” https://bsky.network/docs/jetstream/ (accessed 8 December 2026).
2. Liu, Fei Tony, Kai Ming Ting, and Zhi-Hua Zhou. “Isolation Forest.” *2008 Eighth IEEE International Conference on Data Mining*, 2008. https://doi.org/10.1109/ICDM.2008.17.
3. scikit-learn developers. “IsolationForest.” https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html (accessed 8 December 2026).

## Reproducibility

Run the unit tests with `python -m unittest discover -s tests -v`. To regenerate the synthetic labeled benchmark, run `python streamguard_benchmark.py`; it writes `data/reports/evaluation_labeled.json`, `data/reports/benchmark_test_scores.csv`, and the three benchmark figures under `plots/`, and is deterministic with the fixed seed. For a fully local synthetic end-to-end demo on Windows, run `.\run_sample.cmd`. The synthetic fixture is not used to calculate the historical result tables or benchmark above. Real collected data is intentionally omitted from the submission ZIP.
