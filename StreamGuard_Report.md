# StreamGuard: Exploratory Anomaly Detection in Bluesky Post Activity

**Course:** Projet de traitement de données  
**Field:** Computer Engineering  
**Team:** MENDIL Mohamed Ali  
**Platform:** Bluesky / AT Protocol  
**Analysis date:** 14 December 2026
**Status:** Academic prototype; synthetic labeled benchmark complete; human-labeled evaluation and supervisor approval remain pending

## Abstract

StreamGuard is a small data-mining prototype for identifying unusual public post activity in account-level, five-minute windows on Bluesky. It collects Jetstream events, normalizes them as JSON Lines, builds UTC account-window features with DuckDB, applies transparent threshold rules and an Isolation Forest, and presents aggregate results in a local Streamlit dashboard with five pages: Overview, Candidates, Benchmark, Explain, and Methods & limits.

The prepared sample contains 2,139,064 normalized events and 469,482 account/five-minute windows from 227,428 distinct accounts, spanning 28 October to 14 December 2026. The explainable baseline flagged 4,370 windows. The Isolation Forest flagged 9,385 windows at a 2% contamination setting. These are candidate volumes, not verified spam or bot detections.

Because the real sample has no human labels, the project adds a time-ordered synthetic benchmark. The earliest hour blocks train a clean Isolation Forest, the penultimate block selects the decision threshold, and the final block is scored. On 59,330 test rows plus 593 planted anomalies, the Isolation Forest reached PR-AUC 0.725, F1 0.820, precision 0.759, and recall 0.892 at threshold 0.088; a robust z-score baseline collapsed to PR-AUC 0.007 on this sample, and the rule baseline reached F1 0.664 with recall 1.000. These metrics measure recovery of known planted patterns, not real-world spam prevalence or human-verified accuracy. Expanding-window cross-validation, a pre-registered base-versus-enriched feature ablation, and global/local model explanations probe the stability and transparency of these results. The ablation did not promote the enriched feature set because two planted patterns lost recall, so the base four features remain deployed.

There is an important collection limitation: the sample combines a historical October snapshot, whose four runs used an older collector with cursor resume disabled, with six December sessions from the updated v2 collector. Two of the eight scheduled December sessions collected nothing because name resolution failed, so the sample is six 45-minute sessions spaced across about 30 hours, not a continuous feed. Event timestamps span 28 October 10:17 UTC to 14 December 13:41 UTC. Because sessions are short and separated, bursts between them are missed and the sample cannot be described as complete or representative.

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

The prepared sample mixes two collection generations. The historical part was captured before the current v2 collector update: its four run summaries report 258,041 events, zero invalid WebSocket JSON messages, and 168 reconnects, all with resume disabled, and its receipt times span 28 October 2026 from about 10:17 to 19:15 UTC. The December part was collected with the v2 collector in eight scheduled 45-minute sessions spaced 2.5 hours apart. Six sessions produced data (404,246, 344,086, 299,847, 254,534, 268,725, and 309,585 events); two produced nothing because DNS resolution failed, and one of those also stalled for 3.6 hours in system standby. Across all eight runs the collector recorded 1,767 reconnects, 1,456 of them the DNS failures in the two empty sessions. This is a convenience sample of short, spaced windows, not a random sample of Bluesky users or a continuous feed.

The old collector's collection filter did not restrict event kinds, so the October part contributes account and identity events too. The combined sample contains 2,134,539 commit events, 2,467 account events, and 2,058 identity events. Feature engineering uses only post-collection commit creates and deletes. December collection uses an explicit commit-kind filter.

### 2.2 Data composition and quality

| Check | Result |
| --- | ---: |
| Normalized events | 2,139,064 |
| Commit events | 2,134,539 |
| Account events | 2,467 |
| Identity events | 2,058 |
| Commit operations: create / delete / update | 2,091,568 / 42,354 / 617 |
| Missing DIDs / event times / commit collections | 0 / 0 / 0 |
| Post events missing record-key or cursor deduplication fields | 0 |
| Repeated post-event keys in this sample | 309 |
| Repeated AT URI references | 847,745 |
| Post creates with empty text | 35,898 |
| Mean available created-post text length | 96.42 characters |
| Extracted links on created posts | 182,694 |

Repeated AT URI references are not necessarily duplicate deliveries: a post URI can legitimately occur in create, update, and delete events. Empty text is also contextual; non-text records may be valid. The report and feature builder now fail explicitly on malformed JSONL instead of silently ignoring those lines.

## 3. Data preparation

The preparation pipeline:

1. Reads normalized JSONL with strict parsing.
2. Selects commit events for `app.bsky.feed.post` with `create` or `delete` operations.
3. Removes replayed events with matching DID, collection, record key, operation, and cursor when those fields are available.
4. Floors event timestamps into aligned five-minute UTC windows.
5. Aggregates each account/window and writes CSV and Parquet outputs.

The resulting table contains **469,482 account/window rows** for **227,428 distinct accounts** across 70 five-minute windows in 14 UTC hour blocks. The audited output has no duplicate account/window keys. The core descriptive features are:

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

The real sample has no verified spam labels, so detection performance is measured on a controlled benchmark with planted anomalies. The 14 UTC hour blocks are split in time order: the earliest blocks train, the penultimate block validates, and the final block is tested. The training block stays clean; validation and test each receive synthetic anomaly windows at roughly a 1% rate. A block with fewer than a quarter of the median block's rows is treated as partial and cannot define validation or test.

| Split | Hour blocks | Feature rows | Planted anomalies | Role |
| --- | --- | ---: | ---: | --- |
| Train (clean) | earliest 12 (55 windows) | 367,098 | 0 | Fit the model and baseline |
| Validation | penultimate, 14 Dec 09:00 UTC (8 windows) | 43,054 (+431 planted) | 431 | Select the decision threshold |
| Test | final, 14 Dec 13:00 UTC (7 windows) | 59,330 (+593 planted) | 593 | Score |

The validation and test blocks are two separate December sessions, so the split also tests transport across days and sessions.

The Isolation Forest is fit once on the clean training block. The decision threshold is chosen on validation by maximizing F1 and is then applied unchanged to the test block. The same protocol is applied to a robust z-score baseline (per-feature median and 1.4826 x MAD). The rule baseline is threshold-free and is evaluated on the same test rows. The threshold is never tuned on test, but the ablation, cross-validation, and explanation scripts reuse the same fixed test block and seed, so the test estimate is not fully held out from every model-selection decision; treat it as one controlled sample, not a sealed one-shot result.

## 5. Results

### 5.1 Candidate volume and method agreement

| Method / setting | Candidate windows | Rule/model overlap | Jaccard overlap |
| --- | ---: | ---: | ---: |
| Rule baseline | 4,370 | — | — |
| Isolation Forest, 1% contamination | 4,554 | 3,015 | 0.510 |
| Isolation Forest, 2% contamination | 9,385 | 4,150 | 0.432 |
| Isolation Forest, 5% contamination | 23,447 | 4,370 | 0.186 |

The rule baseline classified 574 candidates as high severity and 3,796 as medium. The model's candidate count changes with contamination, as expected. The Jaccard values describe overlap between two candidate sets; they do not measure correctness. At 5%, the model includes all rule candidates in this sample, but also produces many additional candidates.

### 5.2 Synthetic labeled benchmark

| Method | Test threshold | Flagged | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | fixed rules | 1,193 | 0.497 | 1.000 | 0.664 | — | — |
| Isolation Forest | 0.088031 | 697 | 0.759 | 0.892 | 0.820 | 0.725 [0.686–0.762] | 0.9982 |
| Robust z-score | 0.181287 | 51,983 | 0.011 | 0.949 | 0.021 | 0.007 [0.007–0.008] | 0.3944 |

At the validation-selected threshold, the Isolation Forest flagged 697 test windows with precision 0.759 and recall 0.892. The rule baseline flagged 1,193 windows with precision 0.497 and recall 1.000. Recall of 1.000 for the rules is expected because the planted patterns were designed to trigger those rules; it is not evidence of real-world rule coverage.

The robust z-score baseline collapsed on the extended sample. Its per-feature median and MAD are fitted on clean training data that now includes December bulk-import windows declaring thousands of posts at one timestamp; those extreme windows inflate the scale, so the planted anomalies no longer stand out and the score falls below the 1% base rate (test PR-AUC 0.007, ROC-AUC 0.394, worse than chance). This is a real finding about feature scaling on raw counts, not a coding error, and it is one reason a plain z-score baseline is kept only for contrast.

PR-AUC is the primary metric because planted anomalies are rare. The Isolation Forest's test PR-AUC was 0.725 (95% bootstrap CI 0.686–0.762) and its ROC-AUC was 0.9982 (0.9979–0.9985). Validation PR-AUC was 0.692, slightly lower than test, so the test block is not an easier copy of the validation block. Precision at a fixed review budget was 0.600 at 100 windows (recall 0.101) and 0.645 at 200 windows (recall 0.218). These numbers are lower than the October-only snapshot (PR-AUC 0.800), which is expected: the test block now comes from a different day and the training distribution includes far more extreme windows.

### 5.3 Robustness, ablation, and explanations

`streamguard_cv.py` performs expanding-window rolling-origin validation over one-hour blocks. Each fold trains on every earlier block, selects a threshold on the next block, and scores the following block once. With 14 hour blocks the configuration allows 11 folds and uses the latest 8 (`max_folds`). Across those folds the Isolation Forest's test PR-AUC averaged 0.762 (standard deviation 0.055, range 0.667–0.832) and F1 averaged 0.826 (0.030), while the rules averaged F1 0.681 and the robust z-score averaged PR-AUC 0.256 (0.321). That large spread comes from the early October-only folds, where the z-score still reached 0.706; once December bulk-import windows enter the training blocks the z-score collapses to about 0.007. The final fold reproduces the headline split exactly.

`streamguard_ablation.py` fits the base four-feature set and the enriched 15-feature set on identical clean training blocks, selects each threshold on the same validation block, and scores the same test block. The promotion rule was fixed before the comparison: validation PR-AUC must improve by at least 0.01, the bootstrap intervals must not overlap, and no planted-pattern recall may drop by more than 0.05. On this sample the enriched set cleared the first two conditions — validation PR-AUC rose from 0.6918 to 0.8164 (delta +0.1246; intervals 0.643–0.742 and 0.769–0.857 do not overlap) — but failed the third: BURST_SPAM recall fell from 0.791 to 0.561 (a 0.230 drop) and DELETE_REPOST from 1.000 to 0.866 (0.135), both above the 0.05 limit. The rule therefore **does not promote** the enriched set; the decision, the per-pattern drops, and the reasons are recorded in `evaluation_ablation.json` and `plots/18`. The enriched variant did score higher on test PR-AUC (0.811 versus 0.725) and precision (0.793 versus 0.759), so the negative decision reflects the pre-registered recall safeguard, not a lack of signal. Reporting that trade-off honestly is the point of fixing the rule in advance.

`streamguard_explain.py` reports permutation importance (the validation PR-AUC drop when one feature is shuffled), split-frequency importance, an eleven-row hyperparameter sweep (nine distinct settings), and per-candidate local explanations based on robust z-scores and mean isolation depth. `streamguard_forest.py` renders a two-dimensional anomaly score surface, representative isolation paths, and a depth-limited tree diagram. These views describe the benchmark forest, not causal effects, and they export no DIDs or post text.

### 5.4 Per-pattern recall

| Planted pattern | Planted windows | Isolation Forest detected | Isolation Forest recall | Rules recall |
| --- | ---: | ---: | ---: | ---: |
| BURST_SPAM | 148 | 117 | 0.791 | 1.000 |
| LINK_FARM | 148 | 140 | 0.946 | 1.000 |
| DELETE_REPOST | 119 | 119 | 1.000 | 1.000 |
| COORDINATED_CLUSTER | 178 | 153 | 0.860 | 1.000 |

The model detected every planted DELETE_REPOST window, most LINK_FARM, COORDINATED_CLUSTER, and BURST_SPAM windows. The rules detected every planted window by construction.

### 5.5 Dashboard

The Streamlit dashboard has five pages. Overview summarizes the snapshot, activity by hour block, and candidate composition. Candidates shows the review queue, method agreement, rule triggers, and contamination sensitivity. Benchmark reports the held-out metrics, per-pattern recall, cross-validation stability, and diagnostic figures; its results are fixed and do not change with sidebar filters. The ablation decision lives in `evaluation_ablation.json` and `plots/18`, not on the page. Explain shows permutation and split importance, hyperparameter sensitivity, local explanations, the anomaly score surface, isolation paths, and a shallow tree view. Methods & limits documents the pipeline, features, rules, model configuration, evaluation protocol, privacy boundaries, and prototype limitations.

The dashboard exports aggregates plus a small number of row-level views, never DIDs or post text. The Explain page shows the ten most unusual scored windows and offers `explain_local.csv`, which contains window-level feature values, scores, and pattern labels but no account identifier or text. The Candidates page shows grouped counts only. Hour-block and severity filters affect the descriptive views; method-overlap and benchmark results remain global. This is a review aid, not an enforcement tool.

### 5.6 What the benchmark establishes

The benchmark provides controlled evidence that the pipeline can recover known planted activity patterns under a time-ordered holdout. It does not establish real-world spam prevalence, human-verified accuracy, fairness, or that any candidate account is malicious. Non-injected rows are assumed normal, the planted patterns are stylized, and the test block covers seven five-minute windows from a single 45-minute collection session on a later day than training.

## 6. Privacy, ethics, and operational safeguards

The source events are public, but they can contain personal data, including account identifiers and post text. Raw and normalized records and account-level feature files remain local and are excluded from the submission archive. The ZIP includes only code, documentation, aggregate figures, and a clearly synthetic fixture.

Removing a DID does not make an account/window row anonymous: timestamps and feature combinations may be linkable to public activity. Detector CSVs therefore remain sensitive local files. The dashboard shows aggregate charts and grouped rule-pattern counts on most pages, plus a ten-row scored-window table and a matching CSV download on Explain; neither export contains a DID, post text, or URL. The benchmark labels are synthetic and do not identify real accounts. The project must not be used to accuse users or automate moderation.

## 7. Limitations and risks

- **No human ground truth:** the benchmark uses planted synthetic anomalies and assumes non-injected rows are normal. Metrics measure recovery of known patterns, not real spam or human-verified accuracy.
- **Small time-ordered test block:** the test block contains seven five-minute windows and 59,330 rows from one 45-minute session on one day; estimates are sensitive to this sample.
- **Limited cross-validation:** 11 rolling-origin folds are available and 8 are used, so stability estimates are indicative rather than tight bounds.
- **Short, spaced collection:** the sample is six 45-minute sessions across roughly 30 hours plus an October snapshot; bursts between sessions are missed and the data is not a continuous feed.
- **Two empty sessions:** DNS resolution failed for two of the eight scheduled December sessions, so 2 hours of planned sampling were lost; a 3.6-hour system-standby stall also consumed one session's budget.
- **Extreme bulk imports:** an account can declare thousands of posts with the same timestamp. Those windows are real but extreme, are kept rather than smoothed, and dominate raw-count averages. They are also why the robust z-score baseline collapses on the extended sample.
- **Synthetic patterns are stylized:** injected bursts, link farms, delete/repost behavior, and coordinated clusters may not match real adversarial behavior.
- **Potential gaps:** the October part recorded 168 reconnects without cursor resume, and the December part recorded 1,456 DNS-failure reconnects in the two empty sessions. The sample's completeness cannot be repaired retrospectively.
- **Temporal and platform scope:** data comes from two short Bluesky periods (28 October and 13–14 December 2026); results may not generalize to other periods, platforms, languages, or communities.
- **Pre-registered ablation:** the enriched feature set improved validation and test PR-AUC but reduced recall on two planted patterns, so the base set stays deployed. The negative decision is reported rather than overridden.
- **Provisional thresholds:** the baseline rules are not calibrated moderation policy.
- **Model assumptions:** Isolation Forest treats windows as rows and does not model account relationships, coordination networks, post semantics, or temporal sequence.
- **Separate fits:** dashboard candidate scores come from a full-snapshot 2% fit; benchmark metrics come from a clean-train fit with a validation-selected threshold. Benchmark numbers do not describe the dashboard's exported flags.
- **Feature scope:** link counts rely on recognized AT Protocol link facets; updates are not included in the create/delete feature table.
- **Privacy:** row-level local output remains linkable even when DIDs and text are omitted.
- **Course fit:** the proposed Bluesky activity use case still needs supervisor approval.

## 8. Conclusion and next steps

StreamGuard demonstrates an end-to-end ingestion, quality-reporting, feature-engineering, anomaly-candidate, benchmark, and dashboard workflow. Tests and output checks validate the implemented pipeline on the available data. The synthetic benchmark provides controlled evidence that the model recovers planted activity patterns, but it does not prove that any candidate is malicious or that performance generalizes to real spam.

Before making stronger claims, the team should obtain supervisor approval, complete any further data collection while the machine is awake and connected (for example, plugging the laptop in and repeating the empty sessions), and, only if approved, obtain human-reviewed labels for a sample. A human-labeled evaluation would allow precision, recall, and calibration to be estimated on real activity. Fairness, drift, coordination-aware features, and a more robust scaling of the enriched feature set remain future work. If more data is collected, rerun the benchmark and regenerate the figures before final submission.

## References

1. Bluesky Protocol Services. “Jetstream.” https://bsky.network/docs/jetstream/ (accessed 14 December 2026).
2. Liu, Fei Tony, Kai Ming Ting, and Zhi-Hua Zhou. “Isolation Forest.” *2008 Eighth IEEE International Conference on Data Mining*, 2008. https://doi.org/10.1109/ICDM.2008.17.
3. scikit-learn developers. “IsolationForest.” https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html (accessed 14 December 2026).

## Reproducibility

Run the unit tests with `python -m unittest discover -s tests -v`. To regenerate the synthetic labeled benchmark, run `python streamguard_benchmark.py`; it writes `data/reports/evaluation_labeled.json`, `data/reports/benchmark_test_scores.csv`, and the three benchmark figures under `plots/`, and is deterministic with the fixed seed. For a fully local synthetic end-to-end demo on Windows, run `.\run_sample.cmd`. The synthetic fixture is not used to calculate the historical result tables or benchmark above. Real collected data is intentionally omitted from the submission ZIP.
