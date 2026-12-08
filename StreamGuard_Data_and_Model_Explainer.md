# StreamGuard: Data and Model Explainer

## In one sentence

StreamGuard collects public Bluesky post events, summarizes each account's activity in five-minute UTC windows, and marks unusual windows using simple rules and Isolation Forest. A mark is a **candidate for review**, not proof of spam or a bot. A time-ordered synthetic benchmark provides controlled detection metrics.

## What data is collected?

The current collector subscribes to Bluesky's public Jetstream v2 stream, filtering for `commit` events in the `app.bsky.feed.post` collection. A commit can describe a post creation, update, or deletion. The collector stores:

- the original Jetstream JSON envelope;
- event and receipt times, event kind, account DID, post operation and record key;
- available post text and text length;
- recognized link facets, reply references, language tags, and record creation time;
- the Jetstream sequence cursor used to resume collection.

The current collector requests post commits only. The **historical** dataset was collected with an older filter and also contains account and identity events; the feature builder filters those out.

## How is the data treated?

1. **Collect and preserve:** raw events are appended to JSON Lines (JSONL), one JSON object per line. A second JSONL file contains normalized fields for analysis while retaining the original envelope.
2. **Validate and resume:** malformed live messages are counted and skipped. If saved JSONL is malformed, the analysis scripts stop with an error instead of silently ignoring data. The cursor is checkpointed after raw and normalized writes; reconnects resume from the latest sequence. Replayed post events are removed later when their identifying event fields are available.
3. **Filter and group:** DuckDB reads normalized JSONL, keeps post `create` and `delete` events, and groups by DID and aligned five-minute UTC window. Updates and non-post events do not contribute to the feature table.
4. **Create features:** each account/window gets created-post count, delete count, recognized link-facet count, average available created-post text length, and posts per minute (`created posts / 5`). Posts per minute is descriptive and is left out of the model because it duplicates post count.

The historical output has **175,718 account/window rows** for **105,401 accounts**. These numbers describe the available snapshot, which may have gaps.

## Where are files stored?

| File or folder | Contents |
| --- | --- |
| `data/raw/events.jsonl` | Original public event envelopes; may contain account identifiers and post content. |
| `data/staging/events_normalized.jsonl` | Normalized fields plus the original event; still sensitive. |
| `data/state/last_cursor.json` | Latest collection cursor for resuming. |
| `data/logs/` and `data/reports/ingestion_run_*.json` | Collection progress and run summaries. |
| `data/features/account_activity_5min.csv` / `.parquet` | Feature rows; includes DIDs locally so events can be grouped by account. |
| `data/reports/anomaly_alerts.csv` | Rule candidates; no DID, but row-level times and features can still be linkable. |
| `data/reports/model_scores.csv` | Model features, score, and candidate flag; no DID, but also potentially linkable. |
| `data/reports/*summary*` | Aggregate counts, model settings, and evaluation summaries. |
| `data/reports/evaluation_labeled.json` | Synthetic benchmark metrics, split sizes, per-pattern recall, and plot paths. |
| `data/reports/benchmark_test_scores.csv` | Row-level test scores with planted labels; no DID or post text, but exact windows/features can be linkable. |

The dashboard displays aggregate charts and grouped counts, not individual account windows. The submission ZIP excludes the real `data/` folder and includes only code, aggregate materials, and a synthetic fixture.

## How does the model work exactly?

Isolation Forest is **unsupervised**: it does not learn from labeled examples of spam and normal accounts. It treats each account/five-minute window as an independent row and uses four numeric features:

1. created posts;
2. deleted posts;
3. link count; and
4. average created-post text length.

The implementation first converts these columns to numbers and fills missing values with each feature's median. It then fits a scikit-learn `IsolationForest` with **200 trees**, a fixed random seed of **42**, and default **contamination of 2%**.

In each tree, random feature splits repeatedly divide the rows. A window that is separated from other windows after relatively few splits has a shorter isolation path and is treated as more unusual. The model's decision score is negated so that **higher `anomaly_score` means more unusual**. The model marks predicted outliers (`-1`) as candidates.

Contamination sets the approximate share of rows classified as outliers; it is a model setting, **not an estimate of the real spam rate**. On this snapshot, 2% produced 3,514 model candidates. The evaluation also tries 1% and 5% to show how candidate counts and agreement change.

## How is the model evaluated?

Because the real snapshot has no human labels, the project runs a **time-ordered synthetic benchmark** in `streamguard_benchmark.py`. The five UTC hour blocks are split in order: the earliest blocks train a clean Isolation Forest, the penultimate block selects the decision threshold by maximizing F1, and the final block is evaluated once. Validation and test each receive planted anomaly windows at roughly 1%.

| Split | Feature rows | Planted anomalies |
| --- | ---: | ---: |
| Train (clean) | 96,878 | 0 |
| Validation | 44,144 | 441 |
| Test | 34,696 | 347 |

The Isolation Forest is fit once on the clean training block; the validation-selected threshold is then applied unchanged to test. The same protocol is applied to a robust z-score baseline. On test, Isolation Forest reached PR-AUC 0.800, F1 0.820, precision 0.732, and recall 0.931. The robust z-score reached PR-AUC 0.706 and F1 0.785; the rules reached F1 0.713 with recall 1.000 by construction.

## What can we conclude?

The rule detector flagged 1,468 windows; Isolation Forest flagged 3,514 at 2%. At that setting, 1,449 windows were flagged by both. This overlap describes agreement only. The synthetic benchmark shows that the pipeline can recover known planted patterns under a time-ordered holdout, but it does not establish real-world spam prevalence or human-verified accuracy. The model also does not understand post meaning, account relationships, coordination, or activity over time.

## Short explanation for the professor

> We preserve public Jetstream events, normalize them, and aggregate post creates and deletes into account-level five-minute features. Isolation Forest uses four numeric activity features, median-imputes missing values, and flags roughly the configured contamination share as unusual. A time-ordered synthetic benchmark shows controlled recovery of planted patterns, but the real results remain unlabelled review candidates, not validated spam detections.
