# StreamGuard: Professor Q&A and Study Guide

Use this to understand the project and explain it in your own words. Be precise: StreamGuard finds **unusual activity candidates**; it does not prove that an account is a bot or spammer.

## 30-second explanation

> StreamGuard is an academic anomaly-detection prototype for public Bluesky post activity. It collects post events, groups them by account into five-minute windows, and describes each window with activity features such as post count, deletions, links, and average text length. It compares simple explainable rules with Isolation Forest and displays aggregate results in a five-page local dashboard. Because the real snapshot has no human labels, it also runs a time-ordered synthetic benchmark with planted anomalies, expanding-window cross-validation, a feature ablation, and model explanations. Alerts remain candidates for human review, not proven spam detections.

## Likely professor questions

### 1. What problem are you addressing?

It is difficult to manually inspect a large stream of social activity. The project asks whether public post events can be summarized into account/time-window patterns that deserve closer human review, such as a short burst of posts or deletions.

### 2. Why does this fit Subject 3?

Subject 3 is anomaly detection in social networks. StreamGuard applies that idea to Bluesky posting activity. This is a **proposed application**, not exactly one of the announcement's examples, so I still need the professor's approval.

### 3. What is the unit of analysis?

One account during one aligned five-minute UTC window. A row is a summary of that account's activity in that window, not a judgment about the person or their whole account.

### 4. Where does the data come from?

Bluesky's public Jetstream event stream. The current collector uses its v2 WebSocket endpoint and filters for `commit` events in the `app.bsky.feed.post` collection. It saves raw JSONL and normalized JSONL files locally. The collector can resume from a saved cursor and reconnect after a connection failure.

### 5. What data did you analyze, and what is its main weakness?

The historical snapshot has **258,041 normalized events** and **175,718 account/five-minute windows** for **105,401 distinct accounts**. It covers about 10:17-19:15 UTC on 28 October 2026. Its four collection runs recorded 168 reconnects and did not resume from their cursors. Events may therefore be missing; this is a short historical convenience sample, not a complete or representative Bluesky sample. The updated collector cannot repair that old snapshot.

### 6. What are the project phases?

1. **Business understanding:** define the question, intended use, and limits.
2. **Collection and understanding:** collect public events and inspect their composition and quality.
3. **Preparation:** normalize events and create account/time-window features.
4. **Modeling:** run transparent rules and Isolation Forest.
5. **Evaluation and visualization:** compare candidate volumes and method overlap, run a time-ordered synthetic benchmark, then show aggregate results in the dashboard.
6. **Deliverables:** report, presentation, code, tests, and demo.

### 7. How do you turn events into features?

DuckDB reads the normalized JSONL, keeps post `create` and `delete` commits, removes replay duplicates when event keys are available, and groups by account and aligned five-minute UTC window. The features are created-post count, delete count, link-facet count, average available created-post text length, and posts per minute. Posts per minute is just `posts_created / 5`, so the model excludes it to avoid counting the same signal twice.

### 8. What does the rule detector do?

It flags a window if any of these provisional rules fires:

- **High post volume:** at least 10 created posts in five minutes.
- **High link volume:** at least 3 created posts and 5 extracted links.
- **High delete volume:** at least 3 deletes.

One triggered rule is medium severity; two or more are high. These thresholds are interpretable starting points, not scientifically calibrated moderation thresholds.

### 9. What is Isolation Forest, in simple terms?

It is an unsupervised model that looks for rows that are easier to separate from the rest of the data. Here, each row is an account/time window and the model uses four numeric activity features. The pipeline median-imputes missing feature values, uses 200 trees and a fixed random seed of 42, and marks model outliers as candidates.

### 10. What does “2% contamination” mean?

It tells Isolation Forest the approximate proportion of rows to mark as outliers. It controls candidate volume; it is **not** an estimate that 2% of accounts are spam. The project compares 1%, 2%, and 5% to show how results change when that setting changes.

### 11. What are the main results?

On the historical snapshot, the rules flagged **1,468** windows: **171 high** and **1,297 medium**. Isolation Forest at 2% flagged **3,514** windows. Across 1%, 2%, and 5%, the model flagged 1,758, 3,514, and 8,781 windows respectively.

On the synthetic benchmark, Isolation Forest reached **PR-AUC 0.800**, **F1 0.820**, precision **0.732**, and recall **0.931**. The robust z-score baseline reached PR-AUC 0.706 and F1 0.785; the rules reached F1 0.713 with recall 1.000.

### 12. How did you evaluate the methods?

The real snapshot has no human labels, so agreement between rule and model candidate sets is reported descriptively. For example, at 2% contamination, 1,449 windows were flagged by both, with a Jaccard overlap of 0.410. Jaccard is `intersection / union`; it measures agreement, **not correctness**.

For detection metrics, the project uses a **time-ordered synthetic benchmark**. The five UTC hour blocks are split in order: the earliest blocks train a clean Isolation Forest, the penultimate block selects the threshold, and the final block is evaluated once. Validation and test each receive planted anomaly windows at roughly 1%. On 34,696 test rows plus 347 planted anomalies, Isolation Forest reached PR-AUC 0.800 (95% CI 0.755–0.848), F1 0.820, precision 0.732, and recall 0.931 at threshold 0.076625. These metrics measure recovery of known planted patterns, not real-world spam prevalence or human-verified accuracy.

Because one split can be lucky, the project also runs **expanding-window cross-validation** over hour blocks: each fold trains on all earlier blocks, chooses a threshold on the next block, and tests on the following block. The last fold reproduces the headline split. With a short snapshot only a few folds exist, so this is a stability check rather than a precise confidence interval.

The **feature ablation** compares the base four features with an enriched 15-feature set on identical splits. The promotion rule was fixed in advance: validation PR-AUC must improve by at least 0.01, the bootstrap intervals must not overlap, and no planted-pattern recall may drop by more than 0.05. If any condition fails, the base set stays deployed and the negative result is reported.

For **explanations**, permutation importance measures how much validation PR-AUC drops when one feature is shuffled; split frequency shows which features the trees use; an eleven-row sweep (nine distinct settings) shows sensitivity to tree count and sample size. The forest module adds a two-dimensional score surface, representative isolation paths, and a depth-limited tree view. These describe the fitted forest, not causal effects, and they export no identifiers.

### 13. Does a flagged window mean spam or a bot?

No. It means only that the window met an experimental rule or looked unusual to the model. A journalist or active community account could also behave unusually. A human would need context and a valid review protocol before drawing conclusions.

### 14. What does the dashboard show, and what does it hide?

It has five pages. **Overview** shows snapshot KPIs, activity by hour block, candidate composition, and a benchmark teaser. **Candidates** shows the review queue, method agreement, rule-trigger counts, and contamination sensitivity. **Benchmark** shows held-out metrics, per-pattern recall, cross-validation stability, and diagnostic figures; these results are fixed and do not change with sidebar filters. The ablation decision is recorded in `evaluation_ablation.json` and `plots/18`, not on the page. **Explain** shows permutation and split importance, hyperparameter sensitivity, local explanations, the anomaly score surface, isolation paths, and a shallow tree view. **Methods & limits** documents the pipeline, features, rules, model configuration, evaluation protocol, and privacy boundaries.

It exports aggregates plus a few window-level views, never DIDs or post text. The Explain page lists the ten most unusual scored windows and offers `explain_local.csv` (feature values, scores, and synthetic pattern labels for scored windows, with no account identifier). The Candidates page shows grouped counts only. Local feature files contain account identifiers for grouping, and row-level timestamps/features can still be linkable, so those files remain private. The submission ZIP contains only code, aggregate materials, and a synthetic fixture.

### 15. What are the biggest limitations?

- Historical data may have gaps and covers only one short period.
- Sampling sessions are short and separated, so bursts between sessions are missed.
- There are no human-verified labels; the benchmark uses planted synthetic anomalies and assumes non-injected rows are normal.
- The test block is only four five-minute windows, so benchmark estimates are sensitive to this sample.
- Only a few cross-validation folds are available, so stability estimates are coarse.
- Bulk-import windows can contain thousands of posts with the same timestamp; they are real but extreme and can dominate averages.
- Rule thresholds and model settings are exploratory.
- The model does not analyze post meaning, account relationships, coordinated networks, or activity sequence.
- Unusual activity is not proof of harmful intent.
- The specific Bluesky application still needs professor approval.

### 16. Why keep the project this simple?

The goal is a clear, end-to-end data-mining MVP, not a production moderation system. Rules are easy to explain; Isolation Forest provides a simple unsupervised comparison without pretending we have labels. More complex models would not solve the missing-label and limited-sample problems.

### 17. What would you do next?

First obtain topic approval. Then collect a fresh, bounded sample using the cursor-aware collector and record its coverage. The synthetic benchmark already provides controlled detection metrics; the next step would be an approved human-review protocol to label a sample of real activity, which would let us estimate real precision, recall, and calibration. Network or coordination features could be a later extension.

### 18. How should I demonstrate it?

1. Start `.\run_demo.cmd` to show the prepared local dashboard; it does not collect data. Stop it with **Ctrl+C** after the demo.
2. Explain the question and emphasize that alerts are candidates, not verdicts.
3. Walk through Overview, Candidates, Benchmark, Explain, and Methods & limits. Show the benchmark headline metrics, cross-validation stability, the ablation decision, and the explanation views; explain that labels are synthetic planted anomalies.
4. In VS Code, trace `streamguard_ingest.py` → `streamguard_features.py` → `streamguard_detect.py` / `streamguard_model.py` → `streamguard_benchmark.py` → `streamguard_cv.py` / `streamguard_explain.py` → `streamguard_app.py`.
5. If you want a data-safe pipeline demonstration, `.\run_sample.cmd` uses the synthetic fixture.

## Terms to know

- **Event:** one platform action, such as creating or deleting a post.
- **Feature:** a numeric summary used for analysis, such as posts per five minutes.
- **Anomaly candidate:** an observation that differs from a model's expected pattern; it is not automatically bad.
- **Ground truth:** independently verified labels used to check whether predictions are correct.
- **DID:** a Bluesky account identifier; treat local files containing it as sensitive.
- **JSONL:** a text file containing one JSON object per line.

## If you are unsure during questions

Say what the code actually does, distinguish evidence from assumptions, and be transparent about what is not known. A strong answer is: **“The synthetic benchmark shows the model recovers planted patterns, but without human labels and context we cannot claim that real candidates are bots or spam.”**
