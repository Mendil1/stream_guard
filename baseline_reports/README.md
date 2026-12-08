# Baseline snapshot (before evaluation work)

Captured from the prepared historical dataset on 2026-12-07.

Reference metrics to compare against any later change:

| Metric | Value |
| --- | ---: |
| Normalized events | 258,041 |
| Account / 5-minute windows | 175,718 |
| Distinct accounts (features) | 105,401 |
| Rule candidates | 1,468 |
| Rule HIGH / MEDIUM | 171 / 1,297 |
| Isolation Forest candidates (2%) | 3,514 |
| Rule/model overlap (2%) | 1,449 |
| Jaccard overlap (2%) | 0.410 |
| Model candidates at 1% / 5% | 1,758 / 8,781 |

The `*.json` and `*.txt` files in this folder are copies of the generated
`data/reports/` summaries. `feature_hash.txt` pins the exact feature CSV used.
