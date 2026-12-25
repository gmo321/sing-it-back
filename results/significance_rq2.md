# RQ2 significance: learning the constraints from raw notes

Paired bootstrap over the 500 test couplets (1000 resamples, seed 13; `python -m singback.analysis.bootstrap --metrics count_acc,lsr,br,keyword_cov,repetition,log_ppl`). Delta = A − B; the 95% CI is the 2.5–97.5 percentile range of the resampled deltas; p is two-sided. Same metrics as `significance_rq1.md`.

These are the two RQ2 pairs of the plan's 7 pairs × 6 metrics = 42 tests, so p-values near 0.05 should be read with caution.

### Paired bootstrap: A = `notes_test500`, B = `plain_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 0.8330 | 0.1400 | 0.6930 | [0.6610, 0.7260] | 0.000 |
| lsr | 500 | 0.4287 | 0.4073 | 0.0213 | [-0.0097, 0.0525] | 0.158 |
| br | 500 | 0.8377 | 0.8169 | 0.0208 | [-0.0104, 0.0525] | 0.192 |
| keyword_cov | 500 | 0.9450 | 0.9430 | 0.0020 | [-0.0170, 0.0220] | 0.864 |
| repetition | 500 | 0.2050 | 0.2347 | -0.0297 | [-0.0505, -0.0085] | 0.006 |
| log_ppl | 500 | 5.0633 | 4.9224 | 0.1409 | [0.0204, 0.2590] | 0.022 |

### Paired bootstrap: A = `notes_test500`, B = `training_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 0.8330 | 0.7590 | 0.0740 | [0.0410, 0.1040] | 0.000 |
| lsr | 500 | 0.4287 | 0.5313 | -0.1026 | [-0.1343, -0.0738] | 0.000 |
| br | 500 | 0.8377 | 0.8234 | 0.0144 | [-0.0149, 0.0445] | 0.354 |
| keyword_cov | 500 | 0.9450 | 0.9340 | 0.0110 | [-0.0080, 0.0290] | 0.238 |
| repetition | 500 | 0.2050 | 0.2007 | 0.0043 | [-0.0136, 0.0227] | 0.632 |
| log_ppl | 500 | 5.0633 | 5.1218 | -0.0585 | [-0.1462, 0.0217] | 0.142 |
