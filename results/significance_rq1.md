# RQ1 significance: where to enforce the constraints

Paired bootstrap over the 500 test couplets (1000 resamples, seed 13; `python -m singback.analysis.bootstrap`). Delta = A − B; the 95% CI is the 2.5–97.5 percentile range of the resampled deltas; p is two-sided. Metrics: syllable-count accuracy, LSR (long notes on stressed syllables), BR (pauses at word boundaries), keyword coverage, repetition, and mean log-perplexity (lower = more fluent).

The plan's comparisons are the five pairs below (RQ1) plus two for RQ2 (`significance_rq2.md`, once the Note–lyric pair run exists): 7 pairs × 6 metrics = 42 tests, so p-values near 0.05 should be read with caution. One extra comparison, Training-time vs Decoding-time, is added at the end because the hypothesis "training-time is more fluent" is about these two systems; it is outside the 42 planned tests.

### Paired bootstrap: A = `decoding_test500`, B = `plain_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 1.0000 | 0.1400 | 0.8600 | [0.8390, 0.8840] | 0.000 |
| lsr | 500 | 0.8089 | 0.4073 | 0.4016 | [0.3737, 0.4361] | 0.000 |
| br | 500 | 1.0000 | 0.8169 | 0.1831 | [0.1503, 0.2129] | 0.000 |
| keyword_cov | 500 | 0.8820 | 0.9430 | -0.0610 | [-0.0870, -0.0350] | 0.000 |
| repetition | 500 | 0.1828 | 0.2347 | -0.0519 | [-0.0725, -0.0301] | 0.000 |
| log_ppl | 500 | 5.1541 | 4.9224 | 0.2317 | [0.1144, 0.3498] | 0.000 |

### Paired bootstrap: A = `training_test500`, B = `plain_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 0.7590 | 0.1400 | 0.6190 | [0.5840, 0.6530] | 0.000 |
| lsr | 500 | 0.5313 | 0.4073 | 0.1239 | [0.0950, 0.1581] | 0.000 |
| br | 500 | 0.8234 | 0.8169 | 0.0065 | [-0.0238, 0.0388] | 0.688 |
| keyword_cov | 500 | 0.9340 | 0.9430 | -0.0090 | [-0.0310, 0.0130] | 0.472 |
| repetition | 500 | 0.2007 | 0.2347 | -0.0340 | [-0.0559, -0.0129] | 0.000 |
| log_ppl | 500 | 5.1218 | 4.9224 | 0.1994 | [0.0792, 0.3165] | 0.000 |

### Paired bootstrap: A = `both_test500`, B = `plain_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 1.0000 | 0.1400 | 0.8600 | [0.8390, 0.8840] | 0.000 |
| lsr | 500 | 0.8972 | 0.4073 | 0.4899 | [0.4621, 0.5219] | 0.000 |
| br | 500 | 1.0000 | 0.8169 | 0.1831 | [0.1503, 0.2129] | 0.000 |
| keyword_cov | 500 | 0.8990 | 0.9430 | -0.0440 | [-0.0690, -0.0200] | 0.000 |
| repetition | 500 | 0.1903 | 0.2347 | -0.0444 | [-0.0668, -0.0215] | 0.000 |
| log_ppl | 500 | 5.3080 | 4.9224 | 0.3856 | [0.2574, 0.5098] | 0.000 |

### Paired bootstrap: A = `both_test500`, B = `decoding_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.000 |
| lsr | 500 | 0.8972 | 0.8089 | 0.0883 | [0.0697, 0.1087] | 0.000 |
| br | 500 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 1.000 |
| keyword_cov | 500 | 0.8990 | 0.8820 | 0.0170 | [-0.0090, 0.0430] | 0.214 |
| repetition | 500 | 0.1903 | 0.1828 | 0.0075 | [-0.0107, 0.0254] | 0.400 |
| log_ppl | 500 | 5.3080 | 5.1541 | 0.1539 | [0.0693, 0.2427] | 0.000 |

### Paired bootstrap: A = `both_test500`, B = `training_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 1.0000 | 0.7590 | 0.2410 | [0.2110, 0.2690] | 0.000 |
| lsr | 500 | 0.8972 | 0.5313 | 0.3659 | [0.3410, 0.3923] | 0.000 |
| br | 500 | 1.0000 | 0.8234 | 0.1766 | [0.1481, 0.2021] | 0.000 |
| keyword_cov | 500 | 0.8990 | 0.9340 | -0.0350 | [-0.0590, -0.0110] | 0.004 |
| repetition | 500 | 0.1903 | 0.2007 | -0.0104 | [-0.0284, 0.0057] | 0.226 |
| log_ppl | 500 | 5.3080 | 5.1218 | 0.1862 | [0.1044, 0.2714] | 0.000 |

## Extra comparison (not in the planned 42 tests)

### Paired bootstrap: A = `training_test500`, B = `decoding_test500` (delta = A − B)

| Metric | Pairs | A | B | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| count_acc | 500 | 0.7590 | 1.0000 | -0.2410 | [-0.2690, -0.2110] | 0.000 |
| lsr | 500 | 0.5313 | 0.8089 | -0.2777 | [-0.3061, -0.2500] | 0.000 |
| br | 500 | 0.8234 | 1.0000 | -0.1766 | [-0.2021, -0.1481] | 0.000 |
| keyword_cov | 500 | 0.9340 | 0.8820 | 0.0520 | [0.0260, 0.0800] | 0.000 |
| repetition | 500 | 0.2007 | 0.1828 | 0.0179 | [-0.0005, 0.0370] | 0.060 |
| log_ppl | 500 | 5.1218 | 5.1541 | -0.0323 | [-0.1200, 0.0555] | 0.484 |

