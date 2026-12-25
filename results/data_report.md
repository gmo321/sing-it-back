# Data report

Statistics of `data/processed/couplets.jsonl`. Numbers and single keywords only: no lyrics.

## Pipeline counts

| Quantity | Value | Note |
|---|---|---|
| Songs read (both parsings present) | 7,489 |  |
| Sentence lines (all) | 317,855 |  |
| Clean lines | 72,756 | 22.9% of sentence lines |
| Songs with at least one clean line | 6,058 |  |
| CMU-consistent clean lines | 63,265 | 87.0% of clean lines |
| Couplets before dedup | 27,249 |  |
| Songs with at least one couplet | 4,375 | counted before dedup |
| Couplets after dedup (final) | 25,756 |  |
| Couplets removed by dedup | 1,493 |  |
| Title groups | 6,558 |  |
| Title groups with more than one song | 685 |  |

## Splits and subsets

| Split | Couplets | Share of couplets | Songs |
|---|---|---|---|
| train | 21,726 | 84.4% | 3,484 |
| dev | 1,928 | 7.5% | 336 |
| test | 2,102 | 8.2% | 352 |

| Evaluation subset | Couplets |
|---|---|
| dev200 | 200 |
| test500 | 500 |

The split is by title group, so the couplet shares differ from the 80/10/10 split of the groups.

## Syllables per line

Over all lines of all couplets (a line that belongs to two overlapping couplets is counted twice). The length of a line is its number of notes.

| Syllables | Lines | Share |
|---|---|---|
| 2 | 2,330 | 4.5% |
| 3 | 4,322 | 8.4% |
| 4 | 7,144 | 13.9% |
| 5 | 9,231 | 17.9% |
| 6 | 9,410 | 18.3% |
| 7 | 7,539 | 14.6% |
| 8 | 5,424 | 10.5% |
| 9 | 3,128 | 6.1% |
| 10 | 2,984 | 5.8% |

Maximum: 10; median: 6.

## Pauses per couplet

A pause is a note at position 2 or later in its line with a rest of at least 1 beat before it.

| Pauses | Couplets | Share |
|---|---|---|
| 0 | 8,842 | 34.3% |
| 1 | 5,940 | 23.1% |
| 2 | 5,118 | 19.9% |
| 3+ | 5,856 | 22.7% |

## Note durations

Each note is compared with the median duration of its own line (strictly above = long).

| Notes | Count | Share |
|---|---|---|
| long (above the median) | 82,512 | 27.2% |
| short (below the median) | 66,109 | 21.8% |
| equal to the median | 154,353 | 50.9% |

## Keywords

| Number of keywords | Couplets |
|---|---|
| 1 | 686 |
| 2 | 25,070 |

The 15 most frequent keywords (couplets that have the word as a keyword):

| Keyword | Couplets |
|---|---|
| love | 1,220 |
| know | 497 |
| like | 442 |
| time | 433 |
| see | 428 |
| come | 418 |
| heart | 406 |
| night | 400 |
| one | 389 |
| way | 383 |
| never | 357 |
| now | 349 |
| make | 324 |
| take | 315 |
| life | 305 |

## Comparison with the proposal

| ID | Quantity | Claimed | Measured | Relative difference | Within tolerance |
|---|---|---|---|---|---|
| R-V-01 | Sentence_Parsing files / Sentence_and_Word_Parsing files / songs read | 7,574 / 7,489 / 7,489 | 7,574 / 7,489 / 7,489 | +0.00% / +0.00% / +0.00% | yes (exact) |
| R-V-02 | clean lines; share of sentence lines; songs with a clean line | 72,756; 22.9%; 6,058 | 72,756; 22.9%; 6,058 | +0.00%; -0.05%; +0.00% | yes (+-2%) |
| R-V-03 | CMU-consistent clean lines | 63,114 | 63,265 | +0.24% | yes (+-3%) |
| R-V-04 | couplets before dedup; songs with a couplet | 27,095; 4,374 | 27,249; 4,375 | +0.57%; +0.02% | yes (+-15%) |
| R-V-05 | line length in syllables, over couplet lines: maximum; median | 10; 6 | 10; 6 | n/a | yes (max <= 12, median 5-7) |
| R-V-10 | title groups with more than one song | 266 (different heuristic) | 685 | +157.52% | informational only |

All quantities with a tolerance are within it.

## Integrity

| Item | Value |
|---|---|
| sha256 of couplets.jsonl | `b478c1021e4b169a391c44d91aaec66c37e8ac1859702ca48dfa59f4af575843` |
| seed | 13 |
| Yu et al. commit | `7971979181bb93c0da7d82cf5e9885a0982bf298` |
| cmudict.dict sha256 | `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22` |

