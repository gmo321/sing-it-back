# Gold Reference Metrics

## Evaluation Setup

Gold reference lyrics were evaluated using `singback.evaluation.evaluate`.

- **Gold all:** 25,756 couplets, perplexity disabled.
- **Gold test500:** 500 held-out test couplets, perplexity enabled.
- **Perplexity model:** `openai-community/gpt2-large`.
- **Random seed:** 13.
- **Long-note definition:** Note duration strictly greater than the median duration of its line (TC-12: median rule retained).

## 1. Proposal Validation

| Metric | Proposal | Gold all | Gold test500 | Within tolerance (all) |
|---|---:|---:|---:|---|
| Long-note stress rate (LSR) | 52.5% | 50.53% | 50.06% | Yes |
| Short-note stress rate | 41.5% | 38.41% | 39.18% | Yes (lift criterion) |
| Stress lift | +11.0 pp | +12.12 pp | +10.88 pp | Yes |
| Boundary recall (BR) | 83.3% | 83.07% | 82.92% | Yes |
| Intra-word rest rate (IWR) | 15.5% | 14.74% | 15.69% | Yes |
| Repetition | 0.103 | 0.1023 | 0.0998 | Yes |
| Filler share | 1.3% | 1.08% | 1.05% | Yes |
| Degenerate rate | 0.38% | 0.959% | 0.80% | **No** |

**Tolerance issue:** The full-dataset degenerate rate is 0.959%, exceeding the upper allowed value of 0.88% by approximately 0.079 percentage points. The difference between the measured and proposed values is +0.579 percentage points.

## 2. By-Construction Validation

| Metric | Gold all | Gold test500 | Expected | Status |
|---|---:|---:|---:|---|
| Count accuracy | 1.0 | 1.0 | 1.0 | Pass |
| Mean absolute error | 0.0 | 0.0 | 0.0 | Pass |
| OOV rate | 0.0 | 0.0 | 0.0 | Pass |
| Keyword coverage | 1.0 | 1.0 | 1.0 | Pass |

All required by-construction values passed on both evaluations.

## 3. Additional Reference Metrics

| Metric | Gold all | Gold test500 |
|---|---:|---:|
| Distinct-1 | 0.0244 | 0.2075 |
| Distinct-2 | 0.2037 | 0.6923 |
| Median perplexity | Not computed | 275.05 |
| Mean perplexity | Not computed | 635.61 |
| Valid output rate | 100% | 100% |

Distinct-1 and Distinct-2 are reported separately for the full dataset and test500 because the evaluated corpus sizes differ substantially.

## 4. Observations

1. Gold lyrics exhibit a positive stress lift of +12.12 percentage points, supporting the assumption that stressed syllables are more common on long notes than on short notes.
2. Long-note stress alignment is not perfect, with an LSR of 50.53%, supporting the decision to treat stress as a soft constraint.
3. Boundary recall is 83.07%, indicating that musical pauses and word boundaries are not perfectly aligned in the reference lyrics.
4. Repetition and filler rates are close to the preliminary estimates.
5. The degenerate rate exceeds the proposal tolerance and requires review. Differences in evaluation definitions or sample composition are possible explanations, but have not been verified.
6. The test500 gold-reference perplexity provides a baseline for later comparisons with generated systems.
