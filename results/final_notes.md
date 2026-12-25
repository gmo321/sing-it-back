# Final results: notes on the hypotheses

Numbers from `final_table.md` (test500, 500 couplets), `significance_rq1.md` and `significance_rq2.md` (paired bootstrap; Δ = first system − second, 95% CI, two-sided p). "Fluency" is measured by perplexity under GPT-2 large: the table reports the median, and the bootstrap tests the mean log-perplexity. All seven runs were scored with the same evaluator code.

## RQ1: decoding time, training time, or both?

**H1. Decoding-time satisfies the constraints more often. Supported.**
The rule checker gives 100% syllable-count accuracy and 100% pauses at word boundaries by construction, against Plain's 14.0% and 81.7%. It also puts stressed syllables on 80.9% of long notes, against 40.7% (Δ +40.2 points [37.4, 43.6], p < 0.001). Training-time is far behind on all three: count Δ −24.1 points, LSR Δ −27.8, BR Δ −17.7 against Decoding-time (all p < 0.001).

**H2. Training-time is more fluent. Not supported.**
Both ways of adding the constraints cost about the same fluency compared with Plain: mean log-perplexity +0.23 for Decoding-time ([0.11, 0.35], p < 0.001) and +0.20 for Training-time ([0.08, 0.32], p < 0.001). Training-time's median perplexity is lower than Decoding-time's (152.3 against 165.9), but the paired difference is not significant (Δ log-ppl −0.03 [−0.12, 0.06], p = 0.48; extra comparison, outside the planned tests). What Training-time does keep better is the content: keyword coverage 93.4% against 88.2% (Δ +5.2 points, p < 0.001), the same as Plain (94.3%, p = 0.47).

**H3. Both is best overall. Mixed.**
Both has the best constraint satisfaction: 100% count and pauses, and the highest LSR (89.7%, +8.8 points over Decoding-time [7.0, 10.9], p < 0.001). It is also the least fluent fine-tuned system (median perplexity 189.1; mean log-perplexity +0.15 over Decoding-time and +0.19 over Training-time, both p < 0.001). Its keyword coverage (89.9%) lies between Decoding-time and Training-time. So Both is the best at satisfying the constraints, not the best balance. The α sweep on dev200 suggests why: with the stress penalty switched off (α = 1), Both is as fluent as Decoding-time (median perplexity 135.3 against 140.2) and already reaches 52.7% LSR. Most of its fluency cost comes from pushing LSR far beyond the gold level (50.1%) at α = 0.01.

## RQ2: can a model learn the constraints from raw notes?

**Partly: it learns the syllable count better than Training-time, but not stress or pauses.**
The Note–lyric pair model sees only the keywords and each note's duration and preceding rest, never the spec. It reaches 83.3% syllable-count accuracy (MAE 0.18), far above Plain's 14.0% (Δ +69.3 points [66.1, 72.6], p < 0.001) and **above Training-time's 75.9%**, whose prompt states the count (Δ +7.4 points [4.1, 10.4], p < 0.001). Its count accuracy also falls less on long melodies (85.3% at ≤10 notes to 78.1% at ≥17, against Training-time's 81.3% to 64.1%; `breakdown_length.md`). A plausible reason: the notes prompt lists one item per note, so the model can match syllables to notes one by one, while Training-time must turn a single number into a line of that length.

It does not learn stress from durations: LSR 42.9% and lift +1.4 points, no different from Plain (Δ LSR +2.1 points, p = 0.16) and below Training-time (Δ −10.3 points [−13.4, −7.4], p < 0.001), whose prompt lists the stressed positions. Its BR (83.8%) is at the chance level of every unconstrained system (vs Plain p = 0.19, vs Training-time p = 0.35), although the rests are in its prompt.

Fluency and content are close to Plain's: median perplexity 141.8 (mean log-ppl +0.14 over Plain, p = 0.022, borderline given 42 tests; −0.06 against Training-time, p = 0.14), keyword coverage 94.5% (Plain 94.3%), and less repetition than Plain (0.205 against 0.235, p = 0.006; line 2 = line 1 in 62/500 couplets against Plain's 134).

So RQ2's answer: the length constraint is learnable from raw notes, even better than from an explicit count; the stress and pause constraints are not, at least with durations and rests alone and this amount of data. Only the rule checker guarantees all three.

## Unexpected findings

- **Raw notes teach the count better than an explicit count.** The Note–lyric pair model (83.3%) beats Training-time (75.9%) on count accuracy without being told the count (see RQ2).
- **Training-time learns the syllable count, but not the pauses.** It reaches 75.9% count accuracy (LYRA reports about 20% without auxiliary tasks), but its BR (82.3%) is the same as Plain's (Δ +0.7 points, p = 0.69), although its prompt lists the word starts. See `error_analysis.md` section 2.
- **The constrained systems go beyond the gold lyrics.** Real songs put stressed syllables on only 50.1% of long notes and word boundaries at 82.9% of pauses. Decoding-time and Both reach 80.9–89.7% and 100%. The constraints as defined are stricter than the songs they come from.
- **Low perplexity does not mean a better lyric.** Plain has the lowest median perplexity (128.8) and gold one of the highest (275.1, close to the prompted model's 263.8). Plain's text is predictable partly because it repeats itself: line 2 equals line 1 in 134/500 couplets. Perplexity is a proxy for fluency, not for quality.
- **The rule checker reduces repetition.** Repetition falls from 0.235 (Plain) to 0.183 (Decoding-time, p < 0.001), because a repeated line rarely fits the second line's melody.
- **The checker's fluency cost is concentrated on short melodies**, and on long melodies it lowers perplexity (`error_analysis.md` section 3).

## Limitations

- Constrained systems can only use CMUdict words (lowercase, letters and apostrophes), and a word's stress comes from its first CMUdict pronunciation.
- A long note is one strictly longer than the median of its line (D-17); stress is binary (primary or secondary stress = stressed).
- The rule checker never fell back to unconstrained decoding on test500. Decoding-time restarted with a relaxed setting on 10/500 couplets (2%), Both on none.
- One run per system (beam 8, top-k 50, seed 13); the decoding settings were not tuned per system. α was tuned on dev200 only (D-13).
- Perplexity under GPT-2 large is the only fluency measure; there is no human evaluation.
- 42 planned significance tests (plus one extra), all now run: p-values near 0.05 should be read with caution. All the differences discussed above have p < 0.005 or are reported as not significant.
- In the gate read (D-12), 23–28 of 30 constrained outputs were singable; the error analysis lists the typical failures (filler padding, dangling line ends, missed keywords).
