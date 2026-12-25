# Error analysis by melody length and number of pauses

Final test500 runs (500 couplets each): Plain, Training-time, Decoding-time and Both (α = 0.01, our beam search after the fix in `37828c5`), the Note–lyric pair model (no rule checker), the prompted Qwen3-8B baseline, and the gold lyrics. The Note–lyric pair was added after sections 1–5 were written; its numbers are in the breakdown files and summarised in section 6. Sources:

- `breakdown_length.md`, `breakdown_pauses.md`: every metric per bucket, with the bucket sizes `n`.
- `examples.md`: 20 random couplets (seed 13). Examples are cited below as #1–#20.
- Extra counts (fallbacks, paired perplexity ratios, over/under-length lines, words on long notes): the script in the T-113 card notes.

Bucket sizes are the same for every system: melody length (notes in the couplet) ≤10: n = 201, 11–13: n = 153, 14–16: n = 114, ≥17: n = 32. Pauses 0: n = 160, 1: n = 108, 2: n = 112, 3+: n = 120. The ≥17 bucket is small, so its numbers are less reliable.

## 1. Do unconstrained systems lose count accuracy on longer melodies?

Yes, all three do.

| Syllable-count accuracy (%) | ≤10 (201) | 11–13 (153) | 14–16 (114) | ≥17 (32) |
|---|---:|---:|---:|---:|
| Plain | 18.2 | 15.0 | 7.5 | 6.2 |
| Training-time | 81.3 | 76.5 | 68.9 | 64.1 |
| Prompted | 22.1 | 25.2 | 22.8 | 7.8 |

The count error grows with length too: MAE 1.87 → 3.41 syllables for Plain and 0.20 → 0.39 for Training-time. Decoding-time and Both are at 100% in every bucket because the rule checker enforces the count.

The number of pauses has almost no effect on count accuracy (Plain 12.5–17.5%, Training-time 73.8–77.2%, Prompted 20.9–23.1% across the pause buckets). Length is what makes the count hard.

The errors go both ways. Of 1,000 lines, Plain has 396 too long and 464 too short, and Prompted has 420 too long and 357 too short. Neither system tracks the target length; it writes a line of a typical length. Plain's #10 has 8 and 9 syllables for a 3- and 4-note melody ("who knows when we shall meet again"); its #15 has 6 and 3 for 9 and 9 notes ("woo oh yeah"). Training-time's misses are smaller and mostly one syllable too many (165 too long, 76 too short), e.g. #14 "it sounded so commanding and deserving" (11 for 9).

## 2. Does the Training-time model respect pauses when there are several?

Not better than Plain. The spec in its prompt teaches it the syllable count, but not where the pauses are.

| BR: pauses at word boundaries (%) | 1 pause (108) | 2 (112) | 3+ (120) |
|---|---:|---:|---:|
| Gold | 86.1 | 84.4 | 81.6 |
| Plain | 77.9 | 81.1 | 82.8 |
| Training-time | 78.5 | 82.5 | 83.1 |
| Prompted | 78.8 | 82.4 | 80.4 |

Training-time is within 1.4 points of Plain in every bucket, although its prompt lists the word-start positions. Most of these lines are short words, so a pause falls between words by chance about 80% of the time; this is the level every unconstrained system reaches. Decoding-time and Both are at 100% (hard rule R2).

## 3. Does the rule checker's perplexity cost grow with the number of pauses or long notes?

No. It is driven by melody length, and it is largest on **short** melodies.

Perplexity depends strongly on length for every system, gold included (gold median 455.1 at ≤10 notes, 154.7 at ≥17), so raw per-bucket values can't be compared across buckets. The table uses paired ratios on the same couplets instead: the median of ppl(with the checker) / ppl(same model without it).

| Decoding-time / Plain | | | | |
|---|---|---|---|---|
| by length | ≤10: **2.37** (201) | 11–13: 1.07 (153) | 14–16: 0.75 (114) | ≥17: 0.60 (32) |
| by pauses | 0: **1.60** (160) | 1: 1.27 (108) | 2: 1.00 (112) | 3+: 1.10 (120) |
| by long notes | 0–2: **1.60** (166) | 3–4: 1.14 (219) | 5–6: 1.11 (101) | 7+: 0.33 (14) |

Overall the checker raises Plain's perplexity by a median factor of 1.22 (higher on 57% of couplets). The cost falls as melodies get longer, and it is highest with **no** pauses and few long notes, which are mostly the short melodies. On short melodies the checker must cut Plain's usual line down to 3–5 syllables, which gives fragments such as #10 "kinds of things" (3 notes). On long melodies the checker forces Plain to fill the line instead of stopping early, and the result is often more fluent than Plain's: #6 "to the west end along the avenue / and the airliner zooms past" against Plain's "on the avenue / and the airliner" (5 and 5 syllables for 10 and 7 notes).

For Both / Training-time the median ratio is 1.00 overall (higher on 54% of couplets) and 1.00–1.29 in every bucket. Once the model sees the spec, the checker costs almost no fluency, because the model already writes close to the right length.

## 4. Where does the fallback happen?

Nowhere on test500: 0/500 fallbacks for Decoding-time and for Both. Decoding-time restarts (it relaxes α and widens the beam) on 10/500 couplets: 6 of them in the ≤10-note bucket (n = 201), 2 in 11–13 (153), 2 in 14–16 (114) and none in ≥17 (32); by pauses 1 (0 pauses), 3 (1), 1 (2) and 5 (3+). Short melodies and melodies with many pauses leave the fewest valid word sequences. Both never restarts. In the dev200 sweep, Decoding-time falls back on 1/200 couplets at every α < 1.

## 5. Typical errors of each system

Error tags on the 20 examples (at most three per output; "clean" = no tag):

| Tag | Plain | Training-time | Decoding-time | Both | Prompted |
|---|---:|---:|---:|---:|---:|
| Wrong syllable count | 19 | 10 | 0 | 0 | 20 |
| Line 2 repeats line 1 (or the couplet repeats itself) | 4 | 3 | 2 | 3 | 1 |
| Fragment or dangling line end | 0 | 2 | 2 | 4 | 0 |
| Odd wording or meaning | 1 | 3 | 4 | 4 | 2 |
| Filler padding (oh, yeah, woo, baby) | 1 | 1 | 3 | 5 | 0 |
| Memorised well-known lyric | 3 | 2 | 1 | 1 | 0 |
| A keyword missing | 0 | 0 | 2 | 1 | 0 |
| **Clean** | 0 | 4 | **10** | 5 | 0 |

**Plain.** Wrong count is near universal (19/20 examples; 86% of all lines). It repeats line 1 as line 2 in 134/500 couplets (#9 "i live underwater / i live underwater") and reuses famous lyrics: #14 "i heard it through the grapevine", #20 "mother mary comes to me / speaking words of wisdom let it be".

**Training-time.** Counts are mostly right or off by one (#6 "i saw an airliner streak by", 8 for 7). It repeats line 1 in 73/500 couplets (#7 "made a better place now / made a better place now") and sometimes ends on a dangling word (#6 "...down the avenue when").

**Decoding-time.** No count or pause errors. The errors move to the wording: the checker accepts any dictionary words that fit, so the beam sometimes pads a line with fillers or repeats ("oh oh oh baby woo me night long", #15, on both lines), counts (#8 "one thousand one hundred and one"), or stops a line mid-phrase to hit the count (#17 "and i laughed at the things that you"). Its filler share is 0.037 against Plain's 0.005. Keyword coverage drops on melodies with many pauses (92.8% with no pause, n = 160, to 82.5% with 3+, n = 120), because the keyword must also fit the allowed word starts. Still, it has the most clean outputs (10/20), e.g. #7 "made by the love you give / now i know why you cry".

**Both.** Like Decoding-time, with more filler (share 0.044; #1 "any time you please oh", #9 "day and night underwater yeah") and more dangling ends (#3 "save room for", #19 "now that i found out about"). Keyword coverage drops from 94.7% (0 pauses) to 83.3% (3+).

**Prompted.** The most natural-sounding lines and the fewest repeats (13/500), but the count is wrong in all 20 examples (78% of all lines), in both directions (#13 "kick the world and let it go", 7 for 4).

**Function words on long notes.** Unstressed syllables on long notes are almost all short function words. Over all 500 couplets: Plain 742 such syllables (top: you, the, i, me), Training-time 757 (the, you, me), Prompted 699 (the 84, my, in), Decoding-time 316 (you, to, the) and Both 170 (the, you, to). The stress penalty removes most of them; the ones left are pronouns and articles that CMUdict marks unstressed.

**Odd dictionary words.** Rare on test500: single-letter words other than "a" and "i" appear 2 times in Plain ("k"), once in Training-time and Both ("o") and never in Decoding-time. The reading gate (D-12) found one case on dev ("moon c moon c talk"). Rare but valid words do slip in, such as "naught" (#18 Decoding-time).

## 6. The Note–lyric pair model

Added on 2026-11-30 (`outputs/notes_test500`). Same 20 examples in `examples.md`.

- **Count holds up on long melodies.** Count accuracy 85.3% (≤10 notes), 83.0%, 81.6%, 78.1% (≥17), a drop of 7 points against Training-time's 17 (81.3% → 64.1%). The number of pauses has no effect (79.6–85.9%). Its misses are small and mostly too long: 110 lines too long and 57 too short of 1,000 (Training-time 165 and 76), 156 of them off by one.
- **No stress or pause learning.** LSR stays at 40.0–47.8% in every length bucket (Plain 39.2–47.7%) and BR at 81.5–84.7% in every pause bucket, the chance level of the unconstrained systems.
- **Fewer repeats than the other fine-tuned models.** Line 2 = line 1 in 62/500 couplets (Training-time 73, Plain 134). Example #7: "you made my dreams come true / now you took my heart away" (6/6, 7/6).
- **Perplexity follows length** like every system: median 270.3 at ≤10 notes down to 63.2 at ≥17.

