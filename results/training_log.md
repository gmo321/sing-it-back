# Training and generation log

## Training runs

<!--(Rows should be added by T-046, T-050, T-051.)-->

| Date | Adapter | Base model | GPU | Weights / autocast | Train examples | Steps | Epochs | Batch | Wall-clock min | Train loss first → last | Dev loss first → last | Share `ok` (20 sanity) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-25 | plain | Qwen/Qwen3-0.6B-Base + LoRA r=16 | NVIDIA GeForce RTX 4090 (CSIL) | bf16 / bf16 | 21,726 | 4,074 | 3 | 16 | 11.3 | 4.062 (step 10) → 1.440 (step 4070) | 2.683 (step 200) → 3.128 (step 4074) | 1.00 (20/20) | **Overfits.** The dev loss is lowest at step 1000 (2.638), then rises after each epoch boundary (2.760 at step 1400, 3.040 at step 2800). The training loss drops at each new epoch (2.29 → 2.01 at step 1370, 1.72 → 1.47 at step 2730). The saved adapter is the final (epoch-3) one. The config was kept unchanged (D-29) for the milestone. No resumes, no NaN. Sanity outputs include memorised lyrics, and line 1 = line 2 in 7/20 |
| 2026-11-26 | training | Qwen/Qwen3-0.6B-Base + LoRA r=16 | NVIDIA GeForce RTX 4090 (CSIL) | bf16 / bf16 | 21,726 | 4,074 | 3 | 16 | 11.2 | 3.998 (step 10) → 1.306 (step 4070) | 2.580 (step 200) → 2.836 (step 4074) | 1.00 (20/20) | Same config as Plain (D-29); all prompts fit in `max_len` 160. **Overfits like Plain:** the dev loss is lowest at step 1000 (2.462), then rises after each epoch boundary (2.547 at step 1400, 2.757 at step 2800). The dev loss is below Plain's at every point. The saved adapter is the final (epoch-3) one. No resumes, no NaN. Sanity (`sanity_training`, dev200, first 20): `count_acc` 0.70, `lsr` 0.517, `lift` +0.136, `br` 0.828, `keyword_cov` 0.95, `degenerate_rate` 0.20. Plain has not been scored on the same 20 couplets yet |
| 2026-11-30 | notes | Qwen/Qwen3-0.6B-Base + LoRA r=16 | NVIDIA GeForce RTX 4090 (CSIL) | bf16 / bf16 | 21,726 | 4,074 | 3 | 16 | 11.4 | 4.076 (step 10) → 1.302 (step 4070) | 2.588 (step 200) → 2.843 (step 4074) | 1.00 (20/20) | Same config as Plain (D-29) except `max_len` 192 (`configs/notes.yaml`): the note prompts are the longest, and 18 train and 1 dev examples have 161–175 tokens. `max_len` is only a length check (batches are padded to their own longest example), so the data and training are otherwise identical. **Overfits like Plain and Training-time:** the dev loss is lowest at step 1000 (2.454, slightly below Training-time's 2.462), then rises after each epoch boundary (2.545 at step 1400, 2.785 at step 2800). The saved adapter is the final (epoch-3) one. No resumes, no NaN. Sanity (`sanity_notes`, dev200, first 20, HF generate): `count_acc` 0.85, `lsr` 0.583, `lift` +0.250, `br` 0.897, `keyword_cov` 0.85, `degenerate_rate` 0.05 |

## Generation runs

| Date | System | Run id | Model | Couplets | GPU | Seconds per couplet | Share `ok` | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-25 | prompted | `prompted_test500` | Qwen/Qwen3-8B, 4-bit nf4, thinking off | test500 (500) | NVIDIA GeForce RTX 4090 (CSIL) | 0.44 | 0.994 (497/500) | seed 13; T=0.7, top_p 0.8, top_k 20; 0 `<think>` leaks; outputs in `outputs/prompted_test500/` |
| 2026-11-25 | plain (**preliminary: Hugging Face beam search, not our decoder**) | `plain_test500_prelim_hfbeam` | Qwen/Qwen3-0.6B-Base + plain LoRA adapter (the overfitted 3-epoch run above) | test500 (500) | NVIDIA GeForce RTX 4090 (CSIL) | ≈ 0.58 (288 s total, from file timestamps, includes model loading) | 0.994 (497/500) | `hf_beam`, beam 8, max 48 new tokens, seed 13. Temporary milestone stand-in for T-101; replaced once our decoder (T-071) exists. The 3 rows that aren't `ok` have three lines. Line 1 = line 2 in 144/500. Outputs in `outputs/plain_test500_prelim_hfbeam/` |
| 2026-11-29 | plain | `plain_test500` | Qwen/Qwen3-0.6B-Base + plain LoRA adapter, our beam search (no rule checker) | test500 (500) | NVIDIA GeForce RTX 4090 (CSIL) | 0.47 | 1.000 (500/500) | beam 8, top-k 50, max 48 new tokens, seed 13; code at `934e435` (beam search fix). Final Plain run (T-101), replaces the HF-beam preliminary run. `count_acc` 0.140, `lsr` 0.407, `lift` −0.003, `br` 0.817, median PPL 128.8. Line 1 = line 2 in 134/500. Outputs in `outputs/plain_test500/` |
| 2026-11-29 | decoding | `decoding_test500` | Qwen/Qwen3-0.6B-Base + plain LoRA adapter, our beam search with the rule checker | test500 (500) | NVIDIA GeForce RTX 4090 (CSIL) | 0.54 | 1.000 (500/500) | beam 8, top-k 50, max 48 new tokens, α = 0.01 (D-13), seed 13; code at `934e435`. Rerun after the beam search fix (the 2026-11-28 run used the old stopping rule). Fallback 0/500, restarts 10/500. `count_acc` 1.000, `br` 1.000, `lsr` 0.809, `lift` +0.487, median PPL 165.9. Outputs in `outputs/decoding_test500/` |
| 2026-11-29 | training | `training_test500` | Qwen/Qwen3-0.6B-Base + training LoRA adapter, our beam search (no rule checker) | test500 (500) | NVIDIA GeForce RTX 4090 (CSIL) | 0.49 | 1.000 (500/500) | beam 8, top-k 50, max 48 new tokens, seed 13; code at `934e435`. `count_acc` 0.759, `mae` 0.26, `lsr` 0.531, `lift` +0.145, `br` 0.823, median PPL 152.3. Outputs in `outputs/training_test500/` |
| 2026-11-29 | both | `both_test500` | Qwen/Qwen3-0.6B-Base + training LoRA adapter, our beam search with the rule checker | test500 (500) | NVIDIA GeForce RTX 4090 (CSIL) | 0.53 | 1.000 (500/500) | beam 8, top-k 50, max 48 new tokens, α = 0.01 (D-13), seed 13; code at `934e435`. Fallback 0/500, restarts 0/500. `count_acc` 1.000, `br` 1.000, `lsr` 0.897, `lift` +0.567, median PPL 189.1. Outputs in `outputs/both_test500/` |
| 2026-11-30 | notes | `notes_test500` | Qwen/Qwen3-0.6B-Base + notes LoRA adapter, our beam search (no rule checker) | test500 (500) | NVIDIA GeForce RTX 4090 (CSIL) | 0.53 | 1.000 (500/500) | beam 8, top-k 50, max 48 new tokens, seed 13; code at `ef97569`. `count_acc` 0.833, `mae` 0.18, `lsr` 0.429, `lift` +0.014, `br` 0.838, median PPL 141.8, `keyword_cov` 0.945. Line 1 = line 2 in 62/500. Outputs in `outputs/notes_test500/` |

## Decoder benchmark

Our beam search (`python -m singback.decode.run`) with the Plain adapter on 30 dev couplets (`--subset dev200 --limit 30`), 2026-11-28, NVIDIA GeForce RTX 4090 (CSIL), code at `91ec99f`. Decode settings from `configs/default.yaml`: beam 8, top-k 50, max 48 new tokens, α = 0.01 for the constrained run.

| Run | System | Rule checker | Seconds per couplet | Share `ok` | Fallback share | Restart share | Pruned (sum over 30): R0 / R1 / R2 / R3 / FORMAT |
|---|---|---|---|---|---|---|---|
| `bench_decoding` | decoding | on (α = 0.01) | 0.67 | 1.000 (30/30) | 0.000 | 0.000 | 1,431 / 36,466 / 4,058 / 0 / 211 |
| `bench_plain` | plain | off | 0.34 | 0.967 (29/30) | 0.000 | 0.000 | 0 / 0 / 0 / 0 / 0 |

- Speed is well under the 6 s budget: 500 test couplets take about 6 minutes constrained and 3 minutes unconstrained, so no fallback knob is needed (D-09 unchanged).
- R3 is 0 because α = 0.01 only penalises stress violations; R3 prunes only at α = 0. Most pruning is R1 (syllable count).
- `bench_decoding` evaluated with `--no-ppl`: `count_acc` 1.000, `br` 1.000, `iwr` 0.000 (the hard rules hold on every output), `lsr` 0.809, `lift` +0.440, `keyword_cov` 0.917, `degenerate_rate` 0.033.
- The one `bench_plain` row that is not `ok` is `0afc0f6482cc252d0daedfb5bef8ba4d:18`.
- Both `gen.jsonl` files stay in `runs/` on CSIL for the reading gate (T-073); they are not committed.
- These benchmark runs used the beam search before the fix in `37828c5` (any end-of-text in a hypothesis's top-k counted as finished). The constrained numbers are representative; the unconstrained Plain run here stopped early more often than with the fixed search.
