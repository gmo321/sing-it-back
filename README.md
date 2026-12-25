# Sing It Back: melody-to-lyrics couplets
CMPT 713 (SFU, Fall 2026) final project by Gloria Mo and Marjan Hassanzadehjahromi. Given a melody, the system writes a two-line lyric couplet that fits it: the right number of syllables per note, line breaks at the musical pauses, and stressed syllables on long notes. We compare where these musical constraints are enforced, using the same base model (Qwen3-0.6B-Base with LoRA), data (the Yu et al. 2021 aligned lyrics–melody corpus) and constraint spec: at decoding time (a rule checker inside beam search), at training time (the spec in the input), both, or implicitly (training on raw note–lyric pairs). The baselines are an unconstrained model and a prompted Qwen3-8B.

## Outputs and how to check the evaluation

This archive holds our systems' outputs on the test set (`test500`: 500 test couplets), the result tables and figures, and the code needed to recompute every number.

### What is already included in outputs

| Path | Contents |
|---|---|
| `outputs/<run>/gen.jsonl` | One generated couplet per line: `couplet_id`, `keywords`, `lines`, decoding settings |
| `outputs/<run>/config.json` | The settings the run was made with |
| `outputs/<run>/metrics.json` | Aggregate metrics of the run |
| `outputs/<run>/metrics_items.jsonl` | Per-couplet metrics (used by the bootstrap significance test) |
| `outputs/gold_test500/metrics.json` | The same metrics for the human-written lyrics (the lyrics themselves are not included) |
| `results/` | Result tables (`.md`, `.tex`) and figures (`.pdf`, `.png`) |
| `singback/`, `configs/`, `requirements.txt` | The evaluation code and its settings |
| `runs/demo/0caa6e1a_0_all.html` | A ready-made sing-along page for one test couplet: the melody on a staff, one tab per system, each lyric sung. Open it in a browser; it works offline |

## 1. Install

Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Rebuild the test couplets

The metrics compare each output with the melody of its couplet. The melodies come from public sources and are rebuilt locally (a few minutes, CPU only):

```bash
python -m singback.preprocessing.setup_data    # CMUdict + the Yu et al. (2021) lyrics-melody corpus, checksum-verified
python -m singback.preprocessing.build         # data/processed/couplets.jsonl
```

`build` prints `sha256 couplets.jsonl: b478c1021e4b169a391c44d91aaec66c37e8ac1859702ca48dfa59f4af575843`. A different value means a different set of couplets.

## 3. Recompute the metrics of each run

The runs in `outputs/` are:

| Run folder | System | How the musical constraints are enforced |
|---|---|---|
| `plain_test500` | Plain | not at all (unconstrained baseline) |
| `decoding_test500` | Decoding-time | rule checker inside beam search |
| `training_test500` | Training-time | constraint spec in the model input |
| `both_test500` | Both | spec in the input and rule checker |
| `notes_test500` | Note–lyric pair | implicitly: trained on raw note durations |
| `prompted_test500` | Prompted LLM | prompted Qwen3-8B baseline |
| `gold_test500` | Gold | the human-written lyrics (metrics only) |

Replace `<run>` below with one of these folder names.

Write the recomputed metrics to a separate folder so that the shipped files stay untouched:

```bash
python -m singback.evaluation.evaluate --gen outputs/<run>/gen.jsonl --out-dir check/<run>
```

Perplexity uses `openai-community/gpt2-large` (downloaded on first use, about 3 GB); add `--no-ppl` to skip it. The gold row is recomputed with:

```bash
python -m singback.evaluation.evaluate --gold --subset test500 --out-dir check/gold_test500
```

Each `check/<run>/metrics.json` should match `outputs/<run>/metrics.json`.

## 4. Rebuild the results table

```bash
python -m singback.analysis.tables --runs check/gold_test500 check/plain_test500 check/decoding_test500 \
    check/training_test500 check/both_test500 check/notes_test500 check/prompted_test500 \
    --out results/check_table
```

This writes `results/check_table.md` and `.tex`, to compare with the tables in `results/`.

Significance between two runs (paired bootstrap over couplets):

```bash
python -m singback.analysis.bootstrap --a outputs/<run_a> --b outputs/<run_b>
```

## 5. Run the demo
Sing-along demo page for a test couplet: the melody on a staff and each system's lyric sung to it, written to `runs/demo/` (without `--couplet-id`, a random `test500` couplet is picked):

```bash
python -m singback.demo.singalong --couplet-id <song_id>:<line_idx>
```

On Linux the singing voice needs the `espeak` system package; without it the page plays the melody only.

## Models

- Base model of our systems: `Qwen/Qwen3-0.6B-Base` with LoRA adapters.
- Prompted baseline: `Qwen/Qwen3-8B` (4-bit).
- Perplexity: `openai-community/gpt2-large`.

The LoRA adapters (one zip per adapter) can be downloaded from https://drive.google.com/drive/folders/1hKO9OiYrnykyZ9YGIPRHvSGkUkSqYBh9. They are not needed to check the evaluation.
