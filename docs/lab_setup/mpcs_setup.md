# MPCS GPU setup: environment and data

Steps to set up the project on a MPCS Linux GPU machine over ssh: the Python environment, then the dataset download and build, including the sha256 check.

**Machine:** `secb1013-d11.csil.sfu.ca`, or any other machine in SFU's list under [**"soleboot Linux only, w/ Geforce RTX 4090 w/24GB GDDR memory"**](https://www.sfu.ca/fas/computing/support/csil/rdp-mpcs-workstations.html#:~:text=Geforce%20RTX%204090-,soleboot%20Linux%20only%2C%20w/%20Geforce%20RTX%204090,-secb1010%2Da%23%23.csil)

Use an RTX 4090 machine so that runs are comparable across the team.

## 0. Already set up? Start here

Use this once steps 1–6 have been done. The venv and the downloads live on SFU's shared home server, so this works from **any** CSIL GPU machine, not only the one you set up on.

```bash
ssh <your_id>@secb1013-d11.csil.sfu.ca
nvidia-smi                          # check that the GPU is free; if another user is using most of its memory, log into another machine
source ~/sfuhome/singback_env.sh    # sets WORK / REPO / HF_HOME, activates the venv, cd's into project/
cd "$REPO" && git pull && cd project     # get the latest code (check the branch: git branch --show-current)
sha256sum data/processed/couplets.jsonl  # must be b478c1021e4b169a391c44d91aaec66c37e8ac1859702ca48dfa59f4af575843
```

- If `singback_env.sh` prints **"venv missing"**, the temporary home was cleared. Redo step 4 (and step 5). Models download again on first use.
- No data on this machine yet? Run step 6.
- For anything long, start a `tmux` session first (`tmux new -s <name>`) and run it inside. Detach with `Ctrl+B`, then `D`; come back with `tmux attach -t <name>` (only from the **same machine**).
- `requirements.txt` changed since the last setup? With the venv active, run `pip install --no-cache-dir -r requirements.txt` again.
- The warning `You are sending unauthenticated requests to the HF Hub` is harmless.

## The storage rule, and the two layouts

SFU's note: **save everything in `~/sfuhome` (`/home/<your_id>/sfuhome/`). Treat plain `~` (`/home/<your_id>`) as temporary.**

The repo always goes in `~/sfuhome`. The big files may not fit there:

| What | Size |
|---|---|
| The repo | small |
| The venv (torch with CUDA) | ~6 GB |
| The data (`project/data/`) | ~0.5 GB |
| Models, downloaded on first use: `Qwen3-0.6B-Base` (~1.2 GB), `gpt2-large` for perplexity (~3 GB) | ~4 GB |
| **Total** | **~11 GB** |

So there are two layouts. Step 2 checks the space and you pick one. Every command after that is the same for both, because the location is held in one variable, `WORK`.

| Layout | Repo | venv + model downloads (`WORK`) | Use when |
|---|---|---|---|
| **A: all in sfuhome** | `~/sfuhome/...` | `~/sfuhome/singback_work` | `~/sfuhome` has **≥ 12 GB** free |
| **B: split** | `~/sfuhome/...` | `~/singback_work` (temporary) | `~/sfuhome` has less than 12 GB free |

With layout B, the venv and the downloaded models can disappear at any time. Nothing is lost: the code is in `~/sfuhome` and on GitHub, and step 4 rebuilds the rest (about 10 minutes plus re-downloading). `singback_env.sh` (step 4) warns you when that has happened.

---

## 1. Check the machine

```bash
hostname
nvidia-smi                 # must list an NVIDIA GeForce RTX 4090
python3 --version          # needs 3.11 or newer
ls /usr/bin/python3*       # look for python3.11 / python3.12 if the default is older
git --version
```

- Look at the process list at the bottom of `nvidia-smi`. If someone else is already using most of the GPU memory, log into another machine.
- If Python is older than 3.11, use `python3.11` or `python3.12` instead of `python3` in step 4.

## 2. Check the space and pick a layout

```bash
ls -ld ~/sfuhome                 # must exist
df -h ~/sfuhome                  # free space on the persistent storage
quota -s 2>/dev/null             # your personal quota, if the system reports one
df -h ~                          # free space on the temporary home
```

`df` shows the whole disk. If `quota -s` prints a smaller limit for you, that limit is what counts.

Then set `WORK` for the layout you picked. Copy **one** of these two blocks:

```bash
# Layout A: ~/sfuhome has >= 12 GB free
export WORK=~/sfuhome/singback_work
```
```bash
# Layout B: ~/sfuhome is too small; venv + downloads go to the temporary home
export WORK=~/singback_work
```

Then, for both layouts:

```bash
mkdir -p "$WORK"
df -h "$WORK"                    # confirm there is enough free space here
```

## 3. Get the code (always in `~/sfuhome`)

```bash
cd ~/sfuhome
git clone https://github.sfu.ca/gma89/nlpclass-1261-g-BigDataSmallTalk.git
cd nlpclass-1261-g-BigDataSmallTalk
git checkout main                  # or your own working branch
git log --oneline -1
export REPO=~/sfuhome/nlpclass-1261-g-BigDataSmallTalk
```

`git clone` over HTTPS asks for a username and password. Use a GitHub personal access token as the password; your normal account password won't work.

## 4. Create the venv, install, and save the environment

```bash
python3 -m venv "$WORK/venv"                    # or python3.12 -m venv ... (see step 1)
source "$WORK/venv/bin/activate"
python -m pip install --upgrade pip
cd "$REPO/project"
pip install --no-cache-dir -r requirements.txt  # several minutes; --no-cache-dir keeps ~6 GB of pip cache off your disk
export HF_HOME="$WORK/hf_cache"                 # model downloads go here
```

Save the environment in a small file **in `~/sfuhome`**, so it survives even with layout B:

```bash
cat > ~/sfuhome/singback_env.sh <<EOF
export WORK="$WORK"
export REPO="$REPO"
export HF_HOME="\$WORK/hf_cache"
if [ ! -x "\$WORK/venv/bin/python" ]; then
    echo "venv missing in \$WORK (the temporary home was probably cleared): redo step 4 of shared_setup.md"
else
    source "\$WORK/venv/bin/activate"
fi
cd "\$REPO/project"
EOF
```

**In every new ssh session, run `source ~/sfuhome/singback_env.sh` first.**

## 5. Check the install

```bash
python -c "import sys, torch, transformers, peft; print(sys.version.split()[0], torch.__version__, transformers.__version__, peft.__version__)"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

- The pinned versions are transformers 5.23.0 and peft 0.21.3.
- The second line must start with `True` and name the RTX 4090. If it says `False`, the PyTorch build doesn't match the machine's NVIDIA driver: note the output and the "CUDA Version" at the top of `nvidia-smi`.

## 6. Data: download, build, and check the sha256 (once per machine, CPU)

Run this in a session where the environment is loaded (`source ~/sfuhome/singback_env.sh`). It is safe to re-run: anything already present and verified is skipped.

```bash
python -m singback.preprocessing.setup_data   # CMUdict + a sparse checkout of the Yu et al. repo into data/raw/ (needs git)
python -m singback.preprocessing.build        # data/processed/couplets.jsonl + manifest.json (a few minutes)
sha256sum data/processed/couplets.jsonl
```

- `setup_data` downloads from the original public sources and checks them itself: the sha256 of `cmudict.dict`, and the pinned commit of the Yu et al. repo.
- The data goes in `project/data/` (gitignored). If `~/sfuhome` is short on space, run `export SINGBACK_DATA_DIR=$WORK/data` before both commands, and in every later session (add it to `~/sfuhome/singback_env.sh`).
- **Check** the numbers that `build` prints: `couplets: 25756`, `test: 2102`, `test500: 500`, `dev200: 200`, and
  `sha256 couplets.jsonl: b478c1021e4b169a391c44d91aaec66c37e8ac1859702ca48dfa59f4af575843`
  (the `sha256sum` line must show the same value).
  **If the sha256 differs, stop** and tell the team: the machine would be working on different couplets from everyone else.
- Optional: `python -m pytest -q` (CPU, about 30 seconds) should pass with no data-related skips.

Verified on 2026-11-25 on an RTX 4090 CSIL machine: sha256 matched.
