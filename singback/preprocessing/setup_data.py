"""Download the raw data (CMUdict and part of the Yu et al. dataset) into data/raw/.

Run from the project/ folder:

    python -m singback.preprocessing.setup_data [--config PATH] [--full-repo]

The script is safe to re-run: anything already present and verified is skipped.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from singback.config import cmudict_path, data_dir, load_config, yu_dir
from singback.constants import CMUDICT_SHA256, CMUDICT_URL, YU_COMMIT, YU_REPO_URL
from singback.utils import get_logger, sha256_file

log = get_logger("singback.setup_data")

SENTENCE_DIR = "Sentence_Parsing"
WORD_DIR = "Sentence_and_Word_Parsing"
LIST_FILE = "listSongID.txt"
EXPECTED_COUNTS = {SENTENCE_DIR: 7574, WORD_DIR: 7489}

# Patterns for the sparse checkout (relative to the repo root).
SPARSE_PATTERNS = [
    f"/lmd-full_MIDI_dataset/{SENTENCE_DIR}/",
    f"/lmd-full_MIDI_dataset/{WORD_DIR}/",
    f"/lmd-full_MIDI_dataset/{LIST_FILE}",
]


# --------------------------------------------------------------------------- #
# CMUdict
# --------------------------------------------------------------------------- #
def setup_cmudict(cfg: dict) -> Path:
    """Make sure cmudict.dict exists with the pinned hash; return its path."""
    path = cmudict_path(cfg)
    if path.exists() and sha256_file(path) == CMUDICT_SHA256:
        log.info("cmudict: already present  %s", path)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    # Temporary file in the same folder, so the final rename stays on one filesystem.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="cmudict_", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        log.info("cmudict: downloading %s", CMUDICT_URL)
        urllib.request.urlretrieve(CMUDICT_URL, tmp)
        got = sha256_file(tmp)
        if got != CMUDICT_SHA256:
            raise RuntimeError(
                f"cmudict.dict sha256 mismatch: expected {CMUDICT_SHA256}, got {got}"
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)  # no-op after a successful rename
    log.info("cmudict: downloaded and verified  %s", path)
    return path


# --------------------------------------------------------------------------- #
# Yu et al. dataset
# --------------------------------------------------------------------------- #
def _git(*args: str) -> str:
    """Run one git command (argument list, no shell) and return its stdout."""
    result = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return result.stdout


def _count_npy(folder: Path) -> int:
    """Count .npy files under a folder. The files are only counted, never opened."""
    return sum(1 for _ in folder.rglob("*.npy"))


def _verify_counts(yu: Path) -> dict[str, int]:
    """Count the .npy files; raise if a folder is empty, warn if a count is unexpected."""
    counts = {name: _count_npy(yu / name) for name in (SENTENCE_DIR, WORD_DIR)}
    for name, n in counts.items():
        if n == 0:
            raise RuntimeError(f"{yu / name}: no .npy files found after checkout")
        if n != EXPECTED_COUNTS[name]:
            log.warning("%s: found %d .npy files, expected %d", name, n, EXPECTED_COUNTS[name])
    return counts


def _already_present(repo: Path, yu: Path) -> bool:
    """True if repo is checked out at the pinned commit and both folders exist."""
    if not (repo / ".git").exists():
        return False
    try:
        head = _git("-C", str(repo), "rev-parse", "HEAD").strip()
    except subprocess.CalledProcessError:
        return False
    return head == YU_COMMIT and (yu / SENTENCE_DIR).is_dir() and (yu / WORD_DIR).is_dir()


def _fetch_checkout(repo: Path, sparse: bool) -> None:
    """Init the repo, fetch the pinned commit (sparse or full shallow) and check it out."""
    r = str(repo)
    _git("init", r)
    if "origin" not in _git("-C", r, "remote").split():
        _git("-C", r, "remote", "add", "origin", YU_REPO_URL)
    if sparse:
        _git("-C", r, "sparse-checkout", "init", "--no-cone")
        _git("-C", r, "sparse-checkout", "set", *SPARSE_PATTERNS)
        _git("-C", r, "fetch", "--depth", "1", "--filter=blob:none", "origin", YU_COMMIT)
    else:
        _git("-C", r, "fetch", "--depth", "1", "origin", YU_COMMIT)
    _git("-C", r, "checkout", "FETCH_HEAD")


def setup_yu(cfg: dict, full_repo: bool = False) -> Path:
    """Make sure the needed part of the Yu et al. repo is checked out; return yu_dir(cfg)."""
    repo = data_dir(cfg) / "raw" / "yu2021"
    yu = yu_dir(cfg)

    if _already_present(repo, yu):
        counts = _verify_counts(yu)
        log.info(
            "yu2021: already present   %s  (%s %d, %s %d)",
            yu, SENTENCE_DIR, counts[SENTENCE_DIR], WORD_DIR, counts[WORD_DIR],
        )
        return yu

    if shutil.which("git") is None:
        raise RuntimeError("git was not found. Install git (2.25 or newer) and try again.")

    repo.parent.mkdir(parents=True, exist_ok=True)
    used_sparse = False
    if not full_repo:
        try:
            log.info("yu2021: sparse checkout of the pinned commit %s", YU_COMMIT)
            _fetch_checkout(repo, sparse=True)
            used_sparse = True
        except subprocess.CalledProcessError as err:
            log.warning(
                "yu2021: sparse checkout failed (%s); falling back to a full shallow fetch (~2.4 GB)",
                (err.stderr or "").strip() or err,
            )
    if not used_sparse:
        if repo.exists():
            shutil.rmtree(repo)  # remove the partial folder
        log.info("yu2021: full shallow fetch of the pinned commit %s", YU_COMMIT)
        _fetch_checkout(repo, sparse=False)

    counts = _verify_counts(yu)
    log.info(
        "yu2021: ready (%s)  %s  (%s %d, %s %d)",
        "sparse checkout" if used_sparse else "full shallow fetch",
        yu, SENTENCE_DIR, counts[SENTENCE_DIR], WORD_DIR, counts[WORD_DIR],
    )
    return yu


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CMUdict and the Yu et al. data.")
    parser.add_argument("--config", default=None, help="path to a config YAML (default: configs/default.yaml)")
    parser.add_argument("--full-repo", action="store_true",
                        help="skip the sparse checkout and fetch the whole repo (slow, ~2.4 GB)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cmu = setup_cmudict(cfg)
    yu = setup_yu(cfg, full_repo=args.full_repo)

    print(f"cmudict: {cmu}")
    print(f"yu2021:  {yu}  ({SENTENCE_DIR} {_count_npy(yu / SENTENCE_DIR)}, "
          f"{WORD_DIR} {_count_npy(yu / WORD_DIR)})")


if __name__ == "__main__":
    main()
