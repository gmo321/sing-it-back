"""Tests for singback.preprocessing.setup_data."""
from __future__ import annotations

import hashlib
import subprocess
import urllib.request
from pathlib import Path

import pytest

from singback.config import cmudict_path, yu_dir
from singback.preprocessing import setup_data
from singback.preprocessing.setup_data import setup_cmudict, setup_yu


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """A config whose data folder is a temporary folder."""
    monkeypatch.setenv("SINGBACK_DATA_DIR", str(tmp_path / "data"))
    return {"paths": {"data_dir": str(tmp_path / "data"), "runs_dir": str(tmp_path / "runs")}}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fake_urlretrieve(content: bytes):
    def fake(url, filename=None, *args, **kwargs):
        Path(filename).write_bytes(content)
        return str(filename), None
    return fake


def _no_download(*args, **kwargs):
    raise AssertionError("a download was attempted but the file was already present")


# --------------------------------------------------------------------------- #
# CMUdict
# --------------------------------------------------------------------------- #
def test_cmudict_wrong_hash_raises_and_leaves_no_file(cfg, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve(b"wrong"))
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        setup_cmudict(cfg)
    assert not cmudict_path(cfg).exists()
    # the temporary file is cleaned up too
    assert list(cmudict_path(cfg).parent.iterdir()) == []


def test_cmudict_existing_file_with_matching_hash_is_not_downloaded(cfg, monkeypatch):
    path = cmudict_path(cfg)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"small test file")
    monkeypatch.setattr(setup_data, "CMUDICT_SHA256", _sha(b"small test file"))
    monkeypatch.setattr(urllib.request, "urlretrieve", _no_download)
    assert setup_cmudict(cfg) == path
    assert path.read_bytes() == b"small test file"


def test_cmudict_download_with_matching_hash_is_kept(cfg, monkeypatch):
    content = b"a b c\n"
    monkeypatch.setattr(setup_data, "CMUDICT_SHA256", _sha(content))
    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_urlretrieve(content))
    path = setup_cmudict(cfg)
    assert path.read_bytes() == content
    assert [p.name for p in path.parent.iterdir()] == ["cmudict.dict"]  # no temp file left


# --------------------------------------------------------------------------- #
# Yu et al. dataset (git is replaced by a recorder)
# --------------------------------------------------------------------------- #
class FakeGit:
    """Stands in for subprocess.run. Records each git command and creates the folders on checkout."""

    def __init__(self, yu: Path, head: str = "", fail_on: str | None = None, n_files: int = 2):
        self.yu, self.head, self.fail_on, self.n_files = yu, head, fail_on, n_files
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "git" and isinstance(cmd, list)  # argument list, never a shell string
        assert not kwargs.get("shell")
        self.calls.append(cmd)
        if self.fail_on and self.fail_on in cmd:
            raise subprocess.CalledProcessError(128, cmd, stderr="filter not supported")
        out = ""
        if "rev-parse" in cmd:
            out = self.head
        elif "checkout" in cmd:
            for name in (setup_data.SENTENCE_DIR, setup_data.WORD_DIR):
                (self.yu / name).mkdir(parents=True, exist_ok=True)
                for i in range(self.n_files):
                    (self.yu / name / f"{i}.npy").write_bytes(b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    def has(self, *words: str) -> bool:
        return any(all(w in c for w in words) for c in self.calls)


@pytest.fixture
def git_present(monkeypatch):
    monkeypatch.setattr(setup_data.shutil, "which", lambda name: "/usr/bin/git")


def test_yu_sparse_path_runs_expected_commands(cfg, git_present, monkeypatch):
    fake = FakeGit(yu_dir(cfg))
    monkeypatch.setattr(subprocess, "run", fake)
    assert setup_yu(cfg) == yu_dir(cfg)
    assert fake.has("init")
    assert fake.has("remote", "add", "origin", setup_data.YU_REPO_URL)
    assert fake.has("sparse-checkout", "init", "--no-cone")
    assert fake.has("sparse-checkout", "set", *setup_data.SPARSE_PATTERNS)
    assert fake.has("fetch", "--depth", "1", "--filter=blob:none", "origin", setup_data.YU_COMMIT)
    assert fake.has("checkout", "FETCH_HEAD")


def test_yu_falls_back_to_full_fetch_when_sparse_fails(cfg, git_present, monkeypatch):
    fake = FakeGit(yu_dir(cfg), fail_on="--filter=blob:none")
    monkeypatch.setattr(subprocess, "run", fake)
    assert setup_yu(cfg) == yu_dir(cfg)
    last_init = max(i for i, c in enumerate(fake.calls) if "init" in c and "sparse-checkout" not in c)
    after = fake.calls[last_init:]  # the commands of the full fetch
    assert any("fetch" in c and "--filter=blob:none" not in c for c in after)
    assert not any("sparse-checkout" in c for c in after)
    assert any("checkout" in c and "FETCH_HEAD" in c for c in after)


def test_yu_full_repo_flag_skips_sparse_checkout(cfg, git_present, monkeypatch):
    fake = FakeGit(yu_dir(cfg))
    monkeypatch.setattr(subprocess, "run", fake)
    setup_yu(cfg, full_repo=True)
    assert not fake.has("sparse-checkout")
    assert not fake.has("--filter=blob:none")
    assert fake.has("fetch", "--depth", "1", "origin", setup_data.YU_COMMIT)


def test_yu_already_present_does_nothing(cfg, git_present, monkeypatch):
    yu = yu_dir(cfg)
    (yu.parent / ".git").mkdir(parents=True)
    for name in (setup_data.SENTENCE_DIR, setup_data.WORD_DIR):
        (yu / name).mkdir(parents=True)
        (yu / name / "0.npy").write_bytes(b"")
    fake = FakeGit(yu, head=setup_data.YU_COMMIT + "\n")
    monkeypatch.setattr(subprocess, "run", fake)
    assert setup_yu(cfg) == yu
    assert not fake.has("fetch") and not fake.has("init")


def test_yu_empty_folders_raise(cfg, git_present, monkeypatch):
    fake = FakeGit(yu_dir(cfg), n_files=0)
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="no .npy files"):
        setup_yu(cfg)


def test_yu_unexpected_counts_only_warn(cfg, git_present, monkeypatch):
    fake = FakeGit(yu_dir(cfg), n_files=3)  # 3 files instead of 7574 / 7489: a warning, not an error
    monkeypatch.setattr(subprocess, "run", fake)
    seen = []
    monkeypatch.setattr(setup_data.log, "warning", lambda msg, *a: seen.append(msg % a))
    assert setup_yu(cfg) == yu_dir(cfg)
    assert any("expected 7574" in m for m in seen) and any("expected 7489" in m for m in seen)


def test_yu_missing_git_gives_clear_error(cfg, monkeypatch):
    monkeypatch.setattr(setup_data.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="git was not found"):
        setup_yu(cfg)


def test_setup_data_never_loads_npy_files():
    source = Path(setup_data.__file__).read_text(encoding="utf-8")
    assert "allow_pickle" not in source and "np.load" not in source
