"""Tests for the submission packaging (source.zip and output.zip)."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from singback import package
from singback.package import build_zip, list_output_files, list_source_files

TREE = [
    "project.ipynb", "requirements.txt", "README.md", "README.abc123",
    "singback/a.py", "singback/__pycache__/a.pyc",
    "tests/test_a.py", "tests/fixtures/x.jsonl",
    "data/raw/big.npy", "runs/r/gen.jsonl",
    "outputs/plain_test500/gen.jsonl", "outputs/plain_test500/metrics.json",
    "outputs/plain_dev200/gen.jsonl",
    "outputs/gold_test500/metrics.json", "outputs/gold_test500/metrics_items.jsonl",
    "results/final_table.md", "configs/default.yaml",
]


@pytest.fixture
def tree(tmp_path):
    for rel in TREE:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x\n")          # bytes, so Windows text mode does not turn it into x\r\n
    return tmp_path


def _names(paths):
    return [p.as_posix() for p in paths]


# --------------------------------------------------------------------------- #
# Worked example
# --------------------------------------------------------------------------- #
def test_source_files(tree):
    assert _names(list_source_files(tree)) == [
        "README.abc123", "README.md", "configs/default.yaml", "project.ipynb",
        "requirements.txt", "singback/a.py", "tests/fixtures/x.jsonl", "tests/test_a.py",
    ]


def test_source_files_include_pytest_ini_if_present(tree):
    (tree / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    assert "pytest.ini" in _names(list_source_files(tree))


def test_output_files(tree):
    assert _names(list_output_files(tree)) == [
        "README.md", "configs/default.yaml", "outputs/gold_test500/metrics.json",
        "outputs/plain_test500/gen.jsonl", "outputs/plain_test500/metrics.json",
        "requirements.txt", "results/final_table.md", "singback/a.py",
    ]


def test_demo_template_in_both_zips(tree):
    page = tree / "singback/demo/singalong.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(b"<html></html>\n")
    assert "singback/demo/singalong.html" in _names(list_source_files(tree))
    assert "singback/demo/singalong.html" in _names(list_output_files(tree))


def test_demo_page_in_both_zips(tree):
    page = tree / package.DEMO_PAGE
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(b"<html></html>\n")
    for lister in (list_source_files, list_output_files):
        names = _names(lister(tree))
        # the page is the only runs/ file (the fixture's runs/r/gen.jsonl stays out)
        assert [n for n in names if n.startswith("runs/")] == [package.DEMO_PAGE.as_posix()]
        assert names == sorted(names)


def test_demo_page_size_cap(tree):
    page = tree / package.DEMO_PAGE
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_bytes(b"x" * (6 * 1024 * 1024))         # over MAX_BYTES, under DEMO_MAX_BYTES
    for lister in (list_source_files, list_output_files):
        assert package.DEMO_PAGE.as_posix() in _names(lister(tree))
    page.write_bytes(b"x" * (11 * 1024 * 1024))
    for lister in (list_source_files, list_output_files):
        with pytest.raises(ValueError, match=package.DEMO_PAGE.as_posix()):
            lister(tree)


def test_notebook_size_cap(tree):
    nb = tree / package.NOTEBOOK
    nb.write_bytes(b"x" * (8 * 1024 * 1024))           # over MAX_BYTES, under NOTEBOOK_MAX_BYTES
    assert "project.ipynb" in _names(list_source_files(tree))
    nb.write_bytes(b"x" * (11 * 1024 * 1024))
    with pytest.raises(ValueError, match="project.ipynb"):
        list_source_files(tree)


def test_file_over_5mb_raises_naming_it(tree):
    (tree / "singback" / "huge.py").write_bytes(b"#" * (6 * 1024 * 1024))
    with pytest.raises(ValueError, match="singback/huge.py"):
        list_source_files(tree)


# --------------------------------------------------------------------------- #
# Exclusions
# --------------------------------------------------------------------------- #
def test_forbidden_files_never_listed(tree):
    for rel in ["singback/weights.safetensors", "tests/fixtures/m.bin", "configs/x.pt",
                "results/fig.npy", "outputs/plain_test500/extra.zip", "singback/.DS_Store",
                "tests/.pytest_cache/v/x", "tests/__pycache__/t.pyc"]:
        p = tree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n", encoding="utf-8")
    listed = _names(list_source_files(tree)) + _names(list_output_files(tree))
    assert not any(n.endswith((".safetensors", ".bin", ".pt", ".npy", ".zip", ".DS_Store")) for n in listed)
    assert not any("__pycache__" in n or ".pytest_cache" in n for n in listed)


def test_only_listed_run_files_and_result_types(tree):
    for rel in ["outputs/plain_test500/config.json", "outputs/plain_test500/metrics_items.jsonl",
                "outputs/plain_test500/notes.txt", "results/fig.png", "results/table.tex",
                "results/raw.csv", "outputs/gold_test500/config.json"]:
        (tree / rel).write_text("x\n", encoding="utf-8")
    names = _names(list_output_files(tree))
    assert "outputs/plain_test500/config.json" in names
    assert "outputs/plain_test500/metrics_items.jsonl" in names
    assert "outputs/plain_test500/notes.txt" not in names
    assert "results/fig.png" in names and "results/table.tex" in names
    assert "results/raw.csv" not in names
    assert "outputs/gold_test500/config.json" not in names


def test_big_file_outside_the_lists_is_ignored(tree):
    big = tree / "outputs" / "gold_all" / "metrics_items.jsonl"
    big.parent.mkdir(parents=True)
    big.write_bytes(b"x" * (6 * 1024 * 1024))
    assert "outputs/gold_all/metrics_items.jsonl" not in _names(list_output_files(tree))


def test_missing_optional_files_are_skipped(tmp_path):
    (tmp_path / "singback").mkdir()
    (tmp_path / "singback" / "a.py").write_text("x\n", encoding="utf-8")
    assert _names(list_source_files(tmp_path)) == ["singback/a.py"]
    assert _names(list_output_files(tmp_path)) == ["singback/a.py"]


# --------------------------------------------------------------------------- #
# Zips
# --------------------------------------------------------------------------- #
def test_built_zips_hold_nothing_forbidden(tree):
    for name, lister in (("source", list_source_files), ("output", list_output_files)):
        files = lister(tree)
        zip_path = tree / "dist" / f"{name}.zip"
        build_zip(tree, files, zip_path)
        names = zipfile.ZipFile(zip_path).namelist()
        assert names == sorted(names) == _names(files)
        assert not any(n.startswith(("data/", "runs/")) for n in names)
        assert not any(n.endswith((".npy", ".safetensors")) for n in names)
        assert zipfile.ZipFile(zip_path).read(names[0]) == b"x\n"


def test_cli_builds_both_zips(tree, monkeypatch, capsys):
    monkeypatch.setattr(package, "project_root", lambda: Path(tree))
    package.main(["--which", "both"])
    out = capsys.readouterr().out
    assert "source.zip: 8 files" in out and "output.zip: 8 files" in out
    assert (tree / "dist" / "source.zip").exists() and (tree / "dist" / "output.zip").exists()


def test_cli_source_only(tree, monkeypatch, capsys):
    monkeypatch.setattr(package, "project_root", lambda: Path(tree))
    package.main(["--which", "source"])
    assert (tree / "dist" / "source.zip").exists()
    assert not (tree / "dist" / "output.zip").exists()
