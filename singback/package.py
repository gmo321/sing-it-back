"""Build source.zip and output.zip for submission.

CLI: python -m singback.package [--which source|output|both]

Writes dist/source.zip and/or dist/output.zip (paths relative to project/) and prints the
file lists and sizes. Neither zip ever contains data or model weights:
- source.zip: the notebook, requirements.txt, pytest.ini, README.md and README.<username>,
  configs/, the singback/ Python files and the demo's HTML template (singback/**/*.html),
  and tests/ (with the small synthetic fixtures);
  every file must be under 5 MB, except the notebook (10 MB), whose saved output may embed
  the demo page;
- output.zip: the test500 runs in outputs/ (only metrics.json for gold runs), the result
  tables and figures in results/, README.md and the code (the same files as in
  source.zip: requirements.txt, configs/, singback/ .py files and the HTML template).
Both zips also hold one sing-along demo page, DEMO_PAGE (runs/demo/0caa6e1a_0_all.html), so
the notebook can show it. That page holds one couplet's gold lyric; the team decided
(2026-12-13) to ship this single page because the submission goes only to the instructors.
It is the only file from runs/, has its own size cap DEMO_MAX_BYTES, and is skipped (with a
note) if it has not been built. No other gold lyrics are shipped.
"""
from __future__ import annotations

import argparse
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path

from singback.config import project_root

MAX_BYTES = 5 * 1024 * 1024
# The notebook has a larger cap: its saved output may embed the demo page (about 8 MB).
NOTEBOOK = Path("project.ipynb")
NOTEBOOK_MAX_BYTES = 10 * 1024 * 1024
EXCLUDED_DIRS = {"data", "runs", "dist", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
EXCLUDED_SUFFIXES = {".npy", ".safetensors", ".bin", ".pt", ".zip"}
EXCLUDED_NAMES = {".DS_Store"}
RUN_FILES = ("gen.jsonl", "config.json", "metrics.json", "metrics_items.jsonl")
RESULT_SUFFIXES = (".md", ".tex", ".pdf", ".png")
# The one sing-along page shipped in both zips (couplet 0caa6e1a1c8ef98dfa77f84aedd3a8ab:0).
# It bypasses _keep (runs/ is excluded there) and has its own cap: the page embeds its audio.
DEMO_PAGE = Path("runs/demo/0caa6e1a_0_all.html")
DEMO_MAX_BYTES = 10 * 1024 * 1024
DEMO_BUILD_CMD = ("python -m singback.demo.singalong "
                  "--couplet-id 0caa6e1a1c8ef98dfa77f84aedd3a8ab:0 --no-open")


def _files(root: Path, pattern: str) -> Iterable[Path]:
    """Files under root matching a glob pattern, as paths relative to root."""
    return (p.relative_to(root) for p in root.glob(pattern) if p.is_file())


def _keep(root: Path, candidates: Iterable[Path]) -> list[Path]:
    """Drop excluded paths, sort, and raise ValueError for any file over its cap: 5 MB
    (MAX_BYTES), or 10 MB (NOTEBOOK_MAX_BYTES) for project.ipynb."""
    kept = set()
    for rel in candidates:
        if EXCLUDED_DIRS.intersection(rel.parts[:-1]) or rel.parts[0] in EXCLUDED_DIRS:
            continue
        if rel.suffix in EXCLUDED_SUFFIXES or rel.name in EXCLUDED_NAMES:
            continue
        kept.add(rel)
    too_big = sorted(rel.as_posix() for rel in kept
                     if (root / rel).stat().st_size > (NOTEBOOK_MAX_BYTES if rel == NOTEBOOK else MAX_BYTES))
    if too_big:
        raise ValueError(f"files over the size cap (5 MB; 10 MB for {NOTEBOOK.as_posix()}): "
                         f"{', '.join(too_big)}")
    return sorted(kept, key=lambda p: p.as_posix())


def _code_files(root: Path) -> list[Path]:
    """requirements.txt, configs/**, singback/**/*.py and singback/**/*.html (the demo page
    template): shared by both zips."""
    return [*_files(root, "requirements.txt"), *_files(root, "configs/**/*"),
            *_files(root, "singback/**/*.py"), *_files(root, "singback/**/*.html")]


def _with_demo_page(root: Path, kept: list[Path]) -> list[Path]:
    """Add DEMO_PAGE to an already-kept list if it exists, keeping the list sorted.

    The page bypasses _keep (it lives under the excluded runs/) and has its own cap:
    ValueError if it is over DEMO_MAX_BYTES.
    """
    if not (root / DEMO_PAGE).is_file():
        return kept
    if (root / DEMO_PAGE).stat().st_size > DEMO_MAX_BYTES:
        raise ValueError(f"demo page larger than {DEMO_MAX_BYTES // (1024 * 1024)} MB: "
                         f"{DEMO_PAGE.as_posix()}")
    return sorted([*kept, DEMO_PAGE], key=lambda p: p.as_posix())


def list_source_files(root: Path) -> list[Path]:
    """Relative paths of the files in source.zip, sorted (DEMO_PAGE included if built)."""
    candidates = [
        *_files(root, "project.ipynb"),
        *_files(root, "pytest.ini"),
        *_files(root, "README.*"),          # README.md and the README.<username> files
        *_code_files(root),
        *_files(root, "tests/**/*"),
    ]
    return _with_demo_page(root, _keep(root, candidates))


def list_output_files(root: Path) -> list[Path]:
    """Relative paths of the files in output.zip, sorted (DEMO_PAGE included if built)."""
    candidates = [*_files(root, "README.md"), *_code_files(root)]
    for run in sorted((root / "outputs").glob("*_test500")):
        if not run.is_dir():
            continue
        names = ("metrics.json",) if run.name.startswith("gold") else RUN_FILES
        candidates += [(run / n).relative_to(root) for n in names if (run / n).is_file()]
    for suffix in RESULT_SUFFIXES:
        candidates += _files(root, f"results/*{suffix}")
    return _with_demo_page(root, _keep(root, candidates))


def build_zip(root: Path, files: list[Path], zip_path: Path) -> None:
    """Write the files (relative to root) into zip_path, in sorted order."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(files, key=lambda p: p.as_posix()):
            zf.write(root / rel, rel.as_posix())


def _human(n: int) -> str:
    return f"{n / 1024:.1f} kB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.2f} MB"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build dist/source.zip and dist/output.zip")
    parser.add_argument("--which", choices=("source", "output", "both"), default="both")
    args = parser.parse_args(argv)

    root = project_root()
    jobs = {"source": list_source_files, "output": list_output_files}
    for name in ("source", "output"):
        if args.which not in (name, "both"):
            continue
        files = jobs[name](root)
        zip_path = root / "dist" / f"{name}.zip"
        build_zip(root, files, zip_path)
        print(f"{name}.zip: {len(files)} files")
        for rel in files:
            print(f"  {rel.as_posix():70s} {_human((root / rel).stat().st_size):>10s}")
        print(f"  -> {zip_path.relative_to(root).as_posix()} ({_human(zip_path.stat().st_size)})")
        if not (root / DEMO_PAGE).is_file():
            print(f"  note: demo page {DEMO_PAGE.as_posix()} not found, so it is not in {name}.zip; "
                  f"build it with: {DEMO_BUILD_CMD}")


if __name__ == "__main__":
    main()
