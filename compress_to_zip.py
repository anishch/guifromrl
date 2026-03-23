#!/usr/bin/env python3
"""Zip an entire directory tree into a .zip (default: this repo’s root)."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

DEFAULT_EXCLUDE_DIR_NAMES = frozenset({
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
})


def _is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _should_skip(rel: Path, exclude_dirs: frozenset[str]) -> bool:
    for part in rel.parts:
        if part in exclude_dirs:
            return True
        if part.endswith(".egg-info"):
            return True
    return False


def zip_entire_directory(
    src: Path,
    out: Path,
    *,
    exclude_dirs: frozenset[str],
) -> None:
    src = src.resolve()
    out = out.resolve()
    if not src.is_dir():
        raise NotADirectoryError(src)
    if _is_under(out, src):
        raise ValueError(
            f"Output {out} must not be inside source {src} (avoid zipping the archive into itself)."
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = src.name

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in src.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(src)
            if exclude_dirs and _should_skip(rel, exclude_dirs):
                continue
            arcname = f"{prefix}/{rel.as_posix()}"
            zf.write(path, arcname=arcname)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Zip a whole directory (e.g. cs234-final-project) into one .zip file.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=script_dir,
        help="Directory to archive (default: directory containing this script)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        metavar="ZIP",
        help=f"Output .zip path (default: parent of source / <dirname>.zip)",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Do not skip .git, venv, __pycache__, etc.",
    )
    args = parser.parse_args()

    src = args.source.expanduser().resolve()
    if args.output:
        out = args.output.expanduser().resolve()
    else:
        out = src.parent / f"{src.name}.zip"

    exclude = frozenset() if args.include_all else DEFAULT_EXCLUDE_DIR_NAMES

    try:
        zip_entire_directory(src, out, exclude_dirs=exclude)
    except (OSError, ValueError, NotADirectoryError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    print(out)


if __name__ == "__main__":
    main()
