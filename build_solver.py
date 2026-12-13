"""Assemble single-file solver.py from modular src/*.py slices (byte-exact).

Usage:
    python build_solver.py          # rebuild solver.py from src/*.py
    python build_solver.py --check  # verify solver.py matches src/*.py byte-for-byte
"""
from __future__ import annotations

import argparse
import hashlib
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
OUT_FILE = ROOT / "solver.py"


def assemble() -> tuple[bytes, list[tuple[str, int]]]:
    parts = sorted(SRC_DIR.glob("[0-9][0-9]_*.py"))
    if not parts:
        raise FileNotFoundError(f"No modular source files found in {SRC_DIR}")
    chunks: list[bytes] = []
    manifest: list[tuple[str, int]] = []
    for p in parts:
        raw = p.read_bytes()
        chunks.append(raw)
        manifest.append((p.name, len(raw.splitlines())))
    return b"".join(chunks), manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble or verify single-file solver.py from src/*.py modules.")
    parser.add_argument("--check", action="store_true", help="Verify solver.py matches src/*.py byte-for-byte without writing.")
    args = parser.parse_args(argv)

    try:
        built, manifest = assemble()
    except (FileNotFoundError, OSError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    built_sha = hashlib.sha256(built).hexdigest().upper()
    total_lines = len(built.splitlines())

    if args.check:
        if not OUT_FILE.exists():
            print(f"[FAIL] {OUT_FILE.name} does not exist", file=sys.stderr)
            return 1
        try:
            cur = OUT_FILE.read_bytes()
        except OSError as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 1
        cur_sha = hashlib.sha256(cur).hexdigest().upper()
        if cur != built:
            print(f"[FAIL] {OUT_FILE.name} differs from src/*.py!", file=sys.stderr)
            print(f"  expected sha256: {built_sha}", file=sys.stderr)
            print(f"  current  sha256: {cur_sha}", file=sys.stderr)
            return 1
        print(f"[OK] {OUT_FILE.name} matches {len(manifest)} src/ modules byte-for-byte")
        print(f"     {total_lines:,} lines | {len(built):,} bytes | sha256={built_sha}")
        return 0

    try:
        compile(built.decode("utf-8"), str(OUT_FILE), "exec")
        OUT_FILE.write_bytes(built)
        py_compile.compile(str(OUT_FILE), doraise=True)
    except (UnicodeDecodeError, SyntaxError, py_compile.PyCompileError, OSError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    print(f"[BUILT] {OUT_FILE.name} from {len(manifest)} src/ modules:")
    for name, nlines in manifest:
        print(f"  - src/{name:36s} ({nlines:4d} lines)")
    print(f"Total: {total_lines:,} lines | {len(built):,} bytes | sha256={built_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
