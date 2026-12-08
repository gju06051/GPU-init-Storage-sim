#!/usr/bin/env python3
"""Check generated CSV headers and losslessly remove identical duplicates."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path


def collect_csvs(paths: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for path in paths:
        if path.is_dir():
            files.update(item for item in path.rglob("*.csv") if item.is_file())
        elif path.is_file():
            files.add(path)
        else:
            raise AssertionError(f"CSV path does not exist: {path}")
    return sorted(files)


def duplicate_positions(header: list[str]) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(header):
        positions[name].append(index)
    return {name: indexes for name, indexes in positions.items() if len(indexes) > 1}


def normalize_identical_duplicates(path: Path, rows: list[list[str]]) -> int:
    header = rows[0]
    duplicates = duplicate_positions(header)
    if not duplicates:
        return 0

    for row_number, row in enumerate(rows[1:], start=2):
        for name, indexes in duplicates.items():
            values = [row[index] if index < len(row) else None for index in indexes]
            if len(set(values)) != 1:
                raise AssertionError(
                    f"{path}:{row_number}: duplicate column {name!r} has "
                    f"conflicting values {values!r}"
                )

    retained_indexes: list[int] = []
    seen: set[str] = set()
    for index, name in enumerate(header):
        if name in seen:
            continue
        seen.add(name)
        retained_indexes.append(index)

    normalized = [
        [row[index] if index < len(row) else "" for index in retained_indexes]
        for row in rows
    ]
    mode = path.stat().st_mode
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temporary:
        writer = csv.writer(temporary, lineterminator="\n")
        writer.writerows(normalized)
        temporary_path = Path(temporary.name)
    os.chmod(temporary_path, mode)
    os.replace(temporary_path, path)
    return sum(len(indexes) - 1 for indexes in duplicates.values())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument(
        "--normalize-identical",
        action="store_true",
        help="remove duplicate columns only when every duplicate value agrees",
    )
    args = parser.parse_args()

    files = collect_csvs(args.paths)
    if not files:
        raise AssertionError("no CSV files found")

    normalized_files = 0
    removed_columns = 0
    failures: list[str] = []
    for path in files:
        with path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.reader(source))
        if not rows:
            continue
        duplicates = duplicate_positions(rows[0])
        if not duplicates:
            continue
        if not args.normalize_identical:
            failures.append(f"{path}: {', '.join(sorted(duplicates))}")
            continue
        removed = normalize_identical_duplicates(path, rows)
        normalized_files += 1
        removed_columns += removed

    if failures:
        raise AssertionError(
            "duplicate CSV headers detected:\n  " + "\n  ".join(failures)
        )

    # Re-open every file so normalization is covered by the same strict check.
    for path in files:
        with path.open(encoding="utf-8", newline="") as source:
            header = next(csv.reader(source), [])
        duplicates = duplicate_positions(header)
        if duplicates:
            raise AssertionError(f"{path}: duplicate headers remain: {duplicates}")

    print(
        "PASS: generated CSV headers are unique "
        f"(files={len(files)}, normalized={normalized_files}, "
        f"removed_columns={removed_columns})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
