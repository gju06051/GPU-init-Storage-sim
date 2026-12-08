#!/usr/bin/env python3
"""Compare GIDS summary CSVs for exact simulated-result equivalence.

The default exclusions are deliberately narrow: host wall-clock measurements,
generated output paths, and the log-recovery marker.  Workload commands,
configuration values, simulator status, and every modeled statistic remain part
of the comparison.  ``runner_command`` ignores only its host-side output path,
timeout, resume, and summarize-only controls; modeled command arguments remain
exactly compared.

Examples:
  compare_summary_equivalence.py before.csv after.csv
  compare_summary_equivalence.py before.csv after.csv \
      --key-columns scenario,backend --ignore-column runner_hostname
  compare_summary_equivalence.py before.csv after.csv \
      --require-column sim_cycles,gids_global_sq_occupancy_entry_cycles
  compare_summary_equivalence.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import shlex
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


# Do not add modeled statistics to this list.  In particular, timeout/drain
# status, simulator cycles, commands, queue occupancy, and latency counters are
# intentionally compared even when they describe an unsuccessful run.
DEFAULT_IGNORED_COLUMNS = frozenset(
    {
        "runner_seconds",
        "seconds",
        "gpgpusim_host_timing",
        "summary_recovered_from_logs",
        "stdout",
        "stderr",
        "gpgpusim_result",
        "summary_csv",
        "step_dir",
        "output_path",
        "output_dir",
        "result_path",
        "result_dir",
        "gpgpusim_config_source",
        "gpgpusim_config_run",
        "core_granularity_profile_csv",
        "gids_storage_window_file",
    }
)
DEFAULT_IGNORED_PREFIXES = ("gpgpusim_host_timing_",)

# runner_command remains a compared configuration field.  Normalize only
# arguments that select host-side execution plumbing; all workload and modeled
# simulator arguments remain exact tokens in the comparison.
RUNNER_COMMAND_HOST_VALUE_OPTIONS = frozenset({"--out-dir", "--timeout"})
RUNNER_COMMAND_HOST_FLAGS = frozenset({"--summarize-only", "--resume"})

# Automatic matching is intentionally conservative.  If none of these fields
# uniquely identifies every row, the caller must specify --key-columns.
INFERRED_KEY_CANDIDATES = (
    ("row_key",),
    ("scenario",),
    ("breakdown_row",),
    ("direct_scenario",),
    ("case",),
    ("test",),
    ("name",),
    ("benchmark",),
    ("benchmark", "config_variant", "backend", "latency", "queue_limit"),
    ("benchmark", "backend", "latency", "queue_limit"),
)


class InputError(Exception):
    """Raised for malformed CSV input or an unsafe comparison request."""


@dataclass(frozen=True)
class CsvTable:
    path: Path
    columns: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Comparison:
    issues: tuple[str, ...]
    row_count: int
    compared_columns: tuple[str, ...]
    ignored_columns: tuple[str, ...]
    key_columns: tuple[str, ...]


def read_table(path: Path) -> CsvTable:
    if not path.is_file():
        raise InputError(f"CSV does not exist: {path}")

    try:
        with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.reader(csv_file)
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise InputError(f"CSV is empty: {path}") from exc

            columns = tuple(column.strip() for column in raw_header)
            if not columns or any(not column for column in columns):
                raise InputError(f"CSV has an empty header field: {path}")
            duplicate_columns = sorted(
                {column for column in columns if columns.count(column) > 1}
            )
            if duplicate_columns:
                raise InputError(
                    f"CSV has duplicate columns in {path}: "
                    + ", ".join(duplicate_columns)
                )

            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if not values:
                    continue
                if len(values) != len(columns):
                    raise InputError(
                        f"{path}:{line_number}: expected {len(columns)} fields, "
                        f"found {len(values)}"
                    )
                rows.append(dict(zip(columns, values)))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc

    if not rows:
        raise InputError(f"CSV has a header but no data rows: {path}")
    return CsvTable(path=path, columns=columns, rows=tuple(rows))


def split_column_args(values: list[str]) -> set[str]:
    columns: set[str] = set()
    for value in values:
        columns.update(part.strip() for part in value.split(",") if part.strip())
    return columns


def canonicalize_runner_command(value: str) -> str:
    if not value:
        return value

    try:
        arguments = shlex.split(value)
    except ValueError as exc:
        raise InputError(f"cannot parse runner_command: {exc}") from exc

    canonical: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in RUNNER_COMMAND_HOST_VALUE_OPTIONS:
            if index + 1 >= len(arguments):
                raise InputError(
                    f"runner_command option {argument!r} is missing its value"
                )
            index += 2
            continue
        if any(
            argument.startswith(f"{option}=")
            for option in RUNNER_COMMAND_HOST_VALUE_OPTIONS
        ):
            index += 1
            continue
        if argument in RUNNER_COMMAND_HOST_FLAGS:
            index += 1
            continue
        canonical.append(argument)
        index += 1
    return shlex.join(canonical)


def comparable_value(column: str, value: str) -> str:
    if column == "runner_command":
        return canonicalize_runner_command(value)
    return value


def key_is_usable(table: CsvTable, key_columns: tuple[str, ...]) -> bool:
    keys = [tuple(row[column] for column in key_columns) for row in table.rows]
    return all(all(value != "" for value in key) for key in keys) and len(keys) == len(
        set(keys)
    )


def choose_key_columns(
    baseline: CsvTable,
    candidate: CsvTable,
    comparable_columns: set[str],
    requested: tuple[str, ...] | None,
) -> tuple[str, ...]:
    if requested is not None:
        if not requested:
            raise InputError("--key-columns must name at least one column")
        missing = [
            column
            for column in requested
            if column not in baseline.columns or column not in candidate.columns
        ]
        if missing:
            raise InputError(
                "row-key columns are not present in both CSVs: " + ", ".join(missing)
            )
        if any(column not in comparable_columns for column in requested):
            raise InputError("row-key columns cannot be ignored")
        return requested

    if len(baseline.rows) == 1 and len(candidate.rows) == 1:
        return ()

    for key_columns in INFERRED_KEY_CANDIDATES:
        if not set(key_columns).issubset(comparable_columns):
            continue
        if key_is_usable(baseline, key_columns) and key_is_usable(
            candidate, key_columns
        ):
            return key_columns

    raise InputError(
        "cannot infer a unique row key for a multi-row comparison; pass "
        "--key-columns COL[,COL...]"
    )


def format_key(key_columns: tuple[str, ...], key: tuple[str, ...]) -> str:
    if not key_columns:
        return "<single row>"
    return ", ".join(f"{column}={value!r}" for column, value in zip(key_columns, key))


def index_rows(
    table: CsvTable, key_columns: tuple[str, ...]
) -> dict[tuple[str, ...], dict[str, str]]:
    if not key_columns:
        if len(table.rows) != 1:
            raise InputError(
                f"{table.path}: single-row matching requested for "
                f"{len(table.rows)} rows"
            )
        return {(): table.rows[0]}

    indexed: dict[tuple[str, ...], dict[str, str]] = {}
    for row_number, row in enumerate(table.rows, start=2):
        key = tuple(row[column] for column in key_columns)
        if any(value == "" for value in key):
            raise InputError(
                f"{table.path}:{row_number}: empty row-key component in "
                f"{format_key(key_columns, key)}"
            )
        if key in indexed:
            raise InputError(
                f"{table.path}:{row_number}: duplicate row key "
                f"{format_key(key_columns, key)}"
            )
        indexed[key] = row
    return indexed


def compare_tables(
    baseline: CsvTable,
    candidate: CsvTable,
    *,
    requested_keys: tuple[str, ...] | None = None,
    extra_ignored_columns: set[str] | None = None,
    extra_ignored_prefixes: tuple[str, ...] = (),
    required_columns: set[str] | None = None,
    use_default_ignores: bool = True,
) -> Comparison:
    baseline_columns = set(baseline.columns)
    candidate_columns = set(candidate.columns)
    all_columns = baseline_columns | candidate_columns

    ignored = set(DEFAULT_IGNORED_COLUMNS) if use_default_ignores else set()
    ignored.update(extra_ignored_columns or set())
    ignored_prefixes = (
        DEFAULT_IGNORED_PREFIXES if use_default_ignores else ()
    ) + extra_ignored_prefixes
    ignored.update(
        column
        for column in all_columns
        if any(column.startswith(prefix) for prefix in ignored_prefixes)
    )
    required = required_columns or set()
    required_ignored = required & ignored
    if required_ignored:
        raise InputError(
            "required columns cannot also be ignored: "
            + ", ".join(sorted(required_ignored))
        )
    baseline_required_missing = required - baseline_columns
    candidate_required_missing = required - candidate_columns
    if baseline_required_missing or candidate_required_missing:
        details = []
        if baseline_required_missing:
            details.append(
                "baseline missing " + ", ".join(sorted(baseline_required_missing))
            )
        if candidate_required_missing:
            details.append(
                "candidate missing " + ", ".join(sorted(candidate_required_missing))
            )
        raise InputError("required-column contract failed: " + "; ".join(details))

    comparable_baseline = baseline_columns - ignored
    comparable_candidate = candidate_columns - ignored
    common_comparable = comparable_baseline & comparable_candidate
    issues: list[str] = []

    missing_columns = sorted(comparable_baseline - comparable_candidate)
    extra_columns = sorted(comparable_candidate - comparable_baseline)
    if missing_columns:
        issues.append(
            "SCHEMA columns missing from candidate: " + ", ".join(missing_columns)
        )
    if extra_columns:
        issues.append("SCHEMA columns only in candidate: " + ", ".join(extra_columns))

    key_columns = choose_key_columns(
        baseline, candidate, common_comparable, requested_keys
    )
    baseline_rows = index_rows(baseline, key_columns)
    candidate_rows = index_rows(candidate, key_columns)

    baseline_keys = set(baseline_rows)
    candidate_keys = set(candidate_rows)
    for key in sorted(baseline_keys - candidate_keys):
        issues.append(f"ROWS missing from candidate: {format_key(key_columns, key)}")
    for key in sorted(candidate_keys - baseline_keys):
        issues.append(f"ROWS only in candidate: {format_key(key_columns, key)}")

    ordered_common_columns = tuple(
        column for column in baseline.columns if column in common_comparable
    )
    for key in sorted(baseline_keys & candidate_keys):
        baseline_row = baseline_rows[key]
        candidate_row = candidate_rows[key]
        for column in ordered_common_columns:
            baseline_value = comparable_value(column, baseline_row[column])
            candidate_value = comparable_value(column, candidate_row[column])
            if baseline_value != candidate_value:
                issues.append(
                    f"VALUE {format_key(key_columns, key)} column {column!r}: "
                    f"baseline={baseline_value!r}, "
                    f"candidate={candidate_value!r}"
                )

    return Comparison(
        issues=tuple(issues),
        row_count=len(baseline_keys & candidate_keys),
        compared_columns=ordered_common_columns,
        ignored_columns=tuple(sorted(ignored & all_columns)),
        key_columns=key_columns,
    )


def write_test_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_self_test() -> None:
    baseline_rows = [
        {
            "scenario": "a",
            "sim_cycles": "10",
            "gids_counter": "5",
            "note": "baseline note",
            "runner_seconds": "9.1",
            "summary_csv": "/old/a.csv",
            "gpgpusim_config_source": "/old/worktree/gpgpusim.config",
            "summary_recovered_from_logs": "0",
            "gpgpusim_host_timing_total_us": "8000000",
            "runner_command": (
                "python runner.py --backend bam --max-cycle 40 "
                "--out-dir /old/a --timeout=10 --summarize-only --resume"
            ),
        },
        {
            "scenario": "b",
            "sim_cycles": "20",
            "gids_counter": "7",
            "note": "same",
            "runner_seconds": "10.2",
            "summary_csv": "/old/b.csv",
            "gpgpusim_config_source": "/old/worktree/gpgpusim.config",
            "summary_recovered_from_logs": "0",
            "gpgpusim_host_timing_total_us": "9000000",
            "runner_command": (
                "python runner.py --backend swarmio --max-cycle=80 "
                "--out-dir=/old/b --timeout 20 --summarize-only"
            ),
        },
    ]
    equivalent_rows = [
        {
            **baseline_rows[1],
            "runner_seconds": "1.0",
            "summary_csv": "/new/b.csv",
            "gpgpusim_config_source": "/new/worktree/gpgpusim.config",
            "summary_recovered_from_logs": "1",
            "gpgpusim_host_timing_total_us": "700000",
            "runner_command": (
                "python runner.py --backend swarmio --max-cycle=80 "
                "--out-dir /new/b --timeout=200 --resume"
            ),
        },
        {
            **baseline_rows[0],
            "runner_seconds": "0.9",
            "summary_csv": "/new/a.csv",
            "gpgpusim_config_source": "/new/worktree/gpgpusim.config",
            "summary_recovered_from_logs": "1",
            "gpgpusim_host_timing_total_us": "600000",
            "runner_command": (
                "python runner.py --backend bam --max-cycle 40 "
                "--out-dir=/new/a --timeout 100"
            ),
        },
    ]

    with tempfile.TemporaryDirectory(prefix="gids-summary-equivalence-") as temp:
        root = Path(temp)
        baseline_path = root / "baseline.csv"
        candidate_path = root / "candidate.csv"
        write_test_csv(baseline_path, baseline_rows)
        write_test_csv(candidate_path, equivalent_rows)
        baseline = read_table(baseline_path)
        candidate = read_table(candidate_path)

        equivalent = compare_tables(
            baseline,
            candidate,
            requested_keys=("scenario",),
            extra_ignored_columns={"note"},
            required_columns={"sim_cycles", "gids_counter"},
        )
        assert not equivalent.issues, equivalent.issues

        changed_counter = [dict(row) for row in equivalent_rows]
        changed_counter[0]["gids_counter"] = "8"
        write_test_csv(candidate_path, changed_counter)
        counter_result = compare_tables(
            baseline,
            read_table(candidate_path),
            requested_keys=("scenario",),
            extra_ignored_columns={"note"},
        )
        assert any(issue.startswith("VALUE ") for issue in counter_result.issues)

        changed_modeled_argument = [dict(row) for row in equivalent_rows]
        changed_modeled_argument[0]["runner_command"] = changed_modeled_argument[0][
            "runner_command"
        ].replace("--max-cycle=80", "--max-cycle=81")
        write_test_csv(candidate_path, changed_modeled_argument)
        modeled_argument_result = compare_tables(
            baseline,
            read_table(candidate_path),
            requested_keys=("scenario",),
            extra_ignored_columns={"note"},
        )
        assert any(
            "column 'runner_command'" in issue
            for issue in modeled_argument_result.issues
        )

        changed_schema = [dict(row, new_modeled_counter="0") for row in equivalent_rows]
        write_test_csv(candidate_path, changed_schema)
        schema_result = compare_tables(
            baseline,
            read_table(candidate_path),
            requested_keys=("scenario",),
            extra_ignored_columns={"note"},
        )
        assert any(issue.startswith("SCHEMA ") for issue in schema_result.issues)

        changed_key = [dict(row) for row in equivalent_rows]
        changed_key[0]["scenario"] = "c"
        write_test_csv(candidate_path, changed_key)
        key_result = compare_tables(
            baseline,
            read_table(candidate_path),
            requested_keys=("scenario",),
            extra_ignored_columns={"note"},
        )
        assert any(issue.startswith("ROWS ") for issue in key_result.issues)

        missing_required = [
            {key: value for key, value in row.items() if key != "sim_cycles"}
            for row in equivalent_rows
        ]
        write_test_csv(candidate_path, missing_required)
        try:
            compare_tables(
                baseline,
                read_table(candidate_path),
                requested_keys=("scenario",),
                extra_ignored_columns={"note"},
                required_columns={"sim_cycles", "gids_counter"},
            )
        except InputError as exc:
            assert "required-column contract failed" in str(exc)
        else:
            raise AssertionError("missing required column was not rejected")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", nargs="?", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path)
    parser.add_argument(
        "--key-columns",
        help=(
            "Comma-separated columns forming a unique row key. Single-row "
            "files need no key; common keys are inferred conservatively."
        ),
    )
    parser.add_argument(
        "--ignore-column",
        action="append",
        default=[],
        metavar="COL[,COL...]",
        help="Additional exact column name(s) to ignore; may be repeated.",
    )
    parser.add_argument(
        "--ignore-prefix",
        action="append",
        default=[],
        metavar="PREFIX",
        help="Additional metadata column prefix to ignore; may be repeated.",
    )
    parser.add_argument(
        "--require-column",
        action="append",
        default=[],
        metavar="COL[,COL...]",
        help=(
            "Modeled column(s) that must be present in both CSVs; may be "
            "repeated. This prevents a reduced summary schema from passing "
            "without critical cycle/counter fields."
        ),
    )
    parser.add_argument(
        "--no-default-ignores",
        action="store_true",
        help="Compare host/run metadata too; only explicit --ignore options remain.",
    )
    parser.add_argument(
        "--max-diffs",
        type=int,
        default=50,
        help="Maximum differences to print (default: 50; 0 prints all).",
    )
    parser.add_argument(
        "--show-default-ignores",
        action="store_true",
        help="Print the built-in exact names and prefixes, then exit.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run the helper's in-memory regression cases, then exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.show_default_ignores:
        print("default ignored columns:")
        for column in sorted(DEFAULT_IGNORED_COLUMNS):
            print(f"  {column}")
        print("default ignored prefixes:")
        for prefix in DEFAULT_IGNORED_PREFIXES:
            print(f"  {prefix}*")
        return 0

    if args.self_test:
        try:
            run_self_test()
        except (AssertionError, InputError) as exc:
            print(f"FAIL: summary equivalence self-test: {exc}", file=sys.stderr)
            return 1
        print("PASS: summary equivalence self-test")
        return 0

    if args.baseline is None or args.candidate is None:
        print("error: baseline and candidate CSV paths are required", file=sys.stderr)
        return 2
    if args.max_diffs < 0:
        print("error: --max-diffs cannot be negative", file=sys.stderr)
        return 2

    requested_keys = None
    if args.key_columns is not None:
        requested_keys = tuple(
            column.strip() for column in args.key_columns.split(",") if column.strip()
        )
    extra_ignored = split_column_args(args.ignore_column)
    required_columns = split_column_args(args.require_column)
    extra_prefixes = tuple(prefix for prefix in args.ignore_prefix if prefix)

    try:
        baseline = read_table(args.baseline)
        candidate = read_table(args.candidate)
        unknown_ignored = extra_ignored - (
            set(baseline.columns) | set(candidate.columns)
        )
        if unknown_ignored:
            raise InputError(
                "explicitly ignored columns are absent from both CSVs: "
                + ", ".join(sorted(unknown_ignored))
            )
        result = compare_tables(
            baseline,
            candidate,
            requested_keys=requested_keys,
            extra_ignored_columns=extra_ignored,
            extra_ignored_prefixes=extra_prefixes,
            required_columns=required_columns,
            use_default_ignores=not args.no_default_ignores,
        )
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    key_description = (
        ",".join(result.key_columns) if result.key_columns else "<single row>"
    )
    if result.issues:
        limit = len(result.issues) if args.max_diffs == 0 else args.max_diffs
        print(
            f"FAIL: {len(result.issues)} difference(s); " f"row key={key_description}",
            file=sys.stderr,
        )
        for issue in result.issues[:limit]:
            print(f"  {issue}", file=sys.stderr)
        omitted = len(result.issues) - limit
        if omitted > 0:
            print(
                f"  ... {omitted} additional difference(s) omitted; "
                "use --max-diffs 0 to print all",
                file=sys.stderr,
            )
        return 1

    print(
        f"PASS: {result.row_count} row(s), "
        f"{len(result.compared_columns)} simulated/config column(s) equivalent; "
        f"row key={key_description}; ignored metadata columns="
        f"{len(result.ignored_columns)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
