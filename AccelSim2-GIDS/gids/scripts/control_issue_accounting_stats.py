#!/usr/bin/env python3
"""GIDS_CONTROL_ISSUE_ACCOUNTING evidence: parse the control-issue-debt
statistics from a simulator stdout log and compare two runs (`none`, the
default, vs `steal_slots`).

The shader statistics block (`shader_core_stats::print`, once per kernel end)
carries

    GIDS control issue accounting: control_issue_accounting=<none|steal_slots>
        control_issue_debt_added=<n> control_issue_slots_stolen=<n>
        control_issue_debt_outstanding=<n> control_issue_debt_max=<n>
        control_issue_debt_late=<n> control_issue_debt_wait_cycles=<n>
        control_issue_debt_expired=<n> control_issue_debt_unattributed=<n>
        control_issue_stolen_cores=<n>
    gids_control_issue_slots_stolen_by_core = <csv, one value per shader id>
    gids_control_issue_debt_max_by_core = <csv>
    Warp Occupancy Distribution:
    Stall:<n>	W0_Idle:<n>	W0_Scoreboard:<n>	W1:<n> ... W32:<n>
    gpgpu_scheduler_samples = <n>
    gpgpu_scheduler_issue_active_samples = <n>
    ...

and every GIDS partition echoes the same device-wide reduction next to its M2
and M3 knob lines (`gids_backend_t::print`), followed by its own share:

    GIDS control issue accounting partition N: control_issue_accounting=<...>
        ... partition_control_issue_debt_booked=<n>
        partition_control_issue_debt_unattributed=<n>

`control_issue_debt_added` counts the issue slots the backend's analytical
per-SM calendars charged to shader cores (one per control micro-op:
`gids_backend_t::issue_gids_micro_op`) under either mode; under
`steal_slots` they are queued on the core by ready cycle and
`control_issue_slots_stolen` counts the scheduler cycles that consumed one
instead of issuing a warp instruction (the missing category of the
issue-stall distribution: `samples = W0_Idle + W0_Scoreboard + Stall +
issue_active + stolen` per scheduler sample), `control_issue_debt_outstanding`
the slots still owed at the snapshot (0 under `none`, 0 whenever no warp is
active; `added = stolen + expired + outstanding` under `steal_slots`),
`control_issue_debt_expired` the slots a core could not lose to any warp --
booked while it had no active warp, or still owed when its last warp exited
(BaM's exit-time `release_page` under `GIDS_BAM_PAGE_PIN`, which the calendar
places after the exit) -- dropped instead of charging the next kernel on
that SM, `control_issue_debt_max` the largest
per-core queue depth, `control_issue_debt_late` the slots booked for a cycle
already past when they arrived (the analytical calendar can place a step
before the backend's current cycle; consumed at the next scheduler cycle),
`control_issue_debt_wait_cycles` the sum over stolen slots of (consumption
cycle - booked cycle), the queueing delay the real schedulers imposed on the
control work beyond the calendar's own serialization,
`control_issue_debt_unattributed` the micro-ops with no SM attribution
(partition-side fallback; never booked) and `control_issue_stolen_cores` the
cores that lost at least one slot.

Usage:
    control_issue_accounting_stats.py NONE_RUN_DIR STEAL_RUN_DIR [--out compare.json]

where each run dir is a run_bam_benchmark.py --out-dir or a
run_fixed_backend_matrix.py parent (the stdout log is found under raw/ and
tot_sim_cycles is read from raw/summary.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

ENV_NAME = "GIDS_CONTROL_ISSUE_ACCOUNTING"
ENV_DEFAULT = "none"  # the historical behaviour: the calendars are backend bookkeeping only
ENV_VALUES = ("none", "steal_slots")
# Field order of the shader evidence line; the partition echo appends the two partition_* fields.
CONTROL_FIELDS = ("control_issue_accounting", "control_issue_debt_added", "control_issue_slots_stolen",
                  "control_issue_debt_outstanding", "control_issue_debt_max", "control_issue_debt_late",
                  "control_issue_debt_wait_cycles", "control_issue_debt_expired",
                  "control_issue_debt_unattributed", "control_issue_stolen_cores")
PARTITION_FIELDS = ("partition_control_issue_debt_booked", "partition_control_issue_debt_unattributed")
SCHEDULER_FIELDS = ("gpgpu_scheduler_samples", "gpgpu_scheduler_active_warp_sum",
                    "gpgpu_scheduler_eligible_warp_sum", "gpgpu_scheduler_no_active_samples",
                    "gpgpu_scheduler_no_eligible_active_samples", "gpgpu_scheduler_issue_active_samples")

SHADER_LINE_RE = re.compile(r"^GIDS control issue accounting: (?P<body>.*?)\s*$", re.M)
PARTITION_LINE_RE = re.compile(r"^GIDS control issue accounting partition (?P<partition>\d+): (?P<body>.*?)\s*$",
                               re.M)
BY_CORE_RE = re.compile(r"^gids_control_issue_(?P<name>slots_stolen|debt_max)_by_core = (?P<csv>[0-9,]*)\s*$", re.M)
SCHEDULER_RE = re.compile(r"^(?P<name>gpgpu_scheduler_[a-z_]+) = (?P<value>\d+)\s*$", re.M)
# The issue-stall distribution printed right after the GIDS lines: Stall / W0_Idle / W0_Scoreboard / W1..Wn.
DISTRO_RE = re.compile(r"^Stall:(?P<stall>\d+)\tW0_Idle:(?P<idle>\d+)\tW0_Scoreboard:(?P<scoreboard>\d+)"
                       r"(?P<issued>(?:\tW\d+:\d+)*)\s*$", re.M)


def parse_fields(body: str, partition: bool) -> dict[str, int | str]:
    fields: dict[str, int | str] = {}
    for token in body.split():
        key, separator, value = token.partition("=")
        if not separator or key in fields:
            raise ValueError(f"malformed control-issue token: {token!r}")
        if key == "control_issue_accounting":
            if value not in ENV_VALUES:
                raise ValueError(f"unknown control_issue_accounting {value!r}")
            fields[key] = value
        else:
            fields[key] = int(value)
    wanted = CONTROL_FIELDS + (PARTITION_FIELDS if partition else ())
    missing = [name for name in wanted if name not in fields]
    if missing:
        raise ValueError(f"control-issue line lacks {missing}")
    return fields


def parse_csv_ints(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item != ""]


def parse_control_issue_stats(stdout: str) -> dict:
    """Last printed snapshot of every control-issue line; absent statistics stay empty."""
    shader: dict[str, int | str] = {}
    for match in SHADER_LINE_RE.finditer(stdout):
        shader = parse_fields(match.group("body"), partition=False)
    partitions: dict[int, dict[str, int | str]] = {}
    for match in PARTITION_LINE_RE.finditer(stdout):
        partitions[int(match.group("partition"))] = parse_fields(match.group("body"), partition=True)
    by_core: dict[str, list[int]] = {}
    for match in BY_CORE_RE.finditer(stdout):
        by_core[match.group("name")] = parse_csv_ints(match.group("csv"))
    scheduler: dict[str, int] = {}
    for match in SCHEDULER_RE.finditer(stdout):
        if match.group("name") in SCHEDULER_FIELDS:
            scheduler[match.group("name")] = int(match.group("value"))
    distro: dict[str, int] = {}
    for match in DISTRO_RE.finditer(stdout):
        issued = sum(int(item.split(":")[1]) for item in match.group("issued").split("\t") if item)
        distro = {"stall": int(match.group("stall")), "idle": int(match.group("idle")),
                  "scoreboard": int(match.group("scoreboard")), "issued_instructions": issued}
    return {"shader": shader, "partitions": partitions, "by_core": by_core, "scheduler": scheduler,
            "distro": distro}


def device_fields(fields: dict[str, int | str]) -> dict[str, int | str]:
    """The device-wide part of a partition echo (its own share stripped)."""
    return {name: value for name, value in fields.items() if name in CONTROL_FIELDS}


def check_invariants(stats: dict) -> list[str]:
    """Fail-closed contracts of one run's final snapshot (empty list = consistent)."""
    errors: list[str] = []
    shader = stats["shader"]
    if not shader:
        return ["missing_shader_control_issue_line"]
    steal = shader["control_issue_accounting"] == "steal_slots"
    if not steal:
        for field in ("control_issue_slots_stolen", "control_issue_debt_outstanding", "control_issue_debt_max",
                      "control_issue_debt_wait_cycles", "control_issue_debt_expired", "control_issue_stolen_cores"):
            if shader[field]:
                errors.append(f"steal_counter_without_steal_slots:{field}")
    else:
        if shader["control_issue_debt_added"] != shader["control_issue_slots_stolen"] + \
                shader["control_issue_debt_expired"] + shader["control_issue_debt_outstanding"]:
            errors.append("debt_added_ne_stolen_plus_expired_plus_outstanding")
        if shader["control_issue_slots_stolen"] and not shader["control_issue_debt_max"]:
            errors.append("stolen_slots_without_debt_max")
    # The final snapshot follows the last kernel: no warp is active, so nothing is owed.
    if shader["control_issue_debt_outstanding"]:
        errors.append("control_issue_not_drained:debt_outstanding")
    if shader["control_issue_debt_late"] > shader["control_issue_debt_added"]:
        errors.append("debt_late_exceeds_debt_added")
    if shader["control_issue_debt_wait_cycles"] and not shader["control_issue_slots_stolen"]:
        errors.append("wait_cycles_without_stolen_slots")
    if bool(shader["control_issue_stolen_cores"]) != bool(shader["control_issue_slots_stolen"]):
        errors.append("stolen_cores_disagree_with_slots_stolen")
    booked = 0
    unattributed = 0
    for partition, fields in sorted(stats["partitions"].items()):
        if device_fields(fields) != shader:
            errors.append(f"partition_echo_differs:{partition}")
        booked += fields["partition_control_issue_debt_booked"]
        unattributed += fields["partition_control_issue_debt_unattributed"]
    if stats["partitions"]:
        if booked != shader["control_issue_debt_added"]:
            errors.append("partition_booked_sum_ne_debt_added")
        if unattributed != shader["control_issue_debt_unattributed"]:
            errors.append("partition_unattributed_sum_ne_device_total")
    by_core = stats["by_core"]
    if by_core.get("slots_stolen"):
        if sum(by_core["slots_stolen"]) != shader["control_issue_slots_stolen"]:
            errors.append("by_core_stolen_sum_ne_device_total")
        if sum(1 for value in by_core["slots_stolen"] if value) != shader["control_issue_stolen_cores"]:
            errors.append("by_core_stolen_cores_ne_device_count")
    if by_core.get("debt_max"):
        if max(by_core["debt_max"], default=0) != shader["control_issue_debt_max"]:
            errors.append("by_core_debt_max_ne_device_max")
    scheduler = stats["scheduler"]
    distro = stats["distro"]
    if scheduler and distro and "gpgpu_scheduler_issue_active_samples" in scheduler:
        # Every scheduler sample is exactly one of: idle, scoreboard, pipeline stall, issue, stolen.
        buckets = distro["idle"] + distro["scoreboard"] + distro["stall"] + \
            scheduler["gpgpu_scheduler_issue_active_samples"] + shader["control_issue_slots_stolen"]
        if buckets != scheduler["gpgpu_scheduler_samples"]:
            errors.append("scheduler_samples_ne_stall_buckets_plus_issue_plus_stolen")
    return errors


def find_stdout_log(run_dir: Path) -> Path:
    logs = sorted((run_dir / "raw").rglob("stdout.log"))
    if len(logs) != 1:
        raise FileNotFoundError(f"expected one raw/**/stdout.log under {run_dir}, found {len(logs)}")
    return logs[0]


def read_summary_row(run_dir: Path) -> dict[str, str]:
    with (run_dir / "raw" / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"expected one summary row under {run_dir}, found {len(rows)}")
    return rows[0]


def describe_run(run_dir: Path) -> dict:
    stdout = find_stdout_log(run_dir).read_text(errors="replace")
    summary = read_summary_row(run_dir)
    stats = parse_control_issue_stats(stdout)
    shader = stats["shader"]
    scheduler = stats["scheduler"]
    samples = scheduler.get("gpgpu_scheduler_samples", 0)
    return {
        "run_dir": str(run_dir),
        "tot_sim_cycles": int(summary["tot_sim_cycles"]),
        "gids_total_accesses": int(summary.get("gids_total_accesses", 0) or 0),
        "gids_total_hits": int(summary.get("gids_total_hits", 0) or 0),
        "gids_total_misses": int(summary.get("gids_total_misses", 0) or 0),
        "control": dict(shader),
        "slots_stolen_by_core": list(stats["by_core"].get("slots_stolen", [])),
        "debt_max_by_core": list(stats["by_core"].get("debt_max", [])),
        "scheduler": dict(scheduler),
        "distro": dict(stats["distro"]),
        "stolen_slot_rate": (shader["control_issue_slots_stolen"] / samples) if samples and shader else None,
        "errors": check_invariants(stats),
    }


def compare_runs(none_dir: Path, steal_dir: Path) -> dict:
    none = describe_run(none_dir)
    steal = describe_run(steal_dir)
    none_control, steal_control = none["control"], steal["control"]
    errors = [f"none:{error}" for error in none["errors"]] + [f"steal_slots:{error}" for error in steal["errors"]]
    if none_control.get("control_issue_accounting") != "none":
        errors.append("none_run_mode_mismatch")
    if steal_control.get("control_issue_accounting") != "steal_slots":
        errors.append("steal_slots_run_mode_mismatch")
    none_cycles = none["tot_sim_cycles"]
    return {
        "schema_version": 1,
        "knob": ENV_NAME,
        "none": none,
        "steal_slots": steal,
        "steal_engaged": bool(steal_control.get("control_issue_slots_stolen", 0))
        and bool(steal_control.get("control_issue_stolen_cores", 0)),
        "same_access_count": none["gids_total_accesses"] == steal["gids_total_accesses"],
        "tot_sim_cycles_delta": steal["tot_sim_cycles"] - none_cycles,
        "tot_sim_cycles_ratio": (steal["tot_sim_cycles"] / none_cycles) if none_cycles else None,
        "debt_added_none": none_control.get("control_issue_debt_added", 0),
        "debt_added_steal_slots": steal_control.get("control_issue_debt_added", 0),
        "slots_stolen": steal_control.get("control_issue_slots_stolen", 0),
        "debt_outstanding": steal_control.get("control_issue_debt_outstanding", 0),
        "debt_max": steal_control.get("control_issue_debt_max", 0),
        "debt_late": steal_control.get("control_issue_debt_late", 0),
        "debt_wait_cycles": steal_control.get("control_issue_debt_wait_cycles", 0),
        "debt_wait_cycles_per_stolen_slot": (steal_control["control_issue_debt_wait_cycles"]
                                             / steal_control["control_issue_slots_stolen"])
        if steal_control.get("control_issue_slots_stolen") else None,
        "debt_expired": steal_control.get("control_issue_debt_expired", 0),
        "debt_unattributed": steal_control.get("control_issue_debt_unattributed", 0),
        "stolen_cores": steal_control.get("control_issue_stolen_cores", 0),
        "scheduler_issue_active_samples_delta":
        steal["scheduler"].get("gpgpu_scheduler_issue_active_samples", 0)
        - none["scheduler"].get("gpgpu_scheduler_issue_active_samples", 0),
        "scheduler_samples_delta":
        steal["scheduler"].get("gpgpu_scheduler_samples", 0) - none["scheduler"].get("gpgpu_scheduler_samples", 0),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("none_dir", type=Path)
    parser.add_argument("steal_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = compare_runs(args.none_dir, args.steal_dir)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
