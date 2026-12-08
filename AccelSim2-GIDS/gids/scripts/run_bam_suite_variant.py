#!/usr/bin/env python3
"""Rerun rows of the BaM artifact suite with extra simulator settings.

Takes run_bam_artifact_suite.py's rows (same programs, arguments, profile and
device), adds `--gids-env KEY=VALUE` and/or `--config-overrides` to each
launch, and runs them into --results (one directory per row, verdict.json as
the suite writes it). Nothing under docs/ is written.

    scripts/run_bam_suite_variant.py --results results/<dir> --only cache_wave1_sm22 \\
        --gids-env GIDS_BAM_COMPAT_COUNT_ACCESSES=1

The first use (2026-10-09): the shim's own per-access 64-bit counter update
(GIDS_BAM_COMPAT_COUNT_ACCESSES, off by default) against the A100, where BaM's
statistics counters dominate the warm hit path.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import time

import run_bam_artifact_calibration_campaign as campaign
import run_bam_artifact_suite as suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--only", action="append", required=True, help="row-name prefix (repeatable)")
    parser.add_argument("--gids-env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--config-overrides", default=None, help="run_bam_benchmark.py --config-overrides")
    parser.add_argument("--device-profile", default=None, metavar="GPU:PRODUCT",
                        help="replace (or add) the rows' run_bam_benchmark.py --device-profile")
    parser.add_argument("--gpgpusim-config", default=None, type=Path,
                        help="replace (or add) the rows' --gpgpusim-config, e.g. the 108-SM A100 for the 22-SM rows")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=259200)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true", help="only collect the finished rows")
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= 32:
        parser.error("--jobs must be within 1..32 (host policy)")
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    plan = [r for r in suite.build_plan(results, args.timeout) if any(r["name"].startswith(p) for p in args.only)]
    if not plan:
        parser.error("no suite row matches --only")
    extra = []
    for kv in args.gids_env:
        extra += ["--gids-env", kv]
    if args.config_overrides:
        extra += ["--config-overrides", args.config_overrides]
    def put(cmd: list[str], option: str, value: str) -> None:
        sep = cmd.index("--")
        if option in cmd[:sep]:
            cmd[cmd.index(option) + 1] = value
        else:
            cmd[sep:sep] = [option, value]
    for r in plan:
        sep = r["command"].index("--")
        r["command"][sep:sep] = extra
        if args.device_profile:
            put(r["command"], "--device-profile", args.device_profile)
        if args.gpgpusim_config:
            put(r["command"], "--gpgpusim-config", str(args.gpgpusim_config.resolve()))
        r["variant"] = {"gids_env": args.gids_env, "config_overrides": args.config_overrides,
                        "device_profile": args.device_profile,
                        "gpgpusim_config": str(args.gpgpusim_config) if args.gpgpusim_config else None}
    (results / "variant_plan.json").write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    if not args.report:
        pending = [r for r in plan if not suite.is_done(r) and not campaign.in_progress(r)]
        print(f"plan: {len(plan)} rows, {len(pending)} to run, jobs={args.jobs}", flush=True)
        if args.dry_run:
            for r in pending:
                print("  ", r["name"], "->", " ".join(r["command"]))
            return 0
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for future in as_completed([pool.submit(suite.run_row, r, results) for r in pending]):
                outcome = future.result()
                print(f"{time.strftime('%H:%M:%S')} {outcome['name']}: {outcome['status']} "
                      f"wall={outcome['wall_seconds']}s", flush=True)
    rows = []
    for r in plan:
        out = Path(r["out_dir"])
        verdict = json.loads((out / "verdict.json").read_text()) if (out / "verdict.json").is_file() else {}
        summary = out / "raw/summary.csv"
        record = list(csv.DictReader(summary.open()))[0] if summary.is_file() else {}
        rows.append({"name": r["name"], "status": verdict.get("status"), "wall_seconds": verdict.get("wall_seconds"),
                     "tot_sim_cycles": record.get("tot_sim_cycles"), "comparison": verdict.get("comparison"),
                     "variant": r["variant"]})
        print(f"{r['name']:36s} {verdict.get('status')} cycles={record.get('tot_sim_cycles')}")
    (results / "variant_report.json").write_text(json.dumps({"rows": rows}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
