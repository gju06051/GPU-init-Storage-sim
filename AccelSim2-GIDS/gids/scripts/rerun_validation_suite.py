#!/usr/bin/env python3
"""Rerun the BaM-program rows of the A100 validation on the current simulator and configs.

The validation (gpu_emulator/a100/analyze_validation.py) takes its 108-SM BaM-program rows from three runs:
the device-profile rows of results/bam_artifact_suite_20261006 (their launch logs hold the commands) and
results/validation_suite108_{func,sm22}_20261009 (variant_plan.json). This repeats the same commands, only
with --out-dir under results/validation_suite108_{artifact,func,sm22}_<label>/<row>, so that the current
build and canonical configs replace the dated ones row for row. --gids-env adds GIDS_* settings to every row
(GIDS_BAM_STAT_ATOMICS=0: BaM's statistics counters off, as the performance comparisons run them);
--gpgpu-build and --config-overrides point every row at another build or add config lines.

    scripts/rerun_validation_suite.py --label v108calibns_20261011 --gids-env GIDS_BAM_STAT_ATOMICS=0 [--jobs 10]

A row whose verdict.json exists is skipped; each row's launch log goes next to its directory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shlex
import subprocess
import time

GIDS = Path(__file__).resolve().parent.parent
RESULTS = GIDS / "results"
ARTIFACT_ROWS = ("block_optane_ssd1_t16384", "block_samsung_ssd1_t16384", "block_samsung_ssd2_t16384",
                 "iodepth_optane_t4096_n1", "iodepth_optane_t4096_n2", "iodepth_optane_t4096_n3",
                 "iodepth_optane_t4096_n4", "cache_wave1_sm108_calibrated", "cache_full_sm108_calibrated",
                 "pattern_wave1_sm108_calibrated", "array_optane_wave1_sm108_calibrated",
                 "array_optane_full_sm108_calibrated")


def with_out_dir(command: list[str], out_dir: Path, gids_env: list[str], extra: list[str] = ()) -> list[str]:
    cmd = list(command)
    i = cmd.index("--out-dir")
    cmd[i + 1] = str(out_dir)
    j = cmd.index("--") if "--" in cmd else len(cmd)  # run_bam_benchmark.py's options end at "--"
    return cmd[:j] + [x for e in gids_env for x in ("--gids-env", e)] + list(extra) + cmd[j:]


def rows(label: str, gids_env: list[str], extra: list[str] = ()) -> list[tuple[str, list[str], Path]]:
    out = []
    src = RESULTS / "bam_artifact_suite_20261006"
    for name in ARTIFACT_ROWS:
        first = (src / f"{name}.launch.log").read_text().splitlines()[0]
        cmd = shlex.split(first.split(" ", 3)[3])  # "# <date> <time> <command>"
        out.append((name, cmd, RESULTS / f"validation_suite108_artifact_{label}" / name))
    for group in ("func", "sm22"):
        for r in json.loads((RESULTS / f"validation_suite108_{group}_20261009/variant_plan.json").read_text()):
            out.append((r["name"], r["command"], RESULTS / f"validation_suite108_{group}_{label}" / r["name"]))
    return [(n, with_out_dir(c, d, gids_env, extra), d) for n, c, d in out]


def run_one(name: str, cmd: list[str], out_dir: Path, timeout: int) -> tuple[str, int]:
    if (out_dir / "verdict.json").exists():
        return name, 0
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    log = out_dir.parent / f"{name}.launch.log"
    with open(log, "w") as f:
        f.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {shlex.join(cmd)}\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
    return name, rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gids-env", action="append", default=[], metavar="GIDS_NAME=VALUE",
                    help="passed to every row's run_bam_benchmark.py (repeatable)")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=259200)
    ap.add_argument("--only", action="append", default=[], help="row-name prefix (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpgpu-build", type=Path, default=None, help="run_bam_benchmark.py --gpgpu-build for every row")
    ap.add_argument("--config-overrides", default=None, metavar="LINES",
                    help="run_bam_benchmark.py --config-overrides for every row (\"-opt v;-opt2 v\")")
    a = ap.parse_args()
    extra = (["--gpgpu-build", str(a.gpgpu_build.resolve())] if a.gpgpu_build else []) + \
        (["--config-overrides", a.config_overrides] if a.config_overrides else [])
    todo = [r for r in rows(a.label, a.gids_env, extra) if not a.only or any(r[0].startswith(p) for p in a.only)]
    if a.dry_run:
        for name, cmd, out_dir in todo:
            print(name, out_dir, shlex.join(cmd)[:160])
        return 0
    failed = 0
    with ThreadPoolExecutor(a.jobs) as pool:
        futs = [pool.submit(run_one, n, c, d, a.timeout) for n, c, d in todo]
        for f in as_completed(futs):
            name, rc = f.result()
            failed += rc != 0
            print(f"{time.strftime('%H:%M:%S')} {name} rc={rc}", flush=True)
    print(f"{len(todo)} rows, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
