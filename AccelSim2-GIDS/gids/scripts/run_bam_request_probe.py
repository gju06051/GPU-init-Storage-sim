#!/usr/bin/env python3
"""Run the same real BaM read fixture with observation off/on and validate its request timelines."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from analyze_bam_request_trace import analyze, command_id, records, require
from run_uarch_campaign import (
    PROBE,
    RESULTS,
    ROOT,
    a100_config_text,
    clean_environment,
    inspect_log,
    service_env,
    sha256,
)


def run_fixture(directory, runtime, fixture, config, traced):
    directory.mkdir()
    env = clean_environment(service_env())
    env["CUDA_VISIBLE_DEVICES"] = ""
    if traced:
        shutil.copyfile(fixture / "warp_points.tsv", directory / "warp_points.tsv")
        env["GIDS_BAM_REQUEST_TRACE_DIR"] = str(directory)
    proc = subprocess.run(
        [
            "bash",
            PROBE,
            runtime,
            config,
            directory,
            "--",
            fixture / "bam_request_probe",
        ],
        env=env,
        timeout=600,
    )
    log = (directory / "stdout.log").read_text()
    kernels, controllers, errors = inspect_log(log, proc.returncode)
    require(
        not errors and "GDIO_BAM_REQUEST_PROBE PASS single=64 shared=64" in log,
        f"Fixture validation failed: {directory} ({errors})",
    )
    require(
        [k["kernel"].strip() for k in kernels]
        == ["gdio_bam_single_probe", "gdio_bam_shared_probe"],
        f"Unexpected ROI: {directory}",
    )
    page_counts = re.findall(
        r"#READ IOs:\s*(\d+)\s+#Accesses:\s*(\d+)\s+#Misses:\s*(\d+).*?#Hits:\s*(\d+)",
        log,
    )
    require(
        (not page_counts and log.count("BaM range statistics disabled") == 2)
        or page_counts == [("1", "64", "32", "32")] * 2,
        f"Unexpected logical page counters: {directory}",
    )
    return {"kernels": kernels, "controllers": controllers}


def verify_requests(rows, commands):
    require(
        len(rows) == 4 and all(r["lane_mask"] == "0xffffffff" for r in rows),
        "Expected four full warp/page reads",
    )
    single = [r for r in rows if r["kernel"] == "gdio_bam_single_probe"]
    shared = [r for r in rows if r["kernel"] == "gdio_bam_shared_probe"]
    require(
        [r["path"] for r in single] == ["miss_owner", "immediate_hit"]
        and len({r["dynamic_warp"] for r in single}) == 1
        and single[0]["payload_ready_cycle"] <= single[1]["request_cycle"]
        and single[0]["page_state"] == single[1]["page_state"],
        "Cold and warm are not dependent same-page reads",
    )
    require(
        Counter(r["path"] for r in shared) == {"miss_owner": 1, "fill_waiter": 1}
        and len({r["dynamic_warp"] for r in shared}) == 2,
        "Expected two distinct warps sharing a fill",
    )
    owner = next(r for r in shared if r["path"] == "miss_owner")
    waiter = next(r for r in shared if r["path"] == "fill_waiter")
    require(
        waiter["fill_owner_id"] == owner["request_id"]
        and waiter["dependent_nvme_ids"] == owner["dependent_nvme_ids"]
        and waiter["storage_wait_cycles"] > 0
        and waiter["page_state"] == owner["page_state"],
        "Waiter did not observe the in-flight shared fill",
    )
    hit = single[1]
    require(
        hit["storage_wait_cycles"] == hit["gpu_io_stack_cycles"] == 0
        and not hit["dependent_nvme_ids"],
        "Warm hit issued or waited on storage",
    )
    # This fixture uses the standard synchronous read_data + enqueue_second path.
    # Both requests use the same CID for their main and secondary commands; SQ generation distinguishes them.
    by_id = {":".join(map(str, command_id(c))): c for c in commands}
    for read, expected_lba in [(single[0], 8), (owner, 16)]:
        cmd = [by_id[k] for k in read["dependent_nvme_ids"].split(",")]
        require(
            [(int(c["slba"]), int(c["nlb"])) for c in cmd]
            == [(expected_lba, 8), (expected_lba, 1)]
            and int(cmd[0]["post_cycle"]) <= int(cmd[1]["doorbell_cycle"]),
            "Wrong or unordered physical reads",
        )
    require(len(commands) == 4, "Unexpected extra physical commands")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime",
        type=Path,
        default=ROOT / "AccelSim2-GIDS/gpu-simulator/build/bam_request_probe/gpgpu-sim",
    )
    parser.add_argument(
        "--fixture", type=Path, default=ROOT / "gpu_emulator/build/bam_request_probe_nostats"
    )
    parser.add_argument(
        "--config", type=Path, help="Override the calibrated BaM campaign config"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New directory for both runs and the validated request CSV",
    )
    args = parser.parse_args()
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True)
    else:
        RESULTS.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="bam_request_probe_", dir=RESULTS))
    fixture, runtime = args.fixture.resolve(), args.runtime.resolve()
    config = out / "effective.config"
    config.write_text(args.config.read_text() if args.config else a100_config_text())
    disabled = run_fixture(out / "disabled", runtime, fixture, config, False)
    traced = run_fixture(out / "traced", runtime, fixture, config, True)
    require(disabled == traced, "Tracing changed kernel cycles or controller counters")
    rows = analyze(out / "traced", 4096, require_all_commands=True)
    verify_requests(rows, list(records(out / "traced/nvme.tsv")))
    with (out / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    validation = {
        "status": "PASS",
        "trace_on_equals_off": True,
        "verified_lane_values": 128,
        "page_bytes": 4096,
        "requests": len(rows),
        "nvme_reads": 4,
        **traced,
        "sha256": {
            p.name: sha256(p)
            for p in (
                config,
                runtime / "libcudart.so",
                fixture / "bam_request_probe",
                fixture / "warp_points.tsv",
            )
        },
    }
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(f'PASS: {out / "requests.csv"}')


if __name__ == "__main__":
    main()
