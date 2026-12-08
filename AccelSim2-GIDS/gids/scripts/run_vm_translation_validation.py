#!/usr/bin/env python3
"""Reproducible validation of the GPU address-translation model (gpu_vm).

Runs gids_vm_translation_probe (and optionally the GIDS native fixtures) under
several -vm_mode / page-size / placement / capacity settings and checks:

* equivalence -- ``-vm_mode off`` of this build reproduces a reference build
  (cycles, instructions, L2 accesses, probe checksum), and ``ideal`` with
  ``identity`` placement reproduces ``off`` cycle for cycle;
* correctness -- every probe verifies its data on the host (loads, stores,
  L1-bypass loads, atomics, page boundaries, local memory, several kernels);
* conservation and capacity invariants (vm_translation_invariants.py);
* behavioural properties with known answers (one walk per distinct page,
  PWC-off walks read every level, one walker serialises walks, ...);
* forward progress under minimum capacities (no deadlock, no lost request);
* with --profile (docs/address_translation/hw_profile.md), the published
  reverse-engineered TLB properties, re-measured on the simulator with
  pointer chases (group "hwre").

Results are simulator self-consistency evidence, not hardware accuracy.
docs/address_translation/validation.md records a run of this script.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import vm_translation_invariants as inv

SCRIPT = Path(__file__).resolve()
GIDS = SCRIPT.parents[1]
FRAMEWORK = GIDS.parent
GPGPU_ROOT = FRAMEWORK / "gpu-simulator" / "gpgpu-sim"
PROBE = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/bin/gids_vm_translation_probe"
CONFIGS = {
    # tested Accel-Sim 2.0 H100: 132 SMs, 40 channels, LRC, 2 L2 partitions
    "sm90": GPGPU_ROOT / "configs/tested-cfgs/SM90_H100",
    # canonical GIDS BaM-runner H100 slice: 26 SMs, 16 channels, dram_t
    "h100_1stack": GIDS / "configs/accelsim/canonical/h100_sxm_hbm3sid_1stack_16ch.gpgpusim.config",
    # tested Accel-Sim 2.0 A100: 108 SMs, 40 channels
    "a100": GPGPU_ROOT / "configs/tested-cfgs/SM80_A100",
}
PROFILES = GIDS / "configs/vm"  # published-hardware profiles (hw_profile.md)
# The unmodified simulator loses same-word atomics through the L2 request
# coalescer and the 2-partition L2 of the tested SM90 config (reproduced
# without translation); atomic probes therefore run with both off there.
ATOMIC_FIX = "-gpgpu_lrc_enabled 0;-gpgpu_n_chiplet_partition 1"

CASES_FULL = {
    "stream": ("--mode stream --bytes 1048576 --threads 128 --blocks 64", ""),
    "gather": ("--mode gather --bytes 67108864 --threads 128 --blocks 64", ""),
    "gather_cg": ("--mode gather_cg --bytes 67108864 --threads 128 --blocks 64", ""),
    "stride": ("--mode stride --bytes 67108864 --stride 65536 --threads 64 --blocks 16", ""),
    "same_page": ("--mode same_page --bytes 1048576 --threads 128 --blocks 64", ""),
    "scatter": ("--mode scatter --bytes 16777216 --threads 128 --blocks 32", ""),
    "atomic": ("--mode atomic --bytes 16777216 --stride 4096 --threads 128 --blocks 32 --iters 2",
               ATOMIC_FIX),
    "boundary": ("--mode boundary --bytes 8388608 --threads 128 --blocks 32", ""),
    "local": ("--mode local --bytes 65536 --threads 128 --blocks 16", ""),
    "multi_kernel": ("--mode multi_kernel --bytes 33554432 --threads 128 --blocks 16 --iters 3", ""),
    "mixed": ("--mode mixed --bytes 16777216 --threads 128 --blocks 32", ATOMIC_FIX),
}
CASES_SMALL = {
    "stream": ("--mode stream --bytes 262144 --threads 64 --blocks 8", ""),
    "gather": ("--mode gather --bytes 16777216 --threads 64 --blocks 8", ""),
    "gather_cg": ("--mode gather_cg --bytes 16777216 --threads 64 --blocks 8", ""),
    "stride": ("--mode stride --bytes 16777216 --stride 65536 --threads 32 --blocks 8", ""),
    "same_page": ("--mode same_page --bytes 1048576 --threads 64 --blocks 8", ""),
    "scatter": ("--mode scatter --bytes 4194304 --threads 64 --blocks 8", ""),
    "atomic": ("--mode atomic --bytes 4194304 --stride 4096 --threads 64 --blocks 8 --iters 2",
               ATOMIC_FIX),
    "boundary": ("--mode boundary --bytes 2097152 --threads 64 --blocks 8", ""),
    "local": ("--mode local --bytes 65536 --threads 64 --blocks 4", ""),
    "multi_kernel": ("--mode multi_kernel --bytes 8388608 --threads 64 --blocks 8 --iters 3", ""),
    "mixed": ("--mode mixed --bytes 4194304 --threads 64 --blocks 8", ATOMIC_FIX),
}

# The two known-answer cases again with an L2 TLB large enough for every page
# they touch, so that any walk beyond one per distinct page would show.
CASES_L2BIG = {k: CASES_FULL[k] for k in ("stride", "same_page")}
# Pointer chases replaying the published TLB reverse engineering (TunneLs,
# CCS'23) on the simulator.  64 KiB pages unless a case sets 2 MiB; ranges of
# 1 MiB (16 sub-entries x 64 KiB) or 32 MiB (x 2 MiB).  Each case runs with 2
# and 6 rounds: the difference / 4 is the steady-state count per round, free
# of cold misses and of the kernel's own bookkeeping accesses.
_CH = "--mode chase --chase-page-bytes 65536 --chase-region-bytes 1048576"
_CH2M = "--mode chase --chase-page-bytes 2097152"
_SET = "--chase-set-lines 8 --chase-set-start 20 --chase-set 5"
_HWRE = {
    # L1 TLB: 16 entries (one page per range), shared by the 2 SMs of a TPC
    "l1_fit": (f"{_CH} --chase-sms 0 --chase-regions 16 --bytes 67108864", ""),
    "l1_over": (f"{_CH} --chase-sms 0 --chase-regions 17 --bytes 67108864", ""),
    "l1_tpc_shared": (f"{_CH} --chase-sms 0,1 --chase-regions 12 --bytes 67108864", ""),
    "l1_tpc_private": (f"{_CH} --chase-sms 0,2 --chase-regions 12 --bytes 67108864", ""),
    # GPC TLB: 8-way XOR set; 3 pages per range defeat the 16-entry L1 TLB
    "gpc_fit": (f"{_CH} {_SET} --chase-sms 0 --chase-regions 8 --chase-pages 3 "
                "--bytes 4294967296", ""),
    "gpc_over": (f"{_CH} {_SET} --chase-sms 0 --chase-regions 9 --chase-pages 3 "
                 "--bytes 4294967296", ""),
    "gpc_shared": (f"{_CH} {_SET} --chase-sms 0,2 --chase-regions 5 --chase-pages 4 "
                   "--bytes 4294967296", ""),
    "gpc_private": (f"{_CH} {_SET} --chase-sms 0,20 --chase-regions 5 --chase-pages 4 "
                    "--bytes 4294967296", ""),
    # sub-entries: 16 pages of one 1 MiB range vs 1 page of it
    "sub_16": (f"{_CH} --chase-sms 0 --chase-regions 1 --chase-pages 16 --bytes 67108864", ""),
    "sub_1": (f"{_CH} --chase-sms 0 --chase-regions 1 --chase-pages 1 --bytes 67108864", ""),
    # shared TLB: 8 ways + 8-entry victim buffer of one slice's set
    "l3_fit": (f"{_CH} {_SET} --chase-slice 0 --chase-sms 0 --chase-regions 16 "
               "--chase-pages 2 --bytes 17179869184", ""),
    "l3_over": (f"{_CH} {_SET} --chase-slice 0 --chase-sms 0 --chase-regions 17 "
                "--chase-pages 2 --bytes 17179869184", ""),
    # 2 MiB pages: L1 reach 16 pages; GPC sets indexed from VA bit 25
    "l1_2m_fit": (f"{_CH2M} --chase-region-bytes 2097152 --chase-sms 0 --chase-regions 16 "
                  "--bytes 67108864", "-vm_page_size 2097152"),
    "l1_2m_over": (f"{_CH2M} --chase-region-bytes 2097152 --chase-sms 0 --chase-regions 17 "
                   "--bytes 67108864", "-vm_page_size 2097152"),
    "gpc_2m_fit": (f"{_CH2M} --chase-region-bytes 33554432 --chase-set-lines 8 "
                   "--chase-set-start 25 --chase-set 5 --chase-sms 0 --chase-regions 8 "
                   "--chase-pages 3 --bytes 103079215104",
                   "-vm_page_size 2097152;-vm_phys_mem_size 274877906944"),
    "gpc_2m_over": (f"{_CH2M} --chase-region-bytes 33554432 --chase-set-lines 8 "
                    "--chase-set-start 25 --chase-set 5 --chase-sms 0 --chase-regions 9 "
                    "--chase-pages 3 --bytes 103079215104",
                    "-vm_page_size 2097152;-vm_phys_mem_size 274877906944"),
}
HWRE_ROUNDS = (2, 6)
CASES_HWRE = {f"{name}.r{r}": (f"{args} --iters {r}", lines)
              for name, (args, lines) in _HWRE.items() for r in HWRE_ROUNDS}

CASE_SETS = {"full": CASES_FULL, "small": CASES_SMALL, "l2big": CASES_L2BIG,
             "hwre": CASES_HWRE,
             "routing": {"gather_nc": (
                 "--mode gather_nc --bytes 4096 --threads 1 --blocks 1", "")}}

TINY = ("-vm_mode full;-vm_page_size 4096;-vm_l1_tlb_entries 1;-vm_l1_tlb_mshr_entries 1;"
        "-vm_l1_tlb_mshr_merge 1;-vm_l1_tlb_ports 1;-vm_l2_tlb_entries 1;-vm_l2_tlb_assoc 0;"
        "-vm_l2_tlb_mshr_entries 1;-vm_l2_tlb_mshr_merge 1;-vm_l2_tlb_ports 1;"
        "-vm_l2_tlb_queue_entries 1;-vm_page_walkers 1;-vm_page_walk_queue_entries 0;"
        "-vm_pwc_entries 0")

# (group, tag, config lines, case set)
MATRIX = {
    # Explicit L1D (.nc) must receive its fill even when ordinary global
    # traffic bypasses L1D. Keep this bounded regression opt-in.
    "routing": [
        (f"nc_{mode}_skip{skip}",
         f"-vm_mode {mode};-gpgpu_gmem_skip_L1D {skip};"
         "-gpgpu_max_cycle 50000", "routing")
        for mode in ("off", "ideal", "ideal_l2tlb", "full")
        for skip in (0, 1)
    ],
    "equivalence": [
        ("ref_off", "", "full"),        # run on --ref-build
        ("off", "-vm_mode off", "full"),
        ("ideal_identity", "-vm_mode ideal;-vm_mapping_policy identity", "full"),
    ],
    "modes": [
        ("full64k", "-vm_mode full", "full"),
        ("full4k", "-vm_mode full;-vm_page_size 4096", "full"),
        ("full2m", "-vm_mode full;-vm_page_size 2097152", "full"),
        ("full64k_chunk", "-vm_mode full;-vm_mapping_policy chunk_shuffle", "full"),
        ("full64k_page", "-vm_mode full;-vm_mapping_policy page_shuffle", "full"),
        ("ideal", "-vm_mode ideal", "full"),
        ("ideal_l2tlb", "-vm_mode ideal_l2tlb", "full"),
        ("flush", "-vm_mode full;-vm_flush_at_kernel_launch 1", "full"),
        ("l2big", "-vm_mode full;-vm_l2_tlb_entries 4096", "l2big"),
    ],
    "stress": [
        ("tiny", TINY, "small"),
        ("nopwc_1walker", "-vm_mode full;-vm_pwc_entries 0;-vm_page_walkers 1;"
                          "-vm_page_walk_queue_entries 4", "small"),
    ],
    # With --profile: the regular cases under the profile (its 2 MiB pages,
    # and 64 KiB pages), and the reverse-engineering replays.
    "profile": [
        ("hw2m", "-vm_mode full", "full"),
        ("hw64k", "-vm_mode full;-vm_page_size 65536", "full"),
    ],
    "hwre": [
        ("hwre", "-vm_mode full;-vm_page_size 65536", "hwre"),
    ],
}

_NUM = re.compile(r"^(gpu_tot_sim_cycle|gpu_tot_sim_insn|L2_total_cache_accesses) = (\d+)$", re.M)
_PROBE = re.compile(r"VM_PROBE_RESULT mode=(\S+) status=(\S+) checked=(\d+) errors=(\d+) checksum=(\S+)")
_CHASE = re.compile(r"VM_PROBE_CHASE chain=(\d+) sm=(-?\d+) placed=(-?\d+) accesses=(\d+) "
                    r"rounds=(\d+) last_round_cycles=(\d+) per_access=(\S+)")


def check_run_invariants(parsed: dict, config_text: str) -> list[str]:
    """Translation-enabled runs must emit statistics, even after a crash."""
    try:
        tokens = shlex.split(config_text, comments=True)
    except ValueError as error:
        return [f"invalid configuration text: {error}"]
    if tokens and tokens[-1] == "-vm_mode":
        return ["missing -vm_mode value"]
    modes = [tokens[i + 1] for i, token in enumerate(tokens[:-1]) if token == "-vm_mode"]
    mode = modes[-1] if modes else "off"
    mode = {"0": "off", "1": "ideal", "2": "ideal_l2tlb", "3": "full"}.get(mode, mode)
    enabled = mode != "off"
    errors = inv.check(parsed) if enabled or parsed["stats"] else []
    if (enabled or parsed["stats"]) and parsed["stats"].get("gpu_vm_mode") != mode:
        errors.append(f"expected gpu_vm_mode {mode}")
    if parsed["config"].get("mode", mode) != mode:
        errors.append(f"expected printed config mode {mode}")
    return errors


def check_run_output(text: str, probe_args: str) -> list[str]:
    """Require a complete, successful probe result and comparison metrics."""
    errors = []
    probes = _PROBE.findall(text)
    tokens = shlex.split(probe_args)
    modes = [tokens[i + 1] for i, token in enumerate(tokens[:-1]) if token == "--mode"]
    if len(probes) != 1:
        errors.append(f"expected one VM_PROBE_RESULT, found {len(probes)}")
    for mode, status, checked, failed, _ in probes:
        if status != "PASS" or int(failed) != 0 or int(checked) == 0:
            errors.append(f"probe did not verify data: status={status} checked={checked} errors={failed}")
        if modes and mode != modes[-1]:
            errors.append(f"expected probe mode {modes[-1]}, got {mode}")
    metrics = dict(_NUM.findall(text))
    for key in ("gpu_tot_sim_cycle", "gpu_tot_sim_insn", "L2_total_cache_accesses"):
        if key not in metrics:
            errors.append(f"missing comparison metric {key}")
    if "deadlock detected" in text:
        errors.append("simulator reported deadlock")
    return errors


def run_case(build: Path, cfg_name: str, run_dir: Path, lines: str, args: str,
             timeout: int) -> dict:
    """Run one probe; return parsed results (always, even on failure)."""
    run_dir.mkdir(parents=True, exist_ok=False)
    source = CONFIGS[cfg_name]
    if source.is_dir():
        for item in source.iterdir():
            shutil.copy(item, run_dir / item.name)
    else:
        shutil.copy(source, run_dir / "gpgpusim.config")
    config = run_dir / "gpgpusim.config"
    extra = [line for line in lines.split(";") if line.strip()]
    if extra:
        with config.open("a") as out:
            out.write("\n" + "\n".join(extra) + "\n")
    cmd = (f"set +u; source {shlex.quote(str(GPGPU_ROOT / 'setup'))} >/dev/null; "
           f"export LD_LIBRARY_PATH={shlex.quote(str(build))}:${{LD_LIBRARY_PATH:-}}; "
           f"exec {shlex.quote(str(PROBE))} {args}")
    start = time.time()
    with (run_dir / "stdout.txt").open("w") as out, (run_dir / "stderr.txt").open("w") as err:
        try:
            proc = subprocess.run(["bash", "-c", cmd], cwd=run_dir, stdout=out, stderr=err,
                                  timeout=timeout or None)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "wall_timeout"
    text = (run_dir / "stdout.txt").read_text(errors="replace")
    nums = {k: int(v) for k, v in _NUM.findall(text)}  # last value wins
    probe = _PROBE.findall(text)
    parsed = inv.parse(text)
    return {
        "dir": str(run_dir), "exit": code, "wall_seconds": round(time.time() - start, 1),
        "cycles": nums.get("gpu_tot_sim_cycle"), "insn": nums.get("gpu_tot_sim_insn"),
        "l2_accesses": nums.get("L2_total_cache_accesses"),
        "probe_status": probe[-1][1] if probe else None,
        "probe_errors": int(probe[-1][3]) if probe else None,
        "checksum": probe[-1][4] if probe else None,
        "deadlock": "deadlock detected" in text,
        "chase": [{"chain": int(c), "sm": int(sm), "placed": int(pl), "accesses": int(n),
                   "rounds": int(r), "last_round_cycles": int(cy), "per_access": float(pa)}
                  for c, sm, pl, n, r, cy, pa in _CHASE.findall(text)],
        "vm": parsed["stats"], "drain": parsed["drain"], "vm_config": parsed["config"],
        "invariant_errors": check_run_invariants(parsed, config.read_text()),
        "result_errors": check_run_output(text, args),
    }


def hwre_checks(res: dict) -> tuple[list[dict], list[dict]]:
    """Published TLB properties (hw_profile.md §5) re-measured on the model.

    Steady-state counts per round are (6-round value - 2-round value) / 4.
    Returns the checks and an informational latency table.
    """
    out = []

    def add(name, ok, detail=""):
        out.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    def st(case, key):
        v = [((res.get("hwre", {}).get(f"{case}.r{r}") or {}).get("vm") or {}).get(key)
             for r in HWRE_ROUNDS]
        return None if None in v else (v[1] - v[0]) / (HWRE_ROUNDS[1] - HWRE_ROUNDS[0])

    def raw(case, key, r=HWRE_ROUNDS[1]):
        return ((res.get("hwre", {}).get(f"{case}.r{r}") or {}).get("vm") or {}).get(key)

    def show(*pairs):
        return " ".join(f"{k}={v}" for k, v in pairs)

    m = st("l1_fit", "gpu_vm_l1_miss")
    add("L1 TLB holds 16 pages: no steady-state misses", m == 0, show(("miss/round", m)))
    m = st("l1_over", "gpu_vm_l1_miss")
    add("L1 TLB (LRU): a 17th page makes every access miss", m == 17, show(("miss/round", m)))
    shared, private = st("l1_tpc_shared", "gpu_vm_l1_miss"), st("l1_tpc_private", "gpu_vm_l1_miss")
    add("L1 TLB shared by the 2 SMs of a TPC (12 + 12 pages thrash)",
        shared is not None and shared > 0, show(("miss/round", shared)))
    add("L1 TLB private across TPCs (12 + 12 pages fit)", private == 0,
        show(("miss/round", private)))
    hit, miss = st("gpc_fit", "gpu_vm_gpc_hit"), st("gpc_fit", "gpu_vm_gpc_miss")
    add("GPC TLB set holds 8 ranges (8 ranges x 3 pages: GPC hits, no misses)",
        hit == 24 and miss == 0, show(("hit/round", hit), ("miss/round", miss)))
    miss, walks = st("gpc_over", "gpu_vm_gpc_miss"), st("gpc_over", "gpu_vm_walks_completed")
    add("GPC TLB (8-way LRU): a 9th range in the set misses every access; the shared "
        "TLB still hits", miss == 27 and walks == 0,
        show(("gpc miss/round", miss), ("walks/round", walks)))
    shared, private = st("gpc_shared", "gpu_vm_gpc_miss"), st("gpc_private", "gpu_vm_gpc_miss")
    add("GPC TLB shared by the SMs of one GPC (5 + 5 ranges in one set thrash)",
        shared is not None and shared > 0, show(("miss/round", shared)))
    add("GPC TLB private across GPCs (5 + 5 ranges fit)", private == 0,
        show(("miss/round", private)))
    # With -vm_walk_fill_range the walk of the first page installs the other
    # 15 already, so touching all 16 pages adds no sub-entry fill and no walk.
    sub_cfg = (res.get("hwre", {}).get(f"sub_1.r{HWRE_ROUNDS[1]}") or {}).get("vm_config") or {}
    fill_range = sub_cfg.get("walk_fill_range") == "1"
    ok = True
    detail = []
    for lvl in ("gpc", "l2"):
        alloc = [raw(c, f"gpu_vm_{lvl}_entry_alloc") for c in ("sub_16", "sub_1")]
        subs = [raw(c, f"gpu_vm_{lvl}_sub_fill") for c in ("sub_16", "sub_1")]
        good = (None not in alloc + subs and alloc[0] == alloc[1]
                and subs[0] - subs[1] == (0 if fill_range else 15))
        ok = ok and good
        detail.append(f"{lvl}: alloc={alloc} sub_fill={subs}")
    add("16 pages of one 1 MiB range share one GPC and one shared-TLB entry", ok, " ".join(detail))
    walks = [raw(c, "gpu_vm_walks_completed") for c in ("sub_16", "sub_1")]
    if fill_range:
        filled = raw("sub_1", "gpu_vm_walk_range_fill")
        add("one walk fills all 16 sub-entries of its range (-vm_walk_fill_range)",
            None not in walks and walks[0] == walks[1] and (filled or 0) >= 15,
            show(("walks", walks), ("range-filled", filled)))
    else:
        add("a walk fills only its own sub-entry (16 pages: 15 more walks)",
            None not in walks and walks[0] - walks[1] == 15, show(("walks", walks)))
    walks, vhit = st("l3_fit", "gpu_vm_walks_completed"), st("l3_fit", "gpu_vm_l2_victim_hit")
    add("shared TLB set + victim buffer hold 16 ranges of one slice (no steady walks)",
        walks == 0 and vhit is not None and vhit > 0,
        show(("walks/round", walks), ("victim hits/round", vhit)))
    walks = st("l3_over", "gpu_vm_walks_completed")
    add("shared TLB: a 17th range in the set walks every access", walks == 34,
        show(("walks/round", walks)))
    m = [st("l1_2m_fit", "gpu_vm_l1_miss"), st("l1_2m_over", "gpu_vm_l1_miss")]
    add("2 MiB pages: L1 TLB holds 16 pages, a 17th misses every access", m == [0, 17],
        show(("miss/round", m)))
    m = [st("gpc_2m_fit", "gpu_vm_gpc_miss"), st("gpc_2m_over", "gpu_vm_gpc_miss")]
    add("2 MiB pages: GPC sets indexed from VA bit 25 (8 ranges fit, a 9th misses)",
        m == [0, 27], show(("miss/round", m)))
    placed = all(c["placed"] == c["sm"] for cs in res.get("hwre", {}).values()
                 for c in cs.get("chase", []))
    add("every chain ran on its requested SM", placed)

    # Latency of one dependent load in the steady state (last of 6 rounds), in
    # core cycles: GPGPU-Sim's %clock64 returns 4 x the core cycle count
    # (cuda-sim/ptx_sim.cc, CLOCK64_REG).
    def lat(case):
        ch = (res.get("hwre", {}).get(f"{case}.r{HWRE_ROUNDS[1]}") or {}).get("chase") or []
        return ch[0]["per_access"] / 4.0 if ch else None
    table = [{"level": "L1 TLB hit", "case": "l1_fit", "cycles": lat("l1_fit")},
             {"level": "GPC TLB hit", "case": "gpc_fit", "cycles": lat("gpc_fit")},
             {"level": "shared TLB hit", "case": "gpc_over", "cycles": lat("gpc_over")},
             {"level": "shared TLB miss (walk)", "case": "l3_over", "cycles": lat("l3_over")}]
    c = [t["cycles"] for t in table]
    add("per-load latency grows level by level (L1 < GPC < shared < walk)",
        None not in c and c[0] < c[1] < c[2] < c[3], show(("core cycles", c)))
    for t, prev in zip(table[1:], table):
        t["added"] = None if None in (t["cycles"], prev["cycles"]) else t["cycles"] - prev["cycles"]
    cfg = ((res.get("hwre", {}).get(f"gpc_fit.r{HWRE_ROUNDS[1]}") or {}).get("vm_config") or {})
    for t, key in ((table[1], "gpc_tlb_latency"), (table[2], "l2_tlb_latency")):
        want = float(cfg[key]) if key in cfg else None
        got = t.get("added")
        add(f"{t['level']} adds its configured latency ({key}, within 3 cycles)",
            want is not None and got is not None and abs(got - want) <= 3,
            show(("added", got), ("configured", want)))
    return out, table


def profile_checks(res: dict) -> list[dict]:
    """Launch-time flushes under a profile: one per launch with
    -vm_flush_at_kernel_launch 1, none without."""
    out = []
    for tag in ("hw2m", "hw64k"):
        r = (res.get(tag) or {}).get("multi_kernel") or {}
        flag = (r.get("vm_config") or {}).get("flush_at_kernel_launch")
        if flag is None:
            continue
        n = (r.get("vm") or {}).get("gpu_vm_flushes")
        want, name = ((3, "every kernel launch flushes the TLBs") if flag == "1"
                      else (0, "kernel launches flush nothing"))
        out.append({"check": f"{tag}: {name} (3 launches)",
                    "status": "PASS" if n == want else "FAIL", "detail": f"flushes={n}"})
    return out


def property_checks(res: dict) -> list[dict]:
    """Behavioural checks with answers known from the probe's construction."""
    out = []

    def add(name, ok, detail=""):
        out.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    def vm(tag, case, key, default=None):
        r = res.get(tag, {}).get(case)
        return (r or {}).get("vm", {}).get(key, default)

    def cyc(tag, case):
        return (res.get(tag, {}).get(case) or {}).get("cycles")

    if "l2big" in res:
        # stride = page size: 1024 threads touch 1024 distinct data pages and
        # the one page holding the index and output arrays; with an L2 TLB
        # that holds all of them every page is walked exactly once.
        add("one_walk_per_distinct_page (stride: 1024 data pages + index/output page)",
            vm("l2big", "stride", "gpu_vm_walks_completed") == 1025,
            f"walks={vm('l2big', 'stride', 'gpu_vm_walks_completed')}")
        # 8192 threads read one 4 KiB region: one walk for that data page and
        # one each for the index and output pages; everything else merges.
        add("same_page_single_walk_per_page (data, index, output)",
            vm("l2big", "same_page", "gpu_vm_walks_completed") == 3,
            f"walks={vm('l2big', 'same_page', 'gpu_vm_walks_completed')}")
    if "full64k" in res and "l2big" in res:
        # The default 1024-entry 16-way L2 TLB maps the 1025 consecutive pages
        # of the stride case onto 64 sets: exactly one set receives 17 pages
        # and re-walks the page it evicts.
        add("default_l2_tlb_capacity_rewalk (stride: +1 walk from one 17-page set)",
            vm("full64k", "stride", "gpu_vm_walks_completed") ==
            (vm("l2big", "stride", "gpu_vm_walks_completed") or -2) + 1,
            f"walks={vm('full64k', 'stride', 'gpu_vm_walks_completed')}")
        add("same_page_unaffected_by_l2_capacity",
            vm("full64k", "same_page", "gpu_vm_walks_completed") ==
            vm("l2big", "same_page", "gpu_vm_walks_completed"))
    if "full64k" in res:
        add("same_page_mshr_merging", (vm("full64k", "same_page", "gpu_vm_l1_mshr_merge") or 0) > 0)
        # gather_cg differs from gather only in its data load (__ldcg): those
        # 8192 loads, and only they, are re-injected into the interconnect;
        # its index loads and output stores still use the L1D path.
        n_cg = vm("full64k", "gather_cg", "gpu_vm_translated_inject_icnt")
        add("bypass_reinjected_via_icnt (gather_cg: 8192 __ldcg loads)",
            n_cg == 8192 and vm("full64k", "gather", "gpu_vm_translated_inject_icnt") == 0 and
            (vm("full64k", "gather_cg", "gpu_vm_translated_inject_l1") or 0) + n_cg ==
            vm("full64k", "gather", "gpu_vm_translated_inject_l1"),
            f"cg_icnt={n_cg} cg_l1={vm('full64k', 'gather_cg', 'gpu_vm_translated_inject_l1')} "
            f"gather_l1={vm('full64k', 'gather', 'gpu_vm_translated_inject_l1')}")
        add("l1d_path_reinjected_via_l1", vm("full64k", "gather", "gpu_vm_translated_inject_icnt") == 0
            and (vm("full64k", "gather", "gpu_vm_translated_inject_l1") or 0) > 0)
        add("local_memory_translated", (vm("full64k", "local", "gpu_vm_xlat_requests") or 0) > 0)
        pte = vm("full64k", "gather", "gpu_vm_pte_reads_returned") or 0
        add("pte_traffic_is_32B_per_read", vm("full64k", "gather", "gpu_vm_pte_bytes") == 32 * pte)
    if all(t in res for t in ("full4k", "full64k", "full2m", "ideal")):
        c = [cyc(t, "gather") for t in ("full4k", "full64k", "full2m", "ideal")]
        add("page_size_monotonic_on_gather (4K > 64K > 2M >= ideal)",
            None not in c and c[0] > c[1] > c[2] >= c[3], f"cycles={c}")
        steps = [vm(t, "gather", "gpu_vm_walk_mem_reads_hist") for t in ("full4k", "full2m")]
        add("walk_depth_matches_page_size (4K <= 4 reads, 2M <= 3 reads)",
            steps[0] is not None and steps[1] is not None and
            all(n == 0 for n in steps[1][4:]), f"hist4k={steps[0]} hist2m={steps[1]}")
    if "ideal_l2tlb" in res:
        add("ideal_l2tlb_never_walks", all(
            (r.get("vm", {}).get("gpu_vm_walks_completed", 0) == 0 and
             r.get("vm", {}).get("gpu_vm_l2_hit") == r.get("vm", {}).get("gpu_vm_l2_access"))
            for r in res["ideal_l2tlb"].values()))
    if "flush" in res:
        add("flush_every_kernel_launch (3 launches)",
            vm("flush", "multi_kernel", "gpu_vm_flushes") == 3,
            f"flushes={vm('flush', 'multi_kernel', 'gpu_vm_flushes')}")
    if "nopwc_1walker" in res:
        r = res["nopwc_1walker"]
        add("one_walker_serialises", all(x.get("vm", {}).get("gpu_vm_active_walkers_max", 0) <= 1
                                         for x in r.values()))
        add("walk_queueing_observed", (vm("nopwc_1walker", "gather", "gpu_vm_walk_queue_latency_avg") or 0) > 0)
        hist = vm("nopwc_1walker", "gather", "gpu_vm_walk_mem_reads_hist") or []
        add("pwc_off_reads_every_level", bool(hist) and sum(hist) == hist[-1] == hist[4],
            f"hist={hist}")
    if "tiny" in res:
        g = res["tiny"].get("gather", {}).get("vm", {})
        add("tiny_l1_mshr_full_retries", (g.get("gpu_vm_l1_fail_mshr_entry", 0) +
                                          g.get("gpu_vm_l1_fail_mshr_merge", 0)) > 0)
        add("tiny_l2_head_blocking", (g.get("gpu_vm_l2_mshr_entry_full_stall", 0) +
                                      g.get("gpu_vm_l2_mshr_merge_full_stall", 0) +
                                      g.get("gpu_vm_l2_walk_queue_full_stall", 0)) > 0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build", type=Path, default=FRAMEWORK / "gpu-simulator/build/release/gpgpu-sim",
                    help="directory holding the libcudart.so under test")
    ap.add_argument("--ref-build", type=Path, default=None,
                    help="unmodified reference libcudart.so directory for the equivalence suite")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="sm90")
    ap.add_argument("--groups", default="equivalence,modes,stress")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=0, help="per-run wall timeout, 0 = none")
    ap.add_argument("--profile", default=None,
                    help="translation profile applied to every run of --build (a file, or a "
                         "name under gids/configs/vm, e.g. ampere_a100); never to --ref-build")
    args = ap.parse_args(argv)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not groups or any(group not in MATRIX for group in groups):
        ap.error(f"--groups must select at least one of {','.join(MATRIX)}")
    if len(set(groups)) != len(groups):
        ap.error("--groups must not contain duplicates")
    if args.jobs < 1 or args.timeout < 0:
        ap.error("--jobs must be positive and --timeout must be nonnegative")
    profile_lines, profile_path = "", None
    if args.profile:
        profile_path = Path(args.profile)
        if not profile_path.is_file():
            profile_path = PROFILES / f"{args.profile}.vm.config"
        if not profile_path.is_file():
            ap.error(f"no profile {args.profile}")
        profile_lines = ";".join(
            line.strip() for line in profile_path.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#"))
    if not PROBE.exists():
        ap.error(f"missing {PROBE}; run make -C gpu_benchmark/benchmarks/prepare gids_vm_translation_probe")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for group in groups:
        for tag, lines, caseset in MATRIX[group]:
            build = args.ref_build if tag == "ref_off" else args.build
            if tag == "ref_off" and build is None:
                continue
            cases = CASE_SETS[caseset]
            for case, (probe_args, case_lines) in cases.items():
                # the profile first, so that the matrix and case lines override it
                prof = profile_lines if tag != "ref_off" else ""
                all_lines = ";".join(x for x in (prof, lines, case_lines) if x)
                jobs.append((group, tag, case, build.resolve(), all_lines, probe_args))
    results: dict = {}
    with futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(run_case, b, args.config, out / tag / case, lines, pa, args.timeout):
                   (group, tag, case) for group, tag, case, b, lines, pa in jobs}
        for done in futures.as_completed(pending):
            group, tag, case = pending[done]
            r = done.result()
            r.update(group=group, tag=tag, case=case)
            results.setdefault(tag, {})[case] = r
            print(f"{tag:>15} {case:<13} exit={r['exit']} cycles={r['cycles']} "
                  f"probe={r['probe_status']} inv={'ok' if not r['invariant_errors'] else r['invariant_errors']}",
                  flush=True)

    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    for tag, cases in results.items():
        for case, r in cases.items():
            if r["exit"] != 0 or r["probe_status"] != "PASS" or r["result_errors"]:
                add(f"{tag}/{case}: completes with correct data", False,
                    f"exit={r['exit']} probe={r['probe_status']} errors={r['probe_errors']} "
                    f"deadlock={r['deadlock']} result_errors={r['result_errors']}")
            if r["invariant_errors"]:
                add(f"{tag}/{case}: invariants", False, "; ".join(r["invariant_errors"]))
    ok_runs = sum(1 for c in results.values() for r in c.values()
                  if r["exit"] == 0 and r["probe_status"] == "PASS" and not r["result_errors"])
    add("all runs complete with host-verified data", ok_runs == sum(len(c) for c in results.values()),
        f"{ok_runs}/{sum(len(c) for c in results.values())}")
    keys = ("cycles", "insn", "l2_accesses", "checksum")
    if "ref_off" in results and "off" in results:
        diff = [c for c in results["off"] if any(results["off"][c][k] != results["ref_off"][c][k] for k in keys)]
        add("off == unmodified reference (cycles, insn, L2 accesses, checksum)", not diff, f"differs={diff}")
    if "ideal_identity" in results and "off" in results:
        diff = [c for c in results["off"] if any(results["off"][c][k] != results["ideal_identity"][c][k]
                                                 for k in keys)]
        add("ideal+identity == off", not diff, f"differs={diff}")
    latency_table = []
    if not profile_lines:  # the known answers below assume the paper profile
        checks += property_checks(results)
    else:
        checks += profile_checks(results)
    if "hwre" in results:
        hw, latency_table = hwre_checks(results)
        checks += hw
    status = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    report = {"status": status, "config": args.config, "build": str(args.build.resolve()),
              "profile": str(profile_path) if profile_path else None,
              "profile_lines": profile_lines, "latency": latency_table,
              "ref_build": str(args.ref_build.resolve()) if args.ref_build else None,
              "probe": str(PROBE), "checks": checks,
              "runs": {t: {c: {k: v for k, v in r.items() if k != "vm"} for c, r in cs.items()}
                       for t, cs in results.items()},
              "vm_stats": {t: {c: r["vm"] for c, r in cs.items()} for t, cs in results.items()},
              "evidence_class": "SIMULATOR_SELF_CONSISTENCY_NOT_HARDWARE_ACCURACY"}
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    lines = [f"# gpu_vm validation ({args.config}"
             + (f", profile {profile_path.name}" if profile_path else "") + f"): {status}", "",
             "| check | status | detail |", "| --- | --- | --- |"]
    lines += [f"| {c['check']} | {c['status']} | {c['detail']} |" for c in checks]
    if latency_table:
        lines += ["", "| steady-state dependent load | case | core cycles | added |",
                  "| --- | --- | ---: | ---: |"]
        lines += [f"| {t['level']} | {t['case']} | {t['cycles']} | {t.get('added', '-')} |"
                  for t in latency_table]
    lines += ["", "| run | case | cycles | probe | walks | PTE reads | L1 hit rate |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for tag in sorted(results):
        for case in sorted(results[tag]):
            r = results[tag][case]
            v = r["vm"]
            lines.append(f"| {tag} | {case} | {r['cycles']} | {r['probe_status']} | "
                         f"{v.get('gpu_vm_walks_completed', '-')} | {v.get('gpu_vm_pte_reads_issued', '-')} | "
                         f"{v.get('gpu_vm_l1_hit_rate', '-')} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"{status}: {out / 'summary.md'}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
