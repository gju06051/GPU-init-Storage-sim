#!/usr/bin/env python3
"""Parse gpu_vm statistics from simulator stdout and check conservation and
capacity invariants of the address-translation model.

The invariants are properties the design guarantees (see
docs/address_translation/design.md, "Statistics" and "Validation"), not
copies of the implementation: every accepted request is translated and
re-injected exactly once, every L1 miss is answered exactly once, every walk
issues and consumes its PTE reads, nothing is left in flight, and no
structure exceeds its configured capacity.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

_SCALAR = re.compile(r"^(gpu_vm_[a-z0-9_]+) = (\S+)$")
_LIST = re.compile(r"^(gpu_vm_[a-z0-9_]+) = ?(\d+(?:,\d+)*)$")
_DRAIN = re.compile(r"^gpu_vm_drain: (.*)$")
_GPC_DRAIN = re.compile(r"^gpu_vm_drain_gpc: (.*)$")
_CONFIG = re.compile(r"^GPU VM config: (.*)$")


def parse(text: str) -> dict:
    """Return the last cumulative block, retaining earlier kernel snapshots."""
    stats: dict = {}
    drain: dict = {}
    config: dict = {}
    gpc_drain: dict = {}
    previous: list[dict] = []
    block_config: dict = {}
    for line in text.splitlines():
        if line.startswith("gpu_vm_mode = "):
            if "gpu_vm_mode" in stats:
                previous.append({"stats": stats, "drain": drain,
                                 "gpc_drain": gpc_drain, "config": block_config})
            stats = {}
            drain = {}
            gpc_drain = {}
            block_config = dict(config)
        m = _GPC_DRAIN.match(line)
        if m:
            gpc_drain = dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)
            continue
        m = _DRAIN.match(line)
        if m:
            drain = dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)
            continue
        m = _CONFIG.match(line)
        if m:
            if m.group(1).startswith("mode="):
                config = {}
            for kv in m.group(1).split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    config[k] = v
            continue
        m = _LIST.match(line)
        if m and "," in m.group(2):
            stats[m.group(1)] = [int(x) for x in m.group(2).split(",")]
            continue
        m = _SCALAR.match(line)
        if m:
            value = m.group(2)
            try:
                stats[m.group(1)] = int(value, 16 if value.startswith("0x") else 10)
            except ValueError:
                try:
                    stats[m.group(1)] = float(value)
                except ValueError:
                    stats[m.group(1)] = value
    return {"stats": stats, "drain": drain, "gpc_drain": gpc_drain,
            "config": config, "previous": previous}


# Required inputs to the accounting checks. Validate before arithmetic so a
# truncated or malformed log produces a diagnostic rather than an exception.
_TIMED_COUNTERS = """
l1_access l1_hit l1_miss l1_mshr_merge l1_fill l1_fill_waiters l1_mshr_max
xlat_requests translated_inject_l1 translated_inject_icnt
l2_access l2_hit l2_miss l2_mshr_merge l2_mshr_max l2_queue_max
walks_enqueued walks_started walks_completed walk_queue_max active_walkers_max
pte_reads_issued pte_reads_returned pte_l2_hit pte_l2_miss
pwc_lookup pwc_hit pwc_miss pwc_fill
""".split()
_COUNTER_GROUPS = {
    "gpc_access": "gpc_access gpc_hit gpc_miss gpc_mshr_merge gpc_fill gpc_fill_waiters gpc_mshr_max",
    "gids_xlat": "gids_xlat gids_inject_l1 gids_inject_icnt",
    "walk_range_fill": "walk_range_fill gpc_range_fill pte_range_reads",
    "l2_victim_hit": "l2_victim_hit l2_victim_insert",
    "gpc_victim_hit": "gpc_victim_hit gpc_victim_insert",
}
_TIMED_CONFIG = """walk_steps l1_mshr_entries l2_mshr_entries l2_queue_entries
    walkers walk_queue pwc_entries""".split()
_DRAIN_COUNTERS = ("l1_mshr_entries", "l1_ready", "l2_queue", "l2_mshr",
                   "walk_queue", "active_walkers", "pte_outbound")


def _input_errors(stats: dict, config: dict) -> list[str]:
    mode = stats.get("gpu_vm_mode")
    if mode not in ("ideal", "ideal_l2tlb", "full"):
        return [f"unknown or missing gpu_vm_mode: {mode!r}"]
    required = ["map_collisions"]
    arrays = []
    if mode == "ideal":
        required += ["l1_lookups", "pte_reads_issued", "pte_reads_returned"]
    else:
        required += _TIMED_COUNTERS
        arrays = ["pte_reads_by_step", "walk_mem_reads_hist", "pwc_hit_by_step"]
        for trigger, counters in _COUNTER_GROUPS.items():
            enabled = (trigger == "gpc_access" and config.get("gpc_tlb_entries", "0") != "0"
                       or trigger == "l2_victim_hit" and config.get("l2_tlb_victim_entries", "0") != "0"
                       or trigger == "gids_xlat" and any(k.startswith("gpu_vm_gids_region_") for k in stats))
            if enabled or any("gpu_vm_" + key in stats for key in counters.split()):
                required += counters.split()
    errors = []
    if config.get("mode") != mode:
        errors.append(f"missing or mismatched config mode: {config.get('mode')!r}")
    for key in required + arrays:
        name = "gpu_vm_" + key
        value = stats.get(name)
        valid = (isinstance(value, list) and bool(value) and
                 all(type(v) is int and v >= 0 for v in value)) if key in arrays else (
                     type(value) is int and value >= 0)
        if not valid:
            errors.append(f"missing or invalid counter {name}: {value!r}")
    # Optional statistics must also be well-formed when present.
    for key, value in stats.items():
        if key in ("gpu_vm_mode", "gpu_vm_mapping_policy", "gpu_vm_selftest"):
            continue
        values = value if isinstance(value, list) else [value]
        if not all((isinstance(v, int) or isinstance(v, float) and math.isfinite(v)) and v >= 0 for v in values):
            errors.append(f"invalid statistic {key}: {value!r}")
    numeric_config = """walk_steps walk_fill_range walk_leaf_reads l2_tlb_sub_entries
        gpc_tlb_sub_entries l1_mshr_entries l2_mshr_entries gpc_mshr_entries
        walkers walk_queue l2_queue_entries pwc_entries gpc_tlb_entries
        l2_tlb_victim_entries""".split()
    for key in numeric_config:
        if key in config and not re.fullmatch(r"[0-9]+", str(config[key])):
            errors.append(f"invalid config {key}: {config[key]!r}")
    if config.get("walk_fill_range", "0") not in ("0", "1"):
        errors.append(f"invalid config walk_fill_range: {config['walk_fill_range']!r}")
    dependencies = [] if mode == "ideal" else list(_TIMED_CONFIG)
    if config.get("gpc_tlb_entries", "0") != "0" or "gpu_vm_gpc_access" in stats:
        dependencies += ["gpc_tlb_entries", "gpc_mshr_entries"]
    if config.get("walk_fill_range") == "1":
        dependencies += ["walk_leaf_reads", "l2_tlb_sub_entries"]
        if "gpu_vm_gpc_fill" in stats:
            dependencies += ["gpc_tlb_sub_entries"]
        for key in "walk_range_fill gpc_range_fill pte_range_reads".split():
            if type(stats.get("gpu_vm_" + key)) is not int:
                errors.append(f"missing or invalid counter gpu_vm_{key}")
    if "walkers" in config:
        dependencies += ["walk_queue"]
    for key in dependencies:
        if key not in config:
            errors.append(f"missing config {key}")
    for key in ("walk_steps", "walkers", "l1_mshr_entries", "l2_mshr_entries",
                "walk_leaf_reads", "l2_tlb_sub_entries", "gpc_tlb_sub_entries"):
        if key in config and str(config[key]) == "0":
            errors.append(f"config {key} must be positive")
    return errors


def check(parsed: dict) -> list[str]:
    """Return a list of violated invariants (empty = all hold)."""
    s, d, c = parsed["stats"], parsed["drain"], parsed["config"]
    errors: list[str] = []
    for index, block in enumerate(parsed.get("previous", []), 1):
        # Concurrent kernels may print a snapshot while work remains in flight.
        # Audit accounting only at clean boundaries, and schema at every one.
        earlier = (check(block) if block["drain"].get("clean") == "1" else
                   _input_errors(block["stats"], block["config"]))
        drains = [("drain", _DRAIN_COUNTERS + ("pte_issued", "pte_returned"))]
        if (block["config"].get("gpc_tlb_entries", "0") != "0"
                or "gpu_vm_gpc_access" in block["stats"]):
            drains.append(("gpc_drain", ("gpc_queue", "gpc_mshr")))
        for name, counters in drains:
            drain = block.get(name, {})
            if drain.get("clean") not in ("0", "1") or any(
                    not re.fullmatch(r"[0-9]+", str(drain.get(key, ""))) for key in counters):
                earlier.append(f"missing or invalid {name}: {drain}")
        errors += [f"statistics block {index}: {error}" for error in earlier]

    def need(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    if not s:
        return ["no gpu_vm statistics found"]
    input_errors = _input_errors(s, c)
    if input_errors:
        return errors + input_errors
    mode = s.get("gpu_vm_mode")
    need(d.get("clean") == "1", f"drain not clean: {d}")
    for key in _DRAIN_COUNTERS:
        need(d.get(key) == "0", f"drain has missing or pending {key}: {d.get(key)}")
    for suffix in ("issued", "returned"):
        key = f"pte_{suffix}"
        value = d.get(key, "")
        need(bool(re.fullmatch(r"[0-9]+", str(value)))
             and int(value) == s[f"gpu_vm_pte_reads_{suffix}"],
             f"drain {key} is missing, invalid or differs from gpu_vm_pte_reads_{suffix}")
    need(s.get("gpu_vm_map_collisions", 0) == 0, "physical mapping collisions")
    if c.get("gpc_tlb_entries", "0") != "0" or "gpu_vm_gpc_access" in s:
        gd = parsed.get("gpc_drain", {})
        need(gd.get("clean") == "1", f"GPC drain not clean: {gd}")
        for key in ("gpc_queue", "gpc_mshr"):
            need(gd.get(key) == "0", f"GPC drain has missing or pending {key}: {gd.get(key)}")
    if mode == "ideal":
        need(s.get("gpu_vm_l1_lookups", 0) == 0, "ideal mode used the L1 TLB")
        need(s.get("gpu_vm_pte_reads_issued") == s.get("gpu_vm_pte_reads_returned") == 0,
             "ideal mode walked")
        return errors

    g = s.get
    need(g("gpu_vm_l1_access") == g("gpu_vm_l1_hit") + g("gpu_vm_l1_miss")
         + g("gpu_vm_l1_mshr_merge"), "l1_access != hit + miss + merge")
    need(g("gpu_vm_l1_fill") == g("gpu_vm_l1_miss"),
         "an L1 MSHR entry was not filled exactly once")
    need(g("gpu_vm_l1_fill_waiters") == g("gpu_vm_l1_miss")
         + g("gpu_vm_l1_mshr_merge"), "an L1 MSHR waiter was not woken exactly once")
    need(g("gpu_vm_xlat_requests") == g("gpu_vm_l1_access"),
         "a request was not translated exactly once")
    need(g("gpu_vm_translated_inject_l1") + g("gpu_vm_translated_inject_icnt")
         == g("gpu_vm_xlat_requests"), "a translated request was not re-injected exactly once")
    if "gpu_vm_gpc_access" in s:
        # per-GPC TLB level (docs/address_translation/hw_profile.md)
        need(g("gpu_vm_gpc_access") == g("gpu_vm_l1_miss"),
             "an L1 miss was not served exactly once by its GPC TLB")
        need(g("gpu_vm_gpc_access") == g("gpu_vm_gpc_hit") + g("gpu_vm_gpc_miss")
             + g("gpu_vm_gpc_mshr_merge"), "gpc_access != hit + miss + merge")
        need(g("gpu_vm_gpc_fill") == g("gpu_vm_gpc_miss"),
             "a GPC MSHR entry was not filled exactly once")
        need(g("gpu_vm_gpc_fill_waiters") == g("gpu_vm_gpc_miss")
             + g("gpu_vm_gpc_mshr_merge"), "a GPC MSHR waiter was not woken exactly once")
        need(g("gpu_vm_l2_access") == g("gpu_vm_gpc_miss"),
             "a GPC TLB miss was not served exactly once by the shared TLB")
    else:
        need(g("gpu_vm_l2_access") == g("gpu_vm_l1_miss"),
             "an L1 miss was not served exactly once by the L2 TLB")
    for level in ("l2", "gpc"):
        if f"gpu_vm_{level}_victim_hit" in s:
            need(g(f"gpu_vm_{level}_victim_hit") <= g(f"gpu_vm_{level}_victim_insert"),
                 f"{level} victim-buffer hits exceed insertions")
    need(g("gpu_vm_l2_access") == g("gpu_vm_l2_hit") + g("gpu_vm_l2_miss")
         + g("gpu_vm_l2_mshr_merge"), "l2_access != hit + miss + merge")
    need(g("gpu_vm_walks_enqueued") == g("gpu_vm_l2_miss"), "walks != L2 misses")
    need(g("gpu_vm_walks_started") == g("gpu_vm_walks_enqueued"), "a walk never started")
    need(g("gpu_vm_walks_completed") == g("gpu_vm_walks_started"), "a walk never completed")
    need(g("gpu_vm_pte_reads_issued") == g("gpu_vm_pte_reads_returned"),
         "a PTE read was lost or duplicated")
    by_step = g("gpu_vm_pte_reads_by_step", [])
    need(sum(by_step) == g("gpu_vm_pte_reads_issued"), "PTE reads by step do not add up")
    hist = g("gpu_vm_walk_mem_reads_hist", [])
    # The histogram counts the levels a walk read from memory; a range-filling
    # walk (-vm_walk_fill_range) reads its leaf level as several sectors.
    need(sum(i * n for i, n in enumerate(hist)) + g("gpu_vm_pte_range_reads", 0)
         == g("gpu_vm_pte_reads_issued"), "per-walk PTE read counts do not add up")
    need(sum(hist) == g("gpu_vm_walks_completed"), "walk histogram != completed walks")
    need(g("gpu_vm_pte_l2_hit") + g("gpu_vm_pte_l2_miss") == g("gpu_vm_pte_reads_returned"),
         "a PTE read has no recorded L2 outcome")
    need(g("gpu_vm_pwc_hit") + g("gpu_vm_pwc_miss") == g("gpu_vm_pwc_lookup"),
         "PWC hit + miss != lookups")
    pwc_enabled = int(c["pwc_entries"]) > 0
    need(g("gpu_vm_pwc_lookup") == (g("gpu_vm_walks_started") if pwc_enabled else 0),
         "PWC lookups != walks when enabled, or nonzero when disabled")
    pwc_steps = g("gpu_vm_pwc_hit_by_step")
    need(sum(pwc_steps) == g("gpu_vm_pwc_hit"), "PWC hits by step do not add up")
    steps = int(c.get("walk_steps", 0) or 0)
    if steps:
        need(len(hist) == max(steps, 4) + 1 and all(n == 0 for n in hist[steps + 1:]),
             "a walk read more levels than the radix table has")
        need(hist[0] == 0 if hist else True, "a walk completed without any PTE read")
        need(len(by_step) == max(steps, 4) and all(n == 0 for n in by_step[steps:]),
             "PTE reads by step do not match the radix depth")
        need(len(pwc_steps) == max(steps, 4) and all(n == 0 for n in pwc_steps[steps - 1:]),
             "PWC hit at a leaf or beyond the radix depth")
        if len(by_step) >= steps and len(hist) > steps:
            leaf_reads = int(c.get("walk_leaf_reads", "1")) if c.get("walk_fill_range") == "1" else 1
            need(by_step[steps - 1] == leaf_reads * g("gpu_vm_walks_completed"),
                 "each walk must read its leaf exactly once (or its full leaf block)")
            for step in range(steps - 1):
                need(by_step[step] == sum(hist[steps - step:steps + 1]),
                     f"PTE reads at step {step} disagree with walk depths")
            need(g("gpu_vm_pwc_fill") == (sum(by_step[:steps - 1]) if pwc_enabled else 0),
                 "PWC fills != non-leaf PTE reads when enabled, or nonzero when disabled")
            if not pwc_enabled:
                need(hist[steps] == g("gpu_vm_walks_completed"), "PWC-disabled walk skipped levels")
    if mode == "ideal_l2tlb":
        need(g("gpu_vm_l2_hit") == g("gpu_vm_l2_access"), "ideal L2 TLB must hit every access")
        need(g("gpu_vm_walks_started") == g("gpu_vm_pte_reads_issued") == 0,
             "ideal L2 TLB started a page walk")
    # GIDS native children translated by the SMs (GIDS_NATIVE_CHILD_PATH):
    # each accepted translation was re-injected once, as part of the totals.
    if "gpu_vm_gids_xlat" in s:
        need(g("gpu_vm_gids_inject_l1") + g("gpu_vm_gids_inject_icnt") == g("gpu_vm_gids_xlat"),
             "a GIDS child translation was not re-injected exactly once")
        need(g("gpu_vm_gids_xlat") <= g("gpu_vm_xlat_requests"),
             "GIDS child translations exceed all translations")
        need(g("gpu_vm_gids_inject_l1") <= g("gpu_vm_translated_inject_l1") and
             g("gpu_vm_gids_inject_icnt") <= g("gpu_vm_translated_inject_icnt"),
             "GIDS child injections exceed all injections")
    # capacity bounds (keys printed on the "GPU VM config:" lines)
    def cfg(key):
        return int(c[key]) if key in c else None
    if cfg("walk_fill_range"):
        extra = cfg("walk_leaf_reads") - 1
        need(g("gpu_vm_pte_range_reads") == extra * g("gpu_vm_walks_completed"),
             "a range-filling walk did not read its whole leaf block")
        need(g("gpu_vm_walk_range_fill")
             <= (cfg("l2_tlb_sub_entries") - 1) * g("gpu_vm_walks_completed"),
             "a walk installed more pages than its range holds")
        if "gpu_vm_gpc_fill" in s:
            need(g("gpu_vm_gpc_range_fill")
                 <= (cfg("gpc_tlb_sub_entries") - 1) * g("gpu_vm_gpc_fill"),
                 "a GPC fill installed more pages than its range holds")
    elif "gpu_vm_walk_range_fill" in s:
        need(g("gpu_vm_walk_range_fill") == g("gpu_vm_gpc_range_fill")
             == g("gpu_vm_pte_range_reads") == 0, "range fill without -vm_walk_fill_range")
    if cfg("l1_mshr_entries") is not None:
        need(g("gpu_vm_l1_mshr_max") <= cfg("l1_mshr_entries"), "L1 MSHR over capacity")
    if cfg("l2_mshr_entries") is not None:
        need(g("gpu_vm_l2_mshr_max") <= cfg("l2_mshr_entries"), "L2 MSHR over capacity")
    if cfg("gpc_mshr_entries") is not None and "gpu_vm_gpc_mshr_max" in s:
        need(g("gpu_vm_gpc_mshr_max") <= cfg("gpc_mshr_entries"), "GPC MSHR over capacity")
    if cfg("walkers") is not None:
        need(g("gpu_vm_active_walkers_max") <= cfg("walkers"), "more active walkers than walkers")
        need(g("gpu_vm_walk_queue_max") <= cfg("walk_queue") + cfg("walkers"),
             "walk queue over capacity")
    if cfg("l2_queue_entries"):
        need(g("gpu_vm_l2_queue_max") <= cfg("l2_queue_entries"), "L2 TLB queue over capacity")
    return errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stdout", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    bad = 0
    for path in args.stdout:
        parsed = parse(path.read_text(errors="replace"))
        errs = check(parsed)
        bad += bool(errs)
        if args.json:
            print(json.dumps({"path": str(path), "errors": errs}))
        else:
            print(f"{'PASS' if not errs else 'FAIL'} {path}" + "".join(f"\n  - {e}" for e in errs))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
