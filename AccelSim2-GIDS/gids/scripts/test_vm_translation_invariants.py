#!/usr/bin/env python3
"""Unit tests of the gpu_vm statistics gate (vm_translation_invariants.py).

A self-consistent statistics block must pass, and each single accounting
fault the gate exists to catch (a lost or duplicated request, walk or PTE
read, an unclean drain, a capacity overrun, a placement collision) must fail
on its own.  The simulator-side behaviour is exercised by
run_vm_translation_validation.py.
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import vm_translation_invariants as inv
import run_vm_translation_validation as runner

CONFIG = (
    "GPU VM config: mode=full page_size=65536 mapping=contiguous seed=1 "
    "phys_mem=85899345920 pa_namespace_bit=48 walk_steps=4\n"
    "GPU VM config: l1_tlb_entries=32 l1_tlb_assoc=0 l1_tlb_latency=10 "
    "l1_tlb_ports=4 l1_mshr_entries=32 l1_mshr_merge=192 l2_tlb_entries=1024 "
    "l2_tlb_assoc=16 l2_tlb_latency=80 l2_tlb_ports=8 l2_mshr_entries=128 "
    "l2_mshr_merge=0 l2_queue_entries=0\n"
    "GPU VM config: walkers=32 walk_queue=128 pwc_entries=32 pwc_assoc=0 "
    "pwc_latency=10 pwc_ports=4 pte_inject_per_cluster=1 translated_scan=8 "
    "flush_at_kernel_launch=0\n")

# 100 requests: 60 L1 hits, 10 L1 misses (new entries), 30 merges; the 10 L2
# accesses are 4 hits, 5 misses, 1 merge; 5 walks read 4+1+1+1+4 = 11 PTEs.
GOOD = {
    "gpu_vm_mode": "full", "gpu_vm_map_collisions": 0,
    "gpu_vm_l1_access": 100, "gpu_vm_l1_hit": 60, "gpu_vm_l1_miss": 10,
    "gpu_vm_l1_mshr_merge": 30, "gpu_vm_l1_fill": 10, "gpu_vm_l1_fill_waiters": 40,
    "gpu_vm_l1_mshr_max": 7, "gpu_vm_xlat_requests": 100,
    "gpu_vm_translated_inject_l1": 90, "gpu_vm_translated_inject_icnt": 10,
    "gpu_vm_l2_access": 10, "gpu_vm_l2_hit": 4, "gpu_vm_l2_miss": 5,
    "gpu_vm_l2_mshr_merge": 1, "gpu_vm_l2_mshr_max": 3, "gpu_vm_l2_queue_max": 9,
    "gpu_vm_walks_enqueued": 5, "gpu_vm_walks_started": 5, "gpu_vm_walks_completed": 5,
    "gpu_vm_walk_queue_max": 2, "gpu_vm_active_walkers_max": 3,
    "gpu_vm_walk_mem_reads_hist": [0, 3, 0, 0, 2],
    "gpu_vm_pte_reads_issued": 11, "gpu_vm_pte_reads_returned": 11,
    "gpu_vm_pte_reads_by_step": [2, 2, 2, 5],
    "gpu_vm_pte_l2_hit": 6, "gpu_vm_pte_l2_miss": 5,
    "gpu_vm_pwc_lookup": 5, "gpu_vm_pwc_hit": 3, "gpu_vm_pwc_miss": 2, "gpu_vm_pwc_fill": 6,
    "gpu_vm_pwc_hit_by_step": [0, 0, 3, 0],
}
DRAIN = ("gpu_vm_drain: clean=1 l1_mshr_entries=0 l1_ready=0 l2_queue=0 l2_mshr=0 "
         "walk_queue=0 active_walkers=0 pte_outbound=0 pte_issued=11 pte_returned=11\n")


def render(stats, drain=None):
    if drain is None:
        drain = DRAIN.replace("pte_issued=11", f"pte_issued={stats.get('gpu_vm_pte_reads_issued', 0)}")
        drain = drain.replace("pte_returned=11", f"pte_returned={stats.get('gpu_vm_pte_reads_returned', 0)}")
    lines = [CONFIG.replace("mode=full", "mode=" + stats.get("gpu_vm_mode", "full"))]
    for key, value in stats.items():
        if isinstance(value, list):
            lines.append(f"{key} = {','.join(str(v) for v in value)}\n")
        else:
            lines.append(f"{key} = {value}\n")
    lines.append(drain)
    if "gpu_vm_gpc_access" in stats:
        lines.append("gpu_vm_drain_gpc: clean=1 gpc_queue=0 gpc_mshr=0\n")
    return "".join(lines)


def errors(stats, drain=None):
    return inv.check(inv.parse(render(stats, drain)))


class InvariantGateTest(unittest.TestCase):
    def test_consistent_block_passes(self):
        self.assertEqual(errors(GOOD), [])

    def test_last_block_wins(self):
        stale = dict(GOOD, gpu_vm_l1_access=1)
        text = render(stale) + render(GOOD)
        parsed = inv.parse(text)
        self.assertEqual(parsed["stats"], GOOD)
        self.assertIn("statistics block 1: l1_access", " ".join(inv.check(parsed)))

    def test_inflight_intermediate_snapshot_need_not_be_drained(self):
        pending = dict(GOOD, gpu_vm_walks_completed=4)
        drain = DRAIN.replace("clean=1", "clean=0").replace("active_walkers=0", "active_walkers=1")
        parsed = inv.parse(render(pending, drain) + render(GOOD))
        self.assertEqual(inv.check(parsed), [])

    def test_intermediate_snapshot_must_have_complete_schema(self):
        partial = dict(GOOD)
        del partial["gpu_vm_pte_reads_returned"]
        parsed = inv.parse(render(partial, DRAIN.replace("clean=1", "clean=0")) + render(GOOD))
        self.assertTrue(inv.check(parsed))
        parsed = inv.parse(render(GOOD, "") + render(GOOD))
        self.assertTrue(inv.check(parsed))

    def test_invalid_intermediate_drain_cannot_be_hidden(self):
        pending = DRAIN.replace("clean=1", "clean=0")
        for drain in ("", pending.replace("clean=0", "clean=garbage"),
                      pending.replace("l1_ready=0", "l1_ready=-1"),
                      pending.replace(" pte_issued=11", ""),
                      pending.replace("pte_returned=11", "pte_returned=bad"),
                      DRAIN.replace(" pte_issued=11", "")):
            with self.subTest(drain=drain):
                self.assertTrue(inv.check(inv.parse(render(GOOD, drain) + render(GOOD))))

    def test_truncated_last_block_does_not_reuse_previous_stats_or_drain(self):
        parsed = inv.parse(render(GOOD) + "gpu_vm_mode = full\n")
        self.assertEqual(parsed["stats"], {"gpu_vm_mode": "full"})
        self.assertEqual(parsed["drain"], {})
        self.assertTrue(inv.check(parsed))

    def test_missing_or_invalid_counters_fail_without_crashing(self):
        for key, value in GOOD.items():
            if key == "gpu_vm_mode":
                continue
            for replacement in (None, "invalid", -1):
                with self.subTest(key=key, replacement=replacement):
                    broken = dict(GOOD)
                    if replacement is None:
                        del broken[key]
                    else:
                        broken[key] = replacement
                    self.assertTrue(errors(broken))

    def test_unknown_mode_fails(self):
        self.assertTrue(errors(dict(GOOD, gpu_vm_mode="typo")))

    def test_clean_flag_does_not_hide_pending_requests(self):
        self.assertTrue(errors(GOOD, DRAIN.replace("l1_ready=0", "l1_ready=1")))

    def test_final_drain_pte_totals_must_match_stats(self):
        for key in ("pte_issued", "pte_returned"):
            for replacement in ("", f" {key}=invalid", f" {key}=-1", f" {key}=10"):
                with self.subTest(key=key, replacement=replacement):
                    self.assertTrue(errors(GOOD, DRAIN.replace(f" {key}=11", replacement)))

    def test_runner_requires_stats_when_translation_is_enabled(self):
        missing = inv.parse("VM_PROBE_RESULT mode=stream status=PASS")
        for mode in ("ideal", "ideal_l2tlb", "full", "1", "2", "3"):
            self.assertTrue(runner.check_run_invariants(missing, f"-vm_mode {mode}\n"))
        for config in ("", "-vm_mode off", "-vm_mode 0", "-vm_mode full\n-vm_mode off"):
            self.assertEqual(runner.check_run_invariants(missing, config), [])
        self.assertTrue(runner.check_run_invariants(inv.parse(render(GOOD)), "-vm_mode ideal"))
        self.assertTrue(runner.check_run_invariants(inv.parse(render(GOOD)), "-vm_mode off"))
        self.assertTrue(runner.check_run_invariants(inv.parse("GPU VM config: mode=full\n"), "-vm_mode off"))
        self.assertEqual(runner.check_run_invariants(missing, "-vm_mode full -vm_mode off # comment"), [])
        self.assertEqual(runner.check_run_invariants(inv.parse(render(GOOD)), '-vm_mode "full"'), [])
        for malformed in ('-vm_mode "full', '-vm_mode'):
            self.assertTrue(runner.check_run_invariants(missing, malformed))

    def test_hex_region_addresses_are_numeric(self):
        gids = dict(GOOD, gpu_vm_gids_xlat=0, gpu_vm_gids_inject_l1=0, gpu_vm_gids_inject_icnt=0)
        parsed = inv.parse(render(gids) + "gpu_vm_gids_region_va = 0x200000000000\n")
        self.assertEqual(parsed["stats"]["gpu_vm_gids_region_va"], 1 << 45)
        self.assertEqual(inv.check(parsed), [])

    def test_invalid_config_and_optional_counter_groups_fail(self):
        for key in ("walk_steps", "walkers", "l1_mshr_entries"):
            parsed = inv.parse(render(GOOD))
            parsed["config"][key] = "invalid"
            self.assertTrue(inv.check(parsed))
        parsed = inv.parse(render(GOOD))
        parsed["config"].update(walk_fill_range="1")
        self.assertTrue(inv.check(parsed))
        self.assertTrue(errors(dict(GOOD, gpu_vm_gpc_access=10)))
        self.assertTrue(errors(dict(GOOD, gpu_vm_gids_xlat=1)))
        for key, value in (("walk_fill_range", "2"), ("walk_steps", "²"), ("walk_leaf_reads", "0")):
            parsed = inv.parse(render(GOOD))
            parsed["config"][key] = value
            self.assertTrue(inv.check(parsed))

    def test_capacity_config_cannot_be_missing(self):
        for key in inv._TIMED_CONFIG:
            parsed = inv.parse(render(GOOD))
            del parsed["config"][key]
            with self.subTest(key=key):
                self.assertTrue(inv.check(parsed))
        parsed = inv.parse(render(GOOD))
        parsed["config"] = {}
        self.assertTrue(inv.check(parsed))

    def test_counter_groups_trigger_on_any_member_or_enabled_config(self):
        for counter in ("gpu_vm_gpc_hit", "gpu_vm_gids_inject_l1", "gpu_vm_l2_victim_insert"):
            with self.subTest(counter=counter):
                self.assertTrue(errors(dict(GOOD, **{counter: 0})))
        for key in ("gpc_tlb_entries", "l2_tlb_victim_entries"):
            parsed = inv.parse(render(GOOD))
            parsed["config"][key] = "8"
            with self.subTest(config=key):
                self.assertTrue(inv.check(parsed))
        self.assertTrue(errors(dict(GOOD, gpu_vm_gids_region_va=1 << 45)))

    def test_pwc_enabled_and_disabled_contracts(self):
        self.assertTrue(errors(dict(GOOD, gpu_vm_pwc_lookup=0, gpu_vm_pwc_hit=0,
                                    gpu_vm_pwc_miss=0, gpu_vm_pwc_fill=0,
                                    gpu_vm_pwc_hit_by_step=[0, 0, 0, 0])))
        self.assertTrue(errors(dict(GOOD, gpu_vm_pwc_fill=5)))
        self.assertTrue(errors(dict(GOOD, gpu_vm_pwc_hit_by_step=[0, 0, 0, 3])))
        off = dict(GOOD, gpu_vm_pwc_lookup=0, gpu_vm_pwc_hit=0, gpu_vm_pwc_miss=0,
                   gpu_vm_pwc_fill=0, gpu_vm_pwc_hit_by_step=[0, 0, 0, 0],
                   gpu_vm_pte_reads_issued=20, gpu_vm_pte_reads_returned=20,
                   gpu_vm_pte_reads_by_step=[5, 5, 5, 5], gpu_vm_pte_l2_hit=15,
                   gpu_vm_walk_mem_reads_hist=[0, 0, 0, 0, 5])
        parsed = inv.parse(render(off))
        parsed["config"]["pwc_entries"] = "0"
        self.assertEqual(inv.check(parsed), [])
        parsed["stats"]["gpu_vm_pwc_fill"] = 1
        self.assertTrue(inv.check(parsed))
        # Keeping total reads equal cannot conceal a leaf or radix-level error.
        self.assertTrue(errors(dict(GOOD, gpu_vm_pte_reads_by_step=[2, 3, 2, 4])))
        self.assertTrue(errors(dict(GOOD, gpu_vm_pte_reads_by_step=[1, 3, 2, 5])))

    def test_ideal_l2_must_not_walk_and_obeys_queue_capacity(self):
        self.assertTrue(errors(dict(GOOD, gpu_vm_mode="ideal_l2tlb")))
        ideal = dict(GOOD, gpu_vm_mode="ideal_l2tlb", gpu_vm_l2_hit=10,
                     gpu_vm_l2_miss=0, gpu_vm_l2_mshr_merge=0, gpu_vm_pwc_lookup=0,
                     gpu_vm_pwc_hit=0, gpu_vm_pwc_miss=0, gpu_vm_pwc_fill=0,
                     gpu_vm_pwc_hit_by_step=[0, 0, 0, 0], gpu_vm_walks_enqueued=0,
                     gpu_vm_walks_started=0, gpu_vm_walks_completed=0,
                     gpu_vm_pte_reads_issued=0, gpu_vm_pte_reads_returned=0,
                     gpu_vm_pte_reads_by_step=[0, 0, 0, 0], gpu_vm_pte_l2_hit=0,
                     gpu_vm_pte_l2_miss=0, gpu_vm_walk_mem_reads_hist=[0, 0, 0, 0, 0])
        parsed = inv.parse(render(ideal))
        self.assertEqual(inv.check(parsed), [])
        parsed["config"]["l2_queue_entries"] = "1"
        self.assertIn("L2 TLB queue over capacity", inv.check(parsed))

    def test_each_fault_is_caught(self):
        faults = {
            "request translated twice": {"gpu_vm_xlat_requests": 101},
            "request never re-injected": {"gpu_vm_translated_inject_l1": 89},
            "merge woken twice": {"gpu_vm_l1_fill_waiters": 41},
            "L1 miss answered twice": {"gpu_vm_l2_access": 11, "gpu_vm_l2_hit": 5},
            "walk lost": {"gpu_vm_walks_completed": 4},
            "PTE read lost": {"gpu_vm_pte_reads_returned": 10},
            "per-walk reads inconsistent": {"gpu_vm_walk_mem_reads_hist": [0, 4, 0, 0, 1]},
            "PTE without L2 outcome": {"gpu_vm_pte_l2_miss": 4},
            "walk deeper than the table": {"gpu_vm_walk_mem_reads_hist": [0, 3, 0, 0, 1, 1]},
            "L1 MSHR over capacity": {"gpu_vm_l1_mshr_max": 33},
            "L2 MSHR over capacity": {"gpu_vm_l2_mshr_max": 129},
            "walkers over capacity": {"gpu_vm_active_walkers_max": 33},
            "placement collision": {"gpu_vm_map_collisions": 1},
            "hit/miss split broken": {"gpu_vm_l1_hit": 61},
        }
        for name, change in faults.items():
            with self.subTest(fault=name):
                self.assertTrue(errors(dict(GOOD, **change)), name)

    def test_gpc_level(self):
        # 10 L1 misses reach the GPC TLBs: 5 hits, 4 misses, 1 merge; the 4
        # GPC misses are the shared TLB's accesses (2 hits, 1 miss, 1 merge).
        gpc = dict(GOOD, gpu_vm_gpc_access=10, gpu_vm_gpc_hit=5, gpu_vm_gpc_miss=4,
                   gpu_vm_gpc_mshr_merge=1, gpu_vm_gpc_fill=4, gpu_vm_gpc_fill_waiters=5,
                   gpu_vm_gpc_mshr_max=2, gpu_vm_l2_access=4, gpu_vm_l2_hit=2,
                   gpu_vm_l2_miss=1, gpu_vm_l2_mshr_merge=1, gpu_vm_walks_enqueued=1,
                   gpu_vm_walks_started=1, gpu_vm_walks_completed=1,
                   gpu_vm_walk_mem_reads_hist=[0, 0, 0, 0, 0, 1],
                   gpu_vm_pte_reads_issued=5, gpu_vm_pte_reads_returned=5,
                   gpu_vm_pte_reads_by_step=[1, 1, 1, 1, 1], gpu_vm_pte_l2_hit=2,
                   gpu_vm_pte_l2_miss=3, gpu_vm_pwc_lookup=1, gpu_vm_pwc_hit=0,
                   gpu_vm_pwc_miss=1, gpu_vm_pwc_fill=4, gpu_vm_pwc_hit_by_step=[0] * 5,
                   gpu_vm_l2_victim_hit=1, gpu_vm_l2_victim_insert=3)
        cfg5 = CONFIG.replace("walk_steps=4", "walk_steps=5") + (
            "GPU VM config: pt_format=nvidia_v2 sms_per_tpc=2 gpc_tpcs=8,8 "
            "gpc_tlb_entries=2048 gpc_tlb_assoc=8 gpc_tlb_latency=9 gpc_tlb_ports=4 "
            "gpc_mshr_entries=128 gpc_mshr_merge=0 gpc_tlb_sub_entries=16 "
            "gpc_tlb_index=xor l2_tlb_sub_entries=16 l2_tlb_index=xor l2_tlb_slices=2 "
            "l2_tlb_victim_entries=8\n")

        def check(stats):
            text = render(stats).replace(CONFIG, cfg5)
            return inv.check(inv.parse(text))

        self.assertEqual(check(gpc), [])
        clean = render(gpc).replace(CONFIG, cfg5)
        for drain_change in ("gpu_vm_drain_gpc: clean=1 gpc_queue=1 gpc_mshr=0\n", ""):
            bad = clean.replace("gpu_vm_drain_gpc: clean=1 gpc_queue=0 gpc_mshr=0\n", drain_change)
            self.assertTrue(inv.check(inv.parse(bad)))
        pending = clean.replace("gpu_vm_drain: clean=1", "gpu_vm_drain: clean=0")
        pending = pending.replace("gpu_vm_drain_gpc: clean=1 gpc_queue=0",
                                  "gpu_vm_drain_gpc: clean=0 gpc_queue=2")
        self.assertEqual(inv.check(inv.parse(pending + render(GOOD))), [])
        for line in ("", "gpu_vm_drain_gpc: clean=garbage gpc_queue=2 gpc_mshr=0\n",
                     "gpu_vm_drain_gpc: clean=0 gpc_queue=2\n"):
            bad = pending.replace("gpu_vm_drain_gpc: clean=0 gpc_queue=2 gpc_mshr=0\n", line)
            self.assertTrue(inv.check(inv.parse(bad + render(GOOD))))
        faults = {
            "L1 miss skipped the GPC TLB": {"gpu_vm_gpc_access": 9, "gpu_vm_gpc_hit": 4},
            "GPC miss answered twice": {"gpu_vm_l2_access": 5, "gpu_vm_l2_hit": 3},
            "GPC merge woken twice": {"gpu_vm_gpc_fill_waiters": 6},
            "GPC MSHR over capacity": {"gpu_vm_gpc_mshr_max": 129},
            "victim hit without insertion": {"gpu_vm_l2_victim_hit": 4},
        }
        for name, change in faults.items():
            with self.subTest(fault=name):
                self.assertTrue(check(dict(gpc, **change)), name)

    def test_range_fill(self):
        # One 5-level walk that fills its range: the leaf block is 4 sectors
        # (5 + 3 reads), 15 more pages go into the shared TLB and 30 are
        # copied into GPC TLBs by the 4 GPC fills.
        gpc = dict(GOOD, gpu_vm_gpc_access=10, gpu_vm_gpc_hit=5, gpu_vm_gpc_miss=4,
                   gpu_vm_gpc_mshr_merge=1, gpu_vm_gpc_fill=4, gpu_vm_gpc_fill_waiters=5,
                   gpu_vm_gpc_mshr_max=2, gpu_vm_l2_access=4, gpu_vm_l2_hit=2,
                   gpu_vm_l2_miss=1, gpu_vm_l2_mshr_merge=1, gpu_vm_walks_enqueued=1,
                   gpu_vm_walks_started=1, gpu_vm_walks_completed=1,
                   gpu_vm_walk_mem_reads_hist=[0, 0, 0, 0, 0, 1],
                   gpu_vm_pte_reads_issued=8, gpu_vm_pte_reads_returned=8,
                   gpu_vm_pte_reads_by_step=[1, 1, 1, 1, 4], gpu_vm_pte_l2_hit=5,
                   gpu_vm_pte_l2_miss=3, gpu_vm_pwc_lookup=1, gpu_vm_pwc_hit=0,
                   gpu_vm_pwc_miss=1, gpu_vm_pwc_fill=4, gpu_vm_pwc_hit_by_step=[0] * 5,
                   gpu_vm_walk_range_fill=15, gpu_vm_gpc_range_fill=30,
                   gpu_vm_pte_range_reads=3, gpu_vm_l2_victim_hit=0, gpu_vm_l2_victim_insert=0)
        hw = ("GPU VM config: pt_format=nvidia_v2 sms_per_tpc=2 gpc_tpcs=8,8 "
              "gpc_tlb_entries=2048 gpc_tlb_assoc=8 gpc_tlb_latency=9 gpc_tlb_ports=4 "
              "gpc_mshr_entries=128 gpc_mshr_merge=0 gpc_tlb_sub_entries=16 "
              "gpc_tlb_index=xor l2_tlb_sub_entries=16 l2_tlb_index=xor l2_tlb_slices=2 "
              "l2_tlb_victim_entries=8 walk_fill_range=%d walk_leaf_reads=%d\n")
        cfg = CONFIG.replace("walk_steps=4", "walk_steps=5")

        def check(stats, fill=(1, 4)):
            text = render(stats).replace(CONFIG, cfg + hw % fill)
            return inv.check(inv.parse(text))

        self.assertEqual(check(gpc), [])
        faults = {
            "leaf block read short": {"gpu_vm_pte_range_reads": 2, "gpu_vm_pte_reads_issued": 7,
                                      "gpu_vm_pte_reads_returned": 7, "gpu_vm_pte_l2_hit": 4,
                                      "gpu_vm_pte_reads_by_step": [1, 1, 1, 1, 3]},
            "walk filled beyond its range": {"gpu_vm_walk_range_fill": 16},
            "GPC fill beyond its range": {"gpu_vm_gpc_range_fill": 61},
        }
        for name, change in faults.items():
            with self.subTest(fault=name):
                self.assertTrue(check(dict(gpc, **change)), name)
        # Without the option nothing may be range-filled.
        plain = dict(gpc, gpu_vm_pte_reads_issued=5, gpu_vm_pte_reads_returned=5,
                     gpu_vm_pte_reads_by_step=[1, 1, 1, 1, 1], gpu_vm_pte_l2_hit=2,
                     gpu_vm_pte_range_reads=0, gpu_vm_walk_range_fill=0,
                     gpu_vm_gpc_range_fill=0)
        self.assertEqual(check(plain, (0, 1)), [])
        self.assertTrue(check(dict(plain, gpu_vm_walk_range_fill=1), (0, 1)))

    def test_gids_children(self):
        # 10 of the 90 L1D and 10 icnt re-injections were GIDS children.
        kids = dict(GOOD, gpu_vm_gids_xlat=20, gpu_vm_gids_inject_l1=10,
                    gpu_vm_gids_inject_icnt=10)
        self.assertEqual(errors(kids), [])
        self.assertTrue(errors(dict(kids, gpu_vm_gids_inject_l1=9)))
        self.assertTrue(errors(dict(kids, gpu_vm_gids_xlat=101, gpu_vm_gids_inject_l1=91)))

    def test_unclean_drain_fails(self):
        dirty = DRAIN.replace("clean=1", "clean=0").replace("walk_queue=0", "walk_queue=1")
        self.assertIn("drain not clean", " ".join(errors(GOOD, dirty)))

    def test_missing_stats_fail(self):
        self.assertEqual(inv.check(inv.parse("no vm output\n")), ["no gpu_vm statistics found"])

    def test_ideal_mode_must_not_walk(self):
        ideal = {"gpu_vm_mode": "ideal", "gpu_vm_map_collisions": 0,
                 "gpu_vm_l1_lookups": 0, "gpu_vm_pte_reads_issued": 0,
                 "gpu_vm_pte_reads_returned": 0}
        self.assertEqual(errors(ideal), [])
        self.assertTrue(errors(ideal, DRAIN))
        self.assertTrue(errors(dict(ideal, gpu_vm_pte_reads_issued=4)))
        self.assertTrue(errors(dict(ideal, gpu_vm_pte_reads_returned=4)))


class ValidationRunnerTest(unittest.TestCase):
    OUTPUT = ("gpu_tot_sim_cycle = 100\ngpu_tot_sim_insn = 12\nL2_total_cache_accesses = 8\n"
              "VM_PROBE_RESULT mode=stream status=PASS checked=16 errors=0 checksum=abcd\n")

    def test_complete_probe_output(self):
        self.assertEqual(runner.check_run_output(self.OUTPUT, "--mode stream"), [])

    def test_incomplete_or_contradictory_success_cannot_pass(self):
        broken = [
            self.OUTPUT.replace("errors=0", "errors=1"),
            self.OUTPUT.replace("checked=16", "checked=0"),
            self.OUTPUT.replace("mode=stream", "mode=gather"),
            self.OUTPUT.replace("status=PASS", "status=FAIL"),
            self.OUTPUT + "deadlock detected\n",
            self.OUTPUT + self.OUTPUT,
        ]
        for line in self.OUTPUT.splitlines(keepends=True):
            broken.append(self.OUTPUT.replace(line, ""))
        for output in broken:
            with self.subTest(output=output):
                self.assertTrue(runner.check_run_output(output, "--mode stream"))

    def test_off_baseline_overrides_enabled_profile(self):
        off = next(lines for tag, lines, _ in runner.MATRIX["equivalence"] if tag == "off")
        requested = "-vm_mode full\n" + off.replace(";", "\n")
        self.assertEqual(runner.check_run_invariants(inv.parse(""), requested), [])

    def test_invalid_matrix_selection_fails_before_creating_output(self):
        for groups in ("", "unknown", "modes,modes"):
            with self.subTest(groups=groups), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "results"
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    runner.main(["--out-dir", str(out), "--groups", groups])
                self.assertEqual(raised.exception.code, 2)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
