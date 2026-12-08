#!/usr/bin/env python3
"""GIDS_SM_MAX_OUTSTANDING (M3-1): compiled harness on the shipped per-SM
request-table bodies (ldst_unit::gids_sm_request_table_full / _dispatch /
_retire and shader_core_stats::gids_sm_request_table_totals), source-wiring
contracts (env name and default through the strict helper, the two new
mem_stage_stall_type entries appended after the historical ones, the
admission check ahead of the mem_fetch allocation and the backend's own
admission, the retire at both response-path pops, the evidence lines and
runtime-stat keys, the runner's summary regexes untouched), and the stdout
parser of sm_request_table_stats.py.

The simulator-level behaviour (admission failures, the clamped high-water
mark and the cycle increase under the BaM pattern benchmark) is the M3-1 demo
under results/bam_compat_m3m4_20260916/sm_request_table/demo_*; these tests
pin what that run cannot see: the exact table arithmetic, that the default
(0) never refuses, and that every dispatched access retires exactly once.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import run_fixed_backend_matrix as runner
import run_stage1_v2_native_validation as gate
import sm_request_table_stats as rt

GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"


def between(text: str, start: str, end: str) -> str:
    """Return the source span after the first `start` up to the next `end`."""
    head = text.split(start, 1)
    if len(head) != 2:
        raise AssertionError(f"missing marker: {start!r}")
    return head[1].split(end, 1)[0]


def function_body(source: str, signature: str) -> str:
    """The shipped definition starting at `signature` through its closing brace."""
    start = source.index(signature)
    return source[start:source.index("\n}\n", start) + 3]


def read(name: str) -> str:
    return (CORE / name).read_text()


class EnvContractTests(unittest.TestCase):
    def test_env_name_default_and_strict_helper(self):
        source = read("gids_backend.cc")
        body = function_body(source, "unsigned gids_backend_t::sm_max_outstanding() {")
        self.assertIn('static const unsigned limit = env_u32("GIDS_SM_MAX_OUTSTANDING", 0);', body)
        self.assertEqual(source.count('"GIDS_SM_MAX_OUTSTANDING"'), 1)  # one parse site
        self.assertEqual(rt.ENV_NAME, "GIDS_SM_MAX_OUTSTANDING")
        self.assertEqual(rt.ENV_DEFAULT, 0)
        # env_u32 aborts on trailing text; the accessor adds no parsing of its own.
        self.assertNotIn("getenv", body)
        self.assertNotIn("strtoul", body)

    def test_accessor_is_public_and_the_backend_keeps_the_resolved_value(self):
        header = read("gids_backend.h")
        public = between(header, "class gids_backend_t {\n public:", "\n private:")
        self.assertIn("static unsigned sm_max_outstanding();", public)
        self.assertIn("unsigned m_gids_sm_max_outstanding;", header)
        self.assertIn("m_gids_sm_max_outstanding(sm_max_outstanding()),", read("gids_backend.cc"))
        comment = between(header, "  bool pre_l2_intercept_enabled() const;\n", "  static unsigned sm_max_outstanding();")
        self.assertIn("default 0 = unbounded", comment)
        self.assertIn("pre-L2\n  // intercept path only", comment)

    def test_ldst_unit_reads_the_limit_once_at_construction(self):
        source = read("shader.cc")
        init = function_body(source, "void ldst_unit::init(mem_fetch_interface *icnt,")
        self.assertIn("m_gids_sm_max_outstanding = gids_backend_t::sm_max_outstanding();", init)
        self.assertIn('#include "gids_backend.h"', source)
        self.assertIn("unsigned m_gids_sm_max_outstanding;", read("shader.h"))


class StallTypeContractTests(unittest.TestCase):
    HISTORICAL = ("NO_RC_FAIL = 0", "BK_CONF", "MSHR_RC_FAIL", "ICNT_RC_FAIL", "COAL_STALL", "TLB_STALL",
                  "DATA_PORT_STALL", "WB_ICNT_RC_FAIL", "WB_CACHE_RSRV_FAIL")

    def enum_entries(self):
        block = between(read("stats.h"), "enum mem_stage_stall_type {", "};")
        entries = []
        for line in block.splitlines():
            line = line.split("//", 1)[0].strip().rstrip(",")
            if line:
                entries.append(line)
        return entries

    def test_new_entries_are_appended_after_every_historical_one(self):
        entries = self.enum_entries()
        self.assertEqual(tuple(entries[:len(self.HISTORICAL)]), self.HISTORICAL)
        self.assertEqual(entries[len(self.HISTORICAL):], ["GIDS_ADMIT_FAIL", "GIDS_DIVERGENCE", "N_MEM_STAGE_STALL_TYPE"])

    def test_every_switch_and_print_names_both_labels(self):
        source = read("shader.cc")
        printer = function_body(source, "void ldst_unit::print(FILE *fout) const {")
        for label in ("GIDS_ADMIT_FAIL", "GIDS_DIVERGENCE"):
            self.assertIn(f'case {label}:\n        fprintf(fout, "{label}");', printer)
        stats = function_body(source, "void shader_core_stats::print(FILE *fout) const {")
        self.assertIn('"gpgpu_stall_shd_mem[gl_mem][gids_admit_fail] = %d\\n",\n'
                      "          gpu_stall_shd_mem_breakdown[G_MEM_LD][GIDS_ADMIT_FAIL] +\n"
                      "              gpu_stall_shd_mem_breakdown[G_MEM_ST][GIDS_ADMIT_FAIL]", stats)
        self.assertIn('"gpgpu_stall_shd_mem[gl_mem][gids_divergence] = %d\\n",\n'
                      "          gpu_stall_shd_mem_breakdown[G_MEM_LD][GIDS_DIVERGENCE] +\n"
                      "              gpu_stall_shd_mem_breakdown[G_MEM_ST][GIDS_DIVERGENCE]", stats)
        # No other source indexes the enum by value or names its members.
        for name in ("gpu-sim.cc", "l2cache.cc", "gids_backend.cc"):
            self.assertNotIn("N_MEM_STAGE_STALL_TYPE", read(name), name)


class DispatchPathContractTests(unittest.TestCase):
    def gids_branch(self):
        body = function_body(read("shader.cc"), "bool ldst_unit::memory_cycle(warp_inst_t &inst,")
        return between(body, "  if (gids_pre_l2_handles_accessq_back(inst)) {", "\n  bool bypassL1D = false;")

    def test_admission_check_precedes_allocation_and_backend_admission(self):
        branch = self.gids_branch()
        check = ("      if (gids_sm_request_table_full()) {\n"
                 "        stall_cond = GIDS_ADMIT_FAIL;\n"
                 "        m_stats->gids_sm_admit_fail_cycles[m_sid]++;\n"
                 "        break;\n"
                 "      }\n")
        self.assertEqual(branch.count(check), 1)
        self.assertLess(branch.index("gids_pre_l2_storage_mapping("), branch.index(check))
        self.assertLess(branch.index(check), branch.index("m_mf_allocator->alloc(inst_ptr, gids_access,"))
        self.assertLess(branch.index(check), branch.index("if (mp->gids_pre_l2_full(mf)) {"))
        # The backend's own full check keeps its historical label and retry.
        self.assertIn("if (mp->gids_pre_l2_full(mf)) {\n        delete mf;\n        stall_cond = ICNT_RC_FAIL;\n"
                      "        break;\n      }", branch)

    def test_dispatch_counts_once_per_pushed_access(self):
        branch = self.gids_branch()
        self.assertEqual(branch.count("mp->push_gids_pre_l2(mf);\n      gids_sm_request_table_dispatch();\n"
                                      "      inst.accessq_pop_back();"), 1)
        self.assertEqual(branch.count("gids_sm_request_table_dispatch()"), 1)

    def test_divergence_label_replaces_coal_stall_only_for_the_slot_split(self):
        branch = self.gids_branch()
        self.assertIn("    if (!inst.accessq_empty() && stall_cond == NO_RC_FAIL) {\n"
                      "      stall_cond = GIDS_DIVERGENCE;\n"
                      "      m_stats->gids_sm_divergence_stall_cycles[m_sid]++;\n    }", branch)
        self.assertNotIn("stall_cond = COAL_STALL;\n    if (stall_cond != NO_RC_FAIL)", branch)
        # A warp whose remaining lanes are not storage-backed keeps the
        # historical coalescing label (that break precedes any dispatch).
        edge = between(branch, "&storage_page, &page_offset)) {", "\n      }\n")
        self.assertIn("stall_cond = COAL_STALL;\n        break;", edge)

    def test_ordinary_bypass_path_is_untouched(self):
        body = function_body(read("shader.cc"), "bool ldst_unit::memory_cycle(warp_inst_t &inst,")
        tail = body.split("\n  bool bypassL1D = false;", 1)[1]
        self.assertNotIn("gids_sm_request_table", tail)
        self.assertNotIn("GIDS_ADMIT_FAIL", tail)
        self.assertNotIn("GIDS_DIVERGENCE", tail)
        self.assertEqual(tail.count("stall_cond = ICNT_RC_FAIL;"), 2)


class ResponsePathContractTests(unittest.TestCase):
    def test_retire_at_both_response_fifo_pops_and_nowhere_else(self):
        source = read("shader.cc")
        cycle = function_body(source, "void ldst_unit::cycle() {")
        self.assertIn("      gids_sm_request_table_retire(mf);\n      m_core->store_ack(mf);\n"
                      "      m_response_fifo.pop_front();", cycle)
        self.assertIn("      if (gids_pre_l2_return) gids_sm_request_table_retire(mf);\n"
                      "      mf->set_status(IN_SHADER_FETCHED,", cycle)
        self.assertEqual(cycle.count("gids_sm_request_table_retire("), 2)
        self.assertEqual(source.count("gids_sm_request_table_retire("), 3)  # definition + 2 pops
        # The L1D fill branch never sees a pre-L2 reply (bypassL1D includes it).
        self.assertIn("bool bypassL1D = gids_pre_l2_return ||", cycle)
        fill = between(cycle, "    } else {\n      m_L1D->fill(mf,", "\n    }\n")
        self.assertNotIn("gids_sm_request_table_retire", fill)

    def test_retire_body_filters_pre_l2_returns_and_guards_the_balance(self):
        body = function_body(read("shader.cc"), "void ldst_unit::gids_sm_request_table_retire(mem_fetch *mf) {")
        self.assertIn("mf->is_gids_pre_l2_direct() ||\n      (mf->get_original_mf() &&\n"
                      "       mf->get_original_mf()->is_gids_pre_l2_direct());", body)
        self.assertIn("if (!gids_pre_l2_return) return;", body)
        self.assertIn("assert(m_stats->gids_sm_returned[m_sid] < m_stats->gids_sm_dispatched[m_sid]);", body)
        self.assertIn("m_stats->gids_sm_returned[m_sid]++;", body)


class StatisticsContractTests(unittest.TestCase):
    def test_shader_stats_arrays_are_allocated_and_freed(self):
        header = read("shader.h")
        for name in ("gids_sm_dispatched", "gids_sm_returned", "gids_sm_outstanding_max",
                     "gids_sm_admit_fail_cycles", "gids_sm_divergence_stall_cycles"):
            self.assertIn(f"  unsigned long long *{name};", header)
            self.assertIn(f"    {name} = (unsigned long long *)calloc(\n        config->num_shader(), "
                          "sizeof(unsigned long long));", header)
            self.assertIn(f"    free({name});", header)
        self.assertIn("struct gids_sm_request_table_totals_t {", header)
        self.assertIn("gids_sm_request_table_totals_t gids_sm_request_table_totals() const;", header)

    def test_shader_print_emits_the_device_line_and_per_core_vectors(self):
        stats = function_body(read("shader.cc"), "void shader_core_stats::print(FILE *fout) const {")
        self.assertIn('"GIDS SM request table: sm_max_outstanding=%u sm_dispatched=%llu "\n'
                      '          "sm_returned=%llu sm_outstanding_current=%llu "\n'
                      '          "sm_outstanding_max=%llu sm_admit_fail_cycles=%llu "\n'
                      '          "sm_divergence_stall_cycles=%llu sm_clamped_cores=%u\\n"', stats)
        self.assertIn("gids_backend_t::sm_max_outstanding(), table.dispatched,", stats)
        self.assertIn('fprintf(fout, "gids_sm_outstanding_max_by_core = ");', stats)
        self.assertIn('fprintf(fout, "gids_sm_admit_fail_cycles_by_core = ");', stats)
        self.assertLess(stats.index("gids_divergence] = %d"), stats.index("GIDS SM request table:"))
        self.assertLess(stats.index("GIDS SM request table:"), stats.index("gpu_reg_bank_conflict_stalls = %d"))

    def test_backend_print_echoes_the_knob_per_partition_after_the_m2_lines(self):
        source = read("gids_backend.cc")
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        line = ('"GIDS SM request table partition %u: sm_max_outstanding=%u "\n'
                '              "sm_dispatched=%llu sm_returned=%llu "\n'
                '              "sm_outstanding_current=%llu sm_outstanding_max=%llu "\n'
                '              "sm_admit_fail_cycles=%llu sm_divergence_stall_cycles=%llu "\n'
                '              "sm_clamped_cores=%u\\n"')
        self.assertIn(line, printer)
        self.assertIn("m_partition_id, m_gids_sm_max_outstanding, table.dispatched,", printer)
        self.assertIn("table = m_gpu->gids_shader_stats()->gids_sm_request_table_totals();", printer)
        self.assertLess(printer.index("GIDS BaM probe grouping partition %u"), printer.index(line))
        self.assertIn("const class shader_core_stats *gids_shader_stats() const {", read("gpu-sim.h"))

    def test_runtime_stat_keys_and_progress_fields(self):
        source = read("gids_backend.cc")
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("sm_max_outstanding = %u", "sm_dispatched = %llu", "sm_returned = %llu",
                    "sm_outstanding_current = %llu", "sm_outstanding_max = %llu", "sm_admit_fail_cycles = %llu",
                    "sm_divergence_stall_cycles = %llu", "sm_clamped_cores = %u"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        progress = function_body(source, "void gids_backend_t::print_progress_fields(FILE *fp, bool detailed) const {")
        self.assertIn('field("sm_outstanding_current", table.outstanding_current);', progress)
        self.assertIn('field("sm_admit_fail_cycles", table.admit_fail_cycles);', progress)

    def test_runner_summary_regexes_ignore_the_new_lines(self):
        """The runner extracts GIDS counters from `GIDS backend partition N:`
        and the gids_backend[N]_* keys; the new lines carry another title, so
        every summary field is unchanged whether or not they are present."""
        partition = ("GIDS backend partition 0: enabled=1 hit_rate=0.5 accesses=8 hits=4 misses=4 cache_probes=8 "
                     "busy_waits=0 queue_full=0 sq_full=0 cq_full=0 cid_full=0 storage_reads=4\n")
        extra = ("GIDS SM request table partition 0: sm_max_outstanding=8 sm_dispatched=8 sm_returned=8 "
                 "sm_outstanding_current=0 sm_outstanding_max=8 sm_admit_fail_cycles=3 "
                 "sm_divergence_stall_cycles=0 sm_clamped_cores=1\n"
                 "GIDS SM request table: sm_max_outstanding=8 sm_dispatched=8 sm_returned=8 "
                 "sm_outstanding_current=0 sm_outstanding_max=8 sm_admit_fail_cycles=3 "
                 "sm_divergence_stall_cycles=0 sm_clamped_cores=1\n"
                 "gids_sm_outstanding_max_by_core = 8,0\n"
                 "gids_sm_admit_fail_cycles_by_core = 3,0\n"
                 "gpgpu_stall_shd_mem[gl_mem][gids_admit_fail] = 3\n"
                 "gpgpu_stall_shd_mem[gl_mem][gids_divergence] = 0\n"
                 "gpgpu_n_stall_shd_mem = 3\n")
        self.assertEqual(runner.extract_gids_partition_stats(partition),
                         runner.extract_gids_partition_stats(partition + extra))
        self.assertEqual(runner.extract_last_numeric(partition + extra, "gpgpu_n_stall_shd_mem"), "3")
        # Every partition-line regex of the runner is anchored on the
        # `GIDS backend partition` title, which the new lines do not carry.
        self.assertFalse(runner.BACKEND_PRINT_RE.search(extra))
        for name in ("GIDS_PARTITION_STAT_RE", "GIDS_PENDING_STAT_RE", "GIDS_STORAGE_WINDOW_STAT_RE"):
            self.assertTrue(getattr(runner, name).pattern.startswith("GIDS backend partition "), name)
            self.assertFalse(getattr(runner, name).search(extra), name)
        # The validator's knob-line parser sees the partition echo, not the shader line.
        lines = gate.knob_partition_stats(extra)
        self.assertEqual(lines["GIDS SM request table"][0]["sm_max_outstanding"], "8")
        self.assertEqual(lines["GIDS SM request table"][0]["sm_outstanding_current"], "0")


class ValidatorKnobEchoTests(unittest.TestCase):
    """A profile naming GIDS_SM_MAX_OUTSTANDING is gated on the partition echo
    (value) and drain (sm_outstanding_current == 0); bam_gpu_side does not
    name it, so its C++ default stays in force there."""

    def test_knob_registered_but_not_in_any_profile(self):
        self.assertEqual(gate.KNOB_ECHOES["GIDS_SM_MAX_OUTSTANDING"],
                         ("GIDS SM request table", "sm_max_outstanding", "sm_outstanding_current"))
        for name, flags in gate.PROFILE_FLAGS.items():
            self.assertNotIn("GIDS_SM_MAX_OUTSTANDING", flags, name)
        self.assertTrue(gate.KNOB_LINE_RE.match("GIDS SM request table partition 2: sm_max_outstanding=8\n"))

    def test_echo_and_drain_gate_on_a_profile_that_names_the_knob(self):
        evidence = ("GIDS SM request table partition 0: sm_max_outstanding=8 sm_dispatched=8 sm_returned=8 "
                    "sm_outstanding_current=0 sm_outstanding_max=8 sm_admit_fail_cycles=3 "
                    "sm_divergence_stall_cycles=0 sm_clamped_cores=1\n")
        knobs = {"GIDS_SM_MAX_OUTSTANDING": "8"}
        self.assertEqual(gate.knob_echo_errors(evidence, knobs, {0}), [])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("sm_max_outstanding=8", "sm_max_outstanding=0"),
                                               knobs, {0}), ["runtime_feature_mismatch:0:sm_max_outstanding"])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("sm_outstanding_current=0", "sm_outstanding_current=2"),
                                               knobs, {0}), ["knob_not_drained:0:sm_outstanding_current"])
        self.assertEqual(gate.knob_echo_errors("", knobs, {0}), ["missing_knob_evidence:0:sm_max_outstanding"])
        self.assertEqual(gate.knob_echo_errors(evidence, knobs, {0, 1}), ["missing_knob_evidence:1:sm_max_outstanding"])
        with mock.patch.dict(gate.PROFILE_FLAGS, {"sm_table_test": dict(gate.PROFILE_FLAGS["native_l2_v2"], **knobs)}):
            self.assertIn("sm_table_test", gate.PROFILE_FLAGS)
            flags = gate.PROFILE_FLAGS["sm_table_test"]
            self.assertEqual({name: value for name, value in flags.items() if name in gate.KNOB_ECHOES}, knobs)


SHADER_LINE = ("GIDS SM request table: sm_max_outstanding={limit} sm_dispatched={d} sm_returned={r} "
               "sm_outstanding_current={cur} sm_outstanding_max={mx} sm_admit_fail_cycles={af} "
               "sm_divergence_stall_cycles={dv} sm_clamped_cores={cc}\n")
PARTITION_LINE = ("GIDS SM request table partition {p}: sm_max_outstanding={limit} sm_dispatched={d} sm_returned={r} "
                  "sm_outstanding_current={cur} sm_outstanding_max={mx} sm_admit_fail_cycles={af} "
                  "sm_divergence_stall_cycles={dv} sm_clamped_cores={cc}\n")


def fixture_stdout(limit: int, kernels: int = 2, cores: int = 4) -> str:
    """`kernels` kernel-end blocks over `cores` shaders; cumulative counters, the last block wins."""
    text = ""
    for k in range(1, kernels + 1):
        dispatched = 64 * k
        by_core_max = [min(16, limit) if limit else 16] * cores
        by_core_fail = [10 * k, 0, 5 * k, 0] if limit else [0] * cores
        fields = dict(limit=limit, d=dispatched, r=dispatched, cur=0, mx=max(by_core_max),
                      af=sum(by_core_fail), dv=8 * k, cc=sum(1 for v in by_core_fail if v))
        text += "gpgpu_n_stall_shd_mem = %d\n" % (fields["af"] + fields["dv"])
        text += "gpgpu_stall_shd_mem[gl_mem][coal_stall] = 0\n"
        text += "gpgpu_stall_shd_mem[gl_mem][gids_admit_fail] = %d\n" % fields["af"]
        text += "gpgpu_stall_shd_mem[gl_mem][gids_divergence] = %d\n" % fields["dv"]
        text += SHADER_LINE.format(**fields)
        text += "gids_sm_outstanding_max_by_core = " + ",".join(map(str, by_core_max)) + "\n"
        text += "gids_sm_admit_fail_cycles_by_core = " + ",".join(map(str, by_core_fail)) + "\n"
        for p in range(2):
            text += PARTITION_LINE.format(p=p, **fields)
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_snapshot_per_line_and_by_core_vectors(self):
        stats = rt.parse_sm_request_table_stats(fixture_stdout(8))
        self.assertEqual(stats["shader"]["sm_dispatched"], 128)
        self.assertEqual(stats["shader"]["sm_outstanding_max"], 8)
        self.assertEqual(stats["shader"]["sm_admit_fail_cycles"], 30)
        self.assertEqual(stats["shader"]["sm_clamped_cores"], 2)
        self.assertEqual(set(stats["partitions"]), {0, 1})
        self.assertEqual(stats["partitions"][1], stats["shader"])
        self.assertEqual(stats["by_core"]["outstanding_max"], [8, 8, 8, 8])
        self.assertEqual(stats["by_core"]["admit_fail_cycles"], [20, 0, 10, 0])
        self.assertEqual(stats["stall_breakdown"], {"gids_admit_fail": 30, "gids_divergence": 16})
        self.assertEqual(stats["stall_total"], 46)
        self.assertEqual(rt.check_invariants(stats), [])

    def test_default_run_has_no_limit_and_no_refusals(self):
        stats = rt.parse_sm_request_table_stats(fixture_stdout(0))
        self.assertEqual(stats["shader"]["sm_max_outstanding"], 0)
        self.assertEqual(stats["shader"]["sm_admit_fail_cycles"], 0)
        self.assertEqual(stats["shader"]["sm_outstanding_max"], 16)
        self.assertEqual(rt.check_invariants(stats), [])

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = rt.parse_sm_request_table_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats, {"shader": {}, "partitions": {}, "by_core": {}, "stall_breakdown": {},
                                 "stall_total": None})
        self.assertEqual(rt.check_invariants(stats), ["missing_shader_request_table_line"])

    def test_malformed_lines_are_errors(self):
        with self.assertRaises(ValueError):
            rt.parse_sm_request_table_stats("GIDS SM request table: sm_max_outstanding=8 sm_dispatched=1\n")
        with self.assertRaises(ValueError):
            rt.parse_sm_request_table_stats(fixture_stdout(8).replace("sm_returned=128", "sm_returned=128 sm_returned=1"))

    def test_invariant_checks_fail_closed(self):
        good = fixture_stdout(8)
        cases = {
            "request_table_not_drained:dispatched_ne_returned": ("sm_returned=128", "sm_returned=127"),
            "request_table_not_drained:outstanding_current": ("sm_outstanding_current=0", "sm_outstanding_current=1"),
            "request_table_overflow:outstanding_max_gt_limit": ("sm_outstanding_max=8", "sm_outstanding_max=9"),
            "clamped_cores_disagree_with_admit_fail_cycles": ("sm_clamped_cores=2", "sm_clamped_cores=0"),
            "by_core_admit_fail_sum_ne_device_total": ("_by_core = 20,0,10,0", "_by_core = 20,0,11,0"),
            "stall_breakdown_admit_fail_ne_table_counter": ("[gids_admit_fail] = 30", "[gids_admit_fail] = 31"),
            "stall_breakdown_divergence_ne_table_counter": ("[gids_divergence] = 16", "[gids_divergence] = 15"),
        }
        for error, (old, new) in cases.items():
            with self.subTest(error=error):
                broken = good.replace(old, new)
                self.assertNotEqual(broken, good)
                self.assertIn(error, rt.check_invariants(rt.parse_sm_request_table_stats(broken)))
        unlimited = fixture_stdout(0).replace("sm_admit_fail_cycles=0", "sm_admit_fail_cycles=4")
        self.assertIn("admit_fail_without_limit", rt.check_invariants(rt.parse_sm_request_table_stats(unlimited)))
        # Only the partition echo of partition 1 disagrees with the shader line.
        partition = good.replace("GIDS SM request table partition 1: sm_max_outstanding=8",
                                 "GIDS SM request table partition 1: sm_max_outstanding=4")
        self.assertEqual(rt.check_invariants(rt.parse_sm_request_table_stats(partition)), ["partition_echo_differs:1"])

    def test_compare_runs_reports_engagement_clamp_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-sm-table-") as temporary:
            root = Path(temporary)
            for name, limit, cycles in (("off", 0, 1000), ("on", 8, 1100)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(limit))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_misses,stall_shd_mem\n"
                    f"bam_pattern,{cycles},128,4,{16 if limit == 0 else 46}\n")
            report = rt.compare_runs(root / "off", root / "on")
        self.assertEqual(report["limit"], 8)
        self.assertTrue(report["admit_fail_engaged"])
        self.assertTrue(report["outstanding_clamped"])
        self.assertTrue(report["same_dispatch_count"])
        self.assertEqual(report["tot_sim_cycles_delta"], 100)
        self.assertAlmostEqual(report["tot_sim_cycles_ratio"], 1.1)
        self.assertEqual(report["admit_fail_cycles_delta"], 30)
        self.assertEqual(report["outstanding_max_delta"], -8)
        self.assertEqual(report["stall_shd_mem_delta"], 30)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["off"]["cores_with_storage_traffic"], 4)

    def test_missing_or_ambiguous_stdout_is_an_error(self):
        with tempfile.TemporaryDirectory(prefix="gids-sm-table-") as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            with self.assertRaises(FileNotFoundError):
                rt.find_stdout_log(root)


class CompiledRequestTableUnitTests(unittest.TestCase):
    """The shipped ldst_unit::gids_sm_request_table_full / _dispatch / _retire
    and shader_core_stats::gids_sm_request_table_totals bodies are compiled
    verbatim into a harness with stand-in classes, so the table arithmetic
    under test is the simulator's, not a re-implementation."""

    HARNESS = r"""
#include <cassert>
#include <cstdio>
#include <cstdlib>
struct mem_fetch {
  bool pre_l2;
  mem_fetch *original;
  bool is_gids_pre_l2_direct() const { return pre_l2; }
  mem_fetch *get_original_mf() { return original; }
};
struct shader_core_config {
  unsigned shaders;
  unsigned num_shader() const { return shaders; }
};
struct shader_core_stats {
  const shader_core_config *m_config;
  unsigned long long *gids_sm_dispatched;
  unsigned long long *gids_sm_returned;
  unsigned long long *gids_sm_outstanding_max;
  unsigned long long *gids_sm_admit_fail_cycles;
  unsigned long long *gids_sm_divergence_stall_cycles;
  explicit shader_core_stats(const shader_core_config *config) : m_config(config) {
    gids_sm_dispatched = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_sm_returned = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_sm_outstanding_max = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_sm_admit_fail_cycles = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_sm_divergence_stall_cycles = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
  }
  struct gids_sm_request_table_totals_t {
    unsigned long long dispatched;
    unsigned long long returned;
    unsigned long long outstanding_current;
    unsigned long long outstanding_max;
    unsigned long long admit_fail_cycles;
    unsigned long long divergence_stall_cycles;
    unsigned clamped_cores;
  };
  gids_sm_request_table_totals_t gids_sm_request_table_totals() const;
};
struct ldst_unit {
  shader_core_stats *m_stats;
  unsigned m_sid;
  unsigned m_gids_sm_max_outstanding;
  ldst_unit(shader_core_stats *stats, unsigned sid, unsigned limit)
      : m_stats(stats), m_sid(sid), m_gids_sm_max_outstanding(limit) {}
  bool gids_sm_request_table_full() const;
  void gids_sm_request_table_dispatch();
  void gids_sm_request_table_retire(mem_fetch *mf);
};
%s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
int main() {
  shader_core_config config; config.shaders = 3;
  shader_core_stats stats(&config);
  mem_fetch storage; storage.pre_l2 = true; storage.original = 0;
  mem_fetch plain; plain.pre_l2 = false; plain.original = 0;
  mem_fetch child; child.pre_l2 = false; child.original = &storage;

  // Core 0: limit 8.  Full exactly at 8 outstanding, one entry per dispatch,
  // one entry back per pre-L2 reply, ordinary replies ignored.
  ldst_unit core0(&stats, 0, 8);
  for (unsigned i = 0; i < 8; ++i) {
    expect(core0.gids_sm_request_table_full(), 0, "room_below_limit");
    core0.gids_sm_request_table_dispatch();
  }
  expect(core0.gids_sm_request_table_full(), 1, "full_at_limit");
  expect(stats.gids_sm_outstanding_max[0], 8, "high_water_mark_at_limit");
  core0.gids_sm_request_table_retire(&plain);
  expect(core0.gids_sm_request_table_full(), 1, "ordinary_reply_retires_nothing");
  expect(stats.gids_sm_returned[0], 0, "ordinary_reply_not_counted");
  core0.gids_sm_request_table_retire(&storage);
  expect(core0.gids_sm_request_table_full(), 0, "one_reply_frees_one_entry");
  core0.gids_sm_request_table_dispatch();
  expect(core0.gids_sm_request_table_full(), 1, "refilled_to_limit");
  expect(stats.gids_sm_outstanding_max[0], 8, "high_water_mark_clamped");
  core0.gids_sm_request_table_retire(&child);
  expect(stats.gids_sm_returned[0], 2, "original_mf_reply_retires");
  for (unsigned i = 0; i < 7; ++i) core0.gids_sm_request_table_retire(&storage);
  expect(stats.gids_sm_dispatched[0] - stats.gids_sm_returned[0], 0, "drained_core0");
  expect(stats.gids_sm_dispatched[0], 9, "dispatched_core0");

  // Core 1: limit 0 never refuses; the high-water mark still tracks.
  ldst_unit core1(&stats, 1, 0);
  for (unsigned i = 0; i < 40; ++i) {
    expect(core1.gids_sm_request_table_full(), 0, "unbounded_never_full");
    core1.gids_sm_request_table_dispatch();
  }
  expect(stats.gids_sm_outstanding_max[1], 40, "unbounded_high_water_mark");
  for (unsigned i = 0; i < 40; ++i) core1.gids_sm_request_table_retire(&storage);
  expect(stats.gids_sm_dispatched[1] - stats.gids_sm_returned[1], 0, "drained_core1");

  // Core 2: limit 1, two entries live at the reduction.
  ldst_unit core2(&stats, 2, 1);
  core2.gids_sm_request_table_dispatch();
  expect(core2.gids_sm_request_table_full(), 1, "limit_one_full_after_one");
  stats.gids_sm_admit_fail_cycles[0] = 5;
  stats.gids_sm_admit_fail_cycles[2] = 7;
  stats.gids_sm_divergence_stall_cycles[1] = 3;
  shader_core_stats::gids_sm_request_table_totals_t table = stats.gids_sm_request_table_totals();
  expect(table.dispatched, 9 + 40 + 1, "totals_dispatched");
  expect(table.returned, 9 + 40, "totals_returned");
  expect(table.outstanding_current, 1, "totals_outstanding_current");
  expect(table.outstanding_max, 40, "totals_outstanding_max_is_the_largest_core");
  expect(table.admit_fail_cycles, 12, "totals_admit_fail_cycles");
  expect(table.divergence_stall_cycles, 3, "totals_divergence");
  expect(table.clamped_cores, 2, "totals_clamped_cores");
  core2.gids_sm_request_table_retire(&storage);
  expect(stats.gids_sm_request_table_totals().outstanding_current, 0, "totals_drained");
  if (!failures) std::printf("sm_request_table_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_bodies(self):
        source = read("shader.cc")
        return "\n".join(function_body(source, signature) for signature in (
            "bool ldst_unit::gids_sm_request_table_full() const {",
            "void ldst_unit::gids_sm_request_table_dispatch() {",
            "void ldst_unit::gids_sm_request_table_retire(mem_fetch *mf) {",
            "shader_core_stats::gids_sm_request_table_totals_t\nshader_core_stats::gids_sm_request_table_totals() const {",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_table_arithmetic(self):
        with tempfile.TemporaryDirectory(prefix="gids-sm-table-") as temporary:
            harness = Path(temporary) / "sm_request_table_unit.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "sm_request_table_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("sm_request_table_unit: ok", result.stdout)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_retire_below_zero_is_an_assertion(self):
        """A reply without a dispatch trips the shipped assert (a double retire
        or a retire on the wrong core would be a table leak otherwise)."""
        main = self.HARNESS.split("static int failures = 0;", 1)[0] + r"""
int main() {
  shader_core_config config; config.shaders = 1;
  shader_core_stats stats(&config);
  mem_fetch storage; storage.pre_l2 = true; storage.original = 0;
  ldst_unit core(&stats, 0, 4);
  core.gids_sm_request_table_retire(&storage);
  std::printf("no_assert\n");
  return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="gids-sm-table-") as temporary:
            harness = Path(temporary) / "sm_request_table_assert.cc"
            harness.write_text(main % self.shipped_bodies())
            binary = Path(temporary) / "sm_request_table_assert"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("no_assert", result.stdout)


if __name__ == "__main__":
    unittest.main()
