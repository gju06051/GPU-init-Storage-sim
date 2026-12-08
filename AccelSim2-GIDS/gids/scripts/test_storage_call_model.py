#!/usr/bin/env python3
"""GIDS_STORAGE_CALL_MODEL (M3-2): compiled harness on the shipped blocking
storage-call bodies (shd_warp_t::gids_storage_dispatch / _retire,
shader_core_ctx::gids_storage_call_dispatch / _retire / the cycle()
accumulation, ldst_unit::gids_storage_call_retire and
shader_core_stats::gids_storage_call_totals) and on the shipped strict parse
(gids_backend_t::storage_call_blocking), source-wiring contracts (env name
and default at one parse site, the warp state consulted by
shd_warp_t::waiting() -- the eligibility test of every scheduler policy and
of the `no eligible warps` sample -- the dispatch hook after the per-SM table
dispatch, the retire at both response-path pops ahead of the table retire,
the evidence lines / runtime-stat keys / progress fields, the runner's
summary regexes untouched, the validator's echo + drain gate), and the stdout
parser of storage_call_model_stats.py.

The simulator-level behaviour (blocked-warp cycles under the BaM pattern and
bfs benchmarks, the intra-warp MLP collapse and the cycle increase on the
burst-load smoke) is the M3-2 demo under
results/bam_compat_m3m4_20260916/blocking_call/; these tests pin what those
runs cannot see: the exact per-warp arithmetic, that `future` never blocks,
that a block ends exactly when the last outstanding access returns, and that
the blocked-cycle sum is the live count added once per core cycle.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import run_fixed_backend_matrix as runner
import run_stage1_v2_native_validation as gate
import storage_call_model_stats as sc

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
    def test_env_name_default_values_and_strict_parse(self):
        source = read("gids_backend.cc")
        body = function_body(source, "bool gids_backend_t::storage_call_blocking() {")
        self.assertIn('env_str("GIDS_STORAGE_CALL_MODEL", "future")', body)
        self.assertIn('if (strcmp(value, "blocking") == 0) return true;', body)
        self.assertIn('if (strcmp(value, "future") == 0) return false;', body)
        self.assertIn('"Unsupported GIDS_STORAGE_CALL_MODEL=%s; use future or blocking\\n"', body)
        self.assertIn("abort();", body)
        self.assertIn("static const bool blocking =", body)  # one parse per process
        self.assertEqual(source.count('"GIDS_STORAGE_CALL_MODEL"'), 1)  # one parse site
        self.assertEqual(sc.ENV_NAME, "GIDS_STORAGE_CALL_MODEL")
        self.assertEqual(sc.ENV_DEFAULT, "future")
        self.assertEqual(sc.ENV_VALUES, ("future", "blocking"))
        name = function_body(source, "const char *gids_backend_t::storage_call_model_name() {")
        self.assertIn('return storage_call_blocking() ? "blocking" : "future";', name)

    def test_accessors_are_public_and_the_backend_keeps_the_resolved_value(self):
        header = read("gids_backend.h")
        public = between(header, "class gids_backend_t {\n public:", "\n private:")
        self.assertIn("static bool storage_call_blocking();", public)
        self.assertIn("static const char *storage_call_model_name();", public)
        self.assertIn("bool m_gids_storage_call_blocking;", header)
        self.assertIn("m_gids_storage_call_blocking(storage_call_blocking()),", read("gids_backend.cc"))
        comment = between(header, "  static unsigned sm_max_outstanding();\n", "  static bool storage_call_blocking();")
        self.assertIn("default future = the historical\n  // behaviour", comment)
        self.assertIn("GIDS_SM_MAX_OUTSTANDING still applies under blocking", comment)

    def test_shader_core_reads_the_model_once_at_construction(self):
        source = read("shader.cc")
        ctor = function_body(source, "shader_core_ctx::shader_core_ctx(class gpgpu_sim *gpu,")
        self.assertIn("m_gids_storage_call_blocking = gids_backend_t::storage_call_blocking();", ctor)
        self.assertIn("bool m_gids_storage_call_blocking;", read("shader.h"))
        self.assertEqual(source.count("gids_backend_t::storage_call_blocking()"), 1)


class WarpStateContractTests(unittest.TestCase):
    def test_waiting_consults_the_blocked_flag(self):
        body = function_body(read("shader.cc"), "bool shd_warp_t::waiting() {")
        self.assertIn("  waiting |= m_waiting_ldgsts;\n", body)
        self.assertIn("  waiting |= m_gids_storage_blocked;\n", body)
        self.assertLess(body.index("waiting |= m_waiting_ldgsts;"), body.index("waiting |= m_gids_storage_blocked;"))
        self.assertLess(body.index("waiting |= m_gids_storage_blocked;"), body.index("return waiting;"))

    def test_warp_state_is_initialised_and_reset_with_a_balance_assertion(self):
        header = read("shader.h")
        ctor = between(header, "  shd_warp_t(class shader_core_ctx *shader, unsigned warp_size)", "\n  }\n")
        self.assertIn("m_gids_storage_outstanding = 0;\n    m_gids_storage_blocked = false;\n    reset();", ctor)
        reset = between(header, "  void reset() {", "\n  }\n")
        self.assertIn("assert(m_gids_storage_outstanding == 0);\n    m_gids_storage_blocked = false;", reset)
        self.assertIn("  unsigned m_gids_storage_outstanding;\n  bool m_gids_storage_blocked;", header)
        for accessor in ("unsigned gids_storage_outstanding() const {", "bool gids_storage_blocked() const {",
                         "bool gids_storage_dispatch(bool blocking);", "bool gids_storage_retire();"):
            self.assertIn(accessor, header)

    def test_scheduler_eligibility_sample_and_every_policy_use_waiting(self):
        source = read("shader.cc")
        cycle = function_body(source, "void scheduler_unit::cycle() {")
        sample = between(cycle, "  for (std::vector<shd_warp_t *>::const_iterator sample_iter =",
                         "  m_stats->gpgpu_scheduler_samples++;")
        self.assertIn("if (warp(sample_warp_id).waiting() ||\n        warp(sample_warp_id).ibuffer_empty()) {\n"
                      "      continue;", sample)
        self.assertIn("eligible_warps++;", sample)
        self.assertIn("} else if (eligible_warps == 0) {\n    m_stats->gpgpu_scheduler_no_eligible_active_samples++;",
                      cycle)
        self.assertIn("while (!warp(warp_id).waiting() && !warp(warp_id).ibuffer_empty() &&", cycle)
        self.assertIn("if (lhs->done_exit() || lhs->waiting()) {",
                      function_body(source, "bool scheduler_unit::sort_warps_by_oldest_dynamic_id(shd_warp_t *lhs,"))
        self.assertIn("if (!(*iter)->done_exit() && !(*iter)->waiting()) {",
                      between(source, "void scheduler_unit::order_rrr(", "\n}\n"))
        self.assertIn("bool waiting = (*iter)->waiting();",
                      function_body(source, "void two_level_active_scheduler::order_warps() {"))


class DispatchPathContractTests(unittest.TestCase):
    def gids_branch(self):
        body = function_body(read("shader.cc"), "bool ldst_unit::memory_cycle(warp_inst_t &inst,")
        return between(body, "  if (gids_pre_l2_handles_accessq_back(inst)) {", "\n  bool bypassL1D = false;")

    def test_dispatch_hook_follows_the_table_dispatch_once_per_pushed_access(self):
        branch = self.gids_branch()
        self.assertEqual(branch.count("mp->push_gids_pre_l2(mf);\n      gids_sm_request_table_dispatch();\n"
                                      "      inst.accessq_pop_back();"), 1)
        self.assertEqual(branch.count("m_core->gids_storage_call_dispatch(inst.warp_id());"), 1)
        self.assertLess(branch.index("gids_sm_request_table_dispatch();"),
                        branch.index("m_core->gids_storage_call_dispatch(inst.warp_id());"))
        # Nothing between the pop and the hook but the comment; the load /
        # store accounting that follows is unchanged.
        self.assertIn("      inst.accessq_pop_back();\n      // GIDS_STORAGE_CALL_MODEL: the warp's outstanding storage "
                      "count (the\n      // first dispatch holds the warp under `blocking`).\n"
                      "      m_core->gids_storage_call_dispatch(inst.warp_id());\n      if (inst.is_load()) {", branch)
        # Refused accesses (full table, full backend, window edge) never dispatch.
        for refusal in ("stall_cond = GIDS_ADMIT_FAIL;", "stall_cond = ICNT_RC_FAIL;", "stall_cond = COAL_STALL;"):
            self.assertLess(branch.index(refusal), branch.index("m_core->gids_storage_call_dispatch"))

    def test_ordinary_bypass_path_is_untouched(self):
        body = function_body(read("shader.cc"), "bool ldst_unit::memory_cycle(warp_inst_t &inst,")
        tail = body.split("\n  bool bypassL1D = false;", 1)[1]
        self.assertNotIn("gids_storage_call", tail)


class ResponsePathContractTests(unittest.TestCase):
    def test_retire_at_both_response_fifo_pops_ahead_of_the_table_retire(self):
        source = read("shader.cc")
        cycle = function_body(source, "void ldst_unit::cycle() {")
        self.assertIn("      gids_storage_call_retire(mf);\n      gids_sm_request_table_retire(mf);\n"
                      "      m_core->store_ack(mf);\n      m_response_fifo.pop_front();", cycle)
        self.assertIn("      if (gids_pre_l2_return) gids_storage_call_retire(mf);\n"
                      "      if (gids_pre_l2_return) gids_sm_request_table_retire(mf);\n"
                      "      mf->set_status(IN_SHADER_FETCHED,", cycle)
        self.assertEqual(cycle.count("gids_storage_call_retire("), 2)
        # ldst definition + its call into the core + core definition + 2 pops.
        self.assertEqual(source.count("gids_storage_call_retire("), 5)
        fill = between(cycle, "    } else {\n      m_L1D->fill(mf,", "\n    }\n")
        self.assertNotIn("gids_storage_call_retire", fill)

    def test_ldst_retire_filters_pre_l2_returns_and_keys_on_the_reply_warp(self):
        body = function_body(read("shader.cc"), "void ldst_unit::gids_storage_call_retire(mem_fetch *mf) {")
        self.assertIn("mf->is_gids_pre_l2_direct() ||\n      (mf->get_original_mf() &&\n"
                      "       mf->get_original_mf()->is_gids_pre_l2_direct());", body)
        self.assertIn("if (!gids_pre_l2_return) return;", body)
        self.assertIn("m_core->gids_storage_call_retire(mf->get_wid());", body)
        # The sector children of a pre-L2 request carry the parent's warp id.
        split = function_body(read("l2cache.cc"), "memory_sub_partition::breakdown_request_to_sector_requests(")
        self.assertEqual(split.count("mf->get_wid(),"), 3)
        self.assertNotIn("-1,", split.split("mf->get_wid()", 1)[1].split("\n", 1)[0])

    def test_core_hooks_book_the_transitions_and_guard_the_balance(self):
        source = read("shader.cc")
        dispatch = function_body(source, "void shader_core_ctx::gids_storage_call_dispatch(unsigned warp_id) {")
        self.assertIn("if (warp.gids_storage_dispatch(m_gids_storage_call_blocking)) {", dispatch)
        self.assertIn("m_stats->gids_storage_block_events[m_sid]++;\n    m_stats->gids_storage_blocked_warps[m_sid]++;",
                      dispatch)
        self.assertIn("m_stats->gids_storage_warp_outstanding_max[m_sid] =\n        warp.gids_storage_outstanding();",
                      dispatch)
        retire = function_body(source, "void shader_core_ctx::gids_storage_call_retire(unsigned warp_id) {")
        self.assertIn("if (m_warp[warp_id]->gids_storage_retire()) {\n"
                      "    assert(m_stats->gids_storage_blocked_warps[m_sid] > 0);\n"
                      "    m_stats->gids_storage_blocked_warps[m_sid]--;", retire)
        warp_retire = function_body(source, "bool shd_warp_t::gids_storage_retire() {")
        self.assertIn("assert(m_gids_storage_outstanding > 0);", warp_retire)
        cycle = function_body(source, "void shader_core_ctx::cycle() {")
        self.assertIn("  m_stats->shader_cycles[m_sid]++;\n", cycle)
        self.assertIn("  m_stats->gids_storage_blocked_warp_cycles[m_sid] +=\n"
                      "      m_stats->gids_storage_blocked_warps[m_sid];\n  writeback();", cycle)
        inactive = cycle.index("if (!isactive() && get_not_completed() == 0) {")
        self.assertLess(inactive, cycle.index("gids_storage_blocked_warp_cycles"))
        # An idle core returns before any statistic; meanwhile it only keeps its
        # LDST unit serving GIDS children (GIDS_NATIVE_CHILD_PATH).
        idle = cycle[inactive:cycle.index("m_stats->shader_cycles")]
        self.assertIn("m_ldst_unit->gids_child_busy()", idle)
        self.assertIn("return;", idle)


class StatisticsContractTests(unittest.TestCase):
    ARRAYS = ("gids_storage_blocked_warps", "gids_storage_block_events", "gids_storage_blocked_warp_cycles",
              "gids_storage_blocked_warps_max", "gids_storage_warp_outstanding_max")

    def test_shader_stats_arrays_are_allocated_and_freed(self):
        header = read("shader.h")
        for name in self.ARRAYS:
            self.assertIn(f"  unsigned long long *{name};", header)
            self.assertIn(f"    {name} = (unsigned long long *)calloc(\n        config->num_shader(), "
                          "sizeof(unsigned long long));", header)
            self.assertIn(f"    free({name});", header)
        self.assertIn("struct gids_storage_call_totals_t {", header)
        self.assertIn("gids_storage_call_totals_t gids_storage_call_totals() const;", header)

    def test_shader_print_emits_the_device_line_and_per_core_vectors(self):
        stats = function_body(read("shader.cc"), "void shader_core_stats::print(FILE *fout) const {")
        self.assertIn('"GIDS storage call model: storage_call_model=%s "\n'
                      '          "storage_block_events=%llu storage_blocked_warp_cycles=%llu "\n'
                      '          "storage_blocked_warps_current=%llu storage_blocked_warps_max=%llu "\n'
                      '          "storage_warp_outstanding_max=%llu storage_blocked_cores=%u\\n"', stats)
        self.assertIn("gids_backend_t::storage_call_model_name(), calls.block_events,", stats)
        self.assertIn('fprintf(fout, "gids_storage_blocked_warp_cycles_by_core = ");', stats)
        self.assertIn('fprintf(fout, "gids_storage_block_events_by_core = ");', stats)
        self.assertLess(stats.index("GIDS SM request table:"), stats.index("GIDS storage call model:"))
        self.assertLess(stats.index("GIDS storage call model:"), stats.index("gpu_reg_bank_conflict_stalls = %d"))
        self.assertLess(stats.index("GIDS storage call model:"), stats.index("gpgpu_scheduler_samples = %llu"))

    def test_backend_print_echoes_the_knob_per_partition_after_the_m3_1_line(self):
        source = read("gids_backend.cc")
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        line = ('"GIDS storage call model partition %u: storage_call_model=%s "\n'
                '              "storage_block_events=%llu storage_blocked_warp_cycles=%llu "\n'
                '              "storage_blocked_warps_current=%llu "\n'
                '              "storage_blocked_warps_max=%llu "\n'
                '              "storage_warp_outstanding_max=%llu storage_blocked_cores=%u\\n"')
        self.assertIn(line, printer)
        self.assertIn('m_gids_storage_call_blocking ? "blocking" : "future",', printer)
        self.assertIn("calls = m_gpu->gids_shader_stats()->gids_storage_call_totals();", printer)
        self.assertLess(printer.index("GIDS SM request table partition %u"), printer.index(line))

    def test_runtime_stat_keys_and_progress_fields(self):
        source = read("gids_backend.cc")
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("storage_call_model = %s", "storage_block_events = %llu", "storage_blocked_warp_cycles = %llu",
                    "storage_blocked_warps_current = %llu", "storage_blocked_warps_max = %llu",
                    "storage_warp_outstanding_max = %llu", "storage_blocked_cores = %u"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        progress = function_body(source, "void gids_backend_t::print_progress_fields(FILE *fp, bool detailed) const {")
        self.assertIn('field("storage_blocked_warps_current", calls.blocked_warps_current);', progress)
        self.assertIn('field("storage_block_events", calls.block_events);', progress)

    def test_runner_summary_regexes_ignore_the_new_lines(self):
        partition = ("GIDS backend partition 0: enabled=1 hit_rate=0.5 accesses=8 hits=4 misses=4 cache_probes=8 "
                     "busy_waits=0 queue_full=0 sq_full=0 cq_full=0 cid_full=0 storage_reads=4\n")
        extra = ("GIDS storage call model partition 0: storage_call_model=blocking storage_block_events=4 "
                 "storage_blocked_warp_cycles=100 storage_blocked_warps_current=0 storage_blocked_warps_max=1 "
                 "storage_warp_outstanding_max=8 storage_blocked_cores=1\n"
                 "GIDS storage call model: storage_call_model=blocking storage_block_events=4 "
                 "storage_blocked_warp_cycles=100 storage_blocked_warps_current=0 storage_blocked_warps_max=1 "
                 "storage_warp_outstanding_max=8 storage_blocked_cores=1\n"
                 "gids_storage_blocked_warp_cycles_by_core = 100,0\n"
                 "gids_storage_block_events_by_core = 4,0\n"
                 "gpgpu_scheduler_no_eligible_active_samples = 7\n")
        self.assertEqual(runner.extract_gids_partition_stats(partition),
                         runner.extract_gids_partition_stats(partition + extra))
        self.assertEqual(runner.extract_last_numeric(partition + extra, "gpgpu_scheduler_no_eligible_active_samples"),
                         "7")
        self.assertFalse(runner.BACKEND_PRINT_RE.search(extra))
        for name in ("GIDS_PARTITION_STAT_RE", "GIDS_PENDING_STAT_RE", "GIDS_STORAGE_WINDOW_STAT_RE"):
            self.assertFalse(getattr(runner, name).search(extra), name)
        lines = gate.knob_partition_stats(extra)
        self.assertEqual(lines["GIDS storage call model"][0]["storage_call_model"], "blocking")
        self.assertEqual(lines["GIDS storage call model"][0]["storage_blocked_warps_current"], "0")


class ValidatorKnobEchoTests(unittest.TestCase):
    """A profile naming GIDS_STORAGE_CALL_MODEL is gated on the partition echo
    (value) and drain (storage_blocked_warps_current == 0); no shipped profile
    names it, so `future` stays in force everywhere, bam_gpu_side included."""

    def test_knob_registered_but_not_in_any_profile(self):
        self.assertEqual(gate.KNOB_ECHOES["GIDS_STORAGE_CALL_MODEL"],
                         ("GIDS storage call model", "storage_call_model", "storage_blocked_warps_current"))
        for name, flags in gate.PROFILE_FLAGS.items():
            self.assertNotIn("GIDS_STORAGE_CALL_MODEL", flags, name)
        self.assertTrue(gate.KNOB_LINE_RE.match("GIDS storage call model partition 2: storage_call_model=blocking\n"))

    def test_echo_and_drain_gate_on_a_profile_that_names_the_knob(self):
        evidence = ("GIDS storage call model partition 0: storage_call_model=blocking storage_block_events=4 "
                    "storage_blocked_warp_cycles=100 storage_blocked_warps_current=0 storage_blocked_warps_max=1 "
                    "storage_warp_outstanding_max=8 storage_blocked_cores=1\n")
        knobs = {"GIDS_STORAGE_CALL_MODEL": "blocking"}
        self.assertEqual(gate.knob_echo_errors(evidence, knobs, {0}), [])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("storage_call_model=blocking",
                                                                "storage_call_model=future"), knobs, {0}),
                         ["runtime_feature_mismatch:0:storage_call_model"])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("storage_blocked_warps_current=0",
                                                                "storage_blocked_warps_current=1"), knobs, {0}),
                         ["knob_not_drained:0:storage_blocked_warps_current"])
        self.assertEqual(gate.knob_echo_errors("", knobs, {0}), ["missing_knob_evidence:0:storage_call_model"])
        with mock.patch.dict(gate.PROFILE_FLAGS,
                             {"blocking_test": dict(gate.PROFILE_FLAGS["native_l2_v2"], **knobs)}):
            flags = gate.PROFILE_FLAGS["blocking_test"]
            self.assertEqual({name: value for name, value in flags.items() if name in gate.KNOB_ECHOES}, knobs)


SHADER_LINE = ("GIDS storage call model: storage_call_model={model} storage_block_events={ev} "
               "storage_blocked_warp_cycles={cyc} storage_blocked_warps_current={cur} "
               "storage_blocked_warps_max={mx} storage_warp_outstanding_max={out} storage_blocked_cores={cores}\n")
PARTITION_LINE = ("GIDS storage call model partition {p}: storage_call_model={model} storage_block_events={ev} "
                  "storage_blocked_warp_cycles={cyc} storage_blocked_warps_current={cur} "
                  "storage_blocked_warps_max={mx} storage_warp_outstanding_max={out} storage_blocked_cores={cores}\n")


def fixture_stdout(model: str, kernels: int = 2, cores: int = 4) -> str:
    """`kernels` kernel-end blocks over `cores` shaders; cumulative counters, the last block wins."""
    blocking = model == "blocking"
    text = ""
    for k in range(1, kernels + 1):
        by_core_events = [16 * k, 0, 8 * k, 0] if blocking else [0] * cores
        by_core_cycles = [1000 * k, 0, 500 * k, 0] if blocking else [0] * cores
        fields = dict(model=model, ev=sum(by_core_events), cyc=sum(by_core_cycles), cur=0,
                      mx=2 if blocking else 0, out=8 if blocking else 32,
                      cores=sum(1 for v in by_core_events if v))
        text += SHADER_LINE.format(**fields)
        text += "gids_storage_blocked_warp_cycles_by_core = " + ",".join(map(str, by_core_cycles)) + "\n"
        text += "gids_storage_block_events_by_core = " + ",".join(map(str, by_core_events)) + "\n"
        text += "gpgpu_scheduler_samples = %d\n" % (4000 * k)
        text += "gpgpu_scheduler_active_warp_sum = %d\n" % (8000 * k)
        text += "gpgpu_scheduler_eligible_warp_sum = %d\n" % (900 * k)
        text += "gpgpu_scheduler_no_active_samples = %d\n" % (100 * k)
        text += "gpgpu_scheduler_no_eligible_active_samples = %d\n" % ((3000 if blocking else 2800) * k)
        text += "gpgpu_scheduler_issue_active_samples = %d\n" % (800 * k)
        for p in range(2):
            text += PARTITION_LINE.format(p=p, **fields)
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_snapshot_per_line_and_by_core_vectors(self):
        stats = sc.parse_storage_call_model_stats(fixture_stdout("blocking"))
        self.assertEqual(stats["shader"]["storage_call_model"], "blocking")
        self.assertEqual(stats["shader"]["storage_block_events"], 48)
        self.assertEqual(stats["shader"]["storage_blocked_warp_cycles"], 3000)
        self.assertEqual(stats["shader"]["storage_blocked_cores"], 2)
        self.assertEqual(set(stats["partitions"]), {0, 1})
        self.assertEqual(stats["partitions"][1], stats["shader"])
        self.assertEqual(stats["by_core"]["block_events"], [32, 0, 16, 0])
        self.assertEqual(stats["by_core"]["blocked_warp_cycles"], [2000, 0, 1000, 0])
        self.assertEqual(stats["scheduler"]["gpgpu_scheduler_no_eligible_active_samples"], 6000)
        self.assertEqual(stats["scheduler"]["gpgpu_scheduler_samples"], 8000)
        self.assertEqual(sc.check_invariants(stats), [])

    def test_default_run_never_blocks(self):
        stats = sc.parse_storage_call_model_stats(fixture_stdout("future"))
        self.assertEqual(stats["shader"]["storage_call_model"], "future")
        self.assertEqual(stats["shader"]["storage_block_events"], 0)
        self.assertEqual(stats["shader"]["storage_warp_outstanding_max"], 32)
        self.assertEqual(sc.check_invariants(stats), [])

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = sc.parse_storage_call_model_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats, {"shader": {}, "partitions": {}, "by_core": {}, "scheduler": {}})
        self.assertEqual(sc.check_invariants(stats), ["missing_shader_storage_call_line"])

    def test_malformed_lines_are_errors(self):
        with self.assertRaises(ValueError):
            sc.parse_storage_call_model_stats("GIDS storage call model: storage_call_model=blocking\n")
        with self.assertRaises(ValueError):
            sc.parse_storage_call_model_stats(fixture_stdout("blocking").replace("storage_call_model=blocking",
                                                                                 "storage_call_model=async"))
        with self.assertRaises(ValueError):
            sc.parse_storage_call_model_stats(fixture_stdout("blocking").replace(
                "storage_block_events=48", "storage_block_events=48 storage_block_events=1"))

    def test_invariant_checks_fail_closed(self):
        good = fixture_stdout("blocking")
        cases = {
            "storage_call_not_drained:blocked_warps_current": ("storage_blocked_warps_current=0",
                                                              "storage_blocked_warps_current=1"),
            "blocked_cores_disagree_with_block_events": ("storage_blocked_cores=2", "storage_blocked_cores=0"),
            "block_events_without_blocked_warps_max": ("storage_blocked_warps_max=2", "storage_blocked_warps_max=0"),
            "by_core_blocked_cycles_sum_ne_device_total": ("_by_core = 2000,0,1000,0", "_by_core = 2000,0,1001,0"),
            "by_core_block_events_sum_ne_device_total": ("_by_core = 32,0,16,0", "_by_core = 32,0,17,0"),
            "blocked_warp_cycles_exceed_active_warp_samples": ("gpgpu_scheduler_active_warp_sum = 16000",
                                                               "gpgpu_scheduler_active_warp_sum = 2999"),
        }
        for error, (old, new) in cases.items():
            with self.subTest(error=error):
                broken = good.replace(old, new)
                self.assertNotEqual(broken, good)
                self.assertIn(error, sc.check_invariants(sc.parse_storage_call_model_stats(broken)))
        future = fixture_stdout("future").replace("storage_block_events=0", "storage_block_events=4")
        errors = sc.check_invariants(sc.parse_storage_call_model_stats(future))
        self.assertIn("blocking_counter_without_blocking_model:storage_block_events", errors)
        partition = good.replace("GIDS storage call model partition 1: storage_call_model=blocking",
                                 "GIDS storage call model partition 1: storage_call_model=future")
        self.assertEqual(sc.check_invariants(sc.parse_storage_call_model_stats(partition)),
                         ["partition_echo_differs:1"])

    def test_compare_runs_reports_engagement_mlp_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-call-model-") as temporary:
            root = Path(temporary)
            for name, model, cycles in (("future", "future", 1000), ("blocking", "blocking", 1100)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(model))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_hits,gids_total_misses\n"
                    f"bam_pattern,{cycles},128,124,4\n")
            report = sc.compare_runs(root / "future", root / "blocking")
        self.assertTrue(report["blocking_engaged"])
        self.assertTrue(report["same_access_count"])
        self.assertTrue(report["intra_warp_mlp_reduced"])
        self.assertEqual(report["tot_sim_cycles_delta"], 100)
        self.assertAlmostEqual(report["tot_sim_cycles_ratio"], 1.1)
        self.assertEqual(report["block_events"], 48)
        self.assertEqual(report["blocked_warp_cycles"], 3000)
        self.assertEqual(report["warp_outstanding_max_future"], 32)
        self.assertEqual(report["warp_outstanding_max_blocking"], 8)
        self.assertEqual(report["scheduler_no_eligible_active_samples_delta"], 400)
        self.assertAlmostEqual(report["blocking"]["scheduler_no_eligible_active_rate"], 0.75)
        self.assertEqual(report["errors"], [])

    def test_swapped_runs_are_reported(self):
        with tempfile.TemporaryDirectory(prefix="gids-call-model-") as temporary:
            root = Path(temporary)
            for name, model in (("a", "blocking"), ("b", "future")):
                raw = root / name / "raw" / "canonical" / "x" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(model))
                (root / name / "raw" / "summary.csv").write_text("name,tot_sim_cycles\nx,10\n")
            report = sc.compare_runs(root / "a", root / "b")
        self.assertEqual(report["errors"], ["future_run_model_mismatch", "blocking_run_model_mismatch"])
        with tempfile.TemporaryDirectory(prefix="gids-call-model-") as temporary:
            (Path(temporary) / "raw").mkdir()
            with self.assertRaises(FileNotFoundError):
                sc.find_stdout_log(Path(temporary))


class CompiledStorageCallModelUnitTests(unittest.TestCase):
    """The shipped shd_warp_t::gids_storage_dispatch / _retire,
    shader_core_ctx::gids_storage_call_dispatch / _retire, the cycle()
    accumulation statement, ldst_unit::gids_storage_call_retire and
    shader_core_stats::gids_storage_call_totals bodies are compiled verbatim
    into a harness with stand-in classes, so the arithmetic under test is the
    simulator's, not a re-implementation."""

    HARNESS = r"""
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct mem_fetch {
  bool pre_l2;
  mem_fetch *original;
  unsigned wid;
  bool is_gids_pre_l2_direct() const { return pre_l2; }
  mem_fetch *get_original_mf() { return original; }
  unsigned get_wid() const { return wid; }
};
struct shader_core_config {
  unsigned shaders;
  unsigned num_shader() const { return shaders; }
};
struct shader_core_stats {
  const shader_core_config *m_config;
  unsigned long long *shader_cycles;
  unsigned long long *gids_storage_blocked_warps;
  unsigned long long *gids_storage_block_events;
  unsigned long long *gids_storage_blocked_warp_cycles;
  unsigned long long *gids_storage_blocked_warps_max;
  unsigned long long *gids_storage_warp_outstanding_max;
  explicit shader_core_stats(const shader_core_config *config) : m_config(config) {
    shader_cycles = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_storage_blocked_warps = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_storage_block_events = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_storage_blocked_warp_cycles = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_storage_blocked_warps_max = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_storage_warp_outstanding_max = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
  }
  struct gids_storage_call_totals_t {
    unsigned long long block_events;
    unsigned long long blocked_warp_cycles;
    unsigned long long blocked_warps_current;
    unsigned long long blocked_warps_max;
    unsigned long long warp_outstanding_max;
    unsigned blocked_cores;
  };
  gids_storage_call_totals_t gids_storage_call_totals() const;
};
class shd_warp_t {
 public:
  shd_warp_t() : m_gids_storage_outstanding(0), m_gids_storage_blocked(false) {}
  unsigned gids_storage_outstanding() const { return m_gids_storage_outstanding; }
  bool gids_storage_blocked() const { return m_gids_storage_blocked; }
  bool gids_storage_dispatch(bool blocking);
  bool gids_storage_retire();
  bool waiting() {
    bool waiting = false;
    %(waiting_line)s
    return waiting;
  }
 private:
  unsigned m_gids_storage_outstanding;
  bool m_gids_storage_blocked;
};
struct shader_core_ctx {
  std::vector<shd_warp_t *> m_warp;
  shader_core_stats *m_stats;
  unsigned m_sid;
  bool m_gids_storage_call_blocking;
  shader_core_ctx(shader_core_stats *stats, unsigned sid, bool blocking, unsigned warps)
      : m_stats(stats), m_sid(sid), m_gids_storage_call_blocking(blocking) {
    for (unsigned i = 0; i < warps; ++i) m_warp.push_back(new shd_warp_t());
  }
  void gids_storage_call_dispatch(unsigned warp_id);
  void gids_storage_call_retire(unsigned warp_id);
  void cycle() {
    m_stats->shader_cycles[m_sid]++;
    %(cycle_line)s
  }
};
struct ldst_unit {
  shader_core_ctx *m_core;
  explicit ldst_unit(shader_core_ctx *core) : m_core(core) {}
  void gids_storage_call_retire(mem_fetch *mf);
};
%(bodies)s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
int main() {
  shader_core_config config; config.shaders = 3;
  shader_core_stats stats(&config);

  // Core 0: blocking, two warps.  Warp 0 dispatches an 8-sector instruction:
  // one block event at the first sector, the warp is waiting() until the
  // eighth reply, and cycle() adds the live count once per cycle.
  shader_core_ctx core0(&stats, 0, true, 2);
  ldst_unit ldst0(&core0);
  expect(core0.m_warp[0]->waiting(), 0, "warp0_eligible_before_dispatch");
  for (unsigned i = 0; i < 8; ++i) core0.gids_storage_call_dispatch(0);
  expect(stats.gids_storage_block_events[0], 1, "one_block_event_per_instruction");
  expect(stats.gids_storage_blocked_warps[0], 1, "warp0_counted_blocked");
  expect(core0.m_warp[0]->waiting(), 1, "warp0_waiting_while_outstanding");
  expect(core0.m_warp[0]->gids_storage_outstanding(), 8, "warp0_outstanding_8");
  expect(stats.gids_storage_warp_outstanding_max[0], 8, "warp_outstanding_max_8");
  for (unsigned c = 0; c < 5; ++c) core0.cycle();
  expect(stats.gids_storage_blocked_warp_cycles[0], 5, "five_blocked_warp_cycles_one_warp");
  // Warp 1 joins with two sectors: two warps blocked at once.
  core0.gids_storage_call_dispatch(1);
  core0.gids_storage_call_dispatch(1);
  expect(stats.gids_storage_block_events[0], 2, "second_block_event");
  expect(stats.gids_storage_blocked_warps[0], 2, "two_warps_blocked");
  expect(stats.gids_storage_blocked_warps_max[0], 2, "blocked_warps_high_water_2");
  expect(stats.gids_storage_warp_outstanding_max[0], 8, "warp_outstanding_max_unchanged");
  for (unsigned c = 0; c < 3; ++c) core0.cycle();
  expect(stats.gids_storage_blocked_warp_cycles[0], 5 + 6, "blocked_cycles_sum_over_warps");
  // Replies: seven of warp 0's sectors keep it blocked; the eighth releases it.
  mem_fetch storage0; storage0.pre_l2 = true; storage0.original = 0; storage0.wid = 0;
  mem_fetch plain; plain.pre_l2 = false; plain.original = 0; plain.wid = 0;
  mem_fetch child1; child1.pre_l2 = false; child1.original = &storage0; child1.wid = 1;
  ldst0.gids_storage_call_retire(&plain);
  expect(core0.m_warp[0]->gids_storage_outstanding(), 8, "ordinary_reply_retires_nothing");
  for (unsigned i = 0; i < 7; ++i) ldst0.gids_storage_call_retire(&storage0);
  expect(core0.m_warp[0]->waiting(), 1, "warp0_still_waiting_with_one_outstanding");
  expect(stats.gids_storage_blocked_warps[0], 2, "still_two_blocked");
  ldst0.gids_storage_call_retire(&storage0);
  expect(core0.m_warp[0]->waiting(), 0, "warp0_released_at_zero");
  expect(stats.gids_storage_blocked_warps[0], 1, "one_blocked_after_release");
  core0.cycle();
  expect(stats.gids_storage_blocked_warp_cycles[0], 12, "cycle_adds_remaining_blocked_warp");
  // A sector child carrying warp 1's id retires warp 1's access.
  ldst0.gids_storage_call_retire(&child1);
  expect(core0.m_warp[1]->gids_storage_outstanding(), 1, "child_reply_retires_parent_warp");
  expect(core0.m_warp[1]->waiting(), 1, "warp1_waiting_with_one_outstanding");
  ldst0.gids_storage_call_retire(&child1);
  expect(core0.m_warp[1]->waiting(), 0, "warp1_released");
  expect(stats.gids_storage_blocked_warps[0], 0, "core0_drained");
  // Re-block after a drain: a new block event, not a continuation.
  core0.gids_storage_call_dispatch(0);
  expect(stats.gids_storage_block_events[0], 3, "reblock_is_a_new_event");
  expect(stats.gids_storage_blocked_warps_max[0], 2, "high_water_mark_kept");
  ldst0.gids_storage_call_retire(&storage0);
  expect(stats.gids_storage_blocked_warps[0], 0, "core0_drained_again");

  // Core 1: future never blocks; the outstanding count and its high-water
  // mark are still tracked (the intra-warp MLP evidence).
  shader_core_ctx core1(&stats, 1, false, 1);
  ldst_unit ldst1(&core1);
  for (unsigned i = 0; i < 40; ++i) core1.gids_storage_call_dispatch(0);
  expect(core1.m_warp[0]->waiting(), 0, "future_never_waits");
  expect(stats.gids_storage_block_events[1], 0, "future_no_block_events");
  expect(stats.gids_storage_blocked_warps[1], 0, "future_no_blocked_warps");
  expect(stats.gids_storage_warp_outstanding_max[1], 40, "future_tracks_outstanding_max");
  for (unsigned c = 0; c < 10; ++c) core1.cycle();
  expect(stats.gids_storage_blocked_warp_cycles[1], 0, "future_no_blocked_cycles");
  mem_fetch storage1; storage1.pre_l2 = true; storage1.original = 0; storage1.wid = 0;
  for (unsigned i = 0; i < 40; ++i) ldst1.gids_storage_call_retire(&storage1);
  expect(core1.m_warp[0]->gids_storage_outstanding(), 0, "future_drained");

  // Core 2: blocking, one warp left blocked at the reduction.
  shader_core_ctx core2(&stats, 2, true, 1);
  core2.gids_storage_call_dispatch(0);
  core2.cycle();
  shader_core_stats::gids_storage_call_totals_t totals = stats.gids_storage_call_totals();
  expect(totals.block_events, 3 + 0 + 1, "totals_block_events");
  expect(totals.blocked_warp_cycles, 12 + 0 + 1, "totals_blocked_warp_cycles");
  expect(totals.blocked_warps_current, 1, "totals_blocked_warps_current");
  expect(totals.blocked_warps_max, 2, "totals_blocked_warps_max_is_the_largest_core");
  expect(totals.warp_outstanding_max, 40, "totals_warp_outstanding_max_is_the_largest_core");
  expect(totals.blocked_cores, 2, "totals_blocked_cores");
  mem_fetch storage2; storage2.pre_l2 = true; storage2.original = 0; storage2.wid = 0;
  ldst_unit ldst2(&core2);
  ldst2.gids_storage_call_retire(&storage2);
  expect(stats.gids_storage_call_totals().blocked_warps_current, 0, "totals_drained");
  if (!failures) std::printf("storage_call_model_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_parts(self) -> dict:
        source = read("shader.cc")
        bodies = "\n".join(function_body(source, signature) for signature in (
            "bool shd_warp_t::gids_storage_dispatch(bool blocking) {",
            "bool shd_warp_t::gids_storage_retire() {",
            "void shader_core_ctx::gids_storage_call_dispatch(unsigned warp_id) {",
            "void shader_core_ctx::gids_storage_call_retire(unsigned warp_id) {",
            "void ldst_unit::gids_storage_call_retire(mem_fetch *mf) {",
            "shader_core_stats::gids_storage_call_totals_t\nshader_core_stats::gids_storage_call_totals() const {",
        ))
        waiting = function_body(source, "bool shd_warp_t::waiting() {")
        waiting_line = "waiting |= m_gids_storage_blocked;"
        assert waiting_line in waiting
        cycle = function_body(source, "void shader_core_ctx::cycle() {")
        cycle_line = between(cycle, "  m_stats->shader_cycles[m_sid]++;\n", "  writeback();")
        assert "gids_storage_blocked_warp_cycles" in cycle_line
        return {"bodies": bodies, "waiting_line": waiting_line, "cycle_line": cycle_line}

    def compile_and_run(self, template: str, stem: str):
        with tempfile.TemporaryDirectory(prefix="gids-call-model-") as temporary:
            harness = Path(temporary) / f"{stem}.cc"
            harness.write_text(template % self.shipped_parts())
            binary = Path(temporary) / stem
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            return subprocess.run([str(binary)], capture_output=True, text=True)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_blocking_arithmetic(self):
        result = self.compile_and_run(self.HARNESS, "storage_call_model_unit")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("storage_call_model_unit: ok", result.stdout)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_retire_below_zero_is_an_assertion(self):
        """A reply without a dispatch trips the shipped assert (a double retire
        or a reply keyed to the wrong warp would leak a block otherwise)."""
        main = self.HARNESS.split("static int failures = 0;", 1)[0] + r"""
int main() {
  shader_core_config config; config.shaders = 1;
  shader_core_stats stats(&config);
  shader_core_ctx core(&stats, 0, true, 1);
  ldst_unit ldst(&core);
  mem_fetch storage; storage.pre_l2 = true; storage.original = 0; storage.wid = 0;
  ldst.gids_storage_call_retire(&storage);
  std::printf("no_assert\n");
  return 0;
}
"""
        result = self.compile_and_run(main, "storage_call_model_assert")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("no_assert", result.stdout)


class CompiledStrictParseTests(unittest.TestCase):
    """gids_backend_t::storage_call_blocking is compiled verbatim with a
    stand-in env_str: unset -> future, both spellings accepted exactly, any
    other value aborts (letter case included), one parse per process."""

    HARNESS = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
struct gids_backend_t {
  static bool storage_call_blocking();
  static const char *storage_call_model_name();
  static const char *env_str(const char *name, const char *default_value) {
    const char *value = getenv(name);
    if (!value || !value[0]) return default_value;
    return value;
  }
};
%s
int main() {
  const bool first = gids_backend_t::storage_call_blocking();
  setenv("GIDS_STORAGE_CALL_MODEL", first ? "future" : "blocking", 1);
  const bool second = gids_backend_t::storage_call_blocking();  // cached: one parse per process
  std::printf("%%s %%s\n", gids_backend_t::storage_call_model_name(), first == second ? "cached" : "reparsed");
  return 0;
}
"""

    def shipped_bodies(self):
        source = read("gids_backend.cc")
        return "\n".join(function_body(source, signature) for signature in (
            "bool gids_backend_t::storage_call_blocking() {",
            "const char *gids_backend_t::storage_call_model_name() {",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_parse_matrix(self):
        with tempfile.TemporaryDirectory(prefix="gids-call-model-") as temporary:
            harness = Path(temporary) / "storage_call_model_parse.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "storage_call_model_parse"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            cases = {None: "future cached", "": "future cached", "future": "future cached",
                     "blocking": "blocking cached"}
            for value, wanted in cases.items():
                env = {"PATH": "/usr/bin:/bin"}
                if value is not None:
                    env["GIDS_STORAGE_CALL_MODEL"] = value
                result = subprocess.run([str(binary)], env=env, capture_output=True, text=True)
                self.assertEqual((result.returncode, result.stdout.strip()), (0, wanted), value)
            for value in ("Blocking", "FUTURE", "async", "1", "true", "blocking ", "block"):
                result = subprocess.run([str(binary)], env={"PATH": "/usr/bin:/bin", "GIDS_STORAGE_CALL_MODEL": value},
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0, value)
                self.assertIn(f"Unsupported GIDS_STORAGE_CALL_MODEL={value}; use future or blocking", result.stderr)


if __name__ == "__main__":
    unittest.main()
