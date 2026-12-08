#!/usr/bin/env python3
"""GIDS_CONTROL_ISSUE_ACCOUNTING (M3-4): compiled harness on the shipped
issue-debt bodies (gids_backend_t::book_gids_control_issue_debt,
shader_core_ctx::gids_add_control_issue_debt / gids_control_issue_consume,
the scheduler_unit::cycle hook and shader_core_stats::gids_control_issue_
totals) and on the shipped strict parse (gids_backend_t::control_issue_
steal_slots), source-wiring contracts (env name and default at one parse
site, the shader core reading the mode at construction, the SM attribution
of a micro-op inside issue_gids_micro_op and the booking call after the
calendar update, the gpgpu_sim routing, the scheduler hook placed after the
eligibility sample and before the issue loop behind the per-core bool, the
evidence lines / per-core vectors / partition echo / runtime-stat keys /
progress fields, the runner's summary regexes untouched, the validator's
echo + drain gate), and the stdout parser of control_issue_accounting_stats.py.

The simulator-level behaviour (slots stolen from the BaM pattern and bfs
benchmarks, the issue-stall distribution moving, the cycle deltas) is the
M3-4 demo under results/bam_compat_m3m4_20260916/issue_slot_accounting/;
these tests pin what those runs cannot see: the exact slot arithmetic per
micro-op batch, that `none` books nothing on the scheduler, that the
earliest due slot is consumed first and exactly one per scheduler cycle,
that debt a core cannot lose to any warp expires at its last warp's exit,
and that the debt conservation (added = stolen + expired + outstanding)
holds.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import control_issue_accounting_stats as ci
import run_fixed_backend_matrix as runner
import run_stage1_v2_native_validation as gate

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
        body = function_body(source, "bool gids_backend_t::control_issue_steal_slots() {")
        self.assertIn('env_str("GIDS_CONTROL_ISSUE_ACCOUNTING", "none")', body)
        self.assertIn('if (strcmp(value, "steal_slots") == 0) return true;', body)
        self.assertIn('if (strcmp(value, "none") == 0) return false;', body)
        self.assertIn('"Unsupported GIDS_CONTROL_ISSUE_ACCOUNTING=%s; use none or "\n            "steal_slots\\n"', body)
        self.assertIn("abort();", body)
        self.assertIn("static const bool steal =", body)  # one parse per process
        self.assertEqual(source.count('"GIDS_CONTROL_ISSUE_ACCOUNTING"'), 1)  # one parse site
        self.assertEqual(ci.ENV_NAME, "GIDS_CONTROL_ISSUE_ACCOUNTING")
        self.assertEqual(ci.ENV_DEFAULT, "none")
        self.assertEqual(ci.ENV_VALUES, ("none", "steal_slots"))
        name = function_body(source, "const char *gids_backend_t::control_issue_accounting_name() {")
        self.assertIn('return control_issue_steal_slots() ? "steal_slots" : "none";', name)

    def test_accessors_are_public_and_the_backend_keeps_the_resolved_value(self):
        header = read("gids_backend.h")
        public = between(header, "class gids_backend_t {\n public:", "\n private:")
        self.assertIn("static bool control_issue_steal_slots();", public)
        self.assertIn("static const char *control_issue_accounting_name();", public)
        self.assertIn("bool m_gids_control_issue_steal_slots;", header)
        self.assertIn("unsigned long long m_gids_control_issue_debt_booked;", header)
        self.assertIn("unsigned long long m_gids_control_issue_debt_unattributed;", header)
        source = read("gids_backend.cc")
        self.assertIn("m_gids_control_issue_steal_slots(control_issue_steal_slots()),\n"
                      "      m_gids_control_issue_debt_booked(0),\n"
                      "      m_gids_control_issue_debt_unattributed(0),", source)
        comment = between(header, "  static unsigned bam_extra_shmem_per_cta();\n",
                          "  static bool control_issue_steal_slots();")
        self.assertIn("default none = the\n  // historical behaviour", comment)
        self.assertIn("control_issue_debt_late", comment)
        self.assertIn("control_issue_debt_expired", comment)
        self.assertIn("control_issue_debt_unattributed", comment)

    def test_shader_core_reads_the_mode_once_at_construction(self):
        source = read("shader.cc")
        ctor = function_body(source, "shader_core_ctx::shader_core_ctx(class gpgpu_sim *gpu,")
        self.assertIn("m_gids_control_issue_steal_slots =\n      gids_backend_t::control_issue_steal_slots();\n"
                      "  m_gids_control_issue_debt_outstanding = 0;", ctor)
        header = read("shader.h")
        self.assertIn("  bool m_gids_control_issue_steal_slots;\n"
                      "  std::map<unsigned long long, unsigned long long> m_gids_control_issue_debt;\n"
                      "  unsigned long long m_gids_control_issue_debt_outstanding;", header)
        self.assertEqual(source.count("gids_backend_t::control_issue_steal_slots()"), 1)
        for accessor in ("void gids_add_control_issue_debt(unsigned long long cycle,\n"
                         "                                   unsigned long long count);",
                         "bool gids_control_issue_consume();",
                         "void gids_control_issue_expire();",
                         "bool gids_control_issue_steal_slots() const {\n    return m_gids_control_issue_steal_slots;",
                         "unsigned long long gids_control_issue_debt_outstanding() const {"):
            self.assertIn(accessor, header)


class BookingContractTests(unittest.TestCase):
    def issue(self):
        return function_body(read("gids_backend.cc"), "unsigned long long gids_backend_t::issue_gids_micro_op(")

    def test_sm_attribution_follows_the_calendar_branches(self):
        issue = self.issue()
        attribution = between(issue, "  bool sm_attributed = false;", "\n  unsigned schedulers = 1;")
        # Virtual-warp key naming an SM, or the requesting mem_fetch: attributed.
        self.assertIn("    if (encoded_sm > 0) {\n      sm_id = static_cast<unsigned>((encoded_sm - 1) % num_sms);\n"
                      "      sm_attributed = true;\n    }", attribution)
        self.assertIn("  } else if (data) {\n    sm_id = data->get_sid() % num_sms;\n    warp_id = data->get_wid();\n"
                      "    sm_attributed = true;\n  } else {\n    warp_id = (1U << 20) + m_partition_id;\n  }",
                      attribution)
        self.assertEqual(attribution.count("sm_attributed = true;"), 2)
        # The partition fallback (sm_id = m_partition_id % num_sms) stays unattributed.
        self.assertIn("  unsigned sm_id = m_partition_id % num_sms;", issue)

    def test_booking_uses_the_calendar_quantities_after_the_sm_calendar_update(self):
        issue = self.issue()
        self.assertIn("  s_gids_micro_op_sm_next_ready[sm_id] = issue_done;\n"
                      "  // GIDS_CONTROL_ISSUE_ACCOUNTING: the same count / issue_start / schedulers\n"
                      "  // the calendar just charged, booked on the shader core.\n"
                      "  book_gids_control_issue_debt(sm_attributed, sm_id, issue_start, count,\n"
                      "                               schedulers);", issue)
        self.assertEqual(issue.count("book_gids_control_issue_debt("), 1)
        # issue_cycles = ceil(count / schedulers) is the calendar's reservation the booking mirrors.
        self.assertIn("  unsigned long long issue_cycles =\n"
                      "      (count + static_cast<unsigned long long>(schedulers) - 1) /\n"
                      "      static_cast<unsigned long long>(schedulers);", issue)
        self.assertIn("if (kind >= GIDS_UOP_COUNT || count == 0) return cycle;", issue)

    def test_booking_helper_spreads_slots_and_counts_the_unattributed(self):
        body = function_body(read("gids_backend.cc"), "void gids_backend_t::book_gids_control_issue_debt(")
        self.assertIn("if (count == 0 || !m_gpu) return;", body)
        self.assertIn("  if (!sm_attributed) {\n    m_gids_control_issue_debt_unattributed += count;\n"
                      "    m_gpu->gids_count_control_issue_debt_unattributed(count);\n    return;\n  }", body)
        self.assertIn("if (schedulers == 0) schedulers = 1;", body)
        self.assertIn("m_gids_control_issue_debt_booked += count;", body)
        self.assertIn("m_gpu->gids_add_control_issue_debt(sm_id, issue_start + offset, slots);", body)
        self.assertIn("remaining -= slots;", body)
        header = read("gids_backend.h")
        self.assertIn("  void book_gids_control_issue_debt(bool sm_attributed, unsigned sm_id,\n"
                      "                                    unsigned long long issue_start,\n"
                      "                                    unsigned long long count,\n"
                      "                                    unsigned schedulers);", header)

    def test_gpgpu_sim_routes_to_the_core_by_shader_id(self):
        source = read("gpu-sim.cc")
        add = function_body(source, "void gpgpu_sim::gids_add_control_issue_debt(unsigned sm_id,")
        self.assertIn("if (count == 0 || sm_id >= m_shader_config->num_shader()) return;", add)
        self.assertIn("m_cluster[m_shader_config->sid_to_cluster(sm_id)];", add)
        self.assertIn("cluster->get_shader_cores()[m_shader_config->sid_to_cid(sm_id)];", add)
        self.assertIn("core->gids_add_control_issue_debt(cycle, count);", add)
        unattributed = function_body(source, "void gpgpu_sim::gids_count_control_issue_debt_unattributed(")
        self.assertIn("m_shader_stats->gids_control_issue_debt_unattributed += count;", unattributed)
        header = read("gpu-sim.h")
        self.assertIn("  void gids_add_control_issue_debt(unsigned sm_id, unsigned long long cycle,\n"
                      "                                   unsigned long long count);\n"
                      "  void gids_count_control_issue_debt_unattributed(unsigned long long count);", header)


class SchedulerContractTests(unittest.TestCase):
    HOOK = ("  if (m_shader->gids_control_issue_steal_slots() &&\n"
            "      m_shader->gids_control_issue_consume()) {\n    return;\n  }\n")

    def test_hook_sits_after_the_eligibility_sample_and_before_the_issue_loop(self):
        cycle = function_body(read("shader.cc"), "void scheduler_unit::cycle() {")
        self.assertEqual(cycle.count(self.HOOK), 1)
        self.assertEqual(cycle.count("gids_control_issue_consume()"), 1)
        sample_end = "  } else if (eligible_warps == 0) {\n    m_stats->gpgpu_scheduler_no_eligible_active_samples++;\n  }\n"
        self.assertLess(cycle.index("order_warps();"), cycle.index(self.HOOK))
        self.assertLess(cycle.index("m_stats->gpgpu_scheduler_samples++;"), cycle.index(self.HOOK))
        self.assertLess(cycle.index(sample_end), cycle.index(self.HOOK))
        self.assertLess(cycle.index(self.HOOK),
                        cycle.index("  for (std::vector<shd_warp_t *>::const_iterator iter =\n"
                                    "           m_next_cycle_prioritized_warps.begin();"))
        # The issue-stall buckets and the issue-active sample follow the loop: a
        # stolen cycle lands in none of them (the conservation the parser checks).
        tail = cycle.split(self.HOOK, 1)[1]
        for bucket in ("m_stats->shader_cycle_distro[0]++;", "m_stats->shader_cycle_distro[1]++;",
                       "m_stats->shader_cycle_distro[2]++;",
                       "if (issued_inst) m_stats->gpgpu_scheduler_issue_active_samples++;"):
            self.assertIn(bucket, tail)
        # The bool guard is the only thing the default-off path touches.
        self.assertIn("m_shader->gids_control_issue_steal_slots() &&\n      m_shader->gids_control_issue_consume()",
                      cycle)

    def test_the_scheduler_is_the_only_consumer(self):
        source = read("shader.cc")
        # Definition + the scheduler call.
        self.assertEqual(source.count("gids_control_issue_consume("), 2)
        self.assertEqual(source.count("gids_add_control_issue_debt("), 1)  # the definition; callers live in gpu-sim.cc


class CoreHookContractTests(unittest.TestCase):
    def test_add_counts_under_both_modes_and_queues_only_under_steal_slots(self):
        body = function_body(read("shader.cc"), "void shader_core_ctx::gids_add_control_issue_debt(unsigned long long cycle,")
        self.assertIn("if (count == 0) return;", body)
        self.assertIn("m_stats->gids_control_issue_debt_added[m_sid] += count;", body)
        self.assertIn("      m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;", body)
        self.assertIn("if (cycle < now) m_stats->gids_control_issue_debt_late[m_sid] += count;", body)
        self.assertIn("if (!m_gids_control_issue_steal_slots) return;", body)
        self.assertLess(body.index("gids_control_issue_debt_late"), body.index("if (!m_gids_control_issue_steal_slots) return;"))
        # A core with no active warp expires the slots instead of queueing them.
        self.assertIn("  if (m_active_warps <= 0) {\n    m_stats->gids_control_issue_debt_expired[m_sid] += count;\n"
                      "    return;\n  }", body)
        self.assertLess(body.index("if (!m_gids_control_issue_steal_slots) return;"),
                        body.index("if (m_active_warps <= 0) {"))
        self.assertLess(body.index("if (m_active_warps <= 0) {"), body.index("m_gids_control_issue_debt[cycle] += count;"))
        self.assertIn("m_gids_control_issue_debt_outstanding += count;", body)
        self.assertIn("m_stats->gids_control_issue_debt_max[m_sid] =\n        m_gids_control_issue_debt_outstanding;", body)

    def test_last_warp_exit_expires_the_owed_debt(self):
        source = read("shader.cc")
        fetch = function_body(source, "void shader_core_ctx::fetch() {")
        self.assertIn("            m_gpu->gids_notify_warp_exit(m_sid, warp_id);\n          }\n"
                      "          --m_active_warps;\n          assert(m_active_warps >= 0);\n", fetch)
        self.assertIn("          if (m_active_warps == 0 && m_gids_control_issue_steal_slots)\n"
                      "            gids_control_issue_expire();", fetch)
        # The exit-time release is booked (notify) before the expiry decision.
        self.assertLess(fetch.index("m_gpu->gids_notify_warp_exit(m_sid, warp_id);"),
                        fetch.index("gids_control_issue_expire();"))
        self.assertEqual(source.count("gids_control_issue_expire("), 2)  # the definition + fetch
        expire = function_body(source, "void shader_core_ctx::gids_control_issue_expire() {")
        self.assertIn("if (m_gids_control_issue_debt_outstanding == 0) return;", expire)
        self.assertIn("m_stats->gids_control_issue_debt_expired[m_sid] +=\n      m_gids_control_issue_debt_outstanding;",
                      expire)
        self.assertIn("m_gids_control_issue_debt.clear();\n  m_gids_control_issue_debt_outstanding = 0;\n"
                      "  m_stats->gids_control_issue_debt_outstanding[m_sid] = 0;", expire)
        # The scheduler's cycle() and issue() stay free of the expiry: fetch is its only caller.
        self.assertNotIn("gids_control_issue_expire", function_body(source, "void scheduler_unit::cycle() {"))
        self.assertNotIn("gids_control_issue_expire", function_body(source, "void shader_core_ctx::cycle() {"))

    def test_consume_takes_the_earliest_due_slot_once(self):
        body = function_body(read("shader.cc"), "bool shader_core_ctx::gids_control_issue_consume() {")
        self.assertIn("if (m_gids_control_issue_debt.empty()) return false;", body)
        self.assertIn("m_gids_control_issue_debt.begin();", body)
        self.assertIn("if (due->first > now) return false;", body)
        self.assertIn("m_stats->gids_control_issue_debt_wait_cycles[m_sid] += now - due->first;", body)
        self.assertIn("if (--due->second == 0) m_gids_control_issue_debt.erase(due);", body)
        self.assertIn("assert(m_gids_control_issue_debt_outstanding > 0);\n  m_gids_control_issue_debt_outstanding--;", body)
        self.assertIn("m_stats->gids_control_issue_slots_stolen[m_sid]++;\n  return true;", body)


class StatisticsContractTests(unittest.TestCase):
    ARRAYS = ("gids_control_issue_debt_added", "gids_control_issue_slots_stolen",
              "gids_control_issue_debt_outstanding", "gids_control_issue_debt_max", "gids_control_issue_debt_late",
              "gids_control_issue_debt_wait_cycles", "gids_control_issue_debt_expired")

    def test_shader_stats_arrays_are_allocated_and_freed(self):
        header = read("shader.h")
        for name in self.ARRAYS:
            self.assertIn(f"  unsigned long long *{name};", header)
            self.assertIn(f"    {name} = (unsigned long long *)calloc(\n        config->num_shader(), "
                          "sizeof(unsigned long long));", header)
            self.assertIn(f"    free({name});", header)
        # The device-wide scalar lives in the memset pod.
        pod = between(header, "struct shader_core_stats_pod {", "\nclass shader_core_stats : public shader_core_stats_pod {")
        self.assertIn("  unsigned long long gids_control_issue_debt_unattributed;", pod)
        self.assertIn("struct gids_control_issue_totals_t {", header)
        self.assertIn("gids_control_issue_totals_t gids_control_issue_totals() const;", header)

    def test_shader_print_emits_the_device_line_and_per_core_vectors(self):
        stats = function_body(read("shader.cc"), "void shader_core_stats::print(FILE *fout) const {")
        self.assertIn('"GIDS control issue accounting: control_issue_accounting=%s "\n'
                      '          "control_issue_debt_added=%llu control_issue_slots_stolen=%llu "\n'
                      '          "control_issue_debt_outstanding=%llu control_issue_debt_max=%llu "\n'
                      '          "control_issue_debt_late=%llu control_issue_debt_wait_cycles=%llu "\n'
                      '          "control_issue_debt_expired=%llu "\n'
                      '          "control_issue_debt_unattributed=%llu "\n'
                      '          "control_issue_stolen_cores=%u\\n"', stats)
        self.assertIn("gids_backend_t::control_issue_accounting_name(), control.debt_added,", stats)
        self.assertIn('fprintf(fout, "gids_control_issue_slots_stolen_by_core = ");', stats)
        self.assertIn('fprintf(fout, "gids_control_issue_debt_max_by_core = ");', stats)
        # Next to the issue statistics: after the M3-2 line, before the stall distribution.
        self.assertLess(stats.index("GIDS storage call model:"), stats.index("GIDS control issue accounting:"))
        self.assertLess(stats.index("GIDS control issue accounting:"), stats.index("gpu_reg_bank_conflict_stalls = %d"))
        self.assertLess(stats.index("GIDS control issue accounting:"), stats.index("Warp Occupancy Distribution:"))
        self.assertLess(stats.index("GIDS control issue accounting:"), stats.index("gpgpu_scheduler_samples = %llu"))

    def test_backend_print_echoes_the_knob_per_partition_after_the_m3_3_line(self):
        source = read("gids_backend.cc")
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        line = ('"GIDS control issue accounting partition %u: "\n'
                '              "control_issue_accounting=%s control_issue_debt_added=%llu "\n'
                '              "control_issue_slots_stolen=%llu "\n'
                '              "control_issue_debt_outstanding=%llu "\n'
                '              "control_issue_debt_max=%llu control_issue_debt_late=%llu "\n'
                '              "control_issue_debt_wait_cycles=%llu "\n'
                '              "control_issue_debt_expired=%llu "\n'
                '              "control_issue_debt_unattributed=%llu "\n'
                '              "control_issue_stolen_cores=%u "\n'
                '              "partition_control_issue_debt_booked=%llu "\n'
                '              "partition_control_issue_debt_unattributed=%llu\\n"')
        self.assertIn(line, printer)
        self.assertIn('m_gids_control_issue_steal_slots ? "steal_slots" : "none",', printer)
        self.assertIn("control = m_gpu->gids_shader_stats()->gids_control_issue_totals();", printer)
        self.assertLess(printer.index("GIDS BaM kernel resources partition %u"), printer.index(line))

    def test_runtime_stat_keys_and_progress_fields(self):
        source = read("gids_backend.cc")
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("control_issue_accounting = %s", "control_issue_debt_added = %llu",
                    "control_issue_slots_stolen = %llu", "control_issue_debt_outstanding = %llu",
                    "control_issue_debt_max = %llu", "control_issue_debt_late = %llu",
                    "control_issue_debt_wait_cycles = %llu", "control_issue_debt_expired = %llu",
                    "control_issue_debt_unattributed = %llu",
                    "control_issue_stolen_cores = %u", "partition_control_issue_debt_booked = %llu",
                    "partition_control_issue_debt_unattributed = %llu"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        progress = function_body(source, "void gids_backend_t::print_progress_fields(FILE *fp, bool detailed) const {")
        self.assertIn('field("control_issue_debt_outstanding", control.debt_outstanding);', progress)
        self.assertIn('field("control_issue_slots_stolen", control.slots_stolen);', progress)

    def test_runner_summary_regexes_ignore_the_new_lines(self):
        partition = ("GIDS backend partition 0: enabled=1 hit_rate=0.5 accesses=8 hits=4 misses=4 cache_probes=8 "
                     "busy_waits=0 queue_full=0 sq_full=0 cq_full=0 cid_full=0 storage_reads=4\n")
        extra = ("GIDS control issue accounting partition 0: control_issue_accounting=steal_slots "
                 "control_issue_debt_added=40 control_issue_slots_stolen=39 control_issue_debt_outstanding=1 "
                 "control_issue_debt_max=3 control_issue_debt_late=0 control_issue_debt_wait_cycles=7 "
                 "control_issue_debt_expired=0 control_issue_debt_unattributed=0 control_issue_stolen_cores=2 "
                 "partition_control_issue_debt_booked=40 partition_control_issue_debt_unattributed=0\n"
                 "GIDS control issue accounting: control_issue_accounting=steal_slots control_issue_debt_added=40 "
                 "control_issue_slots_stolen=39 control_issue_debt_outstanding=1 control_issue_debt_max=3 "
                 "control_issue_debt_late=0 control_issue_debt_wait_cycles=7 control_issue_debt_expired=0 "
                 "control_issue_debt_unattributed=0 control_issue_stolen_cores=2\n"
                 "gids_control_issue_slots_stolen_by_core = 30,9\n"
                 "gids_control_issue_debt_max_by_core = 3,1\n"
                 "gpgpu_scheduler_issue_active_samples = 7\n")
        self.assertEqual(runner.extract_gids_partition_stats(partition),
                         runner.extract_gids_partition_stats(partition + extra))
        self.assertEqual(runner.extract_last_numeric(partition + extra, "gpgpu_scheduler_issue_active_samples"), "7")
        self.assertFalse(runner.BACKEND_PRINT_RE.search(extra))
        for name in ("GIDS_PARTITION_STAT_RE", "GIDS_PENDING_STAT_RE", "GIDS_STORAGE_WINDOW_STAT_RE"):
            self.assertFalse(getattr(runner, name).search(extra), name)
        lines = gate.knob_partition_stats(extra)
        self.assertEqual(lines["GIDS control issue accounting"][0]["control_issue_accounting"], "steal_slots")
        self.assertEqual(lines["GIDS control issue accounting"][0]["partition_control_issue_debt_booked"], "40")


class ValidatorKnobEchoTests(unittest.TestCase):
    """A profile naming GIDS_CONTROL_ISSUE_ACCOUNTING is gated on the partition
    echo (value) and drain (control_issue_debt_outstanding == 0: debt a core
    cannot lose to any warp expires at its last warp's exit, so nothing is
    owed once the last kernel ends).  No shipped profile names it, so `none`
    stays in force everywhere, bam_gpu_side included."""

    def test_knob_registered_but_not_in_any_profile(self):
        self.assertEqual(gate.KNOB_ECHOES["GIDS_CONTROL_ISSUE_ACCOUNTING"],
                         ("GIDS control issue accounting", "control_issue_accounting",
                          "control_issue_debt_outstanding"))
        for name, flags in gate.PROFILE_FLAGS.items():
            self.assertNotIn("GIDS_CONTROL_ISSUE_ACCOUNTING", flags, name)
        self.assertTrue(gate.KNOB_LINE_RE.match(
            "GIDS control issue accounting partition 2: control_issue_accounting=steal_slots\n"))

    def test_echo_and_drain_gate_on_a_profile_that_names_the_knob(self):
        evidence = ("GIDS control issue accounting partition 0: control_issue_accounting=steal_slots "
                    "control_issue_debt_added=40 control_issue_slots_stolen=39 control_issue_debt_outstanding=0 "
                    "control_issue_debt_max=3 control_issue_debt_late=0 control_issue_debt_wait_cycles=7 "
                    "control_issue_debt_expired=1 control_issue_debt_unattributed=0 control_issue_stolen_cores=2 "
                    "partition_control_issue_debt_booked=40 partition_control_issue_debt_unattributed=0\n")
        knobs = {"GIDS_CONTROL_ISSUE_ACCOUNTING": "steal_slots"}
        self.assertEqual(gate.knob_echo_errors(evidence, knobs, {0}), [])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("control_issue_accounting=steal_slots",
                                                                "control_issue_accounting=none"), knobs, {0}),
                         ["runtime_feature_mismatch:0:control_issue_accounting"])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("control_issue_debt_outstanding=0",
                                                                "control_issue_debt_outstanding=1"), knobs, {0}),
                         ["knob_not_drained:0:control_issue_debt_outstanding"])
        self.assertEqual(gate.knob_echo_errors("", knobs, {0}),
                         ["missing_knob_evidence:0:control_issue_accounting"])
        with mock.patch.dict(gate.PROFILE_FLAGS,
                             {"steal_test": dict(gate.PROFILE_FLAGS["native_l2_v2"], **knobs)}):
            flags = gate.PROFILE_FLAGS["steal_test"]
            self.assertEqual({name: value for name, value in flags.items() if name in gate.KNOB_ECHOES}, knobs)


SHADER_LINE = ("GIDS control issue accounting: control_issue_accounting={mode} control_issue_debt_added={added} "
               "control_issue_slots_stolen={stolen} control_issue_debt_outstanding={out} "
               "control_issue_debt_max={mx} control_issue_debt_late={late} control_issue_debt_wait_cycles={wait} "
               "control_issue_debt_expired={exp} control_issue_debt_unattributed={un} "
               "control_issue_stolen_cores={cores}\n")
PARTITION_LINE = ("GIDS control issue accounting partition {p}: control_issue_accounting={mode} "
                  "control_issue_debt_added={added} control_issue_slots_stolen={stolen} "
                  "control_issue_debt_outstanding={out} control_issue_debt_max={mx} control_issue_debt_late={late} "
                  "control_issue_debt_wait_cycles={wait} control_issue_debt_expired={exp} "
                  "control_issue_debt_unattributed={un} control_issue_stolen_cores={cores} "
                  "partition_control_issue_debt_booked={booked} partition_control_issue_debt_unattributed={pun}\n")


def fixture_stdout(mode: str, kernels: int = 2, cores: int = 4) -> str:
    """`kernels` kernel-end blocks over `cores` shaders; cumulative counters, the last block wins.

    Both modes book the same debt (the calendars are mode-independent); only
    steal_slots consumes it; the rest expired at the cores' last warp exits
    (nothing is owed at a kernel end).  The scheduler sample count is the sum
    of the five buckets so the conservation invariant holds."""
    steal = mode == "steal_slots"
    text = ""
    for k in range(1, kernels + 1):
        added = 1000 * k
        by_core_stolen = [600 * k, 0, 390 * k, 0] if steal else [0] * cores
        by_core_max = [6, 0, 3, 0] if steal else [0] * cores
        stolen = sum(by_core_stolen)
        fields = dict(mode=mode, added=added, stolen=stolen, out=0, exp=added - stolen if steal else 0,
                      mx=max(by_core_max), late=3 * k, wait=250 * k if steal else 0, un=2 * k,
                      cores=sum(1 for v in by_core_stolen if v))
        text += SHADER_LINE.format(**fields)
        text += "gids_control_issue_slots_stolen_by_core = " + ",".join(map(str, by_core_stolen)) + "\n"
        text += "gids_control_issue_debt_max_by_core = " + ",".join(map(str, by_core_max)) + "\n"
        idle, scoreboard, stall, issue = 5000 * k, 3000 * k, 100 * k, 900 * k
        text += "Warp Occupancy Distribution:\n"
        text += "Stall:%d\tW0_Idle:%d\tW0_Scoreboard:%d\tW1:%d\tW2:%d\tW32:%d\n" % (stall, idle, scoreboard, 10 * k,
                                                                                  20 * k, 870 * k)
        text += "gpgpu_scheduler_samples = %d\n" % (idle + scoreboard + stall + issue + stolen)
        text += "gpgpu_scheduler_active_warp_sum = %d\n" % (16000 * k)
        text += "gpgpu_scheduler_eligible_warp_sum = %d\n" % (1900 * k)
        text += "gpgpu_scheduler_no_active_samples = %d\n" % (100 * k)
        text += "gpgpu_scheduler_no_eligible_active_samples = %d\n" % (2800 * k)
        text += "gpgpu_scheduler_issue_active_samples = %d\n" % issue
        for p in range(2):
            text += PARTITION_LINE.format(p=p, booked=[700 * k, 300 * k][p], pun=[2 * k, 0][p], **fields)
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_snapshot_per_line_by_core_vectors_and_distribution(self):
        stats = ci.parse_control_issue_stats(fixture_stdout("steal_slots"))
        shader = stats["shader"]
        self.assertEqual(shader["control_issue_accounting"], "steal_slots")
        self.assertEqual(shader["control_issue_debt_added"], 2000)
        self.assertEqual(shader["control_issue_slots_stolen"], 1980)
        self.assertEqual(shader["control_issue_debt_outstanding"], 0)
        self.assertEqual(shader["control_issue_debt_expired"], 20)
        self.assertEqual(shader["control_issue_debt_max"], 6)
        self.assertEqual(shader["control_issue_debt_late"], 6)
        self.assertEqual(shader["control_issue_debt_wait_cycles"], 500)
        self.assertEqual(shader["control_issue_debt_unattributed"], 4)
        self.assertEqual(shader["control_issue_stolen_cores"], 2)
        self.assertEqual(set(stats["partitions"]), {0, 1})
        self.assertEqual(ci.device_fields(stats["partitions"][1]), shader)
        self.assertEqual(stats["partitions"][0]["partition_control_issue_debt_booked"], 1400)
        self.assertEqual(stats["partitions"][1]["partition_control_issue_debt_booked"], 600)
        self.assertEqual(stats["by_core"]["slots_stolen"], [1200, 0, 780, 0])
        self.assertEqual(stats["by_core"]["debt_max"], [6, 0, 3, 0])
        self.assertEqual(stats["scheduler"]["gpgpu_scheduler_samples"], 10000 + 6000 + 200 + 1800 + 1980)
        self.assertEqual(stats["distro"], {"stall": 200, "idle": 10000, "scoreboard": 6000, "issued_instructions": 1800})
        self.assertEqual(ci.check_invariants(stats), [])

    def test_default_run_books_but_never_steals(self):
        stats = ci.parse_control_issue_stats(fixture_stdout("none"))
        shader = stats["shader"]
        self.assertEqual(shader["control_issue_accounting"], "none")
        self.assertEqual(shader["control_issue_debt_added"], 2000)
        self.assertEqual(shader["control_issue_slots_stolen"], 0)
        self.assertEqual(shader["control_issue_debt_outstanding"], 0)
        self.assertEqual(shader["control_issue_debt_expired"], 0)
        self.assertEqual(shader["control_issue_debt_late"], 6)
        self.assertEqual(ci.check_invariants(stats), [])

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = ci.parse_control_issue_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats, {"shader": {}, "partitions": {}, "by_core": {}, "scheduler": {}, "distro": {}})
        self.assertEqual(ci.check_invariants(stats), ["missing_shader_control_issue_line"])

    def test_malformed_lines_are_errors(self):
        with self.assertRaises(ValueError):
            ci.parse_control_issue_stats("GIDS control issue accounting: control_issue_accounting=steal_slots\n")
        with self.assertRaises(ValueError):
            ci.parse_control_issue_stats(fixture_stdout("steal_slots").replace("control_issue_accounting=steal_slots",
                                                                               "control_issue_accounting=steal"))
        with self.assertRaises(ValueError):
            ci.parse_control_issue_stats(fixture_stdout("steal_slots").replace(
                "control_issue_debt_added=2000", "control_issue_debt_added=2000 control_issue_debt_added=1"))
        with self.assertRaises(ValueError):  # a partition echo without its own share
            ci.parse_control_issue_stats(fixture_stdout("steal_slots").replace(
                " partition_control_issue_debt_booked=1400 partition_control_issue_debt_unattributed=4", ""))

    def test_invariant_checks_fail_closed(self):
        good = fixture_stdout("steal_slots")
        cases = {
            "debt_added_ne_stolen_plus_expired_plus_outstanding": ("control_issue_debt_expired=20",
                                                                   "control_issue_debt_expired=21"),
            "control_issue_not_drained:debt_outstanding": ("control_issue_debt_outstanding=0",
                                                           "control_issue_debt_outstanding=1"),
            "stolen_cores_disagree_with_slots_stolen": ("control_issue_stolen_cores=2", "control_issue_stolen_cores=0"),
            "by_core_stolen_sum_ne_device_total": ("_by_core = 1200,0,780,0", "_by_core = 1200,0,781,0"),
            "by_core_debt_max_ne_device_max": ("_by_core = 6,0,3,0", "_by_core = 5,0,3,0"),
            "partition_booked_sum_ne_debt_added": ("partition_control_issue_debt_booked=600",
                                                   "partition_control_issue_debt_booked=601"),
            "partition_unattributed_sum_ne_device_total": ("partition_control_issue_debt_unattributed=0",
                                                           "partition_control_issue_debt_unattributed=1"),
            "scheduler_samples_ne_stall_buckets_plus_issue_plus_stolen": ("gpgpu_scheduler_samples = 19980",
                                                                          "gpgpu_scheduler_samples = 19981"),
        }
        for error, (old, new) in cases.items():
            with self.subTest(error=error):
                broken = good.replace(old, new)
                self.assertNotEqual(broken, good)
                self.assertIn(error, ci.check_invariants(ci.parse_control_issue_stats(broken)))
        late = good.replace("control_issue_debt_late=6 ", "control_issue_debt_late=6000 ")
        self.assertIn("debt_late_exceeds_debt_added", ci.check_invariants(ci.parse_control_issue_stats(late)))
        none = fixture_stdout("none").replace("control_issue_slots_stolen=0", "control_issue_slots_stolen=4")
        errors = ci.check_invariants(ci.parse_control_issue_stats(none))
        self.assertIn("steal_counter_without_steal_slots:control_issue_slots_stolen", errors)
        expired = fixture_stdout("none").replace("control_issue_debt_expired=0", "control_issue_debt_expired=4")
        errors = ci.check_invariants(ci.parse_control_issue_stats(expired))
        self.assertIn("steal_counter_without_steal_slots:control_issue_debt_expired", errors)
        stolen_no_max = good.replace("control_issue_debt_max=6", "control_issue_debt_max=0")
        self.assertIn("stolen_slots_without_debt_max", ci.check_invariants(ci.parse_control_issue_stats(stolen_no_max)))
        wait = fixture_stdout("none").replace("control_issue_debt_wait_cycles=0", "control_issue_debt_wait_cycles=9")
        errors = ci.check_invariants(ci.parse_control_issue_stats(wait))
        self.assertIn("steal_counter_without_steal_slots:control_issue_debt_wait_cycles", errors)
        self.assertIn("wait_cycles_without_stolen_slots", errors)
        partition = good.replace("GIDS control issue accounting partition 1: control_issue_accounting=steal_slots",
                                 "GIDS control issue accounting partition 1: control_issue_accounting=none")
        self.assertEqual(ci.check_invariants(ci.parse_control_issue_stats(partition)), ["partition_echo_differs:1"])

    def test_compare_runs_reports_engagement_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-control-issue-") as temporary:
            root = Path(temporary)
            for name, mode, cycles in (("none", "none", 1000), ("steal", "steal_slots", 1100)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(mode))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_hits,gids_total_misses\n"
                    f"bam_pattern,{cycles},128,124,4\n")
            report = ci.compare_runs(root / "none", root / "steal")
        self.assertTrue(report["steal_engaged"])
        self.assertTrue(report["same_access_count"])
        self.assertEqual(report["tot_sim_cycles_delta"], 100)
        self.assertAlmostEqual(report["tot_sim_cycles_ratio"], 1.1)
        self.assertEqual(report["debt_added_none"], 2000)
        self.assertEqual(report["debt_added_steal_slots"], 2000)
        self.assertEqual(report["slots_stolen"], 1980)
        self.assertEqual(report["debt_outstanding"], 0)
        self.assertEqual(report["debt_expired"], 20)
        self.assertEqual(report["debt_max"], 6)
        self.assertEqual(report["debt_late"], 6)
        self.assertEqual(report["debt_wait_cycles"], 500)
        self.assertAlmostEqual(report["debt_wait_cycles_per_stolen_slot"], 500 / 1980)
        self.assertEqual(report["debt_unattributed"], 4)
        self.assertEqual(report["stolen_cores"], 2)
        self.assertEqual(report["scheduler_issue_active_samples_delta"], 0)
        self.assertEqual(report["scheduler_samples_delta"], 1980)
        self.assertAlmostEqual(report["steal_slots"]["stolen_slot_rate"], 1980 / 19980)
        self.assertEqual(report["errors"], [])

    def test_swapped_runs_are_reported(self):
        with tempfile.TemporaryDirectory(prefix="gids-control-issue-") as temporary:
            root = Path(temporary)
            for name, mode in (("a", "steal_slots"), ("b", "none")):
                raw = root / name / "raw" / "canonical" / "x" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(mode))
                (root / name / "raw" / "summary.csv").write_text("name,tot_sim_cycles\nx,10\n")
            report = ci.compare_runs(root / "a", root / "b")
        self.assertEqual(report["errors"], ["none_run_mode_mismatch", "steal_slots_run_mode_mismatch"])
        with tempfile.TemporaryDirectory(prefix="gids-control-issue-") as temporary:
            (Path(temporary) / "raw").mkdir()
            with self.assertRaises(FileNotFoundError):
                ci.find_stdout_log(Path(temporary))


class CompiledIssueDebtUnitTests(unittest.TestCase):
    """The shipped gids_backend_t::book_gids_control_issue_debt,
    shader_core_ctx::gids_add_control_issue_debt / gids_control_issue_consume,
    the scheduler_unit::cycle hook and shader_core_stats::gids_control_issue_
    totals bodies are compiled verbatim into a harness with stand-in classes,
    so the arithmetic under test is the simulator's, not a re-implementation."""

    HARNESS = r"""
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>
#include <vector>
struct shader_core_config {
  unsigned shaders;
  unsigned num_shader() const { return shaders; }
};
struct shader_core_stats {
  const shader_core_config *m_config;
  unsigned long long *gids_control_issue_debt_added;
  unsigned long long *gids_control_issue_slots_stolen;
  unsigned long long *gids_control_issue_debt_outstanding;
  unsigned long long *gids_control_issue_debt_max;
  unsigned long long *gids_control_issue_debt_late;
  unsigned long long *gids_control_issue_debt_wait_cycles;
  unsigned long long *gids_control_issue_debt_expired;
  unsigned long long gids_control_issue_debt_unattributed;
  explicit shader_core_stats(const shader_core_config *config)
      : m_config(config), gids_control_issue_debt_unattributed(0) {
    gids_control_issue_debt_added = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_control_issue_slots_stolen = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_control_issue_debt_outstanding = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_control_issue_debt_max = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_control_issue_debt_late = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_control_issue_debt_wait_cycles = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
    gids_control_issue_debt_expired = (unsigned long long *)calloc(config->num_shader(), sizeof(unsigned long long));
  }
  struct gids_control_issue_totals_t {
    unsigned long long debt_added;
    unsigned long long slots_stolen;
    unsigned long long debt_outstanding;
    unsigned long long debt_max;
    unsigned long long debt_late;
    unsigned long long debt_wait_cycles;
    unsigned long long debt_expired;
    unsigned long long debt_unattributed;
    unsigned stolen_cores;
  };
  gids_control_issue_totals_t gids_control_issue_totals() const;
};
struct shader_core_ctx;
struct gpgpu_sim {
  unsigned long long gpu_tot_sim_cycle;
  unsigned long long gpu_sim_cycle;
  shader_core_stats *m_shader_stats;
  std::vector<shader_core_ctx *> cores;
  std::vector<std::pair<unsigned, std::pair<unsigned long long, unsigned long long> > > bookings;
  gpgpu_sim(shader_core_stats *stats) : gpu_tot_sim_cycle(0), gpu_sim_cycle(0), m_shader_stats(stats) {}
  void gids_add_control_issue_debt(unsigned sm_id, unsigned long long cycle, unsigned long long count);
  void gids_count_control_issue_debt_unattributed(unsigned long long count) {
    m_shader_stats->gids_control_issue_debt_unattributed += count;
  }
};
struct shader_core_ctx {
  gpgpu_sim *m_gpu;
  shader_core_stats *m_stats;
  unsigned m_sid;
  int m_active_warps;
  bool m_gids_control_issue_steal_slots;
  std::map<unsigned long long, unsigned long long> m_gids_control_issue_debt;
  unsigned long long m_gids_control_issue_debt_outstanding;
  unsigned consume_calls;
  shader_core_ctx(gpgpu_sim *gpu, shader_core_stats *stats, unsigned sid, bool steal, int warps)
      : m_gpu(gpu), m_stats(stats), m_sid(sid), m_active_warps(warps), m_gids_control_issue_steal_slots(steal),
        m_gids_control_issue_debt_outstanding(0), consume_calls(0) {}
  void gids_add_control_issue_debt(unsigned long long cycle, unsigned long long count);
  bool gids_control_issue_consume();
  void gids_control_issue_expire();
  bool gids_control_issue_steal_slots() const { return m_gids_control_issue_steal_slots; }
  unsigned long long gids_control_issue_debt_outstanding() const { return m_gids_control_issue_debt_outstanding; }
  // The fetch-stage reclaim of one warp, with the shipped expiry decision.
  void warp_exit() {
    --m_active_warps;
    assert(m_active_warps >= 0);
    %(expiry)s
  }
};
void gpgpu_sim::gids_add_control_issue_debt(unsigned sm_id, unsigned long long cycle, unsigned long long count) {
  bookings.push_back(std::make_pair(sm_id, std::make_pair(cycle, count)));
  if (sm_id < cores.size()) cores[sm_id]->gids_add_control_issue_debt(cycle, count);
}
struct gids_backend_t {
  gpgpu_sim *m_gpu;
  unsigned long long m_gids_control_issue_debt_booked;
  unsigned long long m_gids_control_issue_debt_unattributed;
  explicit gids_backend_t(gpgpu_sim *gpu)
      : m_gpu(gpu), m_gids_control_issue_debt_booked(0), m_gids_control_issue_debt_unattributed(0) {}
  void book_gids_control_issue_debt(bool sm_attributed, unsigned sm_id, unsigned long long issue_start,
                                    unsigned long long count, unsigned schedulers);
};
// One scheduler of a core: the shipped hook decides whether a warp
// instruction issues this cycle.
struct scheduler_unit {
  shader_core_ctx *m_shader;
  unsigned issued;
  explicit scheduler_unit(shader_core_ctx *shader) : m_shader(shader), issued(0) {}
  void cycle() {
    %(hook)s
    issued++;  // a warp instruction would issue here
  }
};
%(bodies)s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
int main() {
  shader_core_config config; config.shaders = 3;
  shader_core_stats stats(&config);
  gpgpu_sim gpu(&stats);
  shader_core_ctx core0(&gpu, &stats, 0, true, 2);   // steal_slots, two warps
  shader_core_ctx core1(&gpu, &stats, 1, false, 1);  // none
  shader_core_ctx core2(&gpu, &stats, 2, true, 1);   // steal_slots, one warp
  gpu.cores.push_back(&core0); gpu.cores.push_back(&core1); gpu.cores.push_back(&core2);
  gids_backend_t backend(&gpu);

  // Booking arithmetic: 5 micro-ops on 4 schedulers from cycle 100 = the
  // calendar's ceil(5/4) = 2 cycles, 4 slots then 1.
  gpu.gpu_tot_sim_cycle = 0; gpu.gpu_sim_cycle = 100;
  backend.book_gids_control_issue_debt(true, 0, 100, 5, 4);
  expect(gpu.bookings.size(), 2, "five_uops_on_four_schedulers_span_two_cycles");
  expect(gpu.bookings[0].second.first, 100, "first_cycle_is_issue_start");
  expect(gpu.bookings[0].second.second, 4, "first_cycle_has_schedulers_slots");
  expect(gpu.bookings[1].second.first, 101, "second_cycle_follows");
  expect(gpu.bookings[1].second.second, 1, "remainder_last");
  expect(backend.m_gids_control_issue_debt_booked, 5, "partition_booked_counts_uops");
  expect(stats.gids_control_issue_debt_added[0], 5, "core_debt_added_5");
  expect(core0.gids_control_issue_debt_outstanding(), 5, "core_outstanding_5");
  expect(stats.gids_control_issue_debt_max[0], 5, "core_debt_max_5");
  expect(stats.gids_control_issue_debt_late[0], 0, "booked_for_now_is_not_late");
  // A single micro-op is one slot at its cycle; schedulers=0 is treated as 1.
  backend.book_gids_control_issue_debt(true, 0, 90, 1, 0);
  expect(gpu.bookings.size(), 3, "one_uop_one_booking");
  expect(stats.gids_control_issue_debt_late[0], 1, "booked_for_a_past_cycle_is_late");
  expect(stats.gids_control_issue_debt_added[0], 6, "core_debt_added_6");
  expect(stats.gids_control_issue_debt_max[0], 6, "core_debt_max_6");
  // An unattributed micro-op is counted, never booked.
  backend.book_gids_control_issue_debt(false, 0, 100, 3, 4);
  expect(gpu.bookings.size(), 3, "unattributed_books_nothing");
  expect(backend.m_gids_control_issue_debt_unattributed, 3, "partition_unattributed_3");
  expect(stats.gids_control_issue_debt_unattributed, 3, "device_unattributed_3");
  expect(stats.gids_control_issue_debt_added[0], 6, "unattributed_not_added");
  // count == 0 books nothing.
  backend.book_gids_control_issue_debt(true, 0, 100, 0, 4);
  expect(gpu.bookings.size(), 3, "zero_count_books_nothing");

  // Consumption at cycle 100 on four schedulers: the late slot (cycle 90) is
  // taken first, then three of the four cycle-100 slots; the cycle-101 slot
  // is not due yet, so the fourth scheduler issues normally.
  std::vector<scheduler_unit> schedulers0(4, scheduler_unit(&core0));
  for (unsigned s = 0; s < 4; ++s) schedulers0[s].cycle();
  expect(stats.gids_control_issue_slots_stolen[0], 4, "four_slots_stolen_at_cycle_100");
  expect(schedulers0[0].issued + schedulers0[1].issued + schedulers0[2].issued + schedulers0[3].issued, 0,
         "no_warp_issue_while_due_slots_remain");
  expect(core0.gids_control_issue_debt_outstanding(), 2, "two_slots_left_after_four_steals");
  expect(stats.gids_control_issue_debt_wait_cycles[0], 10, "late_slot_waited_ten_cycles");
  for (unsigned s = 0; s < 4; ++s) schedulers0[s].cycle();
  expect(stats.gids_control_issue_slots_stolen[0], 5, "one_more_due_slot_at_cycle_100");
  expect(schedulers0[1].issued + schedulers0[2].issued + schedulers0[3].issued, 3,
         "three_schedulers_issue_once_the_due_debt_is_gone");
  expect(core0.gids_control_issue_debt_outstanding(), 1, "cycle_101_slot_still_owed");
  expect(stats.gids_control_issue_debt_outstanding[0], 1, "stats_mirror_the_live_depth");
  gpu.gpu_sim_cycle = 103;  // the cycle-101 slot is consumed two cycles late
  schedulers0[0].cycle();
  expect(stats.gids_control_issue_slots_stolen[0], 6, "cycle_101_slot_consumed_when_due");
  expect(stats.gids_control_issue_debt_wait_cycles[0], 12, "wait_cycles_sum_over_stolen_slots");
  expect(core0.gids_control_issue_debt_outstanding(), 0, "core0_drained");
  expect(stats.gids_control_issue_debt_added[0], stats.gids_control_issue_slots_stolen[0], "added_eq_stolen_when_drained");
  schedulers0[0].cycle();
  expect(schedulers0[0].issued, 1, "empty_queue_issues");

  // none: the same booking counts debt and lateness but queues nothing and
  // never consults the scheduler hook's consume.
  gpu.gpu_sim_cycle = 200;
  backend.book_gids_control_issue_debt(true, 1, 150, 8, 4);
  expect(stats.gids_control_issue_debt_added[1], 8, "none_counts_debt_added");
  expect(stats.gids_control_issue_debt_late[1], 8, "none_counts_late");
  expect(core1.gids_control_issue_debt_outstanding(), 0, "none_queues_nothing");
  expect(stats.gids_control_issue_debt_max[1], 0, "none_no_debt_max");
  scheduler_unit scheduler1(&core1);
  for (unsigned c = 0; c < 3; ++c) scheduler1.cycle();
  expect(scheduler1.issued, 3, "none_never_steals");
  expect(stats.gids_control_issue_slots_stolen[1], 0, "none_no_stolen_slots");
  expect(core1.consume_calls, 0, "none_never_calls_consume");

  // Core 2: booked for the future, undue at the reduction.
  backend.book_gids_control_issue_debt(true, 2, 500, 2, 4);
  scheduler_unit scheduler2(&core2);
  scheduler2.cycle();
  expect(scheduler2.issued, 1, "undue_debt_does_not_steal");
  shader_core_stats::gids_control_issue_totals_t totals = stats.gids_control_issue_totals();
  expect(totals.debt_added, 6 + 8 + 2, "totals_debt_added");
  expect(totals.slots_stolen, 6, "totals_slots_stolen");
  expect(totals.debt_outstanding, 2, "totals_debt_outstanding_is_core2");
  expect(totals.debt_max, 6, "totals_debt_max_is_the_largest_core");
  expect(totals.debt_late, 1 + 8, "totals_debt_late");
  expect(totals.debt_wait_cycles, 12, "totals_wait_cycles");
  expect(totals.debt_expired, 0, "totals_nothing_expired_yet");
  expect(totals.debt_unattributed, 3, "totals_unattributed");
  expect(totals.stolen_cores, 1, "totals_stolen_cores");
  gpu.gpu_sim_cycle = 500;
  scheduler2.cycle(); scheduler2.cycle();
  expect(stats.gids_control_issue_totals().debt_outstanding, 0, "totals_drained");
  expect(stats.gids_control_issue_totals().stolen_cores, 2, "totals_stolen_cores_after_core2");

  // Expiry: core 0 (two warps) owes 3 slots for cycle 600 when its warps
  // leave.  The first exit keeps the debt (a warp remains); the exit-time
  // release booked at the second exit and the 3 owed slots expire with the
  // last warp; a booking to the now-idle core expires on arrival; `none`
  // never expires because it never queues.
  backend.book_gids_control_issue_debt(true, 0, 600, 3, 4);
  expect(core0.gids_control_issue_debt_outstanding(), 3, "core0_owes_three");
  core0.warp_exit();
  expect(core0.gids_control_issue_debt_outstanding(), 3, "one_warp_left_keeps_the_debt");
  expect(stats.gids_control_issue_debt_expired[0], 0, "nothing_expired_with_a_warp_left");
  backend.book_gids_control_issue_debt(true, 0, 500, 1, 4);  // the exiting warp's release
  core0.warp_exit();
  expect(core0.gids_control_issue_debt_outstanding(), 0, "last_exit_expires_the_debt");
  expect(stats.gids_control_issue_debt_expired[0], 4, "four_slots_expired_at_last_exit");
  expect(stats.gids_control_issue_debt_outstanding[0], 0, "stats_mirror_the_expiry");
  backend.book_gids_control_issue_debt(true, 0, 700, 2, 4);
  expect(stats.gids_control_issue_debt_expired[0], 6, "idle_core_expires_on_arrival");
  expect(stats.gids_control_issue_debt_added[0], 6 + 3 + 1 + 2, "expired_slots_still_count_as_added");
  expect(core0.gids_control_issue_debt_outstanding(), 0, "idle_core_queues_nothing");
  expect(stats.gids_control_issue_debt_max[0], 6, "expiry_leaves_the_high_water_mark");
  core1.warp_exit();
  backend.book_gids_control_issue_debt(true, 1, 700, 2, 4);
  expect(stats.gids_control_issue_debt_expired[1], 0, "none_never_expires");
  expect(stats.gids_control_issue_debt_added[1], 10, "none_still_counts_added");
  totals = stats.gids_control_issue_totals();
  expect(totals.debt_expired, 6, "totals_expired");
  // Conservation over the steal_slots cores (core 1 runs `none`: its 10
  // added slots were never queued).
  expect(totals.debt_added - stats.gids_control_issue_debt_added[1],
         totals.slots_stolen + totals.debt_expired + totals.debt_outstanding,
         "added_eq_stolen_plus_expired_plus_outstanding");
  if (!failures) std::printf("control_issue_accounting_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_parts(self) -> dict:
        shader = read("shader.cc")
        backend = read("gids_backend.cc")
        bodies = "\n".join(function_body(source, signature) for source, signature in (
            (backend, "void gids_backend_t::book_gids_control_issue_debt("),
            (shader, "void shader_core_ctx::gids_add_control_issue_debt(unsigned long long cycle,"),
            (shader, "bool shader_core_ctx::gids_control_issue_consume() {"),
            (shader, "void shader_core_ctx::gids_control_issue_expire() {"),
            (shader, "shader_core_stats::gids_control_issue_totals_t\n"
                     "shader_core_stats::gids_control_issue_totals() const {"),
        ))
        # The stand-in counts consume calls: splice a counting wrapper around the shipped body.
        bodies = bodies.replace("bool shader_core_ctx::gids_control_issue_consume() {\n",
                                "bool shader_core_ctx::gids_control_issue_consume() {\n  consume_calls++;\n")
        cycle = function_body(shader, "void scheduler_unit::cycle() {")
        hook = SchedulerContractTests.HOOK
        assert hook in cycle
        fetch = function_body(shader, "void shader_core_ctx::fetch() {")
        expiry = ("if (m_active_warps == 0 && m_gids_control_issue_steal_slots)\n"
                  "            gids_control_issue_expire();")
        assert expiry in fetch
        return {"bodies": bodies, "hook": hook, "expiry": expiry}

    def compile_and_run(self, template: str, stem: str):
        with tempfile.TemporaryDirectory(prefix="gids-control-issue-") as temporary:
            harness = Path(temporary) / f"{stem}.cc"
            harness.write_text(template % self.shipped_parts())
            binary = Path(temporary) / stem
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            return subprocess.run([str(binary)], capture_output=True, text=True)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_issue_debt_arithmetic(self):
        result = self.compile_and_run(self.HARNESS, "control_issue_accounting_unit")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("control_issue_accounting_unit: ok", result.stdout)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_consume_below_zero_is_an_assertion(self):
        """A queue entry without a matching live count trips the shipped
        assert (a corrupted depth would otherwise under-report the debt)."""
        main = self.HARNESS.split("static int failures = 0;", 1)[0] + r"""
int main() {
  shader_core_config config; config.shaders = 1;
  shader_core_stats stats(&config);
  gpgpu_sim gpu(&stats);
  shader_core_ctx core(&gpu, &stats, 0, true, 1);
  core.m_gids_control_issue_debt[0] = 1;  // an entry the live depth does not know
  core.gids_control_issue_consume();
  std::printf("no_assert\n");
  return 0;
}
"""
        result = self.compile_and_run(main, "control_issue_accounting_assert")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("no_assert", result.stdout)


class CompiledStrictParseTests(unittest.TestCase):
    """gids_backend_t::control_issue_steal_slots is compiled verbatim with a
    stand-in env_str: unset -> none, both spellings accepted exactly, any
    other value aborts (letter case included), one parse per process."""

    HARNESS = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
struct gids_backend_t {
  static bool control_issue_steal_slots();
  static const char *control_issue_accounting_name();
  static const char *env_str(const char *name, const char *default_value) {
    const char *value = getenv(name);
    if (!value || !value[0]) return default_value;
    return value;
  }
};
%s
int main() {
  const bool first = gids_backend_t::control_issue_steal_slots();
  setenv("GIDS_CONTROL_ISSUE_ACCOUNTING", first ? "none" : "steal_slots", 1);
  const bool second = gids_backend_t::control_issue_steal_slots();  // cached: one parse per process
  std::printf("%%s %%s\n", gids_backend_t::control_issue_accounting_name(), first == second ? "cached" : "reparsed");
  return 0;
}
"""

    def shipped_bodies(self):
        source = read("gids_backend.cc")
        return "\n".join(function_body(source, signature) for signature in (
            "bool gids_backend_t::control_issue_steal_slots() {",
            "const char *gids_backend_t::control_issue_accounting_name() {",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_parse_matrix(self):
        with tempfile.TemporaryDirectory(prefix="gids-control-issue-") as temporary:
            harness = Path(temporary) / "control_issue_accounting_parse.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "control_issue_accounting_parse"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            cases = {None: "none cached", "": "none cached", "none": "none cached",
                     "steal_slots": "steal_slots cached"}
            for value, wanted in cases.items():
                env = {"PATH": "/usr/bin:/bin"}
                if value is not None:
                    env["GIDS_CONTROL_ISSUE_ACCOUNTING"] = value
                result = subprocess.run([str(binary)], env=env, capture_output=True, text=True)
                self.assertEqual((result.returncode, result.stdout.strip()), (0, wanted), value)
            for value in ("Steal_Slots", "NONE", "steal", "slots", "1", "true", "steal_slots ", "off"):
                result = subprocess.run([str(binary)],
                                        env={"PATH": "/usr/bin:/bin", "GIDS_CONTROL_ISSUE_ACCOUNTING": value},
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0, value)
                self.assertIn(f"Unsupported GIDS_CONTROL_ISSUE_ACCOUNTING={value}; use none or steal_slots",
                              result.stderr)


if __name__ == "__main__":
    unittest.main()
