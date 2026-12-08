#!/usr/bin/env python3
"""GIDS_BAM_NANOSLEEP_UNIT / GIDS_BUSY_POLL_MODEL / GIDS_BAM_LOCK_RETRY_READS:
compiled units on the shipped nanosleep conversion and lock-spin ladder,
source-wiring contracts (env names and defaults, strict parsing, the single
model untouched on the default path, the repeat chain's event structure, where
the ladder is applied, statistics keys) and the stdout parser used to compare
an off/on pair of runs.

The simulator-level behaviour (poll rounds/reads and cycles moving under the
BaM pattern benchmark) is the M2 demo under
results/bam_compat_m2_20260915/poll_model/demo; these tests pin what that run
cannot see: the exact ns -> cycle arithmetic, the ladder shape with and without
retry reads, that `cycles` is the identity, and that the default path never
reaches the repeat chain.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import poll_model_stats as pm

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


class EnvContractTests(unittest.TestCase):
    def test_env_names_defaults_and_strict_values(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn('m_gids_bam_nanosleep_unit(env_str("GIDS_BAM_NANOSLEEP_UNIT", "cycles")),', source)
        self.assertIn('m_gids_busy_poll_model(env_str("GIDS_BUSY_POLL_MODEL", "single")),', source)
        self.assertIn('m_gids_bam_lock_retry_reads(env_bool("GIDS_BAM_LOCK_RETRY_READS", false)),', source)
        self.assertEqual((pm.NANOSLEEP_ENV_NAME, pm.NANOSLEEP_ENV_DEFAULT), ("GIDS_BAM_NANOSLEEP_UNIT", "cycles"))
        self.assertEqual((pm.POLL_MODEL_ENV_NAME, pm.POLL_MODEL_ENV_DEFAULT), ("GIDS_BUSY_POLL_MODEL", "single"))
        self.assertEqual((pm.LOCK_RETRY_READS_ENV_NAME, pm.LOCK_RETRY_READS_ENV_DEFAULT),
                         ("GIDS_BAM_LOCK_RETRY_READS", False))
        unit = between(source, '  if (m_gids_bam_nanosleep_unit == "ns") {', "  if (m_gpu && m_gpu->get_config().get_core_freq() > 0) {")
        self.assertIn("m_gids_bam_nanosleep_ns = true;", unit)
        self.assertIn('} else if (m_gids_bam_nanosleep_unit != "cycles") {', unit)
        self.assertIn('"Unsupported GIDS_BAM_NANOSLEEP_UNIT=%s; use cycles or ns\\n"', unit)
        self.assertIn("abort();", unit)
        model = between(source, '  if (m_gids_busy_poll_model == "repeat") {', "  if (m_gids_storage_sched_instances == 0)")
        self.assertIn("m_gids_busy_poll_repeat = true;", model)
        self.assertIn('} else if (m_gids_busy_poll_model != "single") {', model)
        self.assertIn('"Unsupported GIDS_BUSY_POLL_MODEL=%s; use single or repeat\\n"', model)
        self.assertIn("abort();", model)
        # The core clock comes from the attached GPU config (Hz); 1 GHz otherwise.
        self.assertIn("m_gids_bam_core_clock_hz(1000000000ULL),", source)
        self.assertIn("m_gids_bam_core_clock_hz = m_gpu->get_config().get_core_freq();", source)

    def test_header_declares_the_chain_event_knob_state_and_counters(self):
        header = (CORE / "gids_backend.h").read_text()
        self.assertIn("struct gids_bam_busy_poll_event_t;", header)
        self.assertIn("std::vector<gids_bam_busy_poll_event_t *> busy_pollers;", header)
        event = between(header, "  struct gids_bam_busy_poll_event_t {", "\n  };\n")
        for field in ("unsigned long long sleep_ns;", "unsigned long long next_poll_cycle;",
                      "unsigned long long visible_cycle;", "bool observed_visible;",
                      "gids_control_event_t *pending_read;", "unsigned long long rounds;",
                      "std::list<gids_bam_busy_poll_event_t>::iterator self;"):
            self.assertIn(field, event)
        self.assertIn("sleep_ns(8),", event)
        comment = between(header, "  // One BUSY-page waiter under GIDS_BUSY_POLL_MODEL=repeat:",
                          "  struct gids_bam_busy_poll_event_t {")
        self.assertIn("page_cache.h:1128-1219", comment)
        self.assertIn("observes the state at\n  // its poll (issue) cycle", comment)
        self.assertIn("never a\n  // per-cycle scan, so host cost is O(polls)", comment)
        for member in ("std::string m_gids_bam_nanosleep_unit;", "bool m_gids_bam_nanosleep_ns;",
                       "unsigned long long m_gids_bam_core_clock_hz;", "std::string m_gids_busy_poll_model;",
                       "bool m_gids_busy_poll_repeat;", "bool m_gids_bam_lock_retry_reads;",
                       "std::list<gids_bam_busy_poll_event_t> m_gids_bam_busy_poll_events;",
                       "std::multimap<unsigned long long, gids_bam_busy_poll_event_t *>\n"
                       "      m_gids_bam_busy_poll_timed;",
                       "std::map<gids_control_event_t *, gids_bam_busy_poll_event_t *>\n"
                       "      m_gids_bam_busy_poll_by_read;",
                       "std::vector<gids_bam_busy_poll_event_t *> m_gids_bam_busy_poll_ready;",
                       "unsigned long long m_gids_bam_busy_poll_rounds;",
                       "unsigned long long m_gids_bam_busy_poll_reads;",
                       "unsigned long long m_gids_bam_busy_poll_wait_after_visible_cycles;",
                       "unsigned long long m_gids_bam_busy_poll_completions;",
                       "unsigned long long m_gids_bam_lock_retry_reads_issued;"):
            self.assertIn(member, header)
        self.assertIn("unsigned long long gids_bam_nanosleep_cycles(unsigned long long ns) const;", header)
        self.assertIn("unsigned long long apply_gids_bam_lock_spin(", header)
        # Callers without a queue keep the old two-argument form valid.
        self.assertIn("unsigned long long apply_gids_bam_queue_lock_backoff(\n"
                      "      unsigned long long cycle, unsigned long long lock_ready_cycle,\n"
                      "      unsigned queue_id = ~0U, unsigned long long lock_index = 0,\n"
                      "      const mem_fetch *data = NULL,\n"
                      "      std::vector<gids_control_event_t *> *retry_reads = NULL);", header)
        self.assertIn("unsigned long long apply_gids_bam_cq_pos_lock_backoff(\n"
                      "      unsigned long long cycle, unsigned long long lock_ready_cycle,\n"
                      "      unsigned queue_id = ~0U, unsigned long long lock_index = 0,\n"
                      "      const mem_fetch *data = NULL,\n"
                      "      std::vector<gids_control_event_t *> *retry_reads = NULL);", header)


class DefaultPathContractTests(unittest.TestCase):
    """Defaults off: the BUSY branch takes the historical single-poll waiter
    and every ladder application goes through the identity conversion."""

    def test_busy_branch_selects_the_model_and_keeps_the_single_waiter_verbatim(self):
        source = (CORE / "gids_backend.cc").read_text()
        probe = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        branch = between(probe, "    assert(entry.state == GIDS_PAGE_BUSY);", "    return true;\n  }\n")
        self.assertIn("if (m_gids_busy_poll_repeat) {\n      register_gids_bam_busy_poller(", branch)
        single = between(branch, "    } else {", "\n    }\n")
        self.assertIn("metadata_ready =\n          schedule_gids_bam_busy_poll_ready(metadata_ready, storage_page,\n"
                      "                                            queue_id, data);", single)
        self.assertIn("entry.waiters.push_back(gids_waiter_t(\n"
                      "          arrival_cycle, metadata_ready + busy_wait_cycles, data, is_write,\n"
                      "          page_offset, request_bytes, this));", single)
        self.assertIn("entry.waiters.size() +\n                                         entry.busy_pollers.size()", branch)
        # Exactly one call site: the BUSY branch.
        self.assertEqual(source.count("register_gids_bam_busy_poller("), 2)

    def test_single_model_counts_one_read_and_the_converted_first_sleep(self):
        source = (CORE / "gids_backend.cc").read_text()
        single = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_busy_poll_ready(")
        self.assertIn("unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(8);", single)
        self.assertIn("m_gids_bam_busy_state_polls++;\n  m_gids_bam_busy_poll_reads++;", single)
        self.assertIn("m_gids_bam_busy_poll_cycles += sleep_cycles;", single)
        self.assertIn("m_gids_polling_warp_cycles += sleep_cycles;", single)
        self.assertNotIn("+= 8;", single)
        self.assertIn("GIDS_CONTROL_BAM_PAGE_STATE, false, queue_id,\n"
                      "      storage_page * m_gids_bam_page_state_bytes, data);", single)

    def test_nanosleep_conversion_is_identity_under_cycles(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "unsigned long long gids_backend_t::gids_bam_nanosleep_cycles(")
        self.assertIn("if (!m_gids_bam_nanosleep_ns) return ns;", body)
        self.assertIn("return (ns * m_gids_bam_core_clock_hz + 999999999ULL) / 1000000000ULL;", body)

    def test_every_nanosleep_ladder_application_goes_through_the_helper(self):
        source = (CORE / "gids_backend.cc").read_text()
        spin = function_body(source, "unsigned long long gids_backend_t::apply_gids_bam_lock_spin(")
        self.assertIn("unsigned long long ns = 8;", spin)
        self.assertIn("unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(ns);", spin)
        self.assertIn("if (ns < 256) {\n      ns *= 2;\n      if (ns > 256) ns = 256;\n    }", spin)
        cq = function_body(source, "void gids_backend_t::cycle_gids_cq_poll_waits() {")
        self.assertEqual(cq.count("gids_bam_nanosleep_cycles(waiter->sleep_cycles)"), 2)
        self.assertNotIn("+ sleep_cycles;\n      if (waiter->sleep_cycles < 256) {\n        waiter->sleep_cycles"
                         .replace("+ sleep_cycles", "+ waiter->sleep_cycles"), cq)
        admission = function_body(source, "gids_backend_t::schedule_gids_bam_queue_admission_wait_ready(")
        self.assertIn("wait_cycles = std::min<unsigned long long>(wait_cycles, 256);\n"
                      "  // Callers pass BaM's sq_enqueue / enqueue_second nanosleep ladder value.\n"
                      "  wait_cycles = gids_bam_nanosleep_cycles(wait_cycles);", admission)
        turn = function_body(source, "gids_backend_t::schedule_gids_bam_sq_ticket_turn_wait_ready(")
        self.assertIn("if (wait_cycles == 0) wait_cycles = 1;\n  wait_cycles = gids_bam_nanosleep_cycles(wait_cycles);", turn)
        # The two public backoff entry points delegate to the shared spin with
        # their own kind and counters.
        queue = function_body(source, "unsigned long long gids_backend_t::apply_gids_bam_queue_lock_backoff(")
        self.assertIn("GIDS_CONTROL_BAM_QUEUE_LOCK,", queue)
        self.assertIn("&m_gids_bam_queue_lock_retries,\n      &m_gids_bam_queue_lock_backoff_cycles,\n"
                      "      &m_gids_bam_queue_lock_max_backoff_cycles);", queue)
        pos = function_body(source, "unsigned long long gids_backend_t::apply_gids_bam_cq_pos_lock_backoff(")
        self.assertIn("GIDS_CONTROL_BAM_CQ_POS_LOCK,", pos)
        self.assertIn("&m_gids_bam_cq_pos_lock_retries,\n      &m_gids_bam_cq_pos_lock_backoff_cycles,\n"
                      "      &m_gids_bam_cq_pos_lock_max_backoff_cycles);", pos)

    def test_lock_retry_reads_are_gated_and_every_lock_site_passes_its_queue(self):
        source = (CORE / "gids_backend.cc").read_text()
        spin = function_body(source, "unsigned long long gids_backend_t::apply_gids_bam_lock_spin(")
        self.assertIn("bool emit_reads = m_gids_bam_lock_retry_reads && queue_id != ~0U;", spin)
        reads = between(spin, "    if (emit_reads) {", "\n    }\n")
        self.assertIn("schedule_gids_control_memory_ready(\n          retry_cycle, lock_bytes, kind, false, queue_id, lock_index, data,\n"
                      "          NULL, &read_event);", reads)
        self.assertIn("m_gids_bam_lock_retry_reads_issued++;", reads)
        self.assertIn("retry_cycle = std::max(retry_cycle, read_ready);", reads)
        commit = function_body(source, "unsigned long long gids_backend_t::apply_gids_sq_commit(")
        self.assertIn("cycle = apply_gids_bam_queue_lock_backoff(\n"
                      "        cycle, qs.sq_tail_release_next_ready[queue_id], queue_id,\n"
                      "        gids_queue_tail_lock_offset(), data);", commit)
        self.assertIn("protocol_ready = apply_gids_bam_cq_pos_lock_backoff(\n"
                      "        protocol_ready, qs.cq_pos_lock_next_ready[cq_pos_lock_index],\n"
                      "        queue_id, cqe_pos * bam_queue_lock_bytes, data, &lock_retry_reads);\n"
                      "    attach_cq_consume_lock_retry_reads(&lock_retry_reads,\n"
                      "                                       GIDS_CONTROL_BAM_CQ_POS_LOCK);", source)
        self.assertIn("protocol_ready = apply_gids_bam_queue_lock_backoff(\n"
                      "        protocol_ready, qs.cq_head_release_next_ready[queue_id], queue_id,\n"
                      "        gids_queue_head_lock_offset(), data, &lock_retry_reads);\n"
                      "    attach_cq_consume_lock_retry_reads(&lock_retry_reads,\n"
                      "                                       GIDS_CONTROL_BAM_QUEUE_LOCK);", source)
        # No remaining two-argument call.
        calls = re.findall(r"apply_gids_bam_(?:queue|cq_pos)_lock_backoff\(([^;]*?)\);", source)
        bare = [call for call in calls if call.count(",") < 2 and "unsigned long long" not in call]
        self.assertEqual(bare, [], bare)


class RepeatChainContractTests(unittest.TestCase):
    def test_registration_sleeps_eight_before_the_first_poll_and_pins_the_entry(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "void gids_backend_t::register_gids_bam_busy_poller(")
        self.assertIn("m_gids_bam_busy_state_polls++;", body)
        self.assertIn("poller->self = inserted;", body)
        self.assertIn("poller->virtual_warp_key = m_gids_virtual_warp_key_override;", body)
        self.assertIn("entry->busy_pollers.push_back(poller);", body)
        self.assertIn("unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(poller->sleep_ns);\n"
                      "  if (poller->sleep_ns < 256) poller->sleep_ns *= 2;", body)
        self.assertIn("schedule_gids_bam_busy_poll_wake(poller, metadata_ready + sleep_cycles);", body)

    def test_round_observes_at_issue_and_waits_for_a_native_read(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "void gids_backend_t::issue_gids_bam_busy_poll_round(")
        self.assertIn("poller->observed_visible =\n      poller->visible_cycle != 0 && poller->visible_cycle <= poll_cycle;", body)
        self.assertIn("m_gids_bam_busy_poll_rounds++;\n  m_gids_bam_busy_poll_reads++;", body)
        self.assertIn("GIDS_UOP_WAIT, poller->req, poll_cycle, 1, m_gids_bam_page_state_bytes,", body)
        self.assertIn("GIDS_CONTROL_BAM_PAGE_STATE, false, poller->queue_id,\n"
                      "      poller->storage_page * m_gids_bam_page_state_bytes, poller->req, NULL,\n"
                      "      &read_event);", body)
        native = between(body, "  if (read_event) {", "\n  }\n")
        self.assertIn("retain_gids_control_event(read_event);", native)
        self.assertIn("m_gids_bam_busy_poll_by_read[read_event] = poller;", native)
        self.assertIn("finish_gids_bam_busy_poll_read(poller, read_ready);", body)

    def test_finish_completes_or_reschedules_with_the_ladder(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "void gids_backend_t::finish_gids_bam_busy_poll_read(")
        done = between(body, "  if (poller->observed_visible) {", "\n    return;\n  }\n")
        self.assertIn("unsigned long long visible = read_ready_cycle + poller->busy_wait_cycles;", done)
        self.assertIn("m_gids_bam_busy_poll_wait_after_visible_cycles +=\n          visible - poller->visible_cycle;", done)
        self.assertIn("m_gids_bam_busy_poll_completions++;", done)
        # The ref taken at visibility is handed to the replay.
        self.assertIn("poller->make_dirty, false, true);", done)
        self.assertIn("m_gids_bam_busy_poll_events.erase(poller->self);", done)
        again = body.split("\n    return;\n  }\n", 1)[1]
        self.assertIn("unsigned long long sleep_cycles = gids_bam_nanosleep_cycles(poller->sleep_ns);\n"
                      "  if (poller->sleep_ns < 256) poller->sleep_ns *= 2;", again)
        self.assertIn("schedule_gids_bam_busy_poll_wake(poller, read_ready_cycle + sleep_cycles);", again)

    def test_fill_stamps_pollers_and_holds_the_slot_instead_of_replaying(self):
        source = (CORE / "gids_backend.cc").read_text()
        fill = function_body(source, "void gids_backend_t::finish_gids_fill(gids_fill_event_t &event) {")
        pollers = between(fill, "  entry.waiters.clear();\n", "  entry.busy_pollers.clear();\n}")
        self.assertIn("poller->visible_cycle = std::max(1ULL, visible_cycle);", pollers)
        self.assertIn("acquire_gids_page_ref(event.slot);", pollers)
        self.assertNotIn("schedule_gids_cache_slot_replay", pollers)
        miss = between(source, "  entry.pending_dirty = is_write;\n  entry.waiters.clear();\n",
                       "  tag_to_slot[storage_page] = slot;")
        self.assertIn("entry.busy_pollers.clear();", miss)

    def test_chain_is_driven_by_timed_wakes_and_read_completions_not_a_scan(self):
        source = (CORE / "gids_backend.cc").read_text()
        cycle = function_body(source, "void gids_backend_t::cycle_gids_bam_busy_polls() {")
        self.assertIn("if (m_gids_bam_busy_poll_events.empty()) return;", cycle)
        self.assertIn("ready.swap(m_gids_bam_busy_poll_ready);", cycle)
        self.assertIn("release_gids_control_event_ref(read_event, &released_any);", cycle)
        self.assertIn("while (!m_gids_bam_busy_poll_timed.empty() &&\n"
                      "         m_gids_bam_busy_poll_timed.begin()->first <= current_cycle) {", cycle)
        self.assertIn("issue_gids_bam_busy_poll_round(poller, current_cycle);", cycle)
        self.assertNotIn("for (std::list", cycle)
        notify = function_body(source, "void gids_backend_t::notify_gids_bam_busy_poll_read_ready(")
        self.assertIn("m_gids_bam_busy_poll_ready.push_back(found->second);", notify)
        self.assertIn("if (event->kind == GIDS_CONTROL_BAM_PAGE_STATE) {\n"
                      "        notify_gids_bam_busy_poll_read_ready(event);", source)
        main_cycle = function_body(source, "void gids_backend_t::cycle() {")
        self.assertEqual(main_cycle.count("cycle_gids_cq_poll_waits();\n  cycle_gids_bam_busy_polls();"), 2)
        pending = function_body(source, "bool gids_backend_t::has_pending_work() const {")
        self.assertIn("if (!m_gids_bam_busy_poll_events.empty()) return true;", pending)


class StatisticsPrintTests(unittest.TestCase):
    def test_print_emits_the_poll_model_line_after_the_queue_mapping_one(self):
        source = (CORE / "gids_backend.cc").read_text()
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        self.assertIn('"GIDS BaM poll model partition %u: nanosleep_unit=%s "', printer)
        for field in ("core_clock_hz=%llu", "nanosleep_8ns_cycles=%llu", "nanosleep_256ns_cycles=%llu",
                      "busy_poll_model=%s", "busy_poll_rounds=%llu", "busy_poll_reads=%llu",
                      "busy_poll_wait_after_visible_cycles=%llu", "busy_poll_completions=%llu",
                      "busy_poll_pending=%zu", "lock_retry_reads_enabled=%u", "lock_retry_reads=%llu"):
            self.assertIn(field, printer)
        self.assertLess(printer.index("GIDS storage queue mapping partition %u"),
                        printer.index("GIDS BaM poll model partition %u"))

    def test_runtime_stat_block_exports_the_same_counters(self):
        source = (CORE / "gids_backend.cc").read_text()
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("bam_nanosleep_unit = %s", "bam_nanosleep_core_clock_hz = %llu",
                    "bam_nanosleep_8ns_cycles = %llu", "bam_nanosleep_256ns_cycles = %llu",
                    "busy_poll_model = %s", "bam_busy_poll_rounds = %llu", "bam_busy_poll_reads = %llu",
                    "bam_busy_poll_wait_after_visible_cycles = %llu", "bam_busy_poll_completions = %llu",
                    "bam_busy_poll_pending = %zu", "bam_lock_retry_reads_enabled = %u",
                    "bam_lock_retry_reads = %llu"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        self.assertLess(stat.index("_bam_busy_poll_cycles = %llu"), stat.index("_bam_nanosleep_unit = %s"))
        self.assertLess(stat.index("_bam_lock_retry_reads = %llu"), stat.index("_bam_slot_lock_attempts = %llu"))


POLL_LINE = ("GIDS BaM poll model partition {p}: nanosleep_unit={unit} core_clock_hz=1980000000 "
             "nanosleep_8ns_cycles={ns8} nanosleep_256ns_cycles={ns256} busy_poll_model={model} "
             "busy_poll_rounds={rounds} busy_poll_reads={reads} busy_poll_wait_after_visible_cycles={after} "
             "busy_poll_completions={done} busy_poll_pending={pending} lock_retry_reads_enabled={retry_on} "
             "lock_retry_reads={retry}\n")
PARTITION_LINE = ("GIDS backend partition {p}: enabled=1 accesses=8 storage_reads=2 storage_writebacks=0 "
                  "cq_poll_attempts=10 cq_poll_wait_rounds=1 cq_poll_wait_cycles=10 "
                  "bam_queue_lock_acquires=4 bam_queue_lock_retries={retries} "
                  "bam_queue_lock_backoff_cycles={backoff} bam_queue_lock_max_backoff_cycles={maxb} "
                  "bam_cq_pos_lock_acquires=4 bam_cq_pos_lock_retries=0 bam_cq_pos_lock_backoff_cycles=0 "
                  "bam_cq_pos_lock_max_backoff_cycles=0 bam_cq_pos_lock_hold_cycles=5 "
                  "bam_busy_state_polls={waiters} bam_busy_poll_cycles={poll_cycles} polling_warp_reentries=3 "
                  "polling_warp_cycles=24 waiting_warp_events=3 busy_waits={waiters} max_waiters_per_page=2 "
                  "storage_issue_queue_selections=1,1,0,0 stall_cycles=0 max_stall_cycles=0\n")


def fixture_stdout(on: bool, kernels: int = 2) -> str:
    """Two partitions, `kernels` kernel-end statistics blocks; the last block wins."""
    text = ""
    for k in range(1, kernels + 1):
        for p in range(2):
            text += PARTITION_LINE.format(p=p, retries=k, backoff=(64 if on else 16) * k, maxb=(32 if on else 8) * k,
                                          waiters=3 * k, poll_cycles=(48 if on else 24) * k)
            text += POLL_LINE.format(p=p, unit="ns" if on else "cycles", ns8=16 if on else 8,
                                     ns256=507 if on else 256, model="repeat" if on else "single",
                                     rounds=(40 + p) * k if on else 0, reads=(40 + p) * k if on else 3 * k,
                                     after=(300 + p) * k if on else 0, done=3 * k if on else 0,
                                     pending=0, retry_on=1 if on else 0, retry=(5 * k if on else 0))
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_value_per_partition_and_totals(self):
        stats = pm.parse_poll_model_stats(fixture_stdout(True))
        self.assertEqual(set(stats["partitions"]), {0, 1})
        self.assertEqual(stats["partitions"][1]["unit"], "ns")
        self.assertEqual(stats["partitions"][1]["model"], "repeat")
        self.assertEqual(stats["partitions"][1]["ns8"], 16)
        self.assertEqual(stats["partitions"][1]["ns256"], 507)
        self.assertEqual(stats["partitions"][1]["rounds"], 82)
        self.assertEqual(stats["totals"]["rounds"], 80 + 82)
        self.assertEqual(stats["totals"]["reads"], 80 + 82)
        self.assertEqual(stats["totals"]["after_visible"], 600 + 602)
        self.assertEqual(stats["totals"]["completions"], 12)
        self.assertEqual(stats["totals"]["retry_reads"], 20)

    def test_default_run_reports_cycles_single_and_zero_repeat_counters(self):
        stats = pm.parse_poll_model_stats(fixture_stdout(False))
        self.assertEqual({fields["unit"] for fields in stats["partitions"].values()}, {"cycles"})
        self.assertEqual({fields["model"] for fields in stats["partitions"].values()}, {"single"})
        self.assertEqual(stats["totals"]["rounds"], 0)
        self.assertEqual(stats["totals"]["reads"], 12)  # one per single-model waiter
        self.assertEqual(stats["totals"]["after_visible"], 0)
        self.assertEqual(stats["totals"]["retry_reads"], 0)
        self.assertEqual({fields["retry_enabled"] for fields in stats["partitions"].values()}, {0})

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = pm.parse_poll_model_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats["partitions"], {})
        self.assertEqual(stats["totals"], {name: 0 for name in pm.SUMMED_FIELDS})
        self.assertEqual(pm.parse_contention_stats(""), {})

    def test_contention_reduction_includes_the_busy_poll_counters(self):
        contention = pm.parse_contention_stats(fixture_stdout(True))
        self.assertEqual(contention["bam_busy_state_polls"], 12)
        self.assertEqual(contention["bam_busy_poll_cycles"], 192)
        self.assertEqual(contention["bam_queue_lock_max_backoff_cycles"], 64)
        self.assertEqual(contention["max_waiters_per_page"], 2)
        self.assertEqual(contention["polling_warp_cycles"], 48)

    def test_compare_runs_reports_the_knob_echo_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-poll-model-") as temporary:
            root = Path(temporary)
            for name, on, cycles in (("off", False, 1000), ("on", True, 1300)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(on))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_misses\n"
                    f"bam_pattern,{cycles},5632,4\n")
            report = pm.compare_runs(root / "off", root / "on")
        self.assertEqual((report["off"]["nanosleep_unit"], report["on"]["nanosleep_unit"]), ("cycles", "ns"))
        self.assertEqual((report["off"]["busy_poll_model"], report["on"]["busy_poll_model"]), ("single", "repeat"))
        self.assertEqual((report["off"]["nanosleep_8ns_cycles"], report["on"]["nanosleep_8ns_cycles"]), (8, 16))
        self.assertEqual((report["off"]["lock_retry_reads_enabled"], report["on"]["lock_retry_reads_enabled"]),
                         (False, True))
        self.assertEqual(report["tot_sim_cycles_delta"], 300)
        self.assertEqual(report["busy_poll_rounds_delta"], 162)
        self.assertEqual(report["busy_poll_reads_delta"], 162 - 12)
        self.assertEqual(report["lock_retry_reads_delta"], 20)
        self.assertEqual(report["on"]["busy_poll_pending"], 0)
        self.assertEqual(report["contention_delta"]["bam_busy_poll_cycles"], 96)
        self.assertEqual(report["contention_delta"]["bam_queue_lock_backoff_cycles"], 192)

    def test_parser_regex_matches_the_printed_shape_exactly(self):
        printed = ("GIDS BaM poll model partition 12: nanosleep_unit=ns core_clock_hz=1980000000 "
                   "nanosleep_8ns_cycles=16 nanosleep_256ns_cycles=507 busy_poll_model=repeat "
                   "busy_poll_rounds=346 busy_poll_reads=346 busy_poll_wait_after_visible_cycles=3579 "
                   "busy_poll_completions=7 busy_poll_pending=0 lock_retry_reads_enabled=0 lock_retry_reads=0\n")
        stats = pm.parse_poll_model_stats(printed)
        self.assertEqual(stats["partitions"][12]["rounds"], 346)
        self.assertEqual(stats["partitions"][12]["after_visible"], 3579)
        self.assertEqual(stats["partitions"][12]["completions"], 7)


class NanosleepArithmeticTests(unittest.TestCase):
    def test_python_mirror_of_the_conversion(self):
        for ns in pm.NANOSLEEP_LADDER_NS:
            self.assertEqual(pm.nanosleep_cycles(ns, 1_980_000_000, "cycles"), ns)
        self.assertEqual([pm.nanosleep_cycles(ns, 1_980_000_000) for ns in pm.NANOSLEEP_LADDER_NS],
                         [16, 32, 64, 127, 254, 507])
        self.assertEqual([pm.nanosleep_cycles(ns, 1_000_000_000) for ns in pm.NANOSLEEP_LADDER_NS],
                         list(pm.NANOSLEEP_LADDER_NS))
        self.assertEqual(pm.nanosleep_cycles(8, 1_410_000_000), 12)   # ceil(11.28)
        self.assertEqual(pm.nanosleep_cycles(8, 1_000_000), 1)        # never 0 for a positive sleep
        with self.assertRaises(ValueError):
            pm.nanosleep_cycles(8, 1_980_000_000, "cycle")


class CompiledLadderUnitTests(unittest.TestCase):
    """The shipped gids_bam_nanosleep_cycles / apply_gids_bam_lock_spin bodies
    are compiled verbatim into a harness with a stand-in class, so the
    arithmetic under test is the simulator's, not a re-implementation.  The
    stand-in control-memory scheduler records every retry read and returns a
    fixed latency so both the traffic and the timeline effect are pinned."""

    HARNESS = r"""
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>
struct mem_fetch {};
enum gids_control_event_kind_t { GIDS_CONTROL_BAM_QUEUE_LOCK, GIDS_CONTROL_BAM_CQ_POS_LOCK };
struct gids_control_event_t { unsigned long long dispatch; };
struct gids_backend_t {
  bool m_gids_bam_nanosleep_ns;
  unsigned long long m_gids_bam_core_clock_hz;
  bool m_gids_bam_lock_retry_reads;
  unsigned long long m_gids_bam_lock_retry_reads_issued;
  unsigned long long control_latency;
  std::vector<gids_control_event_t> reads;
  gids_backend_t(bool ns, unsigned long long hz, bool retry_reads, unsigned long long latency)
      : m_gids_bam_nanosleep_ns(ns), m_gids_bam_core_clock_hz(hz), m_gids_bam_lock_retry_reads(retry_reads),
        m_gids_bam_lock_retry_reads_issued(0), control_latency(latency), reads() {}
  unsigned long long gids_bam_nanosleep_cycles(unsigned long long ns) const;
  unsigned long long apply_gids_bam_lock_spin(
      unsigned long long cycle, unsigned long long lock_ready_cycle,
      gids_control_event_kind_t kind, unsigned long long lock_bytes,
      unsigned queue_id, unsigned long long lock_index, const mem_fetch *data,
      std::vector<gids_control_event_t *> *retry_reads,
      unsigned long long *retries, unsigned long long *backoff_cycles,
      unsigned long long *max_backoff_cycles);
  unsigned long long schedule_gids_control_memory_ready(
      unsigned long long dispatch_cycle, unsigned long long, gids_control_event_kind_t, bool,
      unsigned, unsigned long long, const mem_fetch *, gids_control_event_t *,
      gids_control_event_t **created) {
    reads.push_back(gids_control_event_t{dispatch_cycle});
    *created = control_latency == 0 ? &reads.back() : NULL;  // native: event, no latency
    return dispatch_cycle + control_latency;
  }
};
%s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
int main() {
  gids_backend_t cycles(false, 1980000000ULL, false, 0);
  gids_backend_t ns(true, 1980000000ULL, false, 0);
  gids_backend_t ghz(true, 1000000000ULL, false, 0);
  const unsigned long long ladder[] = {8, 16, 32, 64, 128, 256};
  const unsigned long long wanted_1980[] = {16, 32, 64, 127, 254, 507};
  for (unsigned i = 0; i < 6; ++i) {
    expect(cycles.gids_bam_nanosleep_cycles(ladder[i]), ladder[i], "cycles_identity");
    expect(ns.gids_bam_nanosleep_cycles(ladder[i]), wanted_1980[i], "ns_at_1980mhz");
    expect(ghz.gids_bam_nanosleep_cycles(ladder[i]), ladder[i], "ns_at_1ghz_is_identity");
  }
  expect(gids_backend_t(true, 1410000000ULL, false, 0).gids_bam_nanosleep_cycles(8), 12, "ceil_1410mhz");

  // Historical ladder (cycles): 8+16+32+64+128 = 248 < 300 <= 248+256 -> 6 rounds, 504 slept.
  unsigned long long retries = 0, backoff = 0, max_backoff = 0;
  expect(cycles.apply_gids_bam_lock_spin(1000, 1300, GIDS_CONTROL_BAM_QUEUE_LOCK, 4, ~0U, 0, NULL, NULL,
                                         &retries, &backoff, &max_backoff), 1504, "cycles_retry_cycle");
  expect(retries, 6, "cycles_retries");
  expect(backoff, 504, "cycles_backoff");
  expect(max_backoff, 504, "cycles_max_backoff");
  expect(cycles.reads.size(), 0, "cycles_no_reads_by_default");
  expect(cycles.apply_gids_bam_lock_spin(1000, 1000, GIDS_CONTROL_BAM_QUEUE_LOCK, 4, 0, 0, NULL, NULL,
                                         &retries, &backoff, &max_backoff), 1000, "ready_lock_no_spin");
  expect(retries, 6, "ready_lock_no_retry");
  // Accumulating counters: a second spin adds to the same totals, max is a max.
  // 8 < 10 <= 8+16 -> 2 rounds, 24 slept.
  expect(cycles.apply_gids_bam_lock_spin(0, 10, GIDS_CONTROL_BAM_QUEUE_LOCK, 4, ~0U, 0, NULL, NULL,
                                         &retries, &backoff, &max_backoff), 24, "second_spin_two_rounds");
  expect(retries, 8, "second_spin_retries_accumulate");
  expect(backoff, 528, "second_spin_backoff_accumulates");
  expect(max_backoff, 504, "second_spin_max_is_max");

  // ns at 1980 MHz: 16+32+64+127+254 = 493 >= 300 -> 5 rounds.
  retries = backoff = max_backoff = 0;
  expect(ns.apply_gids_bam_lock_spin(1000, 1300, GIDS_CONTROL_BAM_QUEUE_LOCK, 4, ~0U, 0, NULL, NULL,
                                     &retries, &backoff, &max_backoff), 1493, "ns_retry_cycle");
  expect(retries, 5, "ns_retries");
  expect(backoff, 493, "ns_backoff");

  // Retry reads, native control memory (latency 0): one lock-word read per
  // failed round at the round's start, handed back through retry_reads, the
  // timeline unchanged.  Reads are gated on a real queue id.
  gids_backend_t native(false, 1980000000ULL, true, 0);
  std::vector<gids_control_event_t *> handed;
  retries = backoff = max_backoff = 0;
  expect(native.apply_gids_bam_lock_spin(1000, 1300, GIDS_CONTROL_BAM_CQ_POS_LOCK, 4, 2, 64, NULL, &handed,
                                         &retries, &backoff, &max_backoff), 1504, "native_reads_keep_timeline");
  expect(native.reads.size(), 6, "native_one_read_per_round");
  expect(handed.size(), 6, "native_reads_handed_to_caller");
  expect(native.m_gids_bam_lock_retry_reads_issued, 6, "native_reads_counted");
  expect(native.reads[0].dispatch, 1000, "native_first_read_at_spin_start");
  expect(native.reads[1].dispatch, 1008, "native_second_read_after_first_sleep");
  expect(native.reads[5].dispatch, 1248, "native_last_read_before_final_sleep");
  native.reads.clear();
  expect(native.apply_gids_bam_lock_spin(1000, 1300, GIDS_CONTROL_BAM_CQ_POS_LOCK, 4, ~0U, 64, NULL, &handed,
                                         &retries, &backoff, &max_backoff), 1504, "no_queue_no_reads_timeline");
  expect(native.reads.size(), 0, "no_queue_no_reads");
  expect(native.m_gids_bam_lock_retry_reads_issued, 6, "no_queue_not_counted");

  // Retry reads, local control memory (latency 100): the load's return joins
  // each round, so fewer rounds cover the same lock hold.
  gids_backend_t local(false, 1980000000ULL, true, 100);
  retries = backoff = max_backoff = 0;
  // round 1: read 1000->1100, sleep 8 -> 1108; round 2: 1108->1208 +16 -> 1224;
  // round 3: 1224->1324 +32 -> 1356 >= 1300 -> 3 rounds.
  expect(local.apply_gids_bam_lock_spin(1000, 1300, GIDS_CONTROL_BAM_QUEUE_LOCK, 4, 0, 0, NULL, NULL,
                                        &retries, &backoff, &max_backoff), 1356, "local_reads_extend_rounds");
  expect(retries, 3, "local_retries");
  expect(backoff, 56, "local_backoff_counts_sleep_only");
  expect(max_backoff, 356, "local_max_backoff_spans_reads");
  expect(local.reads.size(), 3, "local_one_read_per_round");
  expect(local.m_gids_bam_lock_retry_reads_issued, 3, "local_reads_counted");
  if (!failures) std::printf("bam_poll_model_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_bodies(self):
        source = (CORE / "gids_backend.cc").read_text()
        return "\n".join(function_body(source, signature) for signature in (
            "unsigned long long gids_backend_t::gids_bam_nanosleep_cycles(",
            "unsigned long long gids_backend_t::apply_gids_bam_lock_spin(",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_ladder_arithmetic(self):
        with tempfile.TemporaryDirectory(prefix="gids-poll-model-") as temporary:
            harness = Path(temporary) / "bam_poll_model_unit.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "bam_poll_model_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("bam_poll_model_unit: ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
