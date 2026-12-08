#!/usr/bin/env python3
"""GIDS_BAM_STAT_ATOMICS / GIDS_BAM_CTRL_ROUND_ROBIN: source-wiring contracts
(env names and defaults, strict boolean parsing through env_bool, the
replicated-only rule for the round robin, the default path never emitting a
statistics RMW or advancing the ctrl_counter, the word layout inside the
BAM_EXTRA_READS region, the ctrl_counter RMW inside the storage issue's
dependency capture with read_io_cnt outside it, the fill-time miss_cnt /
hit_cnt emission, the RMW-gate attribution, the statistics keys), the shipped
address / round-robin arithmetic compiled into a harness, the shipped
group-level claim (one acquire_page outcome per warp_page group:
claim_gids_bam_stat_outcome) compiled into a second harness, and the stdout
parser used to compare an off/on pair of runs.

The simulator-level behaviour (events > 0, serialized waits > 0 and the cycle
change under the BaM pattern benchmark) is the M2 demo under
results/bam_compat_m2_20260915/stat_atomics/demo; these tests pin what that run
cannot see: that both knobs are off by default, that every statistics word goes
through the probe's schedule_gids_control_memory_ready helper as a
BAM_EXTRA_READS write that gids_control_is_atomic accepts only under the knob,
that only the ctrl_counter can gate anything, and that the round robin never
changes a dirty victim's write-back queue.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import stat_atomics_stats as sa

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
    def test_env_names_defaults_and_strict_booleans(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn('m_gids_bam_stat_atomics(env_bool("GIDS_BAM_STAT_ATOMICS", false)),', source)
        self.assertIn('m_gids_bam_ctrl_round_robin(\n          env_bool("GIDS_BAM_CTRL_ROUND_ROBIN", false)),', source)
        self.assertEqual((sa.STAT_ATOMICS_ENV_NAME, sa.STAT_ATOMICS_ENV_DEFAULT), ("GIDS_BAM_STAT_ATOMICS", False))
        self.assertEqual((sa.CTRL_ROUND_ROBIN_ENV_NAME, sa.CTRL_ROUND_ROBIN_ENV_DEFAULT),
                         ("GIDS_BAM_CTRL_ROUND_ROBIN", False))
        # env_bool is the strict helper (true/false/yes/no/on/off/1/0, else abort).
        self.assertEqual(source.count('env_bool("GIDS_BAM_STAT_ATOMICS"'), 1)
        self.assertEqual(source.count('env_bool("GIDS_BAM_CTRL_ROUND_ROBIN"'), 1)
        self.assertEqual(source.count('"GIDS_BAM_STAT_ATOMICS"'), 1)
        self.assertEqual(source.count('"GIDS_BAM_CTRL_ROUND_ROBIN"'), 1)

    def test_round_robin_requires_replicated_data_and_aborts_otherwise(self):
        source = (CORE / "gids_backend.cc").read_text()
        check = between(source, "  if (m_gids_bam_ctrl_round_robin &&\n"
                                "      m_gids_storage_data_mapping != \"replicated\") {", "\n  }\n")
        self.assertIn('"GIDS_BAM_CTRL_ROUND_ROBIN=1 requires "\n'
                      '            "GIDS_STORAGE_DATA_MAPPING=replicated (got %s)\\n"', check)
        self.assertIn("abort();", check)
        self.assertEqual(sa.CTRL_ROUND_ROBIN_DATA_MAPPING, "replicated")
        # The check runs after the data mapping has been validated; an unknown
        # data mapping aborts like GIDS_STORAGE_QUEUE_MAPPING does (the old
        # silent fallback to replicated is gone).
        mapping = between(source, '  if (m_gids_storage_data_mapping != "replicated" &&\n'
                                  '      m_gids_storage_data_mapping != "striped") {', "\n  }\n")
        self.assertIn('"Unsupported GIDS_STORAGE_DATA_MAPPING=%s; use replicated or "\n'
                      '            "striped\\n"', mapping)
        self.assertIn("fprintf(stderr,", mapping)
        self.assertIn("abort();", mapping)
        self.assertNotIn('m_gids_storage_data_mapping = "replicated";', mapping)
        self.assertNotIn("Unknown GIDS_STORAGE_DATA_MAPPING", source)
        self.assertLess(source.index('"Unsupported GIDS_STORAGE_DATA_MAPPING=%s; use replicated or "'),
                        source.index('"GIDS_BAM_CTRL_ROUND_ROBIN=1 requires "'))

    def test_header_declares_the_words_state_and_counters(self):
        header = (CORE / "gids_backend.h").read_text()
        words = between(header, "  enum gids_bam_stat_word_t {", "\n  };\n")
        self.assertEqual(re.findall(r"GIDS_BAM_STAT_([A-Z_]+),", words),
                         ["CTRL_COUNTER", "ACCESS_CNT", "MISS_CNT", "HIT_CNT", "READ_IO_CNT", "WORD_COUNT"])
        self.assertEqual(tuple(word.lower() for word in ("CTRL_COUNTER", "ACCESS_CNT", "MISS_CNT", "HIT_CNT",
                                                         "READ_IO_CNT")), sa.STAT_WORDS)
        comment = between(header, "  // GIDS_BAM_STAT_ATOMICS=1: BaM's hot statistics words.",
                          "  enum gids_bam_stat_word_t {")
        self.assertIn("page_cache.h:904-907, 1126-1194", comment)
        self.assertIn("BAM_EXTRA_READS region", comment)
        self.assertIn("All but the ctrl_counter are\n  // fire-and-forget for the requester.", comment)
        cache_state = between(header, "  struct gids_global_cache_state_t {", "\n  };\n")
        self.assertIn("unsigned long long ctrl_counter_next;", cache_state)
        self.assertIn("ctrl_counter_next(0),", cache_state)
        self.assertIn("page_cache.h:1152", cache_state)
        for member in ("bool m_gids_bam_stat_atomics;", "bool m_gids_bam_ctrl_round_robin;",
                       "unsigned long long m_gids_bam_stat_atomic_events;",
                       "unsigned long long m_gids_bam_stat_atomic_bytes;",
                       "std::vector<unsigned long long> m_gids_bam_stat_atomic_events_by_word;",
                       "unsigned long long m_gids_bam_stat_atomic_serialized_waits;",
                       "unsigned long long m_gids_bam_stat_atomic_serialized_wait_cycles;",
                       "unsigned long long m_gids_bam_ctrl_counter_events;",
                       "std::vector<unsigned long long> m_gids_bam_ctrl_round_robin_selections;"):
            self.assertIn(member, header)
        for method in ("unsigned long long schedule_gids_bam_stat_atomic_ready(",
                       "unsigned long long gids_bam_stat_word_index(",
                       "unsigned long long gids_storage_window_index_for_page(",
                       "unsigned long long gids_bam_ctrl_counter_fetch_add();",
                       "unsigned gids_bam_ctrl_round_robin_queue(unsigned queue_id,\n"
                       "                                           unsigned long long ticket,\n"
                       "                                           const mem_fetch *data = NULL) const;",
                       "unsigned long long m_gids_bam_stat_atomic_skipped_pinned;",
                       "unsigned long long m_gids_bam_stat_atomic_skipped_follower;",
                       "bool claim_gids_bam_stat_outcome(const mem_fetch *data,\n"
                       "                                   unsigned long long storage_page);",
                       "unsigned gids_bam_ctrl_count() const;",
                       "bool gids_control_is_bam_stat_atomic(const gids_control_event_t *event) const;",
                       "unsigned long long apply_gids_bam_ctrl_counter(unsigned long long cycle,",
                       "void apply_gids_bam_read_io_count(unsigned long long cycle,"):
            self.assertIn(method, header)
        # No new control event kind: the per-kind statistics vectors keep
        # their historical width (the timing gate compares them verbatim).
        kinds = between(header, "  enum gids_control_event_kind_t {", "\n  };\n")
        self.assertNotIn("STAT_ATOMIC", kinds)
        self.assertNotIn("RANGE_STAT", kinds)
        self.assertNotIn("CTRL_COUNTER", kinds)
        self.assertEqual(len(re.findall(r"GIDS_CONTROL_[A-Z_]+,", kinds)), 32)  # 31 kinds + COUNT
        self.assertEqual(re.findall(r"GIDS_CONTROL_[A-Z_]+,", kinds)[sa.CONTROL_KIND_INDEX["BAM_EXTRA_READS"]],
                         "GIDS_CONTROL_BAM_EXTRA_READS,")

    def test_constructor_initializes_and_sizes_the_counters(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn("m_gids_bam_stat_atomic_events_by_word(GIDS_BAM_STAT_WORD_COUNT, 0),", source)
        self.assertIn("m_gids_bam_ctrl_round_robin_selections.assign(gids_bam_ctrl_count(), 0);", source)
        self.assertIn("      m_gids_bam_stat_atomic_skipped_pinned(0),\n"
                      "      m_gids_bam_stat_atomic_skipped_follower(0),", source)
        init = function_body(source, "void gids_backend_t::init_gids_global_cache_state() {")
        self.assertIn("m_gids_global_cache->ctrl_counter_next = 0;", init)


class PagePinInterplayContractTests(unittest.TestCase):
    """GIDS_BAM_PAGE_PIN=1 x GIDS_BAM_STAT_ATOMICS=1: an access served by the
    warp's pinned page emits no statistics RMW.  In BaM access_cnt / hit_cnt
    are incremented inside range_d_t::acquire_page, which bam_ptr::operator[]
    only calls on a page switch (page_cache.h:459-467); a pinned index never
    enters it."""

    def test_pin_hit_skips_the_access_and_hit_rmws_and_counts_them(self):
        source = (CORE / "gids_backend.cc").read_text()
        # access_cnt lives in the probe sequence the leader skips on a pin
        # hit; the skip is counted where the hit is recognised.
        pin = function_body(source, "bool gids_backend_t::apply_gids_bam_page_pin(")
        hit_branch = between(pin, "  if (pin && pin->storage_page == storage_page) {", "\n    return true;\n  }")
        self.assertIn("if (m_gids_bam_stat_atomics) m_gids_bam_stat_atomic_skipped_pinned++;", hit_branch)
        self.assertIn("neither its\n    // access_cnt nor its hit_cnt fetch_add happens", hit_branch)
        # hit_cnt: process_gids_cache_probe learns the pin hit from its new
        # parameter (sector grouping, native/sidecar/retry events) or from the
        # group's pin_hit (warp_page followers), and skips instead of emitting.
        process = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        self.assertIn("unsigned long long queue_retry_sleep_cycles, bool pin_hit) {", process)
        hit = between(process, "      m_gids_hits++;", "      unsigned long long dispatch_cycle = metadata_ready;")
        self.assertIn("bool served_by_pin = pin_hit;", hit)
        self.assertIn("served_by_pin = group != NULL && group->pin_hit;", hit)
        self.assertIn("if (served_by_pin) {\n          m_gids_bam_stat_atomic_skipped_pinned++;\n        } else {\n"
                      "          schedule_gids_bam_stat_atomic_ready(metadata_ready,\n"
                      "                                              GIDS_BAM_STAT_HIT_CNT,", hit)
        self.assertIn("page_cache.h:459-467", hit)
        # The pin skip is decided after the group claim, so a pin-hit group
        # counts one skipped hit_cnt (its followers are follower skips).
        self.assertLess(hit.index("claim_gids_bam_stat_outcome(data, storage_page)"),
                        hit.index("bool served_by_pin = pin_hit;"))
        # The other hit_cnt sites (fill waiters, repeat pollers) are miss-path
        # visibility events a pinned access cannot reach and stay unguarded.
        self.assertEqual(source.count("m_gids_bam_stat_atomic_skipped_pinned++"), 2)
        # Every process_gids_cache_probe caller forwards the leader's pin_hit:
        # the sidecar leader passes it directly, the native leader and the
        # sidecar retry store it on the probe event, cycle_gids_cache_probes
        # forwards the event's copy, and followers pass nothing (group lookup).
        push = function_body(source, "void gids_backend_t::push_gids(mem_fetch *data) {")
        self.assertEqual(push.count("event->pin_hit = pin_hit;"), 2)
        self.assertIn("chunk.bytes, NULL, NULL, 8, pin_hit)) {", push)
        cycle = function_body(source, "void gids_backend_t::cycle_gids_cache_probes() {")
        self.assertIn("event->cache_retry_sleep_cycles,\n                                  event->pin_hit)) {", cycle)
        header = (CORE / "gids_backend.h").read_text()
        self.assertIn("unsigned long long queue_retry_sleep_cycles,\n"
                      "                                bool pin_hit = false);", header)
        self.assertIn("    bool pin_hit;\n  };", between(header, "  struct gids_probe_event_t {", "\n  struct gids_storage_issue_event_t {"))
        # Documented on the knob itself.
        knob = between(header, "  // GIDS_BAM_STAT_ATOMICS (0 | 1): emit BaM's per-range access/hit/miss/",
                       "  bool m_gids_bam_stat_atomics;")
        self.assertIn("Knob interplay", knob)
        self.assertIn("range_d_t::acquire_page", knob)
        self.assertIn("m_gids_bam_stat_atomic_skipped_pinned", knob)

    def test_config_matrix_documents_the_interplay(self):
        matrix = (GIDS / "configs/CONFIG_MATRIX.md").read_text()
        row = [line for line in matrix.splitlines() if line.startswith("| BaM statistics-word atomics |")]
        self.assertEqual(len(row), 1)
        self.assertIn("GIDS_BAM_PAGE_PIN=1", row[0])
        self.assertIn("acquire_page", row[0])
        self.assertIn("stat_atomic_skipped_pinned", row[0])
        # The group-level rule and its counter are documented on the same row.
        self.assertIn("GIDS_BAM_PROBE_GROUPING=warp_page", row[0])
        self.assertIn("stat_atomic_skipped_follower", row[0])
        self.assertIn("once per probe sequence, i.e. once per BaM `acquire_page`", row[0])


class DefaultPathContractTests(unittest.TestCase):
    """Defaults off: no statistics RMW is created, the ctrl_counter never
    advances, BAM_EXTRA_READS writes stay plain stores, queues are page-derived."""

    def test_every_emission_site_is_gated_by_the_knob(self):
        source = (CORE / "gids_backend.cc").read_text()
        # definition + access (probe) + hit (probe) + miss (fill landing) +
        # hit (fill waiters) + hit (repeat poller) + ctrl_counter + read_io.
        self.assertEqual(source.count("schedule_gids_bam_stat_atomic_ready("), 8)
        probe = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_cache_probe_ready(")
        self.assertIn("if (m_gids_bam_stat_atomics) {\n"
                      "    // BaM acquire_page (page_cache.h:1126): `access_cnt.fetch_add(count)`", probe)
        access = between(probe, "  if (m_gids_bam_stat_atomics) {", "\n  }\n")
        self.assertIn("schedule_gids_bam_stat_atomic_ready(cycle, GIDS_BAM_STAT_ACCESS_CNT,", access)
        # Not a probe dependency and no cycle advance: the call's value is dropped.
        self.assertNotIn("cycle = schedule_gids_bam_stat_atomic_ready", access)
        self.assertNotIn("dependencies", access)
        # The access RMW sits between the TLB lookup and the state fetch_add.
        self.assertLess(probe.index("m_gids_bam_tlb_lookups++;"), probe.index("GIDS_BAM_STAT_ACCESS_CNT"))
        self.assertLess(probe.index("GIDS_BAM_STAT_ACCESS_CNT"), probe.index("m_gids_bam_state_fetch_adds++;"))
        process = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        hit = between(process, "      m_gids_hits++;", "      unsigned long long dispatch_cycle = metadata_ready;")
        self.assertIn("if (m_gids_bam_stat_atomics &&\n"
                      "          claim_gids_bam_stat_outcome(data, storage_page)) {", hit)
        self.assertIn("schedule_gids_bam_stat_atomic_ready(metadata_ready,\n"
                      "                                              GIDS_BAM_STAT_HIT_CNT,", hit)
        self.assertIn("page_cache.h:1194", hit)
        # The claim itself is a no-op returning false with the knob off.
        claim = function_body(source, "bool gids_backend_t::claim_gids_bam_stat_outcome(")
        self.assertIn("if (!m_gids_bam_stat_atomics) return false;", claim)
        self.assertLess(claim.index("if (!m_gids_bam_stat_atomics) return false;"),
                        claim.index("if (!m_gids_bam_probe_group_warp_page) return true;"))
        ctrl = function_body(source, "unsigned long long gids_backend_t::apply_gids_bam_ctrl_counter(")
        self.assertIn("if (!m_gids_bam_stat_atomics && !m_gids_bam_ctrl_round_robin) return cycle;", ctrl)
        self.assertIn('if (m_gids_storage_data_mapping != "replicated") return cycle;', ctrl)
        self.assertIn("if (!m_gids_bam_stat_atomics) return cycle;\n"
                      "  return schedule_gids_bam_stat_atomic_ready(\n"
                      "      cycle, GIDS_BAM_STAT_CTRL_COUNTER, storage_page, queue_id, data);", ctrl)
        self.assertIn("page_cache.h:1150-1152", ctrl)
        read_io = function_body(source, "void gids_backend_t::apply_gids_bam_read_io_count(")
        self.assertIn("if (!m_gids_bam_stat_atomics) return;", read_io)
        self.assertIn("GIDS_BAM_STAT_READ_IO_CNT", read_io)
        self.assertIn("page_cache.h:1160", read_io)

    def test_extra_reads_writes_are_atomic_only_under_the_knob(self):
        source = (CORE / "gids_backend.cc").read_text()
        is_atomic = function_body(source, "bool gids_backend_t::gids_control_is_atomic(const gids_control_event_t *event) const {")
        self.assertIn("case GIDS_CONTROL_BAM_EXTRA_READS:", is_atomic)
        self.assertIn("return m_gids_bam_stat_atomics;", is_atomic)
        self.assertIn("if (!event->is_write) return false;", is_atomic)
        # The historical atomic kinds are untouched.
        for kind in ("BAM_PAGE_STATE", "BAM_REFCOUNT", "BAM_SLOT_LOCK", "BAM_CLOCK_HAND", "BAM_QUEUE_TICKET",
                     "BAM_QUEUE_LOCK", "BAM_CID_TICKET", "BAM_CID_STATE", "BAM_CQ_POS_LOCK", "BAM_CQ_TAIL",
                     "BAM_CQ_HEAD_MARK", "BAM_PC_Q_LOCK"):
            self.assertIn(f"    case GIDS_CONTROL_{kind}:\n", is_atomic)
        classifier = function_body(source, "bool gids_backend_t::gids_control_is_bam_stat_atomic(")
        self.assertIn("return m_gids_bam_stat_atomics && event != NULL && event->is_write &&\n"
                      "         event->kind == GIDS_CONTROL_BAM_EXTRA_READS;", classifier)
        # Storage issues waiting on the ctrl_counter RMW are woken by its completion.
        wake = between(source, "      bool wakes_storage_issue =", ";\n")
        self.assertIn("gids_control_is_bam_stat_atomic(event) ||", wake)
        # RMW-gate attribution happens where the gate is acquired.
        acquire = between(source, "    event->atomic_gate_owned = true;\n    event->atomic_gate_queued = false;\n"
                          "    event->atomic_gate_released_early = false;\n    ++m_gids_atomic_acquires;",
                          'trace_gids_control(event, "atomic_acquire", now());')
        self.assertIn("if (gids_control_is_bam_stat_atomic(event)) {", acquire)
        self.assertIn("m_gids_bam_stat_atomic_serialized_waits++;\n"
                      "        m_gids_bam_stat_atomic_serialized_wait_cycles += wait_cycles;", acquire)
        self.assertIn("m_gids_atomic_wait_cycles += wait_cycles;", acquire)

    def test_statistics_words_share_the_probe_control_path_and_stay_out_of_metadata_atomics(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_stat_atomic_ready(")
        self.assertIn("const unsigned long long word_bytes = 8;", body)
        self.assertIn("m_gids_bam_stat_atomic_events++;\n  m_gids_bam_stat_atomic_bytes += word_bytes;\n"
                      "  m_gids_bam_stat_atomic_events_by_word[static_cast<size_t>(word)]++;\n"
                      "  if (word == GIDS_BAM_STAT_CTRL_COUNTER) m_gids_bam_ctrl_counter_events++;", body)
        self.assertIn("return schedule_gids_control_memory_ready(\n"
                      "      dispatch_cycle, word_bytes, GIDS_CONTROL_BAM_EXTRA_READS, true,\n"
                      "      queue_id, gids_bam_stat_word_index(word, storage_page), data, NULL,\n"
                      "      created_event);", body)
        self.assertNotIn("m_gids_bam_metadata_atomic_ops", body)
        index = function_body(source, "unsigned long long gids_backend_t::gids_bam_stat_word_index(")
        self.assertIn("const unsigned long long word_bytes = 8;\n  const unsigned long long range_block_bytes = 64;",
                      index)
        self.assertIn("if (word == GIDS_BAM_STAT_CTRL_COUNTER) return 0;", index)
        self.assertIn("gids_storage_window_index_for_page(storage_page);", index)
        self.assertEqual((sa.STAT_WORD_BYTES, sa.RANGE_BLOCK_BYTES), (8, 64))


class MissPathContractTests(unittest.TestCase):
    def test_probe_miss_gates_the_command_build_on_the_ctrl_counter_only(self):
        source = (CORE / "gids_backend.cc").read_text()
        probe = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        miss = probe[probe.index("  set_gids_page_state(&entry, GIDS_PAGE_BUSY);"):]
        fill = miss.split("  unsigned worker_id = gids_swarmio_worker_for_queue(queue_id);", 1)[1]
        # Inside the capture window (opened before the BUSY publish), so the
        # storage issue waits for it; then CID / command build; then the
        # capture closes and read_io_cnt is emitted outside it.
        self.assertIn("dispatch_cycle =\n"
                      "      apply_gids_bam_ctrl_counter(dispatch_cycle, storage_page, queue_id, data);\n"
                      "  unsigned cid_id = ~0U;", fill)
        self.assertLess(fill.index("apply_gids_bam_ctrl_counter("), fill.index("apply_gids_bam_cid_allocate("))
        self.assertLess(fill.index("finish_gids_control_dependency_capture(control_begin);"),
                        fill.index("apply_gids_bam_read_io_count(dispatch_cycle, storage_page, queue_id, data);"))
        self.assertLess(fill.index("apply_gids_bam_read_io_count("), fill.index("enqueue_gids_storage_issue("))
        # The existing single capture window is reused, not duplicated.
        self.assertEqual(miss.count("begin_gids_control_dependency_capture()"), 1)
        self.assertEqual(miss.count("finish_gids_control_dependency_capture(control_begin)"), 3)
        # The dirty-victim write-back paths do not touch the statistics words;
        # their fill read does, in issue_gids_dirty_read_after_writeback.
        dirty = between(miss, "  if (dirty_victim) {\n    m_gids_storage_writeback_requests++;", "\n    return true;\n  }\n\n")
        self.assertNotIn("apply_gids_bam_ctrl_counter", dirty)
        self.assertNotIn("apply_gids_bam_read_io_count", dirty)
        self.assertIn("event->queue_id = page_queue_id;", dirty)
        self.assertIn("writeback_control_deps, true, arrival_cycle, storage_page,\n        page_queue_id, slot,", dirty)
        # The write-through (no write-allocate) miss has no fill and no statistics RMW.
        write_through = between(probe, "  if (is_write && !m_gids_write_allocate) {", "\n    return true;\n  }\n")
        self.assertNotIn("stat_atomic", write_through)
        self.assertNotIn("ctrl_counter", write_through)

    def test_round_robin_peeks_before_the_queue_checks_and_advances_once_at_commit(self):
        source = (CORE / "gids_backend.cc").read_text()
        probe = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        peek = between(probe, "  // GIDS_BAM_CTRL_ROUND_ROBIN=1: the fill's SSD comes from the ctrl_counter",
                       "  bool storage_queue_full = gids_storage_queue_full(queue_id);\n"
                       "  gids_bam_queue_status_t bam_status;\n"
                       "  bool bam_queue_full = gids_bam_queue_full(queue_id, true, &bam_status);\n"
                       "  bool worker_queue_full = gids_swarmio_worker_queue_full(queue_id);\n"
                       "  bool sq_only_full")
        self.assertIn("const unsigned page_queue_id = queue_id;\n"
                      "  if (m_gids_bam_ctrl_round_robin) {\n"
                      "    queue_id = gids_bam_ctrl_round_robin_queue(\n"
                      "        queue_id, m_gids_global_cache->ctrl_counter_next, data);\n  }", peek)
        # The peek follows the write-through path (which keeps the page queue)
        # and precedes slot selection.
        self.assertLess(probe.index("if (is_write && !m_gids_write_allocate) {"), probe.index("const unsigned page_queue_id"))
        self.assertLess(probe.index("const unsigned page_queue_id"), probe.index("select_gids_slot(storage_page, &slot,"))
        ctrl = function_body(source, "unsigned long long gids_backend_t::apply_gids_bam_ctrl_counter(")
        self.assertIn("const unsigned long long ticket = gids_bam_ctrl_counter_fetch_add();", ctrl)
        self.assertIn("assert(gids_ssd_for_queue(queue_id) == controller);", ctrl)
        self.assertIn("m_gids_bam_ctrl_round_robin_selections[controller]++;", ctrl)
        self.assertEqual(ctrl.count("gids_bam_ctrl_counter_fetch_add()"), 1)
        # The fetch_add lives in exactly one place besides its definition.
        self.assertEqual(source.count("gids_bam_ctrl_counter_fetch_add()"), 2)
        fetch_add = function_body(source, "unsigned long long gids_backend_t::gids_bam_ctrl_counter_fetch_add() {")
        self.assertIn("return cache->ctrl_counter_next++;", fetch_add)

    def test_dirty_read_after_writeback_makes_its_own_choice(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "bool gids_backend_t::issue_gids_dirty_read_after_writeback(")
        # The requester (poll_owner) resolves the SM under bam_smid.
        self.assertIn("unsigned queue_id = event->queue_id;\n"
                      "  if (m_gids_bam_ctrl_round_robin) {\n"
                      "    queue_id = gids_bam_ctrl_round_robin_queue(\n"
                      "        queue_id, m_gids_global_cache->ctrl_counter_next, event->poll_owner);\n  }", body)
        # Every queue use after the re-map is the local queue_id (the other
        # mention is the comment explaining the re-map).
        self.assertEqual(body.count("= event->queue_id;"), 1)
        self.assertEqual(body.count("(event->queue_id"), 0)
        self.assertEqual(body.count(" event->queue_id,"), 0)
        self.assertLess(body.index("begin_gids_control_dependency_capture();"), body.index("apply_gids_bam_ctrl_counter("))
        self.assertLess(body.index("apply_gids_bam_ctrl_counter("), body.index("apply_gids_bam_cid_allocate("))
        self.assertLess(body.index("finish_gids_control_dependency_capture(control_begin);"),
                        body.index("apply_gids_bam_read_io_count("))
        self.assertLess(body.index("apply_gids_bam_read_io_count("), body.index("enqueue_gids_storage_issue("))
        # The write-back itself (finish_gids_dirty_writeback_read) is untouched.
        writeback = function_body(source, "bool gids_backend_t::finish_gids_dirty_writeback_read(")
        self.assertNotIn("ctrl_counter", writeback)
        self.assertNotIn("stat_atomic", writeback)


class FillPathContractTests(unittest.TestCase):
    def test_miss_cnt_at_dma_landing_and_hit_cnt_per_released_waiter(self):
        source = (CORE / "gids_backend.cc").read_text()
        fill = function_body(source, "void gids_backend_t::finish_gids_fill(gids_fill_event_t &event) {")
        landing = between(fill, "  assert(entry.storage_page == event.storage_page);\n",
                          "  // GIDS_BAM_PUBLISH_EVENTS=1: the DMA has landed but the page stays BUSY")
        self.assertIn("if (m_gids_bam_stat_atomics && !event.publish_committed) {\n"
                      "    schedule_gids_bam_stat_atomic_ready(now(), GIDS_BAM_STAT_MISS_CNT,\n"
                      "                                        event.storage_page, event.queue_id,\n"
                      "                                        event.poll_owner);\n  }", landing)
        self.assertIn("page_cache.h:1167", landing)
        waiters = between(fill, "  for (size_t i = 0; i < entry.waiters.size(); ++i) {", "  entry.waiters.clear();")
        self.assertIn("if (m_gids_bam_stat_atomics && waiter.stat_hit) {", waiters)
        self.assertNotIn("i > 0", waiters)
        self.assertIn("owner->schedule_gids_bam_stat_atomic_ready(\n"
                      "          waiter_visible, GIDS_BAM_STAT_HIT_CNT, event.storage_page,\n"
                      "          event.queue_id, waiter.req);", waiters)
        self.assertLess(waiters.index("GIDS_BAM_STAT_HIT_CNT"), waiters.index("owner->schedule_gids_cache_slot_replay("))
        # waiters[0] is the requester: the miss path clears the list and pushes it first.
        probe = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        self.assertIn("entry.waiters.clear();\n  entry.busy_pollers.clear();\n  entry.waiters.push_back(\n"
                      "      gids_waiter_t(arrival_cycle, metadata_ready, data, is_write,", probe)
        self.assertEqual(source.count("waiters.push_back(gids_waiter_t("), 1)
        self.assertEqual(source.count("entry.waiters.push_back(\n      gids_waiter_t("), 1)
        poll = function_body(source, "void gids_backend_t::finish_gids_bam_busy_poll_read(")
        completion = between(poll, "    m_gids_bam_busy_poll_completions++;", "    schedule_gids_cache_slot_replay(")
        self.assertIn("if (m_gids_bam_stat_atomics && poller->stat_hit) {", completion)
        self.assertIn("schedule_gids_bam_stat_atomic_ready(visible, GIDS_BAM_STAT_HIT_CNT,\n"
                      "                                          poller->storage_page,\n"
                      "                                          poller->queue_id, poller->req);", completion)
        # The historical commit body is untouched.
        self.assertIn("set_gids_page_state(&entry,\n                      make_dirty ? GIDS_PAGE_DIRTY : GIDS_PAGE_VALID);", fill)
        self.assertIn("copy_gids_storage_page_to_cache_slot(event.slot, event.storage_page);", fill)


class GroupLevelOutcomeContractTests(unittest.TestCase):
    """GIDS_BAM_PROBE_GROUPING=warp_page x GIDS_BAM_STAT_ATOMICS=1: BaM's
    acquire_page runs once per coalesce_page group and books access_cnt and
    then hit_cnt or miss_cnt (+ read_io_cnt, ctrl_counter) once, so the
    statistics RMWs are group-level: the leader books access_cnt, the first
    member to resolve the probe (hit, BUSY wait, miss commit) books the
    outcome, every later member books nothing and is counted in
    stat_atomic_skipped_follower.  Under `sector` grouping every sector is
    its own group (behaviour unchanged)."""

    def test_claim_helper_books_once_per_group(self):
        source = (CORE / "gids_backend.cc").read_text()
        claim = function_body(source, "bool gids_backend_t::claim_gids_bam_stat_outcome(")
        self.assertIn("if (!m_gids_bam_stat_atomics) return false;", claim)
        self.assertIn("if (!m_gids_bam_probe_group_warp_page) return true;", claim)
        self.assertIn("gids_bam_probe_group_t *group = find_gids_bam_probe_group(\n"
                      "      gids_bam_probe_group_inst_uid(data), storage_page);\n"
                      "  if (group == NULL) return true;\n"
                      "  if (group->stats_booked) {\n"
                      "    m_gids_bam_stat_atomic_skipped_follower++;\n"
                      "    return false;\n"
                      "  }\n"
                      "  group->stats_booked = true;\n"
                      "  return true;", claim)
        self.assertIn("page_cache.h:1126-1194", claim)
        # The follower counter moves nowhere else.
        self.assertEqual(source.count("m_gids_bam_stat_atomic_skipped_follower++"), 1)
        header = (CORE / "gids_backend.h").read_text()
        group = between(header, "  struct gids_bam_probe_group_t {", "\n  };\n")
        self.assertIn("bool stats_booked;", group)
        self.assertIn("stats_booked(false),", group)
        self.assertIn("claim_gids_bam_stat_outcome", between(header, "    unsigned long long pin_generation;\n",
                                                             "    bool stats_booked;"))

    def test_every_outcome_site_claims_the_group(self):
        source = (CORE / "gids_backend.cc").read_text()
        process = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        # Hit: the claim gates the hit_cnt RMW (and the pin skip inside it).
        hit = between(process, "      m_gids_hits++;", "      unsigned long long dispatch_cycle = metadata_ready;")
        self.assertIn("if (m_gids_bam_stat_atomics &&\n"
                      "          claim_gids_bam_stat_outcome(data, storage_page)) {", hit)
        self.assertIn("stat_atomic_skipped_follower", hit)
        # BUSY: the claim result rides on the waiter / poller and is booked at
        # visibility; the single-poll waiter push stays verbatim.
        busy = between(process, "    assert(entry.state == GIDS_PAGE_BUSY);", "    return true;\n  }\n")
        self.assertIn("const bool stat_hit = claim_gids_bam_stat_outcome(data, storage_page);", busy)
        self.assertLess(busy.index("const bool stat_hit ="), busy.index("if (m_gids_busy_poll_repeat) {"))
        self.assertIn("request_bytes, busy_wait_cycles,\n                                    stat_hit);", busy)
        self.assertIn("entry.waiters.push_back(gids_waiter_t(\n"
                      "          arrival_cycle, metadata_ready + busy_wait_cycles, data, is_write,\n"
                      "          page_offset, request_bytes, this));\n"
                      "      entry.waiters.back().stat_hit = stat_hit;", busy)
        self.assertIn("page_cache.h:1194", busy)
        # Miss commit: claimed right after the requester's waiter record is
        # pushed, so followers finding the page BUSY / VALID book no hit_cnt;
        # the requester's own record keeps stat_hit false.
        miss = process[process.index("  set_gids_page_state(&entry, GIDS_PAGE_BUSY);"):]
        self.assertIn("  tag_to_slot[storage_page] = slot;\n", miss)
        commit = between(miss, "  tag_to_slot[storage_page] = slot;\n", "  m_gids_misses++;")
        self.assertIn("claim_gids_bam_stat_outcome(data, storage_page);", commit)
        self.assertIn("waiters[0]) keeps stat_hit false", commit)
        # Exactly these sites: definition + hit + BUSY + miss commit.
        self.assertEqual(source.count("claim_gids_bam_stat_outcome("), 4)
        # Retry paths (queue full, no slot, victim queue full) return before
        # any claim: no `return false;` follows the miss commit, and the
        # function's last one precedes the commit's claim.
        self.assertNotIn("return false;", miss)
        self.assertLess(process.rindex("return false;"), process.index(commit))

    def test_waiter_and_poller_carry_the_claim_to_visibility(self):
        source = (CORE / "gids_backend.cc").read_text()
        header = (CORE / "gids_backend.h").read_text()
        waiter = between(header, "  struct gids_waiter_t {", "\n  };\n")
        self.assertIn("    bool stat_hit;", waiter)
        self.assertEqual(waiter.count("stat_hit(false)"), 2)  # both constructors
        poller = between(header, "  struct gids_bam_busy_poll_event_t {", "\n  };\n")
        self.assertIn("    bool stat_hit;", poller)
        self.assertIn("stat_hit(false) {}", poller)
        self.assertIn("unsigned long long busy_wait_cycles, bool stat_hit = false);", header)
        register = function_body(source, "void gids_backend_t::register_gids_bam_busy_poller(")
        self.assertIn("unsigned long long busy_wait_cycles, bool stat_hit) {", register)
        self.assertIn("poller->stat_hit = stat_hit;\n  entry->busy_pollers.push_back(poller);", register)
        fill = function_body(source, "void gids_backend_t::finish_gids_fill(gids_fill_event_t &event) {")
        waiters = between(fill, "  for (size_t i = 0; i < entry.waiters.size(); ++i) {", "  entry.waiters.clear();")
        self.assertIn("if (m_gids_bam_stat_atomics && waiter.stat_hit) {", waiters)
        self.assertIn("claim_gids_bam_stat_outcome", waiters)
        poll = function_body(source, "void gids_backend_t::finish_gids_bam_busy_poll_read(")
        self.assertIn("if (m_gids_bam_stat_atomics && poller->stat_hit) {", poll)
        # miss_cnt / read_io_cnt / ctrl_counter are per fill and unchanged.
        self.assertIn("if (m_gids_bam_stat_atomics && !event.publish_committed) {\n"
                      "    schedule_gids_bam_stat_atomic_ready(now(), GIDS_BAM_STAT_MISS_CNT,", fill)
        self.assertNotIn("claim_gids_bam_stat_outcome", function_body(
            source, "unsigned long long gids_backend_t::apply_gids_bam_ctrl_counter("))
        self.assertNotIn("claim_gids_bam_stat_outcome", function_body(
            source, "void gids_backend_t::apply_gids_bam_read_io_count("))

    def test_default_grouping_still_books_every_sector(self):
        # Under `sector` grouping the claim returns true before any group
        # lookup, so the emission sites are the M2 knob-4 ones sector by sector.
        source = (CORE / "gids_backend.cc").read_text()
        claim = function_body(source, "bool gids_backend_t::claim_gids_bam_stat_outcome(")
        self.assertLess(claim.index("if (!m_gids_bam_probe_group_warp_page) return true;"),
                        claim.index("find_gids_bam_probe_group("))
        self.assertEqual(source.count("schedule_gids_bam_stat_atomic_ready("), 8)


class CompiledGroupClaimTests(unittest.TestCase):
    """The shipped claim_gids_bam_stat_outcome body (with the group lookup it
    uses) compiled into a harness and driven over a synthetic sequence: the
    number of members that book an outcome RMW equals the number of groups
    under warp_page (the rest are follower skips), equals the number of
    sectors under `sector` grouping, and is zero with the knob off."""

    HARNESS = r"""
#include <cstdio>
#include <map>
#include <utility>
struct mem_fetch {
  unsigned inst_uid;
  unsigned get_inst_uid() const { return inst_uid; }
};
struct gids_backend_t {
  struct gids_bam_probe_group_t {
    unsigned long long inst_uid = 0;
    unsigned long long storage_page = 0;
    bool stats_booked = false;
  };
  struct gids_global_cache_state_t {
    std::map<std::pair<unsigned long long, unsigned long long>, gids_bam_probe_group_t> probe_groups;
  };
  bool m_gids_bam_stat_atomics = true;
  bool m_gids_bam_probe_group_warp_page = true;
  gids_global_cache_state_t global_instance;
  gids_global_cache_state_t *m_gids_global_cache = &global_instance;
  unsigned long long m_gids_bam_stat_atomic_skipped_follower = 0;
  static unsigned long long gids_bam_probe_group_inst_uid(const mem_fetch *data);
  gids_bam_probe_group_t *find_gids_bam_probe_group(unsigned long long inst_uid, unsigned long long storage_page);
  bool claim_gids_bam_stat_outcome(const mem_fetch *data, unsigned long long storage_page);
  void open_group(unsigned inst_uid, unsigned long long page) {
    gids_bam_probe_group_t &g = m_gids_global_cache->probe_groups[std::make_pair(
        static_cast<unsigned long long>(inst_uid), page)];
    g = gids_bam_probe_group_t();
    g.inst_uid = inst_uid;
    g.storage_page = page;
  }
};
%s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
// `groups` (warp instruction, page) groups of `members` sectors each resolve
// in leader-first order; returns how many members booked an outcome RMW.
static unsigned long long resolve(gids_backend_t &b, unsigned groups, unsigned members, bool open) {
  unsigned long long booked = 0;
  for (unsigned g = 1; g <= groups; ++g) {
    const unsigned long long page = 1000 + g;
    if (open) b.open_group(g, page);
    for (unsigned m = 0; m < members; ++m) {
      mem_fetch sector = {g};
      if (b.claim_gids_bam_stat_outcome(&sector, page)) booked++;
    }
  }
  return booked;
}
int main() {
  // warp_page: 704 groups of 8 sectors (the pattern impl_type 3 demo shape)
  // book 704 outcomes; 704 x 7 followers book nothing.
  gids_backend_t warp_page;
  expect(resolve(warp_page, 704, 8, true), 704, "warp_page_one_outcome_per_group");
  expect(warp_page.m_gids_bam_stat_atomic_skipped_follower, 704 * 7, "warp_page_followers_skipped");
  // A late member of an already-booked group (a BUSY waiter resolving after
  // the leader's hit) is a follower too.
  mem_fetch late = {704};
  expect(warp_page.claim_gids_bam_stat_outcome(&late, 1704), 0, "late_member_is_follower");
  expect(warp_page.m_gids_bam_stat_atomic_skipped_follower, 704 * 7 + 1, "late_member_counted");
  // A member whose group vanished (or an L2 write-back with no instruction)
  // is its own group and books.
  mem_fetch orphan = {9999};
  expect(warp_page.claim_gids_bam_stat_outcome(&orphan, 42), 1, "ungrouped_member_books");
  mem_fetch writeback = {0};
  expect(warp_page.claim_gids_bam_stat_outcome(&writeback, 42), 1, "writeback_books");
  expect(warp_page.m_gids_bam_stat_atomic_skipped_follower, 704 * 7 + 1, "ungrouped_not_counted");
  // The order does not matter: whichever member resolves first books, the
  // leader resolving second is the follower.
  gids_backend_t reordered;
  reordered.open_group(7, 77);
  mem_fetch follower_first = {7};
  expect(reordered.claim_gids_bam_stat_outcome(&follower_first, 77), 1, "first_resolver_books");
  expect(reordered.claim_gids_bam_stat_outcome(&follower_first, 77), 0, "second_resolver_skips");
  expect(reordered.m_gids_bam_stat_atomic_skipped_follower, 1, "reordered_one_skip");
  // sector grouping: every sector books, no follower skip, no group lookup.
  gids_backend_t sector;
  sector.m_gids_bam_probe_group_warp_page = false;
  expect(resolve(sector, 704, 8, false), 704 * 8, "sector_every_sector_books");
  expect(sector.m_gids_bam_stat_atomic_skipped_follower, 0, "sector_no_follower_skips");
  expect(sector.m_gids_global_cache->probe_groups.size(), 0, "sector_no_groups");
  // Knob off: nothing books, nothing is counted, no group is marked.
  gids_backend_t off;
  off.m_gids_bam_stat_atomics = false;
  expect(resolve(off, 4, 8, true), 0, "knob_off_books_nothing");
  expect(off.m_gids_bam_stat_atomic_skipped_follower, 0, "knob_off_counts_nothing");
  unsigned long long marked = 0;
  for (const auto &entry : off.m_gids_global_cache->probe_groups) marked += entry.second.stats_booked ? 1 : 0;
  expect(marked, 0, "knob_off_marks_no_group");
  if (!failures) std::printf("stat_group_claim_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_bodies(self):
        source = (CORE / "gids_backend.cc").read_text()
        return "\n".join(function_body(source, signature) for signature in (
            "unsigned long long gids_backend_t::gids_bam_probe_group_inst_uid(",
            "gids_backend_t::gids_bam_probe_group_t *\ngids_backend_t::find_gids_bam_probe_group(",
            "bool gids_backend_t::claim_gids_bam_stat_outcome(",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_outcome_claims_equal_groups(self):
        with tempfile.TemporaryDirectory(prefix="gids-stat-group-claim-") as temporary:
            harness = Path(temporary) / "stat_group_claim_unit.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "stat_group_claim_unit"
            build = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                                    str(harness), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("stat_group_claim_unit: ok", result.stdout)

    def test_python_mirror_of_the_group_rule(self):
        # 704 groups of 8 sectors, 4 fills: RMWs follow the group count.
        self.assertEqual(sa.expected_events_by_word(704, 4), [4, 704, 4, 700, 4])
        self.assertEqual(sa.expected_stat_events(704, 4), 700 * 2 + 4 * 4)


class StatisticsPrintTests(unittest.TestCase):
    def test_print_emits_the_stat_atomics_line_after_the_publish_one(self):
        source = (CORE / "gids_backend.cc").read_text()
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        self.assertIn('"GIDS BaM stat atomics partition %u: stat_atomics_enabled=%u "', printer)
        for field in ("ctrl_round_robin_enabled=%u", "stat_atomic_events=%llu", "stat_atomic_bytes=%llu",
                      "stat_atomic_events_by_word=%s", "stat_atomic_serialized_waits=%llu",
                      "stat_atomic_serialized_wait_cycles=%llu", "ctrl_counter_events=%llu",
                      "ctrl_counter_value=%llu", "ctrl_round_robin_selections=%s",
                      "stat_atomic_skipped_pinned=%llu", "stat_atomic_skipped_follower=%llu"):
            self.assertIn(field, printer)
        # The skip counters are the line's tail, after the round-robin csv.
        self.assertIn('"ctrl_counter_value=%llu ctrl_round_robin_selections=%s "\n'
                      '            "stat_atomic_skipped_pinned=%llu "\n'
                      '            "stat_atomic_skipped_follower=%llu\\n"', printer)
        self.assertLess(printer.index("GIDS BaM publish partition %u"),
                        printer.index("GIDS BaM stat atomics partition %u"))

    def test_runtime_stat_block_exports_the_same_counters(self):
        source = (CORE / "gids_backend.cc").read_text()
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("bam_stat_atomics_enabled = %u", "bam_ctrl_round_robin_enabled = %u",
                    "bam_stat_atomic_events = %llu", "bam_stat_atomic_bytes = %llu",
                    "bam_stat_atomic_events_by_word = %s", "bam_stat_atomic_serialized_waits = %llu",
                    "bam_stat_atomic_serialized_wait_cycles = %llu", "bam_ctrl_counter_events = %llu",
                    "bam_ctrl_counter_value = %llu", "bam_ctrl_round_robin_selections = %s",
                    "bam_stat_atomic_skipped_pinned = %llu", "bam_stat_atomic_skipped_follower = %llu"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        self.assertLess(stat.index("_bam_publish_pending = %zu"), stat.index("_bam_stat_atomics_enabled = %u"))
        self.assertLess(stat.index("_bam_ctrl_round_robin_selections = %s"),
                        stat.index("_bam_stat_atomic_skipped_pinned = %llu"))
        self.assertLess(stat.index("_bam_stat_atomic_skipped_pinned = %llu"),
                        stat.index("_bam_stat_atomic_skipped_follower = %llu"))
        self.assertLess(stat.index("_bam_stat_atomic_skipped_follower = %llu"),
                        stat.index("_bam_slot_lock_attempts = %llu"))


class RoundRobinQueueContractTests(unittest.TestCase):
    def test_bam_smid_recomputes_the_queue_from_the_requesters_sm(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "unsigned gids_backend_t::gids_bam_ctrl_round_robin_queue(")
        self.assertIn("unsigned queue_id, unsigned long long ticket, const mem_fetch *data) const {", body)
        smid = between(body, '  if (m_gids_storage_queue_mapping == "bam_smid") {', "\n  }\n")
        self.assertIn("const unsigned sm_id = data ? data->get_sid() : ~0U;", smid)
        self.assertIn("return gids_queue_base_for_ssd(controller) + sm_id % local_queue_count;", smid)
        # The page rules (and the no-SM fallback) keep the home group's local index.
        tail = body.split('  if (m_gids_storage_queue_mapping == "bam_smid") {', 1)[1]
        self.assertIn("const unsigned home_ssd = gids_ssd_for_queue(queue_id);", tail)
        self.assertIn("return gids_queue_base_for_ssd(controller) + local_queue % local_queue_count;", tail)
        self.assertIn("page_cache.h:1341", body)
        self.assertIn("HOME SSD", body)
        header = (CORE / "gids_backend.h").read_text()
        comment = between(header, "  // GIDS_BAM_CTRL_ROUND_ROBIN=1: the queue a page fill takes when",
                          "  unsigned gids_bam_ctrl_round_robin_queue(unsigned queue_id,")
        self.assertIn("recomputed from the\n  // requester's SM inside the chosen SSD's group", comment)
        self.assertIn("never wraps the home SSD's local index", comment)


class CompiledArithmeticTests(unittest.TestCase):
    """The shipped gids_bam_stat_word_index / gids_bam_ctrl_round_robin_queue /
    gids_bam_ctrl_count bodies (with the queue-group helpers they call) are
    compiled verbatim into a harness with a stand-in class."""

    HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>
struct mem_fetch {
  unsigned sid;
  unsigned get_sid() const { return sid; }
};
struct gids_backend_t {
  enum gids_bam_stat_word_t {
    GIDS_BAM_STAT_CTRL_COUNTER, GIDS_BAM_STAT_ACCESS_CNT, GIDS_BAM_STAT_MISS_CNT,
    GIDS_BAM_STAT_HIT_CNT, GIDS_BAM_STAT_READ_IO_CNT, GIDS_BAM_STAT_WORD_COUNT,
  };
  struct gids_storage_window_t {
    unsigned long long base, size, storage_page_base;
  };
  unsigned m_gids_num_queues;
  unsigned m_gids_active_ssds;
  unsigned long long m_gids_cache_page_size;
  bool m_gids_storage_api_explicit;
  std::string m_gids_storage_window_file;
  std::string m_gids_storage_queue_mapping;
  mutable std::vector<gids_storage_window_t> m_gids_storage_windows;
  gids_backend_t(unsigned queues, unsigned ssds, const char *mapping = "page_hash")
      : m_gids_num_queues(queues), m_gids_active_ssds(ssds), m_gids_cache_page_size(4096),
        m_gids_storage_api_explicit(true), m_gids_storage_window_file(),
        m_gids_storage_queue_mapping(mapping) {}
  void reload_gids_storage_windows_if_needed() const {}
  unsigned gids_queue_count_for_ssd(unsigned ssd_id) const;
  unsigned gids_queue_base_for_ssd(unsigned ssd_id) const;
  unsigned gids_ssd_for_queue(unsigned queue_id) const;
  unsigned gids_bam_ctrl_count() const;
  unsigned gids_bam_ctrl_round_robin_queue(unsigned queue_id, unsigned long long ticket,
                                           const mem_fetch *data = NULL) const;
  unsigned long long gids_storage_window_index_for_page(unsigned long long storage_page) const;
  unsigned long long gids_bam_stat_word_index(gids_bam_stat_word_t word, unsigned long long storage_page) const;
};
%s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
int main() {
  // Two SSDs, eight QPs (4 + 4): the ticket names the SSD, the local index survives.
  gids_backend_t two(8, 2);
  expect(two.gids_bam_ctrl_count(), 2, "two_ctrls");
  for (unsigned long long t = 0; t < 6; ++t) {
    for (unsigned q = 0; q < 8; ++q) {
      expect(two.gids_bam_ctrl_round_robin_queue(q, t), (t %% 2) * 4 + q %% 4, "two_ssd_round_robin");
      expect(two.gids_ssd_for_queue(two.gids_bam_ctrl_round_robin_queue(q, t)), t %% 2, "ssd_follows_ticket");
    }
  }
  // Three SSDs, five QPs (2 + 2 + 1): the local index wraps into the narrow group.
  gids_backend_t three(5, 3);
  expect(three.gids_bam_ctrl_count(), 3, "three_ctrls");
  expect(three.gids_bam_ctrl_round_robin_queue(1, 2), 4, "narrow_group_wraps_local_1");
  expect(three.gids_bam_ctrl_round_robin_queue(3, 2), 4, "narrow_group_wraps_local_1_from_ssd1");
  expect(three.gids_bam_ctrl_round_robin_queue(4, 0), 0, "wide_group_from_narrow");
  expect(three.gids_bam_ctrl_round_robin_queue(4, 1), 2, "wide_group_from_narrow_ssd1");
  expect(three.gids_bam_ctrl_round_robin_queue(3, 4), 3, "ticket_4_is_ssd1");
  // One SSD: every ticket is controller 0 and the queue is unchanged.
  gids_backend_t one(4, 1);
  expect(one.gids_bam_ctrl_count(), 1, "one_ctrl");
  for (unsigned q = 0; q < 4; ++q) expect(one.gids_bam_ctrl_round_robin_queue(q, 12345 + q), q, "one_ssd_identity");
  // More SSDs than QPs: the controller count is clamped to the QPs.
  gids_backend_t clamped(2, 5);
  expect(clamped.gids_bam_ctrl_count(), 2, "ctrl_count_clamped_to_queues");
  gids_backend_t none(0, 1);
  expect(none.gids_bam_ctrl_round_robin_queue(3, 7), 0, "zero_queues");

  // bam_smid: the queue is `sm %% n_qps` of the CHOSEN controller, not the
  // home SSD's local index wrapped into the new group.  Two SSDs, five QPs
  // (3 + 2): SM 5 maps to queue 5 %% 3 = 2 on SSD 0; ticket 1 sends the fill
  // to SSD 1, whose queue must be 3 + 5 %% 2 = 4 (the old rule gave 3 + 2 %% 2 = 3).
  mem_fetch sm5; sm5.sid = 5;
  mem_fetch sm4; sm4.sid = 4;
  mem_fetch no_sm; no_sm.sid = ~0U;
  gids_backend_t smid(5, 2, "bam_smid");
  expect(smid.gids_bam_ctrl_round_robin_queue(2, 1, &sm5), 4, "smid_recomputed_in_target_group");
  expect(smid.gids_bam_ctrl_round_robin_queue(2, 0, &sm5), 2, "smid_home_controller_identity");
  expect(smid.gids_bam_ctrl_round_robin_queue(1, 1, &sm4), 3, "smid_sm4_target_group");
  for (unsigned long long t = 0; t < 4; ++t) {
    expect(smid.gids_ssd_for_queue(smid.gids_bam_ctrl_round_robin_queue(2, t, &sm5)), t %% 2,
           "smid_ssd_follows_ticket");
  }
  // No resolvable SM (no request, or sid -1): the home group's local index rule.
  expect(smid.gids_bam_ctrl_round_robin_queue(2, 1), 3, "smid_null_request_keeps_local_index");
  expect(smid.gids_bam_ctrl_round_robin_queue(2, 1, &no_sm), 3, "smid_sid_minus_one_keeps_local_index");
  // Page rules ignore the request entirely.
  gids_backend_t page_rule(5, 2, "ssd_data_mapping");
  expect(page_rule.gids_bam_ctrl_round_robin_queue(2, 1, &sm5), 3, "page_rule_ignores_sm");
  expect(two.gids_bam_ctrl_round_robin_queue(5, 0, &sm5), 1, "page_hash_ignores_sm");

  // Word layout: ctrl_counter at 0; range r's block at 64 * (1 + r) with
  // access/miss/hit/read_io at +0/+8/+16/+24.
  gids_backend_t words(4, 1);
  words.m_gids_storage_windows.push_back({0x1000, 8 * 4096, 100});
  words.m_gids_storage_windows.push_back({0x9000, 4096 + 1, 200});
  expect(words.gids_storage_window_index_for_page(103), 0, "window_0");
  expect(words.gids_storage_window_index_for_page(200), 1, "window_1_first_page");
  expect(words.gids_storage_window_index_for_page(201), 1, "window_1_partial_last_page");
  expect(words.gids_storage_window_index_for_page(202), 0, "past_window_1_falls_back_to_0");
  expect(words.gids_storage_window_index_for_page(5), 0, "uncovered_page_is_range_0");
  expect(words.gids_bam_stat_word_index(gids_backend_t::GIDS_BAM_STAT_CTRL_COUNTER, 201), 0, "ctrl_counter_word_0");
  expect(words.gids_bam_stat_word_index(gids_backend_t::GIDS_BAM_STAT_ACCESS_CNT, 103), 64, "range0_access");
  expect(words.gids_bam_stat_word_index(gids_backend_t::GIDS_BAM_STAT_MISS_CNT, 103), 72, "range0_miss");
  expect(words.gids_bam_stat_word_index(gids_backend_t::GIDS_BAM_STAT_HIT_CNT, 103), 80, "range0_hit");
  expect(words.gids_bam_stat_word_index(gids_backend_t::GIDS_BAM_STAT_READ_IO_CNT, 103), 88, "range0_read_io");
  expect(words.gids_bam_stat_word_index(gids_backend_t::GIDS_BAM_STAT_ACCESS_CNT, 201), 128, "range1_access");
  expect(words.gids_bam_stat_word_index(gids_backend_t::GIDS_BAM_STAT_READ_IO_CNT, 201), 152, "range1_read_io");
  // Legacy mode (no explicit API, no window file) never consults the table.
  gids_backend_t legacy(4, 1);
  legacy.m_gids_storage_api_explicit = false;
  legacy.m_gids_storage_windows.push_back({0, 4096, 7});
  expect(legacy.gids_storage_window_index_for_page(7), 0, "legacy_range_0");
  if (!failures) std::printf("stat_atomics_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_bodies(self):
        source = (CORE / "gids_backend.cc").read_text()
        return "\n".join(function_body(source, signature) for signature in (
            "unsigned gids_backend_t::gids_queue_count_for_ssd(",
            "unsigned gids_backend_t::gids_queue_base_for_ssd(",
            "unsigned gids_backend_t::gids_ssd_for_queue(",
            "unsigned gids_backend_t::gids_bam_ctrl_count() const {",
            "unsigned gids_backend_t::gids_bam_ctrl_round_robin_queue(",
            "unsigned long long gids_backend_t::gids_storage_window_index_for_page(",
            "unsigned long long gids_backend_t::gids_bam_stat_word_index(",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_round_robin_and_word_layout(self):
        with tempfile.TemporaryDirectory(prefix="gids-stat-atomics-") as temporary:
            harness = Path(temporary) / "stat_atomics_unit.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "stat_atomics_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("stat_atomics_unit: ok", result.stdout)

    def test_python_mirror_of_the_word_layout(self):
        self.assertEqual(sa.stat_word_index("ctrl_counter", 3), 0)
        self.assertEqual([sa.stat_word_index(word) for word in sa.STAT_WORDS[1:]], [64, 72, 80, 88])
        self.assertEqual(sa.stat_word_index("read_io_cnt", 1), 152)


STAT_LINE = ("GIDS BaM stat atomics partition {p}: stat_atomics_enabled={on} ctrl_round_robin_enabled={rr} "
             "stat_atomic_events={events} stat_atomic_bytes={bytes} stat_atomic_events_by_word={by_word} "
             "stat_atomic_serialized_waits={waits} stat_atomic_serialized_wait_cycles={wait_cycles} "
             "ctrl_counter_events={ctrl} ctrl_counter_value={ctrl_value} ctrl_round_robin_selections={selections} "
             "stat_atomic_skipped_pinned={skipped} stat_atomic_skipped_follower={followers}\n")
PARTITION_LINE = ("GIDS backend partition {p}: enabled=1 accesses=8 storage_reads=2 storage_writebacks=0 "
                  "cq_poll_attempts=10 cq_poll_wait_rounds=1 cq_poll_wait_cycles=10 "
                  "bam_queue_lock_acquires=4 bam_queue_lock_retries=0 bam_queue_lock_backoff_cycles=0 "
                  "bam_queue_lock_max_backoff_cycles=0 bam_cq_pos_lock_acquires=4 bam_cq_pos_lock_retries=0 "
                  "bam_cq_pos_lock_backoff_cycles=0 bam_cq_pos_lock_max_backoff_cycles=0 "
                  "bam_cq_pos_lock_hold_cycles=5 bam_busy_state_polls=3 bam_busy_poll_cycles=24 "
                  "polling_warp_reentries=3 polling_warp_cycles=24 waiting_warp_events=3 busy_waits=3 "
                  "max_waiters_per_page=2 control_memory_requests={requests} control_memory_read_requests=20 "
                  "control_memory_write_requests={writes} control_memory_bytes={cbytes} "
                  "control_native_completions={requests} metadata_requests=8 "
                  "bam_metadata_atomic_ops=24 bam_metadata_atomic_bytes=96 bam_state_fetch_adds=8 "
                  "bam_tlb_lookups=8 control_kind_requests={kinds} storage_issue_queue_selections={queues} "
                  "stall_cycles=0 max_stall_cycles=0\n")
GATE_LINES = ("gids_native_backend[{p}]_metadata_atomic_acquires = {acquires}\n"
              "gids_native_backend[{p}]_metadata_atomic_contentions = {contentions}\n"
              "gids_native_backend[{p}]_metadata_atomic_wait_cycles = {wait_cycles}\n")


def fixture_stdout(on: bool, round_robin: bool = False, kernels: int = 2,
                   accesses_per_partition: int = 8, misses_per_partition: int = 2,
                   pinned_per_partition: int = 0, followers_per_partition: int = 0) -> str:
    """Two partitions, `kernels` kernel-end statistics blocks; the last block wins.
    Per block: `accesses` probes of which `misses` fill (replicated data),
    `pinned` hits served by a GIDS_BAM_PAGE_PIN=1 pin (two RMWs skipped each)
    and `followers` warp_page group members whose group had already booked."""
    text = ""
    for k in range(1, kernels + 1):
        for p in range(2):
            accesses = accesses_per_partition * k
            misses = misses_per_partition * k
            by_word = sa.expected_events_by_word(accesses, misses) if on else [0] * len(sa.STAT_WORDS)
            events = sum(by_word)
            waits = misses * (p + 1) if on else 0
            ctrl_value = 2 * misses if (on or round_robin) else 0  # device-wide: both partitions' fills
            selections = [misses - misses // 2, misses // 2] if round_robin else [0, 0]
            kinds = [8 * k] * 24 + [events] + [0] * 6
            text += PARTITION_LINE.format(
                p=p, requests=40 * k + events, writes=20 * k + events, cbytes=1000 * k + 8 * events,
                kinds=",".join(str(v) for v in kinds),
                queues=",".join(str(v) for v in ([selections[0], 0, selections[1], 0] if round_robin
                                                 else [misses, 0, 0, 0])))
            text += STAT_LINE.format(p=p, on=1 if on else 0, rr=1 if round_robin else 0, events=events,
                                     bytes=8 * events, by_word=",".join(str(v) for v in by_word), waits=waits,
                                     wait_cycles=100 * waits, ctrl=by_word[0], ctrl_value=ctrl_value,
                                     selections=",".join(str(v) for v in selections),
                                     skipped=2 * pinned_per_partition * k if on else 0,
                                     followers=followers_per_partition * k if on else 0)
            text += GATE_LINES.format(p=p, acquires=24 * k + events, contentions=3 * k + waits,
                                      wait_cycles=500 * k + 100 * waits)
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_value_per_partition_and_totals(self):
        stats = sa.parse_stat_atomics(fixture_stdout(True))
        self.assertEqual(set(stats["partitions"]), {0, 1})
        partition = stats["partitions"][1]
        self.assertEqual((partition["enabled"], partition["round_robin"]), (1, 0))
        # Last block: 16 accesses, 4 misses -> 4 ctrl + 16 access + 4 miss + 12 hit + 4 read_io.
        self.assertEqual(partition["by_word"], [4, 16, 4, 12, 4])
        self.assertEqual(partition["events"], 40)
        self.assertEqual(partition["serialized_waits"], 8)
        self.assertEqual(stats["totals"]["events"], 80)
        self.assertEqual(stats["totals"]["bytes"], 640)
        self.assertEqual(stats["totals"]["by_word"], [8, 32, 8, 24, 8])
        self.assertEqual(stats["totals"]["ctrl_counter_events"], 8)
        self.assertEqual(stats["totals"]["serialized_waits"], 12)
        self.assertEqual(stats["totals"]["serialized_wait_cycles"], 1200)
        self.assertEqual(stats["totals"]["round_robin_selections"], [0, 0])
        self.assertEqual(stats["totals"]["skipped_pinned"], 0)
        self.assertEqual(stats["totals"]["skipped_follower"], 0)

    def test_pinned_skips_are_summed_and_reported(self):
        stats = sa.parse_stat_atomics(fixture_stdout(True, pinned_per_partition=3))
        self.assertEqual(stats["partitions"][1]["skipped_pinned"], 12)  # last block: 2 x 3 x 2
        self.assertEqual(stats["totals"]["skipped_pinned"], 24)

    def test_follower_skips_are_summed_and_reported(self):
        stats = sa.parse_stat_atomics(fixture_stdout(True, followers_per_partition=7))
        self.assertEqual(stats["partitions"][1]["skipped_follower"], 14)  # last block: 7 x 2
        self.assertEqual(stats["totals"]["skipped_follower"], 28)

    def test_default_run_reports_disabled_and_zero_counters(self):
        stats = sa.parse_stat_atomics(fixture_stdout(False))
        self.assertEqual({fields["enabled"] for fields in stats["partitions"].values()}, {0})
        self.assertEqual({fields["round_robin"] for fields in stats["partitions"].values()}, {0})
        self.assertEqual(stats["totals"], {"events": 0, "bytes": 0, "serialized_waits": 0,
                                           "serialized_wait_cycles": 0, "ctrl_counter_events": 0,
                                           "skipped_pinned": 0, "skipped_follower": 0,
                                           "by_word": [0, 0, 0, 0, 0], "round_robin_selections": [0, 0]})

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = sa.parse_stat_atomics("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats["partitions"], {})
        self.assertEqual(stats["totals"], {"events": 0, "bytes": 0, "serialized_waits": 0,
                                           "serialized_wait_cycles": 0, "ctrl_counter_events": 0,
                                           "skipped_pinned": 0, "skipped_follower": 0,
                                           "by_word": [], "round_robin_selections": []})
        self.assertEqual(sa.parse_gate_stats(""), {})
        self.assertEqual(sa.parse_contention_stats(""), {})

    def test_gate_and_contention_reductions(self):
        text = fixture_stdout(True)
        self.assertEqual(sa.parse_gate_stats(text),
                         {"metadata_atomic_acquires": 2 * 48 + 80, "metadata_atomic_contentions": 2 * 6 + 12,
                          "metadata_atomic_wait_cycles": 2 * 1000 + 1200})
        contention = sa.parse_contention_stats(text)
        self.assertEqual(contention["control_memory_requests"], 2 * 80 + 80)
        self.assertEqual(contention["control_kind_requests_bam_extra_reads"], 80)
        self.assertEqual(contention["control_kind_requests"][0], 32)
        self.assertEqual(contention["storage_issue_queue_selections"], [8, 0, 0, 0])

    def test_probe_sequences_follow_the_grouping_line(self):
        # No grouping line: per sector.  A warp_page line: the groups led.
        self.assertEqual(sa.probe_sequences(fixture_stdout(True), 5632), 5632)
        grouping = ("GIDS BaM probe grouping partition 0: probe_grouping=warp_page page_pin_enabled=0 "
                    "probe_groups_led=400 probe_group_followers=2800 probe_group_cross_partition_followers=0 "
                    "probe_group_max_sectors=8 probe_group_follower_wait_cycles=1 probe_group_release_events=400 "
                    "probe_group_release_skips=2800 probe_groups_open=0 probe_groups_closed_by_count=400 "
                    "probe_groups_closed_by_warp_exit=0 page_pin_hits=0 page_pin_switches=0 page_pin_exit_releases=0 "
                    "page_pin_release_deferrals=0 page_pin_stale_hits=0 page_pinned_evictions_blocked=0 "
                    "page_pins_live=0 page_pin_skipped_no_inst=0 page_pin_deferred_releases=0 "
                    "page_pin_releases_pending=0\n")
        two = grouping + grouping.replace("partition 0", "partition 1").replace("probe_groups_led=400", "probe_groups_led=304")
        self.assertEqual(sa.probe_sequences(fixture_stdout(True) + two, 5632), 704)
        self.assertEqual(sa.probe_sequences(grouping.replace("warp_page", "sector"), 5632), 5632)
        # Mixed groupings (impossible in one run) fall back to sectors.
        self.assertEqual(sa.probe_sequences(grouping + grouping.replace("partition 0", "partition 1")
                                            .replace("warp_page", "sector"), 5632), 5632)

    def test_expected_events_follow_bam_acquire_page(self):
        # 22528 probes, 15 fills (the 512-thread pattern demo): 2 per hit, 4 per replicated miss.
        self.assertEqual(sa.expected_stat_events(22528, 15), 22513 * 2 + 15 * 4)
        self.assertEqual(sa.expected_events_by_word(22528, 15), [15, 22528, 15, 22513, 15])
        self.assertEqual(sa.expected_stat_events(10, 4, replicated=False), 6 * 2 + 4 * 3)
        self.assertEqual(sa.expected_events_by_word(10, 4, replicated=False), [0, 10, 4, 6, 4])
        self.assertEqual((sa.EVENTS_PER_HIT, sa.EVENTS_PER_REPLICATED_MISS, sa.EVENTS_PER_STRIPED_MISS), (2, 4, 3))

    def test_compare_runs_reports_the_knob_echo_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-stat-atomics-") as temporary:
            root = Path(temporary)
            for name, on, rr, cycles in (("off", False, False, 1000), ("on", True, True, 1040)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(on, rr, pinned_per_partition=1,
                                                               followers_per_partition=5))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_hits,gids_total_misses,gids_total_busy_waits\n"
                    f"bam_pattern,{cycles},32,22,8,2\n")
            report = sa.compare_runs(root / "off", root / "on")
        self.assertEqual(report["knobs"], ["GIDS_BAM_STAT_ATOMICS", "GIDS_BAM_CTRL_ROUND_ROBIN"])
        self.assertEqual((report["off"]["stat_atomics_enabled"], report["on"]["stat_atomics_enabled"]), (False, True))
        self.assertEqual((report["off"]["ctrl_round_robin_enabled"], report["on"]["ctrl_round_robin_enabled"]),
                         (False, True))
        self.assertEqual(report["tot_sim_cycles_delta"], 40)
        self.assertEqual(report["stat_atomic_events_delta"], 80)
        # 32 sectors (no grouping line: per sector) of which 8 / 2 = 4 were
        # pin-served: the expectation follows the acquire_page count.
        self.assertEqual(report["expected_stat_atomic_events_on"], sa.expected_stat_events(28, 8))
        self.assertEqual((report["off"]["probe_sequences"], report["on"]["probe_sequences"]), (32, 32))
        self.assertEqual(report["expected_stat_atomic_events_by_word_on"],
                         {"ctrl_counter": 8, "access_cnt": 28, "miss_cnt": 8, "hit_cnt": 20, "read_io_cnt": 8})
        self.assertEqual(report["on"]["stat_atomic_events_by_word"],
                         {"ctrl_counter": 8, "access_cnt": 32, "miss_cnt": 8, "hit_cnt": 24, "read_io_cnt": 8})
        self.assertEqual(report["stat_atomic_serialized_wait_cycles_per_wait"], 100.0)
        self.assertEqual(report["ctrl_counter_events_delta"], 8)
        self.assertEqual(report["on"]["ctrl_counter_value"], 8)
        self.assertEqual(report["ctrl_round_robin_selections_delta"], [4, 4])
        self.assertEqual((report["off"]["stat_atomic_skipped_pinned"], report["on"]["stat_atomic_skipped_pinned"]),
                         (0, 8))
        self.assertEqual(report["stat_atomic_skipped_pinned_delta"], 8)
        self.assertEqual((report["off"]["stat_atomic_skipped_follower"], report["on"]["stat_atomic_skipped_follower"]),
                         (0, 20))
        self.assertEqual(report["stat_atomic_skipped_follower_delta"], 20)
        self.assertEqual(report["gate_delta"]["metadata_atomic_wait_cycles"], 1200)
        self.assertEqual(report["contention_delta"]["control_memory_requests"], 80)
        self.assertEqual(report["contention_delta"]["control_kind_requests_bam_extra_reads"], 80)
        self.assertEqual(report["contention_delta"]["storage_issue_queue_selections"], [-4, 0, 4, 0])

    def test_parser_regex_matches_the_printed_shape_exactly(self):
        printed = ("GIDS BaM stat atomics partition 12: stat_atomics_enabled=1 ctrl_round_robin_enabled=0 "
                   "stat_atomic_events=45086 stat_atomic_bytes=360688 stat_atomic_events_by_word=15,22528,15,22513,15 "
                   "stat_atomic_serialized_waits=1234 stat_atomic_serialized_wait_cycles=56789 "
                   "ctrl_counter_events=15 ctrl_counter_value=15 ctrl_round_robin_selections=0 "
                   "stat_atomic_skipped_pinned=660 stat_atomic_skipped_follower=4928")
        match = sa.STAT_ATOMICS_RE.match(printed)
        self.assertIsNotNone(match)
        self.assertEqual(match.group("partition"), "12")
        self.assertEqual(match.group("by_word"), "15,22528,15,22513,15")
        self.assertEqual(match.group("skipped_pinned"), "660")
        self.assertEqual(match.group("skipped_follower"), "4928")
        # The M2 fix-round shape (no skipped_follower tail) and the
        # pre-M2-review shape (no skipped_pinned either) no longer match.
        self.assertIsNone(sa.STAT_ATOMICS_RE.match(printed.rsplit(" ", 1)[0]))
        self.assertIsNone(sa.STAT_ATOMICS_RE.match(printed.rsplit(" ", 2)[0]))
        # A trailing field the backend does not print must not match.
        self.assertIsNone(sa.STAT_ATOMICS_RE.match(printed + " extra=1"))
        self.assertIsNone(sa.STAT_ATOMICS_RE.match(printed.replace("stat_atomics_enabled=1", "stat_atomics_enabled=2")))
        self.assertTrue(re.fullmatch(r"[A-Za-z_ ]+", "GIDS BaM stat atomics partition "))


if __name__ == "__main__":
    unittest.main()
