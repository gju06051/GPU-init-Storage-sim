#!/usr/bin/env python3
"""GIDS_BAM_PUBLISH_EVENTS: source-wiring contracts (env name and default,
strict boolean parsing through env_bool, the default path never reaching the
publish chain, the miss-path BUSY RMW inside the storage issue's dependency
capture, the fill-commit offset store / VALID RMW / TLB write chain and its
sidecar vs native completion, the statistics keys) and the stdout parser used
to compare an off/on pair of runs.

The simulator-level behaviour (publish events > 0 and the visibility delay
under the BaM pattern benchmark) is the M2 demo under
results/bam_compat_m2_20260915/publish_events/demo; these tests pin what that
run cannot see: that the knob is off by default, that every publish goes
through the same schedule_gids_control_memory_ready helper the probe uses, that
waiters are released only by the re-entered finish_gids_fill, and that the
dead schedule_gids_bam_page_state_ready helper is gone.
"""
from pathlib import Path
import re
import tempfile
import unittest

import publish_events_stats as pe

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
    def test_env_name_default_and_strict_boolean(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn('m_gids_bam_publish_events(env_bool("GIDS_BAM_PUBLISH_EVENTS", false)),', source)
        self.assertEqual((pe.ENV_NAME, pe.ENV_DEFAULT), ("GIDS_BAM_PUBLISH_EVENTS", False))
        # env_bool is the strict helper (true/false/yes/no/on/off/1/0, else abort).
        self.assertEqual(source.count('env_bool("GIDS_BAM_PUBLISH_EVENTS"'), 1)
        self.assertIn("// GIDS_BAM_PUBLISH_EVENTS (strict env_bool, default off) needs no further\n"
                      "  // resolution:", source)

    def test_header_declares_the_publish_event_knob_state_and_counters(self):
        header = (CORE / "gids_backend.h").read_text()
        self.assertIn("bool publish_committed = false;", between(header, "  struct gids_fill_event_t {", "\n  };\n"))
        event = between(header, "  struct gids_bam_publish_event_t {", "\n  };\n")
        for field in ("gids_fill_event_t fill;", "unsigned long long fill_cycle;",
                      "unsigned long long visible_cycle;", "gids_control_event_t *valid_event;",
                      "std::list<gids_bam_publish_event_t>::iterator self;"):
            self.assertIn(field, event)
        comment = between(header, "  // GIDS_BAM_PUBLISH_EVENTS=1: a filled page whose metadata publish is in",
                          "  struct gids_bam_publish_event_t {")
        self.assertIn("page_cache.h:1162-1175", comment)
        self.assertIn("The slot stays BUSY and keeps collecting\n  // waiters until the VALID publish completes",
                      comment)
        self.assertIn("std::vector<gids_control_event_t *> publish_dependencies;",
                      between(header, "  struct gids_dram_cache_event_t {", "\n  };\n"))
        for member in ("bool m_gids_bam_publish_events;",
                       "std::list<gids_bam_publish_event_t> m_gids_bam_publish_pending;",
                       "std::multimap<unsigned long long, gids_bam_publish_event_t *>\n"
                       "      m_gids_bam_publish_timed;",
                       "std::map<gids_control_event_t *, gids_bam_publish_event_t *>\n"
                       "      m_gids_bam_publish_by_event;",
                       "std::vector<gids_bam_publish_event_t *> m_gids_bam_publish_ready;",
                       "unsigned long long m_gids_bam_publish_event_count;",
                       "unsigned long long m_gids_bam_publish_bytes;",
                       "unsigned long long m_gids_bam_publish_visibility_delay_cycles;"):
            self.assertIn(member, header)
        for method in ("unsigned long long schedule_gids_bam_publish_ready(",
                       "unsigned long long schedule_gids_bam_busy_publish_ready(",
                       "void schedule_gids_bam_fill_publish(const gids_fill_event_t &event);",
                       "void finish_gids_bam_publish(gids_bam_publish_event_t *publish,",
                       "void notify_gids_bam_publish_ready(gids_control_event_t *event);",
                       "void cycle_gids_bam_publishes();"):
            self.assertIn(method, header)
        # The dead helper is gone from both files.
        self.assertNotIn("schedule_gids_bam_page_state_ready", header)
        self.assertNotIn("schedule_gids_bam_page_state_ready", (CORE / "gids_backend.cc").read_text())


class DefaultPathContractTests(unittest.TestCase):
    """Defaults off: no publish event is created and finish_gids_fill commits
    the page on the call that lands the DMA, as before."""

    def test_fill_commit_is_gated_by_the_knob_and_the_committed_flag(self):
        source = (CORE / "gids_backend.cc").read_text()
        fill = function_body(source, "void gids_backend_t::finish_gids_fill(gids_fill_event_t &event) {")
        gate = between(fill, "  assert(entry.storage_page == event.storage_page);\n",
                       "  unsigned long long visible_cycle = now();")
        self.assertIn("if (m_gids_bam_publish_events && !event.publish_committed) {\n"
                      "    schedule_gids_bam_fill_publish(event);\n    return;\n  }", gate)
        # The commit body is the historical one: state, waiters, pollers.
        self.assertIn("set_gids_page_state(&entry,\n                      make_dirty ? GIDS_PAGE_DIRTY : GIDS_PAGE_VALID);", fill)
        self.assertIn("copy_gids_storage_page_to_cache_slot(event.slot, event.storage_page);", fill)
        self.assertIn("owner->schedule_gids_cache_slot_replay(", fill)
        self.assertIn("poller->visible_cycle = std::max(1ULL, visible_cycle);", fill)
        # Exactly two entry points call finish_gids_fill besides the publish
        # commit: the fill-commit path and the native DRAM-cache fill.
        self.assertEqual(source.count("finish_gids_fill(event->fill);"), 1)
        self.assertEqual(source.count("finish_gids_fill(fill);"), 2)

    def test_miss_path_busy_publish_is_gated_and_inside_the_capture_window(self):
        source = (CORE / "gids_backend.cc").read_text()
        probe = function_body(source, "bool gids_backend_t::process_gids_cache_probe(")
        miss = probe[probe.index("  set_gids_page_state(&entry, GIDS_PAGE_BUSY);"):]
        self.assertIn("  unsigned long long dispatch_cycle = metadata_ready + miss_issue_cycles;\n"
                      "  // The capture window opens here so that the GIDS_BAM_PUBLISH_EVENTS BUSY\n"
                      "  // RMW below joins the storage issue's control dependencies; nothing between\n"
                      "  // this cursor and the command build creates control events otherwise.\n"
                      "  gids_control_capture_cursor_t control_begin =\n"
                      "      begin_gids_control_dependency_capture();\n"
                      "  if (m_gids_bam_publish_events) {\n"
                      "    dispatch_cycle = schedule_gids_bam_busy_publish_ready(\n"
                      "        dispatch_cycle, storage_page, queue_id, data);\n  }", miss)
        # One cursor serves the direct fill, the sidecar dirty write-back and
        # the native dirty write-back (carried on the DRAM cache event).
        self.assertEqual(miss.count("begin_gids_control_dependency_capture()"), 1)
        self.assertEqual(miss.count("finish_gids_control_dependency_capture(control_begin)"), 3)
        native_dirty = between(miss, "    if (gids_dram_cache_uses_native()) {", "      return true;\n    }")
        self.assertIn("if (m_gids_bam_publish_events) {\n"
                      "        // The write-back's command build happens after the victim read\n"
                      "        // returns (finish_gids_dirty_writeback_read); carry the BUSY RMW.\n"
                      "        event->publish_dependencies =\n"
                      "            finish_gids_control_dependency_capture(control_begin);\n      }", native_dirty)
        self.assertNotIn("writeback_control_begin", miss)
        writeback = function_body(source, "bool gids_backend_t::finish_gids_dirty_writeback_read(")
        self.assertIn("control_deps.insert(control_deps.end(), event->publish_dependencies.begin(),\n"
                      "                      event->publish_dependencies.end());\n"
                      "  event->publish_dependencies.clear();", writeback)
        # The write-through (no write-allocate) miss has no page fill: no publish.
        write_through = between(probe, "  if (is_write && !m_gids_write_allocate) {", "\n    return true;\n  }\n")
        self.assertNotIn("publish", write_through)

    def test_only_the_two_gated_sites_reach_the_publish_helpers(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertEqual(source.count("schedule_gids_bam_busy_publish_ready("), 2)  # definition + miss path
        self.assertEqual(source.count("schedule_gids_bam_fill_publish("), 2)  # definition + finish_gids_fill
        # definition + the BUSY helper's call + the three fill-commit calls.
        self.assertEqual(source.count("schedule_gids_bam_publish_ready("), 5)
        bodies = (function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_busy_publish_ready(")
                  + function_body(source, "void gids_backend_t::schedule_gids_bam_fill_publish("))
        self.assertEqual(bodies.count("schedule_gids_bam_publish_ready("), 4)


class PublishChainContractTests(unittest.TestCase):
    def test_publish_helper_uses_the_probe_control_path_and_counts(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_publish_ready(")
        self.assertIn("if (event_kind == GIDS_CONTROL_BAM_PAGE_STATE) {\n"
                      "    m_gids_bam_metadata_atomic_ops++;\n"
                      "    m_gids_bam_metadata_atomic_bytes += bytes;\n  }", body)
        self.assertIn("m_gids_bam_publish_event_count++;\n  m_gids_bam_publish_bytes += bytes;", body)
        self.assertIn("return schedule_gids_control_memory_ready(dispatch_cycle, bytes, event_kind,\n"
                      "                                           true, queue_id, index, data,\n"
                      "                                           issue_after_event, created_event);", body)
        busy = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_busy_publish_ready(")
        self.assertIn("page_cache.h:1139", busy)
        self.assertIn("dispatch_cycle, GIDS_CONTROL_BAM_PAGE_STATE, m_gids_bam_page_state_bytes,\n"
                      "      storage_page * m_gids_bam_page_state_bytes, queue_id, data);", busy)

    def test_fill_publish_chains_offset_valid_tlb_and_arms_completion(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "void gids_backend_t::schedule_gids_bam_fill_publish(")
        self.assertIn("page_cache.h:1162-1175", body)
        self.assertIn("const unsigned long long page_offset_bytes = 4;", body)
        self.assertIn("m_gids_metadata_requests++;\n  m_gids_metadata_bytes_total += page_offset_bytes;", body)
        offset = between(body, "  gids_control_event_t *offset_event = NULL;", "  gids_control_event_t *valid_event = NULL;")
        self.assertIn("cycle, GIDS_CONTROL_METADATA, page_offset_bytes,", offset)
        self.assertIn("(m_gids_control_shared_addresses ? event.storage_page\n"
                      "                                       : m_gids_metadata_requests) *\n"
                      "          metadata_bytes,", offset)
        self.assertIn("event.queue_id, event.poll_owner, NULL, &offset_event);", offset)
        valid = between(body, "  gids_control_event_t *valid_event = NULL;", "  unsigned long long visible_cycle = cycle;")
        self.assertIn("cycle, GIDS_CONTROL_BAM_PAGE_STATE, m_gids_bam_page_state_bytes,\n"
                      "      event.storage_page * m_gids_bam_page_state_bytes, event.queue_id,\n"
                      "      event.poll_owner, offset_event, &valid_event);", valid)
        tlb = between(body, "  unsigned long long visible_cycle = cycle;", "  m_gids_bam_publish_pending.push_back(")
        self.assertIn("cycle, GIDS_CONTROL_BAM_TLB_ENTRY, m_gids_bam_tlb_entry_bytes,\n"
                      "      event.storage_page * m_gids_bam_tlb_entry_bytes, event.queue_id,\n"
                      "      event.poll_owner, valid_event, NULL);", tlb)
        self.assertIn("publish->fill = event;\n  publish->fill.publish_committed = true;\n"
                      "  publish->fill_cycle = now();", body)
        native = between(body, "  if (valid_event) {", "\n  }\n")
        self.assertIn("retain_gids_control_event(valid_event);", native)
        self.assertIn("m_gids_bam_publish_by_event[valid_event] = publish;", native)
        # Sidecar: commit at the analytical ready cycle (or now when it is not
        # in the future).
        sidecar = body.split("  if (valid_event) {", 1)[1].split("\n  }\n", 1)[1]
        self.assertIn("publish->visible_cycle = visible_cycle;", sidecar)
        self.assertIn("if (visible_cycle <= now()) {\n    finish_gids_bam_publish(publish, now());\n    return;\n  }",
                      sidecar)
        self.assertIn("m_gids_bam_publish_timed.insert(std::make_pair(visible_cycle, publish));", sidecar)

    def test_finish_accumulates_the_delay_and_reenters_finish_gids_fill(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "void gids_backend_t::finish_gids_bam_publish(")
        self.assertIn("if (visible_cycle > publish->fill_cycle) {\n"
                      "    m_gids_bam_publish_visibility_delay_cycles +=\n"
                      "        visible_cycle - publish->fill_cycle;\n  }", body)
        # Copy the fill before the record is erased, then commit.
        self.assertIn("gids_fill_event_t fill = publish->fill;\n"
                      "  m_gids_bam_publish_pending.erase(publish->self);\n"
                      "  finish_gids_fill(fill);", body)

    def test_chain_is_driven_by_timed_wakes_and_valid_completions_not_a_scan(self):
        source = (CORE / "gids_backend.cc").read_text()
        cycle = function_body(source, "void gids_backend_t::cycle_gids_bam_publishes() {")
        self.assertIn("if (m_gids_bam_publish_pending.empty()) return;", cycle)
        self.assertIn("ready.swap(m_gids_bam_publish_ready);", cycle)
        self.assertIn("std::max(current_cycle, valid_event->ready_cycle);", cycle)
        self.assertIn("release_gids_control_event_ref(valid_event, &released_any);", cycle)
        self.assertIn("while (!m_gids_bam_publish_timed.empty() &&\n"
                      "         m_gids_bam_publish_timed.begin()->first <= current_cycle) {", cycle)
        self.assertNotIn("for (std::list", cycle)
        notify = function_body(source, "void gids_backend_t::notify_gids_bam_publish_ready(")
        self.assertIn("m_gids_bam_publish_ready.push_back(found->second);", notify)
        self.assertIn("if (event->kind == GIDS_CONTROL_BAM_PAGE_STATE) {\n"
                      "        notify_gids_bam_busy_poll_read_ready(event);\n"
                      "        notify_gids_bam_publish_ready(event);", source)
        main_cycle = function_body(source, "void gids_backend_t::cycle() {")
        self.assertEqual(main_cycle.count("cycle_gids_bam_busy_polls();\n  cycle_gids_bam_publishes();"), 2)
        pending = function_body(source, "bool gids_backend_t::has_pending_work() const {")
        self.assertIn("if (!m_gids_bam_publish_pending.empty()) return true;", pending)


class StatisticsPrintTests(unittest.TestCase):
    def test_print_emits_the_publish_line_after_the_poll_model_one(self):
        source = (CORE / "gids_backend.cc").read_text()
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        self.assertIn('"GIDS BaM publish partition %u: publish_events_enabled=%u "', printer)
        for field in ("publish_events=%llu", "publish_bytes=%llu", "publish_visibility_delay_cycles=%llu",
                      "publish_pending=%zu"):
            self.assertIn(field, printer)
        self.assertLess(printer.index("GIDS BaM poll model partition %u"),
                        printer.index("GIDS BaM publish partition %u"))

    def test_runtime_stat_block_exports_the_same_counters(self):
        source = (CORE / "gids_backend.cc").read_text()
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("bam_publish_events_enabled = %u", "bam_publish_events = %llu", "bam_publish_bytes = %llu",
                    "bam_publish_visibility_delay_cycles = %llu", "bam_publish_pending = %zu"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        self.assertLess(stat.index("_bam_lock_retry_reads = %llu"), stat.index("_bam_publish_events_enabled = %u"))
        self.assertLess(stat.index("_bam_publish_pending = %zu"), stat.index("_bam_slot_lock_attempts = %llu"))


PUBLISH_LINE = ("GIDS BaM publish partition {p}: publish_events_enabled={on} publish_events={events} "
                "publish_bytes={bytes} publish_visibility_delay_cycles={delay} publish_pending={pending}\n")
PARTITION_LINE = ("GIDS backend partition {p}: enabled=1 accesses=8 storage_reads=2 storage_writebacks=0 "
                  "cq_poll_attempts=10 cq_poll_wait_rounds=1 cq_poll_wait_cycles=10 "
                  "bam_queue_lock_acquires=4 bam_queue_lock_retries=0 bam_queue_lock_backoff_cycles=0 "
                  "bam_queue_lock_max_backoff_cycles=0 bam_cq_pos_lock_acquires=4 bam_cq_pos_lock_retries=0 "
                  "bam_cq_pos_lock_backoff_cycles=0 bam_cq_pos_lock_max_backoff_cycles=0 "
                  "bam_cq_pos_lock_hold_cycles=5 bam_busy_state_polls=3 bam_busy_poll_cycles=24 "
                  "polling_warp_reentries=3 polling_warp_cycles=24 waiting_warp_events=3 busy_waits=3 "
                  "max_waiters_per_page=2 control_memory_requests={requests} control_memory_read_requests=20 "
                  "control_memory_write_requests={writes} control_memory_bytes={cbytes} "
                  "control_native_completions={requests} metadata_requests={metadata} "
                  "bam_metadata_atomic_ops={atomics} bam_metadata_atomic_bytes={abytes} bam_state_fetch_adds=8 "
                  "bam_tlb_lookups=8 control_kind_requests={kinds} storage_issue_queue_selections=1,1,0,0 "
                  "stall_cycles=0 max_stall_cycles=0\n")


def fixture_stdout(on: bool, kernels: int = 2, misses_per_partition: int = 2) -> str:
    """Two partitions, `kernels` kernel-end statistics blocks; the last block wins."""
    text = ""
    for k in range(1, kernels + 1):
        for p in range(2):
            misses = misses_per_partition * k
            events = pe.EVENTS_PER_MISS * misses if on else 0
            pbytes = pe.expected_publish_bytes(misses) if on else 0
            kinds = [8 * k + (misses if on else 0), 8 * k + (2 * misses if on else 0), 8 * k + (misses if on else 0),
                     16 * k, 0, 0, 0, 8 * k]
            text += PARTITION_LINE.format(
                p=p, requests=40 * k + events, writes=20 * k + events, cbytes=1000 * k + pbytes,
                metadata=8 * k + (misses if on else 0), atomics=24 * k + (2 * misses if on else 0),
                abytes=96 * k + (8 * misses if on else 0), kinds=",".join(str(v) for v in kinds))
            text += PUBLISH_LINE.format(p=p, on=1 if on else 0, events=events, bytes=pbytes,
                                        delay=(300 + p) * misses if on else 0, pending=0)
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_value_per_partition_and_totals(self):
        stats = pe.parse_publish_stats(fixture_stdout(True))
        self.assertEqual(set(stats["partitions"]), {0, 1})
        self.assertEqual(stats["partitions"][1]["enabled"], 1)
        self.assertEqual(stats["partitions"][1]["events"], 16)  # 4 misses x 4 events in the last block
        self.assertEqual(stats["totals"]["events"], 32)
        self.assertEqual(stats["totals"]["bytes"], 2 * pe.expected_publish_bytes(4))
        self.assertEqual(stats["totals"]["visibility_delay"], 300 * 4 + 301 * 4)
        self.assertEqual(stats["totals"]["pending"], 0)

    def test_default_run_reports_disabled_and_zero_counters(self):
        stats = pe.parse_publish_stats(fixture_stdout(False))
        self.assertEqual({fields["enabled"] for fields in stats["partitions"].values()}, {0})
        self.assertEqual(stats["totals"], {"events": 0, "bytes": 0, "visibility_delay": 0, "pending": 0})

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = pe.parse_publish_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats["partitions"], {})
        self.assertEqual(stats["totals"], {name: 0 for name in pe.SUMMED_FIELDS})
        self.assertEqual(pe.parse_contention_stats(""), {})

    def test_contention_reduction_sums_scalars_and_the_kind_histogram(self):
        contention = pe.parse_contention_stats(fixture_stdout(True))
        self.assertEqual(contention["control_memory_requests"], 2 * (80 + 16))
        self.assertEqual(contention["control_memory_write_requests"], 2 * (40 + 16))
        self.assertEqual(contention["bam_metadata_atomic_ops"], 2 * (48 + 8))
        self.assertEqual(contention["metadata_requests"], 2 * (16 + 4))
        self.assertEqual(contention["max_waiters_per_page"], 2)
        self.assertEqual(contention["control_kind_requests"][:3], [2 * 20, 2 * 24, 2 * 20])
        self.assertEqual(contention["control_kind_requests_metadata"], 40)
        self.assertEqual(contention["control_kind_requests_bam_page_state"], 48)
        self.assertEqual(contention["control_kind_requests_bam_tlb_entry"], 40)

    def test_expected_bytes_follow_the_bam_metadata_layout(self):
        # BUSY + VALID PAGE_STATE RMWs (4 B each), 4 B offset store, 32 B TLB entry.
        self.assertEqual(pe.expected_publish_bytes(1), 44)
        self.assertEqual(pe.expected_publish_bytes(15), 660)
        self.assertEqual(pe.expected_publish_bytes(1, page_state_bytes=8, tlb_entry_bytes=64), 84)
        self.assertEqual(pe.PAGE_OFFSET_BYTES, 4)
        self.assertEqual(pe.EVENTS_PER_MISS, 4)

    def test_compare_runs_reports_the_knob_echo_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-publish-events-") as temporary:
            root = Path(temporary)
            for name, on, cycles in (("off", False, 1000), ("on", True, 1030)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(on))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_misses\n"
                    f"bam_pattern,{cycles},5632,8\n")
            report = pe.compare_runs(root / "off", root / "on")
        self.assertEqual(report["knobs"], ["GIDS_BAM_PUBLISH_EVENTS"])
        self.assertEqual((report["off"]["publish_events_enabled"], report["on"]["publish_events_enabled"]),
                         (False, True))
        self.assertEqual(report["tot_sim_cycles_delta"], 30)
        self.assertEqual(report["publish_events_delta"], 32)
        self.assertEqual(report["expected_publish_events_on"], 32)
        self.assertEqual(report["publish_bytes_delta"], 2 * pe.expected_publish_bytes(4))
        self.assertEqual(report["publish_visibility_delay_per_fill"], (1200 + 1204) / 8)
        self.assertEqual(report["on"]["publish_pending"], 0)
        self.assertEqual(report["contention_delta"]["control_memory_requests"], 32)
        self.assertEqual(report["contention_delta"]["control_kind_requests"][:3], [8, 16, 8])
        self.assertEqual(report["contention_delta"]["bam_metadata_atomic_ops"], 16)

    def test_parser_regex_matches_the_printed_shape_exactly(self):
        printed = ("GIDS BaM publish partition 12: publish_events_enabled=1 publish_events=60 "
                   "publish_bytes=660 publish_visibility_delay_cycles=4321 publish_pending=0")
        match = pe.PUBLISH_RE.match(printed)
        self.assertIsNotNone(match)
        self.assertEqual(match.group("partition"), "12")
        self.assertEqual(match.group("events"), "60")
        # A trailing field the backend does not print must not match.
        self.assertIsNone(pe.PUBLISH_RE.match(printed + " extra=1"))
        self.assertIsNone(pe.PUBLISH_RE.match(printed.replace("publish_events_enabled=1", "publish_events_enabled=2")))
        self.assertTrue(re.fullmatch(r"[A-Za-z_ ]+", "GIDS BaM publish partition "))


if __name__ == "__main__":
    unittest.main()
