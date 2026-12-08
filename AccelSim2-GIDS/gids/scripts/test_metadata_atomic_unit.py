#!/usr/bin/env python3
"""GIDS_METADATA_ATOMIC_UNIT_CYCLES (M4 anchor knob): source contracts and evidence keys.

The knob shortens the timing-level RMW gate hold from the full read+write
round trip (historical, value 0) to an L2-slice atomic-unit service time of N
cycles: the gate is released N cycles after acquisition by a timed pass at the
head of cycle_gids_control_memory while the requester still waits for its own
response; an RMW whose round trip finishes first releases at completion and
cancels its calendar entry; an early-released RMW never re-acquires the gate
for its write phase and passes the write-before-read-response check.
"""

from pathlib import Path
import re
import unittest


GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
BACKEND = (CORE / "gids_backend.cc").read_text(encoding="utf-8")
HEADER = (CORE / "gids_backend.h").read_text(encoding="utf-8")
MATRIX = (GIDS / "configs/CONFIG_MATRIX.md").read_text(encoding="utf-8")


class AtomicUnitKnobContracts(unittest.TestCase):
    def test_env_name_default_and_dependency(self):
        self.assertIn('env_u32("GIDS_METADATA_ATOMIC_UNIT_CYCLES", 0)', BACKEND)
        self.assertIn("requires GIDS_METADATA_ATOMIC_SERIALIZATION=1", BACKEND)

    def test_default_path_never_schedules_or_releases_early(self):
        # Scheduling and the timed pass are both behind the knob.
        self.assertIn("if (m_gids_metadata_atomic_unit_cycles) {\n      event->atomic_gate_unit_release_cycle", BACKEND)
        self.assertIn("if (m_gids_metadata_atomic_unit_cycles) release_gids_atomic_unit_holds(current_cycle);", BACKEND)

    def test_early_release_marks_event_and_wakes_subscribers(self):
        body = BACKEND[BACKEND.index("void gids_backend_t::release_gids_atomic_unit_holds"):
                       BACKEND.index("void gids_backend_t::cancel_gids_atomic_unit_release")]
        self.assertIn("if (!event->atomic_gate_owned) continue;", body)
        self.assertIn("release_gids_atomic_gate(event);", body)
        self.assertIn("event->atomic_gate_released_early = true;", body)
        self.assertIn("++m_gids_atomic_releases;", body)
        self.assertIn("++m_gids_atomic_unit_releases;", body)
        self.assertIn("owner->notify_gids_control_response_ready();", body)

    def test_no_reacquire_after_early_release(self):
        self.assertIn("!event->atomic_gate_owned && !event->atomic_gate_released_early &&\n      event->issued_chunks < event->total_chunks", BACKEND)

    def test_ordering_checks_accept_early_release(self):
        self.assertEqual(BACKEND.count("(event->atomic_gate_owned || event->atomic_gate_released_early)"), 2)

    def test_completion_cancels_pending_timed_release(self):
        self.assertIn("cancel_gids_atomic_unit_release(event);\n        release_gids_atomic_gate(event);", BACKEND)

    def test_header_state(self):
        for token in ("bool atomic_gate_released_early = false;", "unsigned long long atomic_gate_unit_release_cycle = 0;",
                      "unsigned m_gids_metadata_atomic_unit_cycles = 0;",
                      "std::multimap<unsigned long long, gids_control_event_t *> m_gids_atomic_unit_release_calendar;",
                      "unsigned long long m_gids_atomic_unit_releases = 0;"):
            self.assertIn(token, HEADER)

    def test_evidence_keys_printed(self):
        self.assertIn('_metadata_atomic_unit_cycles = %u', BACKEND)
        self.assertIn('_metadata_atomic_unit_releases = %llu', BACKEND)
        self.assertIn('field("metadata_atomic_unit_cycles", m_gids_metadata_atomic_unit_cycles);', BACKEND)
        self.assertIn('field("metadata_atomic_unit_releases", m_gids_atomic_unit_releases);', BACKEND)

    def test_config_matrix_row(self):
        self.assertRegex(MATRIX, re.compile(r"^\| .*`GIDS_METADATA_ATOMIC_UNIT_CYCLES", re.M))
        self.assertRegex(MATRIX, re.compile(r"^\| .*`GIDS_METADATA_ATOMIC_GATE_BYTES", re.M))


class AtomicGateBytesKnobContracts(unittest.TestCase):
    """GIDS_METADATA_ATOMIC_GATE_BYTES: the RMW gate's exclusion domain (0 = exact word, historical)."""

    def test_env_name_default_power_of_two_and_dependency(self):
        self.assertIn('env_u32("GIDS_METADATA_ATOMIC_GATE_BYTES", 0)', BACKEND)
        self.assertIn("must be 0 (exact word) or a power of two", BACKEND)
        self.assertIn("GIDS_METADATA_ATOMIC_GATE_BYTES=%u requires GIDS_METADATA_ATOMIC_SERIALIZATION=1", BACKEND)

    def test_key_helper_is_identity_at_default(self):
        self.assertIn("unsigned m_gids_metadata_atomic_gate_bytes = 0;", HEADER)
        self.assertIn("return m_gids_metadata_atomic_gate_bytes\n"
                      "               ? addr & ~static_cast<unsigned long long>(m_gids_metadata_atomic_gate_bytes - 1)\n"
                      "               : addr;", HEADER)

    def test_every_gate_and_wakeup_site_uses_the_key(self):
        # acquire, completion release, timed release: gate keyed by the block.
        self.assertIn("g_gids_metadata_atomic_gate.acquire(gids_atomic_gate_key(event->addr), event, enqueue)", BACKEND)
        # Every release goes through the one helper that hands the key on (FIFO mode).
        self.assertEqual(BACKEND.count("g_gids_metadata_atomic_gate.release(gids_atomic_gate_key(event->addr), event)"), 1)
        self.assertEqual(BACKEND.count("release_gids_atomic_gate(event);"), 3)
        self.assertNotIn("g_gids_metadata_atomic_gate.acquire(event->addr", BACKEND)
        self.assertNotIn("g_gids_metadata_atomic_gate.release(event->addr", BACKEND)
        # A contended waiter sleeps on the block and both releases wake the block's subscribers.
        self.assertIn("response_addresses.insert(gids_atomic_gate_key(event->addr));", BACKEND)
        self.assertEqual(BACKEND.count("g_gids_response_addresses.subscribers(gids_atomic_gate_key(event->addr))"), 2)
        self.assertIn("g_gids_response_addresses.subscribers(key)", BACKEND)  # retire-while-queued hand-off
        self.assertNotIn("g_gids_response_addresses.subscribers(event->addr)", BACKEND)

    def test_evidence_keys_printed(self):
        self.assertIn("metadata_atomic_gate_bytes=%u", BACKEND)
        self.assertIn('_metadata_atomic_gate_bytes = %u', BACKEND)
        self.assertIn('field("metadata_atomic_gate_bytes", m_gids_metadata_atomic_gate_bytes);', BACKEND)


class AtomicUnitHandoffKnobContracts(unittest.TestCase):
    """GIDS_METADATA_ATOMIC_UNIT_HANDOFF: partition (historical) | fifo.

    `partition` frees the gate inside the owner partition's control cycle, so a
    same-word stream at unit 1 drains at ~2 cycles per RMW and the partition
    index decides who waits (the 108-SM cache Itr1 2.17x of the artifact
    suite). `fifo` runs the timed releases in a pre-pass before any partition's
    backend cycle and hands the key to the oldest waiter, so unit N is N
    cycles per same-word RMW independent of the partition count.
    """
    L2 = (CORE / "l2cache.cc").read_text(encoding="utf-8")
    MODEL = (CORE / "gids_v2_model.h").read_text(encoding="utf-8")

    def test_env_name_default_and_dependency(self):
        self.assertIn('env_str("GIDS_METADATA_ATOMIC_UNIT_HANDOFF", "partition")', BACKEND)
        self.assertIn("Unsupported GIDS_METADATA_ATOMIC_UNIT_HANDOFF=%s (partition | fifo)", BACKEND)
        self.assertIn("GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo requires GIDS_METADATA_ATOMIC_SERIALIZATION=1", BACKEND)
        self.assertIn("bool m_gids_metadata_atomic_unit_fifo = false;", HEADER)

    def test_default_never_enqueues_and_gate_release_without_waiters_is_historical(self):
        self.assertIn("const bool enqueue = m_gids_metadata_atomic_unit_fifo && !event->atomic_gate_queued;", BACKEND)
        # acquire() only appends with enqueue; release() erases the entry when no waiter is queued.
        self.assertIn("if (enqueue) found->second.waiters.push_back(owner);", self.MODEL)
        self.assertIn("if (found->second.waiters.empty()) {\n      owners.erase(found);\n      return NULL;", self.MODEL)
        # The pre-pass is a no-op unless fifo and a unit are configured.
        self.assertIn("if (!m_gids_metadata_atomic_unit_fifo || !m_gids_metadata_atomic_unit_cycles) return;\n"
                      "  release_gids_atomic_unit_holds(now());", BACKEND)

    def test_pre_pass_runs_before_every_partition_cycle(self):
        body = self.L2[self.L2.index("void memory_partition_unit::begin_gids_native_dram_cycle"):]
        body = body[:body.index("\n}\n")]
        self.assertIn("m_gids_backend->begin_gids_atomic_unit_cycle();", body)
        # ... and before the native_sidecar() early return, so non-sidecar backends get it too.
        self.assertLess(body.index("begin_gids_atomic_unit_cycle"), body.index("native_sidecar()"))

    def test_fifo_handoff_grants_the_queue_head_and_retire_cleans_up(self):
        self.assertIn("found->second.owner = found->second.waiters.front();", self.MODEL)
        # The grantee is not deferred behind a later same-warp RMW parked on the same key (deadlock otherwise).
        self.assertIn("(m_gids_metadata_atomic_unit_fifo && event->atomic_gate_queued &&\n"
                      "           g_gids_metadata_atomic_gate.holds(gids_atomic_gate_key(event->addr), event));", BACKEND)
        self.assertIn("              owns_gate)) {", BACKEND)
        self.assertIn("if (granted) ++m_gids_atomic_fifo_handoffs;", BACKEND)
        self.assertIn("event->atomic_gate_queued = false;\n    event->atomic_gate_released_early = false;\n    ++m_gids_atomic_acquires;", BACKEND)
        retire = BACKEND[BACKEND.index("void gids_backend_t::retire_gids_control_event"):]
        retire = retire[:retire.index("m_gids_control_event_erases++")]
        self.assertIn("if (event->atomic_gate_queued) {", retire)
        self.assertIn("g_gids_metadata_atomic_gate.holds(key, event)", retire)
        self.assertIn("g_gids_metadata_atomic_gate.abandon(key, event);", retire)

    def test_evidence_keys_printed(self):
        self.assertIn("metadata_atomic_unit_handoff=%s metadata_atomic_fifo_enqueues=%llu", BACKEND)
        self.assertIn('_metadata_atomic_unit_handoff = %s', BACKEND)
        self.assertIn('field("metadata_atomic_fifo_handoffs", m_gids_atomic_fifo_handoffs);', BACKEND)

    def test_config_matrix_row(self):
        self.assertRegex(MATRIX, re.compile(r"^\| .*`GIDS_METADATA_ATOMIC_UNIT_HANDOFF", re.M))


class AtomicSinglePhaseKnobContracts(unittest.TestCase):
    """GIDS_METADATA_ATOMIC_SINGLE_PHASE: one L2-slice access per gated RMW instead of read + write phases."""

    def test_env_name_default_and_dependency(self):
        self.assertIn('env_bool("GIDS_METADATA_ATOMIC_SINGLE_PHASE", false)', BACKEND)
        self.assertIn("GIDS_METADATA_ATOMIC_SINGLE_PHASE=1 requires GIDS_METADATA_ATOMIC_SERIALIZATION=1", BACKEND)
        self.assertIn("bool m_gids_metadata_atomic_single_phase = false;", HEADER)

    def test_default_keeps_the_two_phase_split(self):
        self.assertIn('m_gids_metadata_atomic_traffic == "legacy" &&\n'
                      '       m_gids_metadata_atomic_serialization && !m_gids_metadata_atomic_single_phase', BACKEND)
        self.assertIn("if (m_gids_metadata_atomic_two_phase && gids_control_is_atomic(event)) {\n"
                      "      event->atomic_phase_chunks = event->total_chunks;\n"
                      "      event->total_chunks *= 2;", BACKEND)

    def test_evidence_keys_printed(self):
        self.assertIn("metadata_atomic_single_phase=%u", BACKEND)
        self.assertIn('_metadata_atomic_single_phase = %u', BACKEND)
        self.assertIn('field("metadata_atomic_single_phase", m_gids_metadata_atomic_single_phase ? 1U : 0U);', BACKEND)

    def test_config_matrix_row(self):
        self.assertRegex(MATRIX, re.compile(r"^\| .*`GIDS_METADATA_ATOMIC_SINGLE_PHASE", re.M))


class IndependentAtomicTrafficContracts(unittest.TestCase):
    def test_mode_and_conflict_guards(self):
        self.assertIn('env_str("GIDS_METADATA_ATOMIC_TRAFFIC", "legacy")', BACKEND)
        self.assertIn('m_gids_metadata_atomic_traffic == "read_write" ||', BACKEND)
        self.assertIn('Explicit GIDS_METADATA_ATOMIC_TRAFFIC conflicts', BACKEND)
        self.assertIn('GIDS read_write atomic traffic requires native control', BACKEND)

    def test_ordering_does_not_require_a_disabled_gate(self):
        self.assertEqual(BACKEND.count('m_gids_metadata_atomic_serialization &&\n'
                                     '             !(event->atomic_gate_owned || event->atomic_gate_released_early)'), 1)
        self.assertIn('event->completed_chunks < phase_chunks', BACKEND)
        self.assertIn('++m_gids_metadata_atomic_two_phase_events;', BACKEND)
        for field in ('metadata_atomic_traffic', 'metadata_atomic_two_phase',
                      'metadata_atomic_two_phase_events', 'control_hierarchy', 'control_issue_accounting'):
            self.assertIn(']_' + field + ' = ', BACKEND)


if __name__ == "__main__":
    unittest.main()
