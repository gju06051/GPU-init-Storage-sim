#!/usr/bin/env python3
"""GIDS_BAM_PROBE_GROUPING / GIDS_BAM_PAGE_PIN: source-wiring contracts (env
names and defaults, strict parsing through env_str / env_bool with the abort
message, the default path never grouping or pinning, the leader / follower
split in push_gids and cycle_gids_cache_probes, the group release helper, the
pin's reference and eviction accounting, the warp-exit hook through shader ->
gpgpu_sim -> memory_partition_unit -> backend, the statistics keys), the
shipped coalescing arithmetic compiled into a harness, and the stdout parser
used to compare an off/on pair of runs.

The simulator-level behaviour (8 sectors per group, the coalescing statistics
flipping to 32-lane groups, pin hits and exit releases under the BaM pattern
benchmark) is the M2 demo under
results/bam_compat_m2_20260915/warp_page_grouping/demo; these tests pin what
that run cannot see: that both knobs are off by default, that a request
without a warp instruction (L2 write-back) or on the direct raw path stays per
sector, that only a group's last member emits the REF_RELEASE RMW, and that a
pinned slot is counted when the victim scan skips it.

The M2 review fixes add: no pin for requests without a warp instruction (L2
write-backs), one REF_RELEASE per REF_ACQUIRE when a pin moves or its warp
exits while covered groups still drain (deferred to the last member), the
follower path never dereferencing a vanished group, the group's expected
member count derived from the L2 unit through the request chunking, and the
closed-by-count / closed-by-warp-exit counters.  The pin balance is verified
by a second compiled harness that drives the shipped pin / group-release
bodies over a synthetic sequence (REF_ACQUIRE == REF_RELEASE per page), under
both groupings: under `sector` grouping each covered sector's transaction is
its own group of one (gids_transaction_t::pin_coverage), so a pin switch or
warp exit with covered sectors still completing defers the pin's release to
the last of them instead of letting each of them emit one (the M2 fix-round
double release: 8 acquires vs 13 releases).
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import probe_grouping_stats as pg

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
    def test_env_names_defaults_and_strict_parsing(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn('m_gids_bam_probe_grouping(env_str("GIDS_BAM_PROBE_GROUPING", "sector")),', source)
        self.assertIn('m_gids_bam_page_pin(env_bool("GIDS_BAM_PAGE_PIN", false)),', source)
        self.assertEqual(source.count('env_str("GIDS_BAM_PROBE_GROUPING"'), 1)
        self.assertEqual(source.count('env_bool("GIDS_BAM_PAGE_PIN"'), 1)
        self.assertEqual((pg.GROUPING_ENV_NAME, pg.GROUPING_ENV_DEFAULT, pg.GROUPING_ENV_VALUES),
                         ("GIDS_BAM_PROBE_GROUPING", "sector", ("sector", "warp_page")))
        self.assertEqual((pg.PIN_ENV_NAME, pg.PIN_ENV_DEFAULT), ("GIDS_BAM_PAGE_PIN", False))
        # Unknown grouping values abort like GIDS_STORAGE_QUEUE_MAPPING does.
        resolution = between(source, '  if (m_gids_bam_probe_grouping == "warp_page") {',
                             "  if (m_gids_storage_sched_instances == 0)")
        self.assertIn("m_gids_bam_probe_group_warp_page = true;", resolution)
        self.assertIn('} else if (m_gids_bam_probe_grouping != "sector") {', resolution)
        self.assertIn('"Unsupported GIDS_BAM_PROBE_GROUPING=%s; use sector or warp_page\\n"', resolution)
        self.assertIn("abort();", resolution)
        # The pin is a plain strict boolean with no further resolution.
        self.assertIn("// GIDS_BAM_PAGE_PIN (strict env_bool, default off) needs no further\n"
                      "  // resolution:", resolution)
        # The knob pair sits next to the other knob strings.
        self.assertIn("std::string m_gids_bam_probe_grouping;\n  bool m_gids_bam_probe_group_warp_page;\n"
                      "  bool m_gids_bam_page_pin;", (CORE / "gids_backend.h").read_text())

    def test_header_declares_the_group_and_pin_state_and_counters(self):
        header = (CORE / "gids_backend.h").read_text()
        group = between(header, "  struct gids_bam_probe_group_t {", "\n  };\n")
        for field in ("unsigned sm_id;", "unsigned warp_id;", "unsigned long long inst_uid;",
                      "unsigned long long storage_page;", "unsigned leader_partition;",
                      "unsigned long long lane_mask;", "unsigned lanes;", "unsigned expected_sectors;",
                      "unsigned sectors;", "unsigned outstanding;", "bool probe_ready;",
                      "unsigned long long probe_ready_cycle;", "bool pin_hit;", "bool pin_covered;",
                      "bool pin_release_pending;", "unsigned long long pin_generation;", "bool stats_booked;",
                      "bool closed;"):
            self.assertIn(field, group)
        comment = between(header, "  // GIDS_BAM_PROBE_GROUPING=warp_page: the sectors of one warp instruction",
                          "  struct gids_bam_probe_group_t {")
        self.assertIn("page_cache.h:1332-1367", comment)
        self.assertIn("acquire_page(count = popc(eq_mask))", comment)
        pin = between(header, "  struct gids_bam_page_pin_t {", "\n  };\n")
        for field in ("unsigned long long storage_page;", "unsigned slot;", "bool ref_held;",
                      "unsigned queue_id;", "unsigned partition_id;", "unsigned long long hits;",
                      "unsigned long long generation;", "unsigned covered_outstanding;"):
            self.assertIn(field, pin)
        self.assertIn("covered_outstanding(0) {}", pin)
        # The pin's capacity requirement is stated on the record itself.
        self.assertIn("Capacity: a pin holds its slot against eviction",
                      between(header, "  // GIDS_BAM_PAGE_PIN=1: BaM's bam_ptr keeps the page",
                              "  struct gids_bam_page_pin_t {"))
        transaction = between(header, "  struct gids_transaction_t {", "\n  };\n")
        self.assertIn("std::vector<std::pair<unsigned long long, unsigned long long> >\n"
                      "        pin_coverage;", transaction)
        pending = between(header, "  struct gids_bam_pending_pin_release_t {", "\n  };\n")
        for field in ("unsigned long long storage_page;", "unsigned slot;", "bool ref_held;",
                      "unsigned queue_id;", "unsigned sm_id;", "unsigned warp_id;", "unsigned partition_id;",
                      "unsigned groups_outstanding;"):
            self.assertIn(field, pending)
        self.assertIn("page_cache.h:437-467",
                      between(header, "  // GIDS_BAM_PAGE_PIN=1: BaM's bam_ptr keeps the page",
                              "  struct gids_bam_page_pin_t {"))
        # Device-wide tables in the shared cache state, a pin-reference count
        # on the cache entry, and the group fields on the probe event.
        global_state = between(header, "  struct gids_global_cache_state_t {", "\n  };\n")
        self.assertIn("gids_bam_probe_group_t>\n        probe_groups;", global_state)
        self.assertIn("std::map<unsigned long long, gids_bam_page_pin_t> page_pins;", global_state)
        self.assertIn("unsigned long long pin_generation_next;", global_state)
        self.assertIn("std::map<unsigned long long, gids_bam_pending_pin_release_t>\n"
                      "        pending_pin_releases;", global_state)
        self.assertIn("unsigned pin_refs;", between(header, "  struct gids_cache_entry_t {", "\n  };\n"))
        probe_event = between(header, "  struct gids_probe_event_t {", "\n  };\n")
        for field in ("unsigned long long group_inst_uid;", "bool group_leader;", "bool group_wait;"):
            self.assertIn(field, probe_event)
        for member in ("unsigned long long m_gids_bam_probe_groups_led;",
                       "unsigned long long m_gids_bam_probe_group_followers;",
                       "unsigned long long m_gids_bam_probe_group_cross_partition_followers;",
                       "unsigned long long m_gids_bam_probe_group_max_sectors;",
                       "unsigned long long m_gids_bam_probe_group_follower_wait_cycles;",
                       "unsigned long long m_gids_bam_probe_group_release_events;",
                       "unsigned long long m_gids_bam_probe_group_release_skips;",
                       "unsigned long long m_gids_bam_page_pin_hits;",
                       "unsigned long long m_gids_bam_page_pin_switches;",
                       "unsigned long long m_gids_bam_page_pin_exit_releases;",
                       "unsigned long long m_gids_bam_page_pin_release_deferrals;",
                       "unsigned long long m_gids_bam_page_pin_stale_hits;",
                       "unsigned long long m_gids_bam_page_pinned_evictions_blocked;",
                       "unsigned long long m_gids_bam_probe_groups_closed_by_count;",
                       "unsigned long long m_gids_bam_probe_groups_closed_by_warp_exit;",
                       "unsigned long long m_gids_bam_page_pin_skipped_no_inst;",
                       "unsigned long long m_gids_bam_page_pin_deferred_releases;"):
            self.assertIn(member, header)
        for method in ("void notify_warp_exit(unsigned sm_id, unsigned warp_id);",
                       "static unsigned long long gids_bam_probe_group_inst_uid(",
                       "gids_bam_probe_group_t *find_gids_bam_probe_group(",
                       "gids_bam_probe_group_t *create_gids_bam_probe_group(",
                       "void join_gids_bam_probe_group(gids_bam_probe_group_t *group,",
                       "void account_gids_bam_probe_group_lanes(",
                       "void gids_bam_probe_group_eq_mask(mem_fetch *data,",
                       "void retire_gids_bam_probe_group_if_done(unsigned long long inst_uid,",
                       "unsigned long long schedule_gids_bam_group_refcount_release_ready(",
                       "gids_bam_page_pin_t *find_gids_bam_page_pin(const mem_fetch *data);",
                       "bool gids_bam_page_pin_covers(const mem_fetch *data,",
                       "bool apply_gids_bam_page_pin(unsigned long long dispatch_cycle,",
                       "void take_gids_bam_page_pin_ref(const mem_fetch *data,",
                       "unsigned long long schedule_gids_bam_page_pin_release_ready(",
                       "static bool gids_bam_request_has_warp(const mem_fetch *data);",
                       "unsigned long long gids_bam_probe_group_member_bytes(",
                       "bool release_or_defer_gids_bam_page_pin(unsigned long long dispatch_cycle,",
                       "unsigned long long schedule_gids_bam_pending_pin_release_ready(",
                       "void record_gids_bam_pin_coverage(const mem_fetch *data,",
                       "unsigned long long take_gids_bam_pin_coverage(const mem_fetch *data,",
                       "bool claim_gids_bam_stat_outcome(const mem_fetch *data,"):
            self.assertIn(method, header)
        # The probe helper takes the group so its statistics are per group.
        self.assertIn("      std::vector<gids_control_event_t *> *dependencies,\n"
                      "      const gids_bam_probe_group_t *group = NULL);", header)
        self.assertIn("unsigned long long replay_chunks_expected = 1,\n"
                      "                                            bool skip_match_page = false);", header)

    def test_mem_fetch_and_warp_inst_expose_the_instruction_identity(self):
        mem_fetch = (CORE / "mem_fetch.h").read_text()
        self.assertIn("unsigned get_inst_uid() const {\n"
                      "    return (!m_inst || m_inst->empty()) ? 0 : m_inst->get_uid();\n  }", mem_fetch)
        self.assertIn("const warp_inst_t *get_inst_ptr() const { return m_inst.get(); }", mem_fetch)
        model = (CORE.parent / "abstract_hardware_model.h").read_text()
        self.assertIn("bool has_addr(unsigned n) const {\n"
                      "    return m_per_scalar_thread_valid && n < m_per_scalar_thread.size() &&\n"
                      "           !m_per_scalar_thread[n].memreqaddr.empty();\n  }", model)


class DefaultPathContractTests(unittest.TestCase):
    """Defaults off: every sector leads its own probe sequence, MATCH_PAGE is
    issued per request, releases are per sector, no pin is consulted."""

    def test_push_gids_groups_only_under_the_knob_and_never_on_the_direct_path(self):
        source = (CORE / "gids_backend.cc").read_text()
        push = function_body(source, "void gids_backend_t::push_gids(mem_fetch *data) {")
        self.assertIn("  const unsigned long long group_inst_uid =\n"
                      "      (m_gids_bam_probe_group_warp_page && !m_gids_direct_io_mode)\n"
                      "          ? gids_bam_probe_group_inst_uid(data)\n          : 0;", push)
        self.assertIn("bool all_chunks_follow = group_inst_uid != 0;", push)
        self.assertIn("m_gids_direct_io_mode ? 0 : chunks.size(), all_chunks_follow);", push)
        # Follower: the group is looked up again and checked for NULL (a
        # vanished group makes the chunk a leader instead of a NULL
        # dereference); it joins, emits no probe events, waits for the group
        # (native) or starts at the group's ready cycle (sidecar).
        self.assertIn("    gids_bam_probe_group_t *group =\n"
                      "        chunk_follows[i]\n"
                      "            ? find_gids_bam_probe_group(group_inst_uid, chunk.storage_page)\n"
                      "            : NULL;\n"
                      "    if (chunk_follows[i] && group == NULL) chunk_follows[i] = false;\n"
                      "    if (group) {", push)
        follower = between(push, "    if (group) {", "\n      continue;\n    }\n\n    // Leader")
        self.assertIn("join_gids_bam_probe_group(group, current_cycle);", follower)
        self.assertNotIn("find_gids_bam_probe_group", follower)
        self.assertNotIn("schedule_gids_bam_cache_probe_ready", follower)
        self.assertIn("event->group_inst_uid = group_inst_uid;\n        event->group_wait = true;", follower)
        self.assertIn("std::max(current_cycle, group->probe_ready_cycle);", follower)
        # Leader: creates the group only under the knob, consults the pin,
        # and skips the probe events on a pin hit.
        leader = push[push.index("    // Leader (every sector under GIDS_BAM_PROBE_GROUPING=sector)."):]
        self.assertIn("    group = group_inst_uid != 0\n                ? create_gids_bam_probe_group(", leader)
        self.assertIn("const bool pin_hit = apply_gids_bam_page_pin(", leader)
        self.assertIn("      if (!pin_hit) {\n        schedule_gids_bam_cache_probe_ready(", leader)
        self.assertIn("&event->control_dependencies, group);", leader)
        self.assertIn("event->group_inst_uid = group_inst_uid;\n        event->group_leader = true;", leader)
        self.assertIn("        pin_hit ? gids_op_ready\n                : schedule_gids_bam_cache_probe_ready(", leader)
        self.assertIn("    if (group) {\n      group->probe_ready = true;\n"
                      "      group->probe_ready_cycle = metadata_ready;\n    }", leader)
        # The pin helper itself is a no-op without the knob.
        pin = function_body(source, "bool gids_backend_t::apply_gids_bam_page_pin(")
        self.assertIn("if (!m_gids_bam_page_pin || !m_gids_global_cache || data == NULL) {\n    return false;\n  }", pin)
        self.assertIn("page_cache.h:459-467", pin)

    def test_match_page_is_skipped_only_for_followers(self):
        source = (CORE / "gids_backend.cc").read_text()
        begin = function_body(source, "unsigned long long gids_backend_t::begin_gids_transaction(")
        self.assertIn("  if (skip_match_page) return arrival_cycle;\n"
                      "  unsigned long long match_ready =\n"
                      "      issue_gids_micro_op(GIDS_UOP_MATCH_PAGE, data, arrival_cycle, 1, 0,\n"
                      "                          false);", begin)

    def test_sector_statistics_are_unchanged_and_group_statistics_are_per_group(self):
        source = (CORE / "gids_backend.cc").read_text()
        probe = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_cache_probe_ready(")
        sector = between(probe, "  if (group == NULL) {", "\n  }\n  cycle = schedule_gids_control_dependency_ready(")
        for line in ("if (data) lanes = data->get_access_warp_mask().count();",
                     "if (lanes > m_gids_bam_warp_size) lanes = m_gids_bam_warp_size;",
                     "m_gids_bam_warp_groups++;\n    m_gids_bam_warp_leaders++;",
                     "if (lanes < m_gids_bam_warp_size) m_gids_bam_warp_divergent_groups++;",
                     "if (lanes > 1) m_gids_bam_warp_coalesced_lanes += lanes - 1;"):
            self.assertIn(line, sector)
        # The WARP_GROUP read still follows and indexes by the group count.
        self.assertIn("queue_id, m_gids_bam_warp_groups * m_gids_bam_warp_group_bytes,", probe)
        account = function_body(source, "void gids_backend_t::account_gids_bam_probe_group_lanes(")
        self.assertIn("if (group->lane_mask == 0) group->lane_mask = lane_mask;", account)
        self.assertIn("m_gids_bam_warp_groups++;\n  m_gids_bam_warp_leaders++;", account)
        create = function_body(source, "gids_backend_t::create_gids_bam_probe_group(")
        self.assertIn("gids_bam_probe_group_eq_mask(data, storage_page, &group.lane_mask,\n"
                      "                               &group.expected_sectors);", create)
        self.assertIn("group.closed = group.sectors >= group.expected_sectors;", create)
        eq_mask = function_body(source, "void gids_backend_t::gids_bam_probe_group_eq_mask(")
        # The lane mask stays BaM's eq_mask (first address on the page); the
        # expected members are L2 units split like gids_request_chunks().
        self.assertIn("if (gids_addr_to_page(addr, &page) && page == storage_page) {\n"
                      "      *lane_mask |= (1ULL << lane);\n    }", eq_mask)
        self.assertIn("const unsigned long long unit = gids_bam_probe_group_member_bytes(data);", eq_mask)
        self.assertIn("const unsigned long long first_unit = (addr / unit) * unit;", eq_mask)
        self.assertIn("const unsigned long long last_unit = ((addr + data_bytes - 1) / unit) * unit;", eq_mask)
        self.assertIn("if (!gids_addr_range_to_mapping(unit_addr, 1, &unit_page,\n"
                      "                                      &unit_offset)) {", eq_mask)
        self.assertIn("if (chunk_page == storage_page) members.insert(unit_addr);", eq_mask)
        self.assertIn("*expected_sectors = static_cast<unsigned>(members.size());", eq_mask)
        self.assertNotIn("SECTOR_SIZE", eq_mask)
        unit = function_body(source, "unsigned long long gids_backend_t::gids_bam_probe_group_member_bytes(")
        self.assertIn("if (m_config && !m_config->m_L2_config.disabled()) {\n"
                      "    const unsigned atom = m_config->m_L2_config.get_atom_sz();\n"
                      "    if (atom != 0) return atom;\n  }", unit)
        self.assertIn("const unsigned long long bytes = gids_request_bytes(data);\n"
                      "  return bytes == 0 ? SECTOR_SIZE : bytes;", unit)
        # Closing by count is counted in create and join; closing by exit in
        # notify_warp_exit.
        self.assertIn("group.closed = group.sectors >= group.expected_sectors;\n"
                      "  if (group.closed) m_gids_bam_probe_groups_closed_by_count++;", create)
        join = function_body(source, "void gids_backend_t::join_gids_bam_probe_group(")
        self.assertIn("if (!group->closed && group->sectors >= group->expected_sectors) {\n"
                      "    group->closed = true;\n    m_gids_bam_probe_groups_closed_by_count++;\n  }", join)
        exit_body = function_body(source, "void gids_backend_t::notify_warp_exit(unsigned sm_id, unsigned warp_id) {")
        self.assertIn("if (!group.closed) {\n        group.closed = true;\n"
                      "        m_gids_bam_probe_groups_closed_by_warp_exit++;\n      }", exit_body)

    def test_release_helper_falls_back_to_the_historical_call_when_both_knobs_are_off(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "unsigned long long\ngids_backend_t::schedule_gids_bam_group_refcount_release_ready(")
        self.assertIn("  if (!m_gids_bam_probe_group_warp_page && !m_gids_bam_page_pin) {\n"
                      "    return schedule_gids_bam_refcount_release_ready(\n"
                      "        dispatch_cycle, storage_page, queue_id, data, dependencies,\n"
                      "        release_slot);\n  }", body)
        self.assertIn("page_cache.h:1408-1437", body)
        # Only the last member emits the RMW; a pin-covered group (or a pinned
        # page) is not released by a member -- unless the pin's release was
        # deferred to it; earlier members free their functional reference
        # directly.
        self.assertIn("if (group && group->pin_release_pending && last_member &&\n"
                      "      m_gids_global_cache) {", body)
        self.assertIn("if (found->second.groups_outstanding == 0) {\n"
                      "        pending = &found->second;\n"
                      "        pending_generation = group->pin_generation;\n      }", body)
        self.assertIn("  if (pending) {", body)
        self.assertIn("ready_cycle = schedule_gids_bam_pending_pin_release_ready(\n"
                      "        dispatch_cycle, pending, data, dependencies);\n"
                      "    m_gids_global_cache->pending_pin_releases.erase(pending_generation);", body)
        # The page-at-completion check survives only for the warp_page
        # grouping's ungrouped requests; a sector settles against the pin
        # instance that covered it (pin_absorbs) or that instance's pending record.
        self.assertIn("} else if (pin_absorbs ||\n"
                      "             (m_gids_bam_page_pin &&\n"
                      "              ((group && group->pin_covered) ||\n"
                      "               (m_gids_bam_probe_group_warp_page &&\n"
                      "                gids_bam_page_pin_covers(data, storage_page))))) {\n"
                      "    m_gids_bam_page_pin_release_deferrals++;\n  } else if (last_member) {", body)
        sector = between(body, "  if (group == NULL && m_gids_bam_page_pin &&\n"
                               "      !m_gids_bam_probe_group_warp_page && m_gids_global_cache) {",
                         "\n  if (pending) {")
        self.assertIn("take_gids_bam_pin_coverage(data, storage_page);", sector)
        self.assertIn("if (pin && pin->generation == generation) {\n"
                      "        if (pin->covered_outstanding > 0) pin->covered_outstanding--;\n"
                      "        pin_absorbs = true;", sector)
        self.assertIn("m_gids_global_cache->pending_pin_releases.find(generation);", sector)
        self.assertIn("if (found->second.groups_outstanding == 0) {\n"
                      "            pending = &found->second;\n"
                      "            pending_generation = generation;\n"
                      "          } else {\n            pin_absorbs = true;\n          }", sector)
        self.assertEqual(source.count("take_gids_bam_pin_coverage("), 2)  # definition + settlement
        self.assertIn("if (slot != ~0U) release_gids_page_ref(slot);", body)
        self.assertIn("if (group) retire_gids_bam_probe_group_if_done(inst_uid, storage_page);", body)
        # Both completion paths go through the helper; the historical call
        # survives only inside it and the pin release.
        hit_return = between(function_body(source, "bool gids_backend_t::finish_gids_dram_cache_event("),
                             "  if (event->kind == GIDS_DRAM_CACHE_HIT_RETURN) {", "\n    return true;\n  }")
        self.assertIn("ready_cycle = schedule_gids_bam_group_refcount_release_ready(\n"
                      "        ready_cycle, event->storage_page, event->queue_id, event->req,\n"
                      "        &release_dependencies, event->slot);", hit_return)
        write = function_body(source, "bool gids_backend_t::finish_gids_storage_write_completion(")
        self.assertIn("schedule_gids_bam_group_refcount_release_ready(\n"
                      "          dependency_ready, event->storage_page, event->queue_id, event->req,\n"
                      "          &release_dependencies, ~0U);", write)
        # definition + historical fallback + last-member emission + pin
        # release + deferred pin release.
        self.assertEqual(source.count("schedule_gids_bam_refcount_release_ready("), 5)

    def test_probe_cycle_waits_followers_on_the_group_and_publishes_the_leader(self):
        source = (CORE / "gids_backend.cc").read_text()
        cycle = function_body(source, "void gids_backend_t::cycle_gids_cache_probes() {")
        follower = between(cycle, "    if (event->group_wait) {", "\n    } else {")
        self.assertIn("if (group && !group->probe_ready) {\n        ++it;\n        continue;\n      }", follower)
        self.assertIn("if (group) ready_cycle = std::max(ready_cycle, group->probe_ready_cycle);", follower)
        self.assertIn("event->group_wait = false;", follower)
        leader = between(cycle, "      if (event->group_leader) {", "        event->group_leader = false;")
        self.assertIn("if (group && !group->probe_ready) {\n          group->probe_ready = true;\n"
                      "          group->probe_ready_cycle = ready_cycle;\n        }", leader)
        # The historical predicates are intact in the non-group branch.
        default = between(cycle, "    } else {", "      if (event->group_leader) {")
        self.assertIn("if (m_gids_control_host_optimization &&\n          (!metadata_ready || !state_ready)) {", default)
        self.assertIn("release_gids_control_dependencies(&event->control_dependencies);", default)

    def test_pin_reference_and_eviction_accounting(self):
        source = (CORE / "gids_backend.cc").read_text()
        replay = function_body(source, "void gids_backend_t::schedule_gids_cache_slot_replay(")
        self.assertIn("if (!ref_already_acquired) acquire_gids_page_ref(slot);\n"
                      "  // GIDS_BAM_PAGE_PIN=1: the warp's pin takes its own reference at the\n"
                      "  // pinned page's first replay (no-op when the knob is off).\n"
                      "  take_gids_bam_page_pin_ref(data, storage_page, slot);", replay)
        take = function_body(source, "void gids_backend_t::take_gids_bam_page_pin_ref(")
        self.assertIn("if (!m_gids_bam_page_pin || data == NULL) return;", take)
        self.assertIn("if (!gids_bam_request_has_warp(data)) return;", take)
        self.assertIn("acquire_gids_page_ref(slot);\n  cache[slot].pin_refs++;\n  pin->slot = slot;\n  pin->ref_held = true;", take)
        release = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_page_pin_release_ready(")
        self.assertIn("cache[pin->slot].pin_refs--;", release)
        self.assertIn("dispatch_cycle, pin->storage_page, pin->queue_id, NULL, NULL,\n      release_slot);", release)
        self.assertIn("m_gids_virtual_warp_key_override = old_override;", release)
        select = function_body(source, "bool gids_backend_t::select_gids_slot(")
        self.assertEqual(select.count("if (entry.pin_refs > 0) m_gids_bam_page_pinned_evictions_blocked++;"), 2)
        for skip in re.finditer(r"if \(entry\.state == GIDS_PAGE_BUSY \|\| entry\.refcount > 0\) \{\n(.*?)\n\s+continue;",
                                select, re.S):
            self.assertIn("m_gids_bam_victim_refcount_blocked++;", skip.group(1))
            self.assertIn("pin_refs > 0", skip.group(1))

    def test_warp_exit_hook_reaches_the_backend_and_is_a_no_op_by_default(self):
        source = (CORE / "gids_backend.cc").read_text()
        exit_body = function_body(source, "void gids_backend_t::notify_warp_exit(unsigned sm_id, unsigned warp_id) {")
        self.assertIn("if (!m_gids_bam_probe_group_warp_page && !m_gids_bam_page_pin) return;", exit_body)
        self.assertIn("m_gids_bam_page_pin_exit_releases++;\n"
                      "      release_or_defer_gids_bam_page_pin(now(), &found->second, NULL);\n"
                      "      m_gids_global_cache->page_pins.erase(found);", exit_body)
        self.assertIn("if (m_gids_bam_probe_group_warp_page && owns_gids_global_cache()) {", exit_body)
        self.assertIn("group.closed = true;", exit_body)
        shader = (CORE / "shader.cc").read_text()
        self.assertIn("          if (did_exit) {\n            m_warp[warp_id]->set_done_exit();\n"
                      "            // GIDS: the warp's storage-side state (BaM bam_ptr pin, probe\n"
                      "            // groups) ends with the warp; a no-op under default knobs.\n"
                      "            m_gpu->gids_notify_warp_exit(m_sid, warp_id);\n          }", shader)
        gpu = (CORE / "gpu-sim.cc").read_text()
        self.assertIn("void gpgpu_sim::gids_notify_warp_exit(unsigned sm_id, unsigned warp_id) {", gpu)
        self.assertIn("if (*it) (*it)->gids_notify_warp_exit(sm_id, warp_id);", gpu)
        partition = (CORE / "l2cache.cc").read_text()
        self.assertIn("void memory_partition_unit::gids_notify_warp_exit(unsigned sm_id,\n"
                      "                                                  unsigned warp_id) {\n"
                      "  if (m_gids_backend) m_gids_backend->notify_warp_exit(sm_id, warp_id);\n}", partition)

    def test_global_tables_reset_with_the_shared_cache(self):
        source = (CORE / "gids_backend.cc").read_text()
        init = function_body(source, "void gids_backend_t::init_gids_global_cache_state() {")
        self.assertIn("m_gids_global_cache->tag_to_slot.clear();\n"
                      "    m_gids_global_cache->probe_groups.clear();\n"
                      "    m_gids_global_cache->page_pins.clear();\n"
                      "    m_gids_global_cache->pending_pin_releases.clear();\n"
                      "    m_gids_global_cache->pin_generation_next = 0;", init)


class ReviewFixContractTests(unittest.TestCase):
    """The M2 review fixes on the pin: no pin for instruction-less requests,
    one REF_RELEASE per REF_ACQUIRE across a pin switch / warp exit."""

    def test_instruction_less_requests_consult_no_pin(self):
        source = (CORE / "gids_backend.cc").read_text()
        guard = function_body(source, "bool gids_backend_t::gids_bam_request_has_warp(")
        self.assertIn("return data != NULL && data->get_inst_uid() != 0 &&\n"
                      "         data->get_sid() != ~0U && data->get_wid() != ~0U;", guard)
        pin = function_body(source, "bool gids_backend_t::apply_gids_bam_page_pin(")
        self.assertIn("  if (!gids_bam_request_has_warp(data)) {\n", pin)
        self.assertIn("m_gids_bam_page_pin_skipped_no_inst++;\n    return false;\n  }", pin)
        self.assertIn("phantom pin", pin)
        # The guard precedes the pin lookup (no (-1, -1) key is ever formed).
        self.assertLess(pin.index("gids_bam_request_has_warp(data)"), pin.index("find_gids_bam_page_pin(data)"))
        covers = function_body(source, "bool gids_backend_t::gids_bam_page_pin_covers(")
        self.assertIn("if (!gids_bam_request_has_warp(data)) return false;", covers)
        find = function_body(source, "gids_backend_t::gids_bam_page_pin_t *gids_backend_t::find_gids_bam_page_pin(")
        self.assertIn("if (!m_gids_global_cache || !gids_bam_request_has_warp(data)) return NULL;", find)
        self.assertEqual(source.count("m_gids_bam_page_pin_skipped_no_inst++"), 1)

    def test_pin_switch_and_exit_defer_the_release_to_draining_groups(self):
        source = (CORE / "gids_backend.cc").read_text()
        pin = function_body(source, "bool gids_backend_t::apply_gids_bam_page_pin(")
        # Both the establishing and the hit group are pin-covered and record
        # the pin's generation; the switch goes through the deferral helper.
        self.assertIn("      group->pin_hit = true;\n      group->pin_covered = true;\n"
                      "      group->pin_generation = pin->generation;", pin)
        self.assertIn("    m_gids_bam_page_pin_switches++;\n"
                      "    release_or_defer_gids_bam_page_pin(dispatch_cycle, pin, data);", pin)
        self.assertIn("pin->generation = ++m_gids_global_cache->pin_generation_next;", pin)
        self.assertIn("    group->pin_covered = true;\n    group->pin_generation = pin->generation;\n"
                      "  } else {\n", pin)
        self.assertIn("    record_gids_bam_pin_coverage(data, storage_page, pin);\n  }\n  return false;\n}", pin)
        # Both the establishing and the hit sector record their coverage
        # (definition + two call sites).
        self.assertEqual(source.count("record_gids_bam_pin_coverage("), 3)
        self.assertEqual(pin.count("record_gids_bam_pin_coverage(data, storage_page, pin);"), 2)
        coverage = function_body(source, "void gids_backend_t::record_gids_bam_pin_coverage(")
        self.assertIn("tx->second.pin_coverage.push_back(\n"
                      "      std::make_pair(storage_page, pin->generation));\n"
                      "  pin->covered_outstanding++;", coverage)
        take = function_body(source, "unsigned long long gids_backend_t::take_gids_bam_pin_coverage(")
        self.assertIn("if (it->first != storage_page) continue;\n"
                      "    const unsigned long long generation = it->second;\n"
                      "    coverage.erase(it);\n    return generation;", take)
        self.assertIn("  return 0;\n}", take)
        self.assertEqual(source.count("schedule_gids_bam_page_pin_release_ready("), 2)  # definition + helper
        defer = function_body(source, "bool gids_backend_t::release_or_defer_gids_bam_page_pin(")
        self.assertIn("if (group.pin_generation != pin->generation || group.outstanding == 0) {\n"
                      "        continue;\n      }\n      group.pin_release_pending = true;\n"
                      "      groups_outstanding++;", defer)
        self.assertIn("if (groups_outstanding == 0) {\n"
                      "    schedule_gids_bam_page_pin_release_ready(dispatch_cycle, pin, data);\n"
                      "    return false;\n  }", defer)
        self.assertIn("pending.groups_outstanding = groups_outstanding;", defer)
        self.assertIn("pin->covered_outstanding = 0;\n  pin->ref_held = false;\n"
                      "  m_gids_bam_page_pin_deferred_releases++;\n  return true;", defer)
        # Sector grouping counts the covered sector transactions instead of groups.
        self.assertIn("} else if (!m_gids_bam_probe_group_warp_page && m_gids_global_cache &&\n"
                      "             pin->generation != 0) {\n"
                      "    groups_outstanding = pin->covered_outstanding;\n  }", defer)
        deferred = function_body(source, "unsigned long long gids_backend_t::schedule_gids_bam_pending_pin_release_ready(")
        self.assertIn("cache[pending->slot].pin_refs--;", deferred)
        self.assertIn("m_gids_bam_probe_group_release_events++;\n"
                      "  return schedule_gids_bam_refcount_release_ready(\n"
                      "      dispatch_cycle, pending->storage_page, pending->queue_id, data,\n"
                      "      dependencies, release_slot);", deferred)


class StatisticsPrintTests(unittest.TestCase):
    def test_print_emits_the_grouping_line_after_the_stat_atomics_one(self):
        source = (CORE / "gids_backend.cc").read_text()
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        self.assertIn('"GIDS BaM probe grouping partition %u: probe_grouping=%s "', printer)
        for field in ("page_pin_enabled=%u", "probe_groups_led=%llu", "probe_group_followers=%llu",
                      "probe_group_cross_partition_followers=%llu", "probe_group_max_sectors=%llu",
                      "probe_group_follower_wait_cycles=%llu", "probe_group_release_events=%llu",
                      "probe_group_release_skips=%llu", "probe_groups_open=%zu",
                      "probe_groups_closed_by_count=%llu", "probe_groups_closed_by_warp_exit=%llu",
                      "page_pin_hits=%llu", "page_pin_switches=%llu", "page_pin_exit_releases=%llu",
                      "page_pin_release_deferrals=%llu", "page_pin_stale_hits=%llu",
                      "page_pinned_evictions_blocked=%llu", "page_pins_live=%zu",
                      "page_pin_skipped_no_inst=%llu", "page_pin_deferred_releases=%llu",
                      "page_pin_releases_pending=%zu"):
            self.assertIn(field, printer)
        self.assertLess(printer.index("GIDS BaM stat atomics partition %u"),
                        printer.index("GIDS BaM probe grouping partition %u"))

    def test_runtime_stat_block_exports_the_same_counters(self):
        source = (CORE / "gids_backend.cc").read_text()
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("bam_probe_grouping = %s", "bam_page_pin_enabled = %u", "bam_probe_groups_led = %llu",
                    "bam_probe_group_followers = %llu", "bam_probe_group_cross_partition_followers = %llu",
                    "bam_probe_group_max_sectors = %llu", "bam_probe_group_follower_wait_cycles = %llu",
                    "bam_probe_group_release_events = %llu", "bam_probe_group_release_skips = %llu",
                    "bam_probe_groups_open = %zu", "bam_probe_groups_closed_by_count = %llu",
                    "bam_probe_groups_closed_by_warp_exit = %llu",
                    "bam_page_pin_hits = %llu", "bam_page_pin_switches = %llu",
                    "bam_page_pin_exit_releases = %llu", "bam_page_pin_release_deferrals = %llu",
                    "bam_page_pin_stale_hits = %llu", "bam_page_pinned_evictions_blocked = %llu",
                    "bam_page_pins_live = %zu", "bam_page_pin_skipped_no_inst = %llu",
                    "bam_page_pin_deferred_releases = %llu", "bam_page_pin_releases_pending = %zu"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        self.assertLess(stat.index("_bam_ctrl_round_robin_selections = %s"), stat.index("_bam_probe_grouping = %s"))
        self.assertLess(stat.index("_bam_page_pins_live = %zu"), stat.index("_bam_page_pin_releases_pending = %zu"))
        self.assertLess(stat.index("_bam_page_pin_releases_pending = %zu"),
                        stat.index("_bam_slot_lock_attempts = %llu"))
        progress = function_body(source, "void gids_backend_t::print_progress_fields(FILE *fp, bool detailed) const {")
        self.assertIn('field("bam_probe_groups_open",', progress)
        self.assertIn('field("bam_page_pins_live",', progress)
        self.assertIn('field("bam_page_pin_releases_pending",', progress)


class CompiledArithmeticTests(unittest.TestCase):
    """The shipped account_gids_bam_probe_group_lanes body (BaM's count =
    popc(eq_mask) with the sector model's fallbacks) is compiled verbatim into
    a harness with a stand-in class."""

    HARNESS = r"""
#include <cstdio>
struct gids_backend_t {
  struct gids_bam_probe_group_t {
    unsigned long long lane_mask = 0;
    unsigned lanes = 0;
    unsigned expected_sectors = 0;
  };
  unsigned m_gids_bam_warp_size = 32;
  unsigned long long m_gids_bam_warp_groups = 0;
  unsigned long long m_gids_bam_warp_leaders = 0;
  unsigned long long m_gids_bam_warp_coalesced_lanes = 0;
  unsigned long long m_gids_bam_warp_divergent_groups = 0;
  void account_gids_bam_probe_group_lanes(gids_bam_probe_group_t *group,
                                          unsigned long long lane_mask,
                                          unsigned long long request_bytes);
};
%s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
int main() {
  gids_backend_t b;
  // A coalesced 32-lane u64 read: eq_mask has every lane, 8 sectors expected.
  gids_backend_t::gids_bam_probe_group_t full;
  full.lane_mask = 0xffffffffULL;
  full.expected_sectors = 8;
  b.account_gids_bam_probe_group_lanes(&full, 0xfULL, 32);
  expect(full.lanes, 32, "full_lanes");
  expect(full.expected_sectors, 8, "full_expected_kept");
  expect(b.m_gids_bam_warp_groups, 1, "one_group");
  expect(b.m_gids_bam_warp_leaders, 1, "one_leader");
  expect(b.m_gids_bam_warp_coalesced_lanes, 31, "31_coalesced");
  expect(b.m_gids_bam_warp_divergent_groups, 0, "not_divergent");
  // Four lanes on a page: divergent, three coalesced behind the master.
  gids_backend_t::gids_bam_probe_group_t four;
  four.lane_mask = 0x0f000000ULL;
  four.expected_sectors = 1;
  b.account_gids_bam_probe_group_lanes(&four, 0x0f000000ULL, 32);
  expect(four.lanes, 4, "four_lanes");
  expect(b.m_gids_bam_warp_coalesced_lanes, 34, "34_coalesced");
  expect(b.m_gids_bam_warp_divergent_groups, 1, "one_divergent");
  // No per-lane addresses: the leading sector's lanes stand in, and the
  // group expects only itself.
  gids_backend_t::gids_bam_probe_group_t sector_only;
  b.account_gids_bam_probe_group_lanes(&sector_only, 0xffULL, 32);
  expect(sector_only.lane_mask, 0xffULL, "sector_mask_adopted");
  expect(sector_only.lanes, 8, "eight_lanes");
  expect(sector_only.expected_sectors, 1, "expects_itself");
  // No lanes at all: bytes / 4, then one.
  gids_backend_t::gids_bam_probe_group_t bytes_only;
  b.account_gids_bam_probe_group_lanes(&bytes_only, 0, 32);
  expect(bytes_only.lanes, 8, "bytes_over_four");
  gids_backend_t::gids_bam_probe_group_t nothing;
  b.account_gids_bam_probe_group_lanes(&nothing, 0, 0);
  expect(nothing.lanes, 1, "at_least_one");
  expect(b.m_gids_bam_warp_groups, 5, "five_groups");
  expect(b.m_gids_bam_warp_divergent_groups, 4, "four_divergent");
  // Wider than the warp: clamped.
  gids_backend_t::gids_bam_probe_group_t wide;
  wide.lane_mask = ~0ULL;
  b.account_gids_bam_probe_group_lanes(&wide, 0, 32);
  expect(wide.lanes, 32, "clamped_to_warp");
  expect(b.m_gids_bam_warp_coalesced_lanes, 31 + 3 + 7 + 7 + 0 + 31, "coalesced_total");
  if (!failures) std::printf("probe_grouping_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_bodies(self):
        source = (CORE / "gids_backend.cc").read_text()
        return function_body(source, "void gids_backend_t::account_gids_bam_probe_group_lanes(")

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_group_lane_accounting(self):
        with tempfile.TemporaryDirectory(prefix="gids-probe-grouping-") as temporary:
            harness = Path(temporary) / "probe_grouping_unit.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "probe_grouping_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("probe_grouping_unit: ok", result.stdout)


class CompiledPinBalanceTests(unittest.TestCase):
    """The shipped pin / group-release bodies (apply_gids_bam_page_pin,
    release_or_defer_gids_bam_page_pin, schedule_gids_bam_group_refcount_release_ready,
    schedule_gids_bam_pending_pin_release_ready, notify_warp_exit and the
    lookups they use) are compiled verbatim into a harness whose stand-in
    records REF_ACQUIRE (the probe sequence a non-pin-hit leader runs) and
    REF_RELEASE (schedule_gids_bam_refcount_release_ready) per page, then
    driven over a synthetic sequence with pin hits, a page switch and a warp
    exit while covered groups still drain.  REF_ACQUIRE must equal
    REF_RELEASE per page, the pending / pin / group tables must drain, and
    an instruction-less request must never touch a pin."""

    HARNESS = r"""
#include <cstddef>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>
struct mem_fetch {
  unsigned sid, wid, inst_uid;
  unsigned get_sid() const { return sid; }
  unsigned get_wid() const { return wid; }
  unsigned get_inst_uid() const { return inst_uid; }
};
struct gpu_stub {
  struct config_t { unsigned num_shader() const { return 4; } };
  config_t get_config() const { return config_t(); }
};
struct gids_backend_t {
  struct gids_control_event_t {};
  struct gids_cache_entry_t {
    unsigned long long storage_page = ~0ULL;
    unsigned refcount = 0;
    unsigned pin_refs = 0;
  };
  struct gids_transaction_t {
    unsigned cache_slot = ~0U;
    std::vector<std::pair<unsigned long long, unsigned long long> > pin_coverage;
  };
%(structs)s
  struct gids_global_cache_state_t {
    std::vector<gids_cache_entry_t> cache;
    std::map<unsigned long long, unsigned> tag_to_slot;
    std::map<std::pair<unsigned long long, unsigned long long>, gids_bam_probe_group_t> probe_groups;
    std::map<unsigned long long, gids_bam_page_pin_t> page_pins;
    unsigned long long pin_generation_next = 0;
    std::map<unsigned long long, gids_bam_pending_pin_release_t> pending_pin_releases;
  };
  // Knobs and state.
  bool m_gids_bam_page_pin = true;
  bool m_gids_bam_probe_group_warp_page = true;
  bool m_gids_bam_stat_atomics = true;
  bool m_gids_enabled = true;
  unsigned m_partition_id = 0;
  gpu_stub gpu_instance;
  gpu_stub *m_gpu = &gpu_instance;
  gids_global_cache_state_t global_instance;
  gids_global_cache_state_t *m_gids_global_cache = &global_instance;
  unsigned long long m_gids_virtual_warp_key_override = 0;
  std::map<const mem_fetch *, unsigned long long> m_gids_transaction_by_req;
  std::map<unsigned long long, gids_transaction_t> m_gids_transactions;
  // Counters the bodies touch.
  unsigned long long m_gids_bam_page_pin_hits = 0, m_gids_bam_page_pin_switches = 0,
      m_gids_bam_page_pin_exit_releases = 0, m_gids_bam_page_pin_release_deferrals = 0,
      m_gids_bam_page_pin_stale_hits = 0, m_gids_bam_page_pin_skipped_no_inst = 0,
      m_gids_bam_page_pin_deferred_releases = 0, m_gids_bam_stat_atomic_skipped_pinned = 0,
      m_gids_bam_probe_group_release_events = 0, m_gids_bam_probe_group_release_skips = 0,
      m_gids_bam_probe_group_followers = 0, m_gids_bam_probe_group_cross_partition_followers = 0,
      m_gids_bam_probe_group_max_sectors = 0, m_gids_bam_probe_groups_closed_by_count = 0,
      m_gids_bam_probe_groups_closed_by_warp_exit = 0;
  // Harness bookkeeping: RMWs per page and the warp key each release was charged to.
  std::map<unsigned long long, unsigned> acquires, releases;
  std::vector<unsigned long long> release_keys;
  unsigned long long now() const { return 1000; }
  bool owns_gids_global_cache() const { return true; }
  std::vector<gids_cache_entry_t> &gids_cache_state() { return m_gids_global_cache->cache; }
  const std::map<unsigned long long, unsigned> &gids_tag_to_slot_state() const { return m_gids_global_cache->tag_to_slot; }
  void acquire_gids_page_ref(unsigned slot) { m_gids_global_cache->cache[slot].refcount++; }
  void release_gids_page_ref(unsigned slot) { m_gids_global_cache->cache[slot].refcount--; }
  unsigned long long warp_key(const mem_fetch *data) const {
    if (m_gids_virtual_warp_key_override != 0) return m_gids_virtual_warp_key_override;
    return data ? ((static_cast<unsigned long long>(data->get_sid() %% 4 + 1) << 32) | data->get_wid()) : 0;
  }
  unsigned long long schedule_gids_bam_refcount_release_ready(
      unsigned long long dispatch_cycle, unsigned long long storage_page, unsigned queue_id,
      const mem_fetch *data = NULL, std::vector<gids_control_event_t *> *dependencies = NULL,
      unsigned release_slot = ~0U) {
    (void)queue_id; (void)dependencies;
    releases[storage_page]++;
    release_keys.push_back(warp_key(data));
    if (release_slot != ~0U) release_gids_page_ref(release_slot);
    return dispatch_cycle + 1;
  }
  // Shipped bodies.
  static unsigned long long gids_bam_probe_group_inst_uid(const mem_fetch *data);
  static bool gids_bam_request_has_warp(const mem_fetch *data);
  gids_bam_probe_group_t *find_gids_bam_probe_group(unsigned long long inst_uid, unsigned long long storage_page);
  void join_gids_bam_probe_group(gids_bam_probe_group_t *group, unsigned long long arrival_cycle);
  void retire_gids_bam_probe_group_if_done(unsigned long long inst_uid, unsigned long long storage_page);
  unsigned long long schedule_gids_bam_group_refcount_release_ready(
      unsigned long long dispatch_cycle, unsigned long long storage_page, unsigned queue_id, mem_fetch *data,
      std::vector<gids_control_event_t *> *dependencies, unsigned release_slot);
  gids_bam_page_pin_t *find_gids_bam_page_pin(const mem_fetch *data);
  bool gids_bam_page_pin_covers(const mem_fetch *data, unsigned long long storage_page);
  bool apply_gids_bam_page_pin(unsigned long long dispatch_cycle, mem_fetch *data, unsigned long long storage_page,
                               unsigned queue_id, gids_bam_probe_group_t *group);
  void take_gids_bam_page_pin_ref(const mem_fetch *data, unsigned long long storage_page, unsigned slot);
  unsigned long long schedule_gids_bam_page_pin_release_ready(unsigned long long dispatch_cycle,
                                                              gids_bam_page_pin_t *pin, const mem_fetch *data);
  bool release_or_defer_gids_bam_page_pin(unsigned long long dispatch_cycle, gids_bam_page_pin_t *pin,
                                          const mem_fetch *data);
  unsigned long long schedule_gids_bam_pending_pin_release_ready(
      unsigned long long dispatch_cycle, gids_bam_pending_pin_release_t *pending, mem_fetch *data,
      std::vector<gids_control_event_t *> *dependencies);
  void notify_warp_exit(unsigned sm_id, unsigned warp_id);
  void record_gids_bam_pin_coverage(const mem_fetch *data, unsigned long long storage_page,
                                    gids_bam_page_pin_t *pin);
  unsigned long long take_gids_bam_pin_coverage(const mem_fetch *data, unsigned long long storage_page);

  // Harness drivers mirroring push_gids' leader path (create_gids_bam_probe_group
  // without the instruction-derived fields) and a member's completion.  Under
  // `sector` grouping (m_gids_bam_probe_group_warp_page false) every sector
  // is a leader with its own transaction, as begin_gids_transaction creates.
  unsigned long long next_transaction = 0;
  void open_transaction(const mem_fetch *data, unsigned slot) {
    const unsigned long long id = ++next_transaction;
    m_gids_transaction_by_req[data] = id;
    m_gids_transactions[id].cache_slot = slot;
  }
  gids_bam_probe_group_t *lead(mem_fetch *data, unsigned long long page, unsigned expected, unsigned slot) {
    gids_bam_probe_group_t *group = NULL;
    if (!m_gids_transaction_by_req.count(data)) open_transaction(data, slot);
    if (m_gids_bam_probe_group_warp_page && data->get_inst_uid() != 0) {
      gids_bam_probe_group_t &g = m_gids_global_cache->probe_groups[std::make_pair(
          static_cast<unsigned long long>(data->get_inst_uid()), page)];
      g = gids_bam_probe_group_t();
      g.sm_id = data->get_sid(); g.warp_id = data->get_wid(); g.inst_uid = data->get_inst_uid();
      g.storage_page = page; g.expected_sectors = expected; g.sectors = 1; g.outstanding = 1;
      g.closed = g.sectors >= g.expected_sectors;
      group = &g;
    }
    const bool pin_hit = apply_gids_bam_page_pin(now(), data, page, 0, group);
    if (!pin_hit) acquires[page]++;  // schedule_gids_bam_cache_probe_ready's REF_ACQUIRE
    // The replay: the member's functional reference and the pin's own.
    acquire_gids_page_ref(slot);
    take_gids_bam_page_pin_ref(data, page, slot);
    return group;
  }
  void follow(mem_fetch *data, unsigned long long page, unsigned slot) {
    gids_bam_probe_group_t *group = find_gids_bam_probe_group(data->get_inst_uid(), page);
    join_gids_bam_probe_group(group, now());
    acquire_gids_page_ref(slot);
    take_gids_bam_page_pin_ref(data, page, slot);
  }
  void complete(mem_fetch *data, unsigned long long page, unsigned slot) {
    schedule_gids_bam_group_refcount_release_ready(now(), page, 0, data, NULL, slot);
  }
};
%(bodies)s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
%(main)s
"""

    MAIN_WARP_PAGE = r"""
int main() {
  const unsigned long long A = 100, B = 101, C = 102, D = 103;
  gids_backend_t b;
  b.m_gids_global_cache->cache.resize(4);
  for (unsigned s = 0; s < 4; ++s) {
    b.m_gids_global_cache->cache[s].storage_page = A + s;
    b.m_gids_global_cache->tag_to_slot[A + s] = s;
  }
  // Warp (SM 0, warp 1): instruction uids 1..3; a second warp (SM 1, warp 2): 4..5.
  mem_fetch i1 = {0, 1, 1}, i2 = {0, 1, 2}, i3 = {0, 1, 3}, j4 = {1, 2, 4}, j5 = {1, 2, 5};
  mem_fetch writeback = {~0U, ~0U, 0};

  // 1. inst 1 leads on A (two members expected): establishes the pin, one REF_ACQUIRE.
  gids_backend_t::gids_bam_probe_group_t *g1 = b.lead(&i1, A, 2, 0);
  expect(b.acquires[A], 1, "establishing_leader_acquires");
  expect(b.m_gids_global_cache->page_pins.size(), 1, "one_pin");
  expect(g1->pin_covered, 1, "establishing_group_pin_covered");
  expect(g1->pin_generation, 1, "generation_1");
  b.follow(&i1, A, 0);
  expect(g1->closed && g1->outstanding == 2, 1, "g1_closed_with_two_outstanding");
  // 2. inst 2 leads on A (two members expected, the second arrives late): a
  //    pin hit, no acquire, both statistics RMWs skipped.
  gids_backend_t::gids_bam_probe_group_t *g2 = b.lead(&i2, A, 2, 0);
  expect(b.acquires[A], 1, "pin_hit_does_not_acquire");
  expect(b.m_gids_bam_page_pin_hits, 1, "one_pin_hit");
  expect(g2->pin_hit && g2->pin_covered, 1, "hit_group_pin_covered");
  expect(b.m_gids_bam_stat_atomic_skipped_pinned, 1, "access_cnt_skipped_at_leader");
  // 3. One member of g1 completes while the pin covers A: deferral, no RMW.
  b.complete(&i1, A, 0);
  expect(b.releases[A], 0, "member_under_pin_releases_nothing");
  expect(b.m_gids_bam_page_pin_release_deferrals, 1, "one_deferral");
  // 4. inst 3 leads on B while g1 (1) and g2 (1) still drain: the switch is
  //    deferred to their last member instead of emitting a second RMW.
  gids_backend_t::gids_bam_probe_group_t *g3 = b.lead(&i3, B, 1, 1);
  expect(b.m_gids_bam_page_pin_switches, 1, "one_switch");
  expect(b.releases[A], 0, "switch_with_draining_groups_defers");
  expect(b.m_gids_bam_page_pin_deferred_releases, 1, "one_deferred_release");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 1, "one_pending_record");
  expect(b.m_gids_global_cache->pending_pin_releases[1].groups_outstanding, 2, "two_groups_outstanding");
  expect(g1->pin_release_pending && g2->pin_release_pending, 1, "both_groups_marked");
  expect(g3->pin_release_pending, 0, "new_group_not_marked");
  expect(b.acquires[B], 1, "new_page_acquires");
  expect(b.m_gids_global_cache->cache[0].pin_refs, 1, "pin_ref_travels_with_the_record");
  // 5. g2's leader completes: one group left, still no RMW; g2 has reported
  //    and stays open for its late member, which then completes as a plain
  //    pin-covered member (no second report, no RMW).
  b.complete(&i2, A, 0);
  expect(b.releases[A], 0, "not_the_last_group_yet");
  expect(b.m_gids_global_cache->pending_pin_releases[1].groups_outstanding, 1, "one_group_outstanding");
  expect(g2->pin_release_pending, 0, "reported_group_unmarked");
  expect(b.m_gids_global_cache->probe_groups.count(std::make_pair(2ULL, A)), 1, "g2_still_open");
  b.follow(&i2, A, 0);
  b.complete(&i2, A, 0);
  expect(b.releases[A], 0, "late_member_releases_nothing");
  expect(b.m_gids_global_cache->pending_pin_releases[1].groups_outstanding, 1, "late_member_does_not_report");
  expect(b.m_gids_global_cache->probe_groups.count(std::make_pair(2ULL, A)), 0, "g2_retired_after_late_member");
  // 6. g1's last member completes: the single deferred REF_RELEASE for A.
  b.complete(&i1, A, 0);
  expect(b.releases[A], 1, "single_deferred_release");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 0, "pending_record_drained");
  expect(b.m_gids_global_cache->cache[0].pin_refs, 0, "pin_ref_dropped_with_the_rmw");
  expect(b.m_gids_global_cache->cache[0].refcount, 0, "slot_0_refs_balanced");
  expect(b.m_gids_bam_probe_group_release_events, 1, "deferred_release_counted_as_group_release");
  expect(b.m_gids_global_cache->probe_groups.count(std::make_pair(1ULL, A)) +
         b.m_gids_global_cache->probe_groups.count(std::make_pair(2ULL, A)), 0, "groups_on_A_retired");
  // 7. The warp exits while g3 (on B) still drains: deferred again; then g3 completes.
  b.notify_warp_exit(0, 1);
  expect(b.m_gids_bam_page_pin_exit_releases, 1, "one_exit_release");
  expect(b.releases[B], 0, "exit_with_draining_group_defers");
  expect(b.m_gids_global_cache->page_pins.size(), 0, "pin_erased_at_exit");
  expect(b.m_gids_bam_probe_groups_closed_by_warp_exit, 0, "g3_was_closed_by_count");
  b.complete(&i3, B, 1);
  expect(b.releases[B], 1, "single_release_for_B");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 0, "no_pending_after_exit_drain");
  expect(b.m_gids_global_cache->probe_groups.size(), 0, "all_groups_retired");
  expect(b.m_gids_global_cache->cache[1].refcount + b.m_gids_global_cache->cache[1].pin_refs, 0, "slot_1_refs_balanced");

  // 8. Second warp: switch and exit with nothing draining emit the RMW at once
  //    (historical path), charged to the pinning warp's key.
  b.lead(&j4, C, 1, 2);
  b.complete(&j4, C, 2);
  b.lead(&j5, D, 1, 3);
  expect(b.releases[C], 1, "immediate_switch_release");
  expect(b.m_gids_bam_page_pin_deferred_releases, 2, "no_new_deferral");
  expect(b.release_keys.back(), (static_cast<unsigned long long>(1 % 4 + 1) << 32) | 2, "switch_release_charged_to_pinning_warp");
  b.complete(&j5, D, 3);
  b.notify_warp_exit(1, 2);
  expect(b.releases[D], 1, "immediate_exit_release");
  // 9. An L2 write-back (sid/wid -1, no instruction) consults no pin.
  const size_t pins_before = b.m_gids_global_cache->page_pins.size();
  expect(b.apply_gids_bam_page_pin(b.now(), &writeback, A, 0, NULL), 0, "writeback_no_pin_hit");
  expect(b.m_gids_global_cache->page_pins.size(), pins_before, "writeback_creates_no_phantom_pin");
  expect(b.m_gids_bam_page_pin_skipped_no_inst, 1, "writeback_skip_counted");
  expect(b.gids_bam_page_pin_covers(&writeback, A), 0, "writeback_not_covered");
  b.take_gids_bam_page_pin_ref(&writeback, A, 0);
  expect(b.m_gids_global_cache->cache[0].pin_refs, 0, "writeback_takes_no_pin_ref");
  expect(b.find_gids_bam_page_pin(&writeback) == NULL, 1, "writeback_finds_no_pin");
  // Balance: every REF_ACQUIRE has exactly one REF_RELEASE, per page.
  for (unsigned long long page = A; page <= D; ++page) {
    expect(b.releases[page], b.acquires[page], "acquire_release_balance");
    expect(b.acquires[page], 1, "one_acquire_per_page");
  }
  expect(b.m_gids_global_cache->page_pins.size(), 0, "pins_drained");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 0, "pending_drained");
  expect(b.m_gids_global_cache->probe_groups.size(), 0, "groups_drained");
  for (unsigned s = 0; s < 4; ++s) {
    expect(b.m_gids_global_cache->cache[s].refcount, 0, "slot_refcount_zero");
    expect(b.m_gids_global_cache->cache[s].pin_refs, 0, "slot_pin_refs_zero");
  }
  if (!failures) std::printf("pin_balance_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    # GIDS_BAM_PROBE_GROUPING=sector + GIDS_BAM_PAGE_PIN=1: eight sectors of
    # one warp on page A (the 256-byte warp span at 32-byte sectors), a pin
    # switch to B while five of them are still completing, then the exit.
    # The M2 fix-round runtime emitted the pin's release at the switch AND one
    # per completing sector no longer finding the pin on its page (8 acquires
    # vs 13 releases); each sector must instead settle against the pin
    # instance that covered it.
    MAIN_SECTOR = r"""
int main() {
  const unsigned long long A = 100, B = 101, C = 102;
  gids_backend_t b;
  b.m_gids_bam_probe_group_warp_page = false;
  b.m_gids_global_cache->cache.resize(3);
  for (unsigned s = 0; s < 3; ++s) {
    b.m_gids_global_cache->cache[s].storage_page = A + s;
    b.m_gids_global_cache->tag_to_slot[A + s] = s;
  }
  // Warp (SM 0, warp 1): eight sectors of one instruction on A, two on B.
  mem_fetch a[8], bb[2];
  for (unsigned i = 0; i < 8; ++i) a[i] = {0, 1, 10};
  for (unsigned i = 0; i < 2; ++i) bb[i] = {0, 1, 11};
  // Second warp (SM 1, warp 2) on C.
  mem_fetch c1 = {1, 2, 20};

  // 1. The first sector establishes the pin (one REF_ACQUIRE); the other
  //    seven are pin hits; every sector is counted outstanding on the pin.
  for (unsigned i = 0; i < 8; ++i) expect(b.lead(&a[i], A, 1, 0) == NULL, 1, "sector_has_no_group");
  expect(b.acquires[A], 1, "one_acquire_for_eight_sectors");
  expect(b.m_gids_bam_page_pin_hits, 7, "seven_pin_hits");
  expect(b.m_gids_global_cache->page_pins.size(), 1, "one_pin");
  gids_backend_t::gids_bam_page_pin_t *pin = b.find_gids_bam_page_pin(&a[0]);
  expect(pin != NULL, 1, "pin_found");
  expect(pin->covered_outstanding, 8, "eight_sectors_covered");
  expect(pin->generation, 1, "generation_1");
  expect(b.m_gids_transactions.size(), 8, "eight_transactions");
  expect(b.m_gids_transactions[1].pin_coverage.size(), 1, "coverage_recorded");
  expect(b.m_gids_global_cache->cache[0].pin_refs, 1, "pin_ref_taken");
  // 2. Three sectors complete under the live pin: absorbed, no RMW.
  for (unsigned i = 0; i < 3; ++i) b.complete(&a[i], A, 0);
  expect(b.releases[A], 0, "live_pin_absorbs");
  expect(b.m_gids_bam_page_pin_release_deferrals, 3, "three_deferrals");
  expect(pin->covered_outstanding, 5, "five_still_covered");
  // 3. The warp moves to B with five sectors of A outstanding: the pin's
  //    release is deferred to the last of them, its slot reference travels.
  b.lead(&bb[0], B, 1, 1);
  expect(b.m_gids_bam_page_pin_switches, 1, "one_switch");
  expect(b.releases[A], 0, "switch_with_outstanding_sectors_defers");
  expect(b.m_gids_bam_page_pin_deferred_releases, 1, "one_deferred_release");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 1, "one_pending_record");
  expect(b.m_gids_global_cache->pending_pin_releases[1].groups_outstanding, 5, "five_sectors_pending");
  expect(b.m_gids_global_cache->cache[0].pin_refs, 1, "pin_ref_travels");
  expect(b.acquires[B], 1, "new_page_acquires");
  pin = b.find_gids_bam_page_pin(&bb[0]);
  expect(pin->generation, 2, "generation_2");
  expect(pin->covered_outstanding, 1, "new_pin_covers_its_sector");
  // 4. Four of the five outstanding sectors complete: they no longer find
  //    the pin on A and must NOT release; the record counts them down.
  for (unsigned i = 3; i < 7; ++i) b.complete(&a[i], A, 0);
  expect(b.releases[A], 0, "moved_pin_sectors_release_nothing");
  expect(b.m_gids_global_cache->pending_pin_releases[1].groups_outstanding, 1, "one_sector_pending");
  expect(b.m_gids_bam_page_pin_release_deferrals, 7, "seven_deferrals");
  // 5. The last sector of A emits the single deferred REF_RELEASE.
  b.complete(&a[7], A, 0);
  expect(b.releases[A], 1, "single_deferred_release");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 0, "pending_drained");
  expect(b.m_gids_global_cache->cache[0].pin_refs, 0, "pin_ref_dropped_with_the_rmw");
  expect(b.m_gids_global_cache->cache[0].refcount, 0, "slot_0_refs_balanced");
  expect(b.m_gids_bam_probe_group_release_events, 1, "deferred_release_counted");
  // 6. B: a pin hit, both sectors complete under the live pin, then the exit
  //    releases immediately (nothing outstanding).
  b.lead(&bb[1], B, 1, 1);
  expect(b.m_gids_bam_page_pin_hits, 8, "eight_pin_hits");
  b.complete(&bb[0], B, 1);
  b.complete(&bb[1], B, 1);
  expect(pin->covered_outstanding, 0, "b_sectors_drained");
  b.notify_warp_exit(0, 1);
  expect(b.m_gids_bam_page_pin_exit_releases, 1, "one_exit_release");
  expect(b.releases[B], 1, "immediate_exit_release");
  expect(b.m_gids_global_cache->page_pins.size(), 0, "pin_erased_at_exit");
  expect(b.m_gids_bam_page_pin_deferred_releases, 1, "no_new_deferral_at_exit");
  // 7. Second warp: exit while its only sector is outstanding defers to it.
  b.lead(&c1, C, 1, 2);
  b.notify_warp_exit(1, 2);
  expect(b.releases[C], 0, "exit_with_outstanding_sector_defers");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 1, "exit_pending_record");
  b.complete(&c1, C, 2);
  expect(b.releases[C], 1, "single_release_after_exit");
  // 8. An L2 write-back (no warp) on A: no coverage, historical release.
  mem_fetch writeback = {~0U, ~0U, 0};
  b.open_transaction(&writeback, 0);
  b.acquire_gids_page_ref(0);
  b.acquires[A]++;  // its own probe sequence's REF_ACQUIRE
  expect(b.apply_gids_bam_page_pin(b.now(), &writeback, A, 0, NULL), 0, "writeback_no_pin");
  expect(b.take_gids_bam_pin_coverage(&writeback, A), 0, "writeback_uncovered");
  b.complete(&writeback, A, 0);
  expect(b.releases[A], 2, "writeback_releases_itself");
  // Balance: every REF_ACQUIRE has exactly one REF_RELEASE, per page.
  for (unsigned long long page = A; page <= C; ++page) {
    expect(b.releases[page], b.acquires[page], "acquire_release_balance");
  }
  expect(b.m_gids_global_cache->page_pins.size(), 0, "pins_drained");
  expect(b.m_gids_global_cache->pending_pin_releases.size(), 0, "pending_drained_final");
  expect(b.m_gids_global_cache->probe_groups.size(), 0, "no_groups_under_sector");
  for (unsigned s = 0; s < 3; ++s) {
    expect(b.m_gids_global_cache->cache[s].refcount, 0, "slot_refcount_zero");
    expect(b.m_gids_global_cache->cache[s].pin_refs, 0, "slot_pin_refs_zero");
  }
  unsigned long long coverage_left = 0;
  for (const auto &tx : b.m_gids_transactions) coverage_left += tx.second.pin_coverage.size();
  expect(coverage_left, 0, "coverage_records_consumed");
  if (!failures) std::printf("sector_pin_balance_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    SHIPPED_BODIES = (
        "unsigned long long gids_backend_t::gids_bam_probe_group_inst_uid(",
        "bool gids_backend_t::gids_bam_request_has_warp(",
        "gids_backend_t::gids_bam_probe_group_t *\ngids_backend_t::find_gids_bam_probe_group(",
        "void gids_backend_t::join_gids_bam_probe_group(",
        "void gids_backend_t::retire_gids_bam_probe_group_if_done(",
        "unsigned long long\ngids_backend_t::schedule_gids_bam_group_refcount_release_ready(",
        "gids_backend_t::gids_bam_page_pin_t *gids_backend_t::find_gids_bam_page_pin(",
        "bool gids_backend_t::gids_bam_page_pin_covers(",
        "bool gids_backend_t::apply_gids_bam_page_pin(",
        "void gids_backend_t::take_gids_bam_page_pin_ref(",
        "unsigned long long gids_backend_t::schedule_gids_bam_page_pin_release_ready(",
        "bool gids_backend_t::release_or_defer_gids_bam_page_pin(",
        "unsigned long long gids_backend_t::schedule_gids_bam_pending_pin_release_ready(",
        "void gids_backend_t::notify_warp_exit(unsigned sm_id, unsigned warp_id) {",
        "void gids_backend_t::record_gids_bam_pin_coverage(",
        "unsigned long long gids_backend_t::take_gids_bam_pin_coverage(",
    )

    def harness_source(self, main: str) -> str:
        source = (CORE / "gids_backend.cc").read_text()
        header = (CORE / "gids_backend.h").read_text()
        structs = "".join(
            "  struct %s {%s\n  };\n" % (name, between(header, "  struct %s {" % name, "\n  };\n"))
            for name in ("gids_bam_probe_group_t", "gids_bam_page_pin_t", "gids_bam_pending_pin_release_t"))
        bodies = "\n".join(function_body(source, signature) for signature in self.SHIPPED_BODIES)
        return self.HARNESS % {"structs": structs, "bodies": bodies, "main": main}

    def run_harness(self, name: str, main: str, banner: str) -> None:
        with tempfile.TemporaryDirectory(prefix="gids-pin-balance-") as temporary:
            harness = Path(temporary) / f"{name}.cc"
            harness.write_text(self.harness_source(main))
            binary = Path(temporary) / name
            build = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                                    str(harness), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn(banner, result.stdout)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_pin_event_balance(self):
        self.run_harness("pin_balance_unit", self.MAIN_WARP_PAGE, "pin_balance_unit: ok")

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_sector_grouping_pin_event_balance(self):
        self.run_harness("sector_pin_balance_unit", self.MAIN_SECTOR, "sector_pin_balance_unit: ok")


GROUPING_LINE = ("GIDS BaM probe grouping partition {p}: probe_grouping={grouping} page_pin_enabled={pin} "
                 "probe_groups_led={led} probe_group_followers={followers} "
                 "probe_group_cross_partition_followers={cross} probe_group_max_sectors={max_sectors} "
                 "probe_group_follower_wait_cycles={wait} probe_group_release_events={releases} "
                 "probe_group_release_skips={skips} probe_groups_open={open} "
                 "probe_groups_closed_by_count={closed_count} probe_groups_closed_by_warp_exit={closed_exit} "
                 "page_pin_hits={pin_hits} "
                 "page_pin_switches={switches} page_pin_exit_releases={exits} "
                 "page_pin_release_deferrals={deferrals} page_pin_stale_hits={stale} "
                 "page_pinned_evictions_blocked={blocked} page_pins_live={pins} "
                 "page_pin_skipped_no_inst={no_inst} page_pin_deferred_releases={deferred} "
                 "page_pin_releases_pending={pending}\n")
PARTITION_LINE = ("GIDS backend partition {p}: enabled=1 accesses={accesses} hits={hits} misses=1 "
                  "cache_probes={accesses} busy_waits=2 metadata_requests={probes} "
                  "bam_refcount_acquires={probes} bam_refcount_releases={probes} bam_state_fetch_adds={probes} "
                  "bam_tlb_lookups={probes} bam_metadata_atomic_ops={atomics} bam_metadata_atomic_bytes={abytes} "
                  "bam_warp_groups={groups} bam_warp_leaders={groups} bam_warp_coalesced_lanes={coalesced} "
                  "bam_warp_divergent_groups={divergent} uop_match_page={match} uop_cache_probe={probes} "
                  "uop_ref_acquire={probes} uop_ref_release={probes} control_memory_requests={control} "
                  "control_memory_write_requests=10 control_memory_bytes=1000 control_native_completions={control} "
                  "cache_slot_ref_acquires={accesses} cache_slot_ref_releases={accesses} evictions=0 "
                  "bam_victim_refcount_blocked=0 stall_cycles=0 max_stall_cycles=0\n")


def fixture_stdout(on: bool, pin: bool = False, kernels: int = 2, sectors_per_group: int = 8) -> str:
    """Two partitions, `kernels` kernel-end statistics blocks; the last block
    wins.  Each partition sees 4 groups of `sectors_per_group` sectors per
    kernel, all 32-lane coalesced reads of 8-byte elements."""
    text = ""
    for k in range(1, kernels + 1):
        for p in range(2):
            groups = 4 * k
            accesses = groups * sectors_per_group
            probes = groups if on else accesses
            lanes_per_probe = 32 if on else 32 // sectors_per_group
            text += PARTITION_LINE.format(
                p=p, accesses=accesses, hits=accesses - 3, probes=probes, atomics=3 * probes,
                abytes=12 * probes, groups=probes, coalesced=probes * (lanes_per_probe - 1),
                divergent=0 if on else probes, match=probes if on else accesses, control=6 * probes + 8)
            text += GROUPING_LINE.format(
                p=p, grouping="warp_page" if on else "sector", pin=1 if pin else 0,
                led=groups if on else 0, followers=(accesses - groups) if on else 0, cross=0,
                max_sectors=sectors_per_group if on else 0, wait=(100 + p) * groups if on else 0,
                releases=0 if pin else (groups if on else 0), skips=0 if pin else ((accesses - groups) if on else 0),
                open=0, closed_count=(groups - 1) if on else 0, closed_exit=1 if on else 0,
                pin_hits=(groups - 1) if pin else 0, switches=0, exits=1 if pin else 0,
                deferrals=accesses if pin else 0, stale=0, blocked=2 * k if pin else 0, pins=0,
                no_inst=p if pin else 0, deferred=1 if pin else 0, pending=0)
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_value_per_partition_totals_and_global_fields(self):
        stats = pg.parse_grouping_stats(fixture_stdout(True))
        self.assertEqual(set(stats["partitions"]), {0, 1})
        self.assertEqual(stats["partitions"][1]["grouping"], "warp_page")
        self.assertEqual(stats["partitions"][1]["groups_led"], 8)  # last block: 4 x 2 groups
        self.assertEqual(stats["totals"]["groups_led"], 16)
        self.assertEqual(stats["totals"]["followers"], 2 * (64 - 8))
        self.assertEqual(stats["totals"]["max_sectors"], 8)
        self.assertEqual(stats["totals"]["follower_wait_cycles"], 100 * 8 + 101 * 8)
        self.assertEqual(stats["totals"]["release_events"], 16)
        self.assertEqual(stats["totals"]["release_skips"], 2 * 56)
        self.assertEqual((stats["totals"]["groups_open"], stats["totals"]["pins_live"],
                          stats["totals"]["pin_releases_pending"]), (0, 0, 0))
        self.assertEqual(stats["totals"]["groups_closed_by_count"], 2 * 7)
        self.assertEqual(stats["totals"]["groups_closed_by_warp_exit"], 2)

    def test_default_run_reports_sector_grouping_and_zero_counters(self):
        stats = pg.parse_grouping_stats(fixture_stdout(False))
        self.assertEqual({fields["grouping"] for fields in stats["partitions"].values()}, {"sector"})
        self.assertEqual({fields["pin_enabled"] for fields in stats["partitions"].values()}, {0})
        self.assertEqual({name: value for name, value in stats["totals"].items() if value},
                         {})

    def test_pin_counters(self):
        stats = pg.parse_grouping_stats(fixture_stdout(True, pin=True))
        self.assertEqual({fields["pin_enabled"] for fields in stats["partitions"].values()}, {1})
        self.assertEqual(stats["totals"]["pin_hits"], 2 * 7)
        self.assertEqual(stats["totals"]["pin_exit_releases"], 2)
        self.assertEqual(stats["totals"]["pin_release_deferrals"], 2 * 64)
        self.assertEqual(stats["totals"]["pinned_evictions_blocked"], 2 * 4)
        self.assertEqual((stats["totals"]["release_events"], stats["totals"]["release_skips"]), (0, 0))
        self.assertEqual(stats["totals"]["pin_skipped_no_inst"], 1)  # partition 1 only
        self.assertEqual(stats["totals"]["pin_deferred_releases"], 2)
        self.assertEqual(stats["totals"]["pin_releases_pending"], 0)

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = pg.parse_grouping_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats["partitions"], {})
        self.assertEqual(stats["totals"], {name: 0 for name in (*pg.SUMMED_FIELDS, *pg.MAXED_FIELDS,
                                                                *pg.GLOBAL_FIELDS)})
        self.assertEqual(pg.parse_contention_stats(""), {})

    def test_contention_reduction_and_coalescing_summary(self):
        off = pg.parse_contention_stats(fixture_stdout(False))
        on = pg.parse_contention_stats(fixture_stdout(True))
        self.assertEqual(off["bam_tlb_lookups"], 2 * 64)
        self.assertEqual(on["bam_tlb_lookups"], 2 * 8)
        self.assertEqual(off["uop_match_page"], 2 * 64)
        self.assertEqual(on["uop_match_page"], 2 * 8)
        self.assertEqual((off["accesses"], on["accesses"]), (128, 128))
        self.assertEqual(pg.coalescing_summary(off), {"warp_groups": 128, "lanes_per_group": 4.0,
                                                      "divergent_share": 1.0})
        self.assertEqual(pg.coalescing_summary(on), {"warp_groups": 16, "lanes_per_group": 32.0,
                                                     "divergent_share": 0.0})
        self.assertEqual(pg.coalescing_summary({}), {"warp_groups": 0, "lanes_per_group": None,
                                                     "divergent_share": None})

    def test_compare_runs_reports_the_knob_echo_ratios_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-probe-grouping-") as temporary:
            root = Path(temporary)
            for name, on, cycles in (("off", False, 1000), ("on", True, 700)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(on))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_misses\n"
                    f"bam_pattern,{cycles},128,2\n")
            report = pg.compare_runs(root / "off", root / "on")
        self.assertEqual(report["knobs"], ["GIDS_BAM_PROBE_GROUPING", "GIDS_BAM_PAGE_PIN"])
        self.assertEqual((report["off"]["probe_grouping"], report["on"]["probe_grouping"]), ("sector", "warp_page"))
        self.assertEqual((report["off"]["page_pin_enabled"], report["on"]["page_pin_enabled"]), (False, False))
        self.assertEqual(report["tot_sim_cycles_delta"], -300)
        self.assertEqual(report["probe_groups_led_on"], 16)
        self.assertEqual(report["sectors_per_group_on"], 8.0)
        self.assertEqual(report["off_over_on_ratios"]["bam_tlb_lookups"], 8.0)
        self.assertEqual(report["off_over_on_ratios"]["bam_warp_groups"], 8.0)
        self.assertEqual(report["contention_delta"]["bam_warp_divergent_groups"], -128)
        self.assertEqual(report["contention_delta"]["accesses"], 0)
        self.assertEqual(report["contention_delta"]["bam_warp_coalesced_lanes"], 16 * 31 - 128 * 3)

    def test_parser_regex_matches_the_printed_shape_exactly(self):
        printed = ("GIDS BaM probe grouping partition 15: probe_grouping=warp_page page_pin_enabled=1 "
                   "probe_groups_led=44 probe_group_followers=308 probe_group_cross_partition_followers=0 "
                   "probe_group_max_sectors=8 probe_group_follower_wait_cycles=308 "
                   "probe_group_release_events=0 probe_group_release_skips=0 probe_groups_open=0 "
                   "probe_groups_closed_by_count=44 probe_groups_closed_by_warp_exit=0 "
                   "page_pin_hits=44 page_pin_switches=0 page_pin_exit_releases=0 "
                   "page_pin_release_deferrals=352 page_pin_stale_hits=0 page_pinned_evictions_blocked=0 "
                   "page_pins_live=0 page_pin_skipped_no_inst=0 page_pin_deferred_releases=0 "
                   "page_pin_releases_pending=0")
        match = pg.GROUPING_RE.match(printed)
        self.assertIsNotNone(match)
        self.assertEqual((match.group("partition"), match.group("grouping"), match.group("followers")),
                         ("15", "warp_page", "308"))
        self.assertEqual((match.group("groups_closed_by_count"), match.group("pin_releases_pending")), ("44", "0"))
        self.assertIsNone(pg.GROUPING_RE.match(printed + " extra=1"))
        # The pre-M2-review shape (no closed_by / skipped / deferred / pending fields) no longer matches.
        self.assertIsNone(pg.GROUPING_RE.match(printed.replace(
            "probe_groups_closed_by_count=44 probe_groups_closed_by_warp_exit=0 ", "").rsplit(" ", 3)[0]))
        self.assertIsNone(pg.GROUPING_RE.match(printed.replace("page_pin_enabled=1", "page_pin_enabled=2")))
        self.assertEqual(pg.SECTOR_BYTES, 32)


if __name__ == "__main__":
    unittest.main()
