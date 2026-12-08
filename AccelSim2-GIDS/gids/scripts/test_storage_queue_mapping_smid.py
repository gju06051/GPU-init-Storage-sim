#!/usr/bin/env python3
"""GIDS_STORAGE_QUEUE_MAPPING=bam_smid: compiled arithmetic unit on the shipped
gids_queue_for_page() body, source-wiring contracts (env name and default,
strict parsing, every mem_fetch-carrying call site passes its request, the
direct raw path's bam_sm_mod untouched, statistics keys) and the stdout
parser used to compare an off/on pair of runs.

The simulator-level behaviour (queue histogram and tail-lock counters moving
under the BaM pattern benchmark) is the M2 demo under
results/bam_compat_m2_20260915/bam_smid/demo; these tests pin what that run
cannot see: the exact queue arithmetic for multi-SSD layouts, the fallback
rule, and that the default path never consults the mem_fetch.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import queue_mapping_stats as qm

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
    def test_env_name_default_and_accepted_values(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn('env_str("GIDS_STORAGE_QUEUE_MAPPING", "page_hash")', source)
        self.assertEqual(qm.ENV_NAME, "GIDS_STORAGE_QUEUE_MAPPING")
        self.assertEqual(qm.ENV_DEFAULT, "page_hash")
        block = between(source, "  // bam_smid reproduces BaM's `get_smid() % n_qps` SQ choice per SSD;",
                        'if (m_gids_storage_data_mapping != "replicated"')
        for value in qm.ENV_VALUES:
            self.assertIn(f'm_gids_storage_queue_mapping != "{value}"', block)
        self.assertIn('"Unsupported GIDS_STORAGE_QUEUE_MAPPING=%s; use page_hash, "', block)
        self.assertIn("abort();", block)
        self.assertIn("fprintf(stderr,", block)
        # The old silent fallback to page_hash is gone.
        self.assertNotIn("Unknown GIDS_STORAGE_QUEUE_MAPPING", source)
        self.assertNotIn('m_gids_storage_queue_mapping = "page_hash";', source)

    def test_header_signature_defaults_keep_callers_without_a_request_valid(self):
        header = (CORE / "gids_backend.h").read_text()
        self.assertIn("unsigned gids_queue_for_page(unsigned long long storage_page,\n"
                      "                               const mem_fetch *data = NULL,\n"
                      "                               unsigned sm_override = ~0U) const;", header)
        self.assertIn("unsigned gids_ssd_for_storage_page(unsigned long long storage_page,\n"
                      "                                     unsigned long long *local_page) const;", header)
        self.assertIn("mutable unsigned long long m_gids_queue_mapping_smid_choices;", header)
        self.assertIn("mutable unsigned long long m_gids_queue_mapping_smid_fallbacks;", header)
        self.assertIn("std::vector<unsigned long long> m_gids_queue_requests_by_queue;", header)
        comment = between(header, "// Storage-queue choice for one page under GIDS_STORAGE_QUEUE_MAPPING.",
                          "unsigned gids_queue_for_page(")
        self.assertIn("page_hash (default)", comment)
        self.assertIn("bam_smid: the same SSD, then", comment)
        self.assertIn("gids_queue_mapping_smid_fallbacks", comment)
        self.assertIn("Default behaviour ignores `data`", comment)

    def test_constructor_initialises_counters_and_bounds_the_histogram(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn("m_gids_queue_mapping_smid_choices(0),", source)
        self.assertIn("m_gids_queue_mapping_smid_fallbacks(0),", source)
        self.assertIn("m_gids_queue_requests_by_queue(),", source)
        self.assertIn("m_gids_queue_requests_by_queue.assign(std::min(m_gids_num_queues, 64U), 0);", source)
        self.assertEqual(qm.HISTOGRAM_QUEUE_BOUND, 64)


class MappingBodyContractTests(unittest.TestCase):
    def body(self):
        source = (CORE / "gids_backend.cc").read_text()
        return function_body(source, "unsigned gids_backend_t::gids_queue_for_page(unsigned long long storage_page,")

    def test_bam_smid_branch_uses_sm_id_modulo_the_ssd_local_queue_count(self):
        body = self.body()
        branch = between(body, 'if (m_gids_storage_queue_mapping == "bam_smid") {',
                         'if (m_gids_storage_queue_mapping == "ssd_data_mapping") {')
        self.assertIn("gids_ssd_for_storage_page(storage_page, &local_page)", branch)
        self.assertIn("gids_queue_count_for_ssd(controller)", branch)
        self.assertIn("sm_override != ~0U ? sm_override : (data ? data->get_sid() : ~0U)", branch)
        self.assertIn("return gids_queue_base_for_ssd(controller) + sm_id % local_queue_count;", branch)
        self.assertIn("m_gids_queue_mapping_smid_choices++;", branch)
        fallback = between(branch, "if (sm_id == ~0U) {", "\n    }\n")
        self.assertIn("m_gids_queue_mapping_smid_fallbacks++;", fallback)
        self.assertIn("static_cast<unsigned>(local_page % local_queue_count)", fallback)
        # BaM provenance and the explicit non-goal (per-miss controller round robin).
        self.assertIn("page_cache.h:1341/1274", branch)
        self.assertIn("ctrl_counter->fetch_add(1) % n_ctrls", branch)
        self.assertIn("not\n    // reproduced here (separate knob)", branch)
        self.assertIn("page_cache.h:610/617", branch)

    def test_default_and_ssd_data_mapping_branches_never_read_the_request(self):
        body = self.body()
        tail = body.split('if (m_gids_storage_queue_mapping == "ssd_data_mapping") {', 1)[1]
        self.assertNotIn("data", tail)
        self.assertNotIn("sm_override", tail)
        self.assertIn("return static_cast<unsigned>(storage_page % m_gids_num_queues);", tail)
        # The default path is reached only after both string tests fail.
        self.assertLess(body.index('== "bam_smid"'), body.index('== "ssd_data_mapping"'))
        self.assertLess(body.index('== "ssd_data_mapping"'), body.index("storage_page % m_gids_num_queues"))

    def test_ssd_for_storage_page_keeps_the_three_data_mapping_rules(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "unsigned gids_backend_t::gids_ssd_for_storage_page(")
        self.assertIn('if (m_gids_storage_data_mapping == "striped") {', body)
        self.assertIn("controller = static_cast<unsigned>(storage_page % controller_count);\n"
                      "    local = storage_page / controller_count;", body)
        self.assertIn("} else if (m_gids_storage_pages_per_ssd > 0) {", body)
        self.assertIn("(storage_page / m_gids_storage_pages_per_ssd) % controller_count", body)
        self.assertIn("local = storage_page % m_gids_storage_pages_per_ssd;", body)
        self.assertIn("controller_count = std::min(controller_count, m_gids_num_queues);", body)


class CallSiteWiringTests(unittest.TestCase):
    def test_ctrl_round_robin_keeps_the_sm_rule_inside_the_chosen_ssd(self):
        # GIDS_BAM_CTRL_ROUND_ROBIN re-maps a bam_smid queue to another SSD:
        # the queue must be `sm % that SSD's n_qps` (BaM page_cache.h:1341
        # after :1152), recomputed from the requester, never the home SSD's
        # local index wrapped into the target group (they differ when the
        # queue pairs split unevenly across SSDs).
        source = (CORE / "gids_backend.cc").read_text()
        body = function_body(source, "unsigned gids_backend_t::gids_bam_ctrl_round_robin_queue(")
        self.assertIn("const mem_fetch *data) const {", body)
        smid = between(body, 'if (m_gids_storage_queue_mapping == "bam_smid") {', "\n  }\n")
        self.assertIn("const unsigned sm_id = data ? data->get_sid() : ~0U;", smid)
        self.assertIn("if (sm_id != ~0U) {\n"
                      "      return gids_queue_base_for_ssd(controller) + sm_id % local_queue_count;\n    }", smid)
        # Both fill paths hand the requester over (the direct miss and the
        # fill read behind a dirty victim's write-back).
        self.assertEqual(source.count("gids_bam_ctrl_round_robin_queue(\n"
                                      "        queue_id, m_gids_global_cache->ctrl_counter_next, data);"), 1)
        self.assertEqual(source.count("gids_bam_ctrl_round_robin_queue(\n"
                                      "        queue_id, m_gids_global_cache->ctrl_counter_next, event->poll_owner);"), 1)
        self.assertEqual(source.count("gids_bam_ctrl_round_robin_queue("), 3)  # definition + 2 callers

    def test_every_request_carrying_call_site_passes_its_mem_fetch(self):
        source = (CORE / "gids_backend.cc").read_text()
        calls = re.findall(r"gids_queue_for_page\(([^;]*?)\)\)?;", source)
        # No remaining single-argument call: each site names the request it has.
        bare = [call for call in calls if "," not in call]
        self.assertEqual(bare, [], bare)
        full = function_body(source, "bool gids_backend_t::full(const mem_fetch *data) const {")
        self.assertIn(": gids_queue_for_page(storage_page, data);", full)
        chunks = function_body(source, "gids_backend_t::gids_request_chunks(const mem_fetch *data) const {")
        self.assertEqual(chunks.count("gids_queue_for_page(first_storage_page, data)"), 1)
        self.assertEqual(chunks.count("gids_queue_for_page(storage_page, data)"), 1)
        replay = function_body(source, "void gids_backend_t::schedule_gids_cache_slot_replay(")
        self.assertIn("event->queue_id = gids_queue_for_page(storage_page, data);", replay)
        peek = function_body(source, "unsigned gids_backend_t::gids_direct_io_queue_for_request_peek(")
        self.assertIn("return gids_queue_for_page(storage_page, data, sm_override);", peek)

    def test_dirty_victim_writeback_follows_the_evicting_requester(self):
        source = (CORE / "gids_backend.cc").read_text()
        victim = between(source, "  unsigned victim_queue_id = queue_id;\n\n  if (dirty_victim) {", "bool victim_storage_queue_full")
        self.assertIn("victim_queue_id = gids_queue_for_page(victim_page, data);", victim)
        self.assertIn("page_cache.h:610/617", victim)

    def test_direct_raw_bam_sm_mod_policy_is_unchanged(self):
        source = (CORE / "gids_backend.cc").read_text()
        peek = function_body(source, "unsigned gids_backend_t::gids_direct_io_queue_for_request_peek(")
        branch = between(peek, 'if (m_gids_direct_io_queue_policy == "bam_sm_mod") {', "\n  }\n")
        self.assertIn("sm_override != ~0U ? sm_override : (data ? data->get_sid() : m_partition_id)", branch)
        self.assertIn("return sm_id % m_gids_num_queues;", branch)

    def test_push_counts_request_chunks_per_queue_once(self):
        source = (CORE / "gids_backend.cc").read_text()
        push = function_body(source, "void gids_backend_t::push_gids(mem_fetch *data) {")
        block = between(push, "  // Per-queue histogram of the queues requests were mapped to", "unsigned long long gids_op_ready = begin_gids_transaction(")
        self.assertEqual(block.count("m_gids_queue_requests_by_queue[queue_id]++;"), 1)
        self.assertEqual(block.count("m_gids_queue_requests_by_queue[chunks[i].queue_id]++;"), 1)
        self.assertIn("if (m_gids_direct_io_mode) {", block)
        self.assertIn("if (queue_id < m_gids_queue_requests_by_queue.size()) {", block)
        self.assertIn("if (chunks[i].queue_id < m_gids_queue_requests_by_queue.size()) {", block)
        self.assertEqual(source.count("m_gids_queue_requests_by_queue["), 2)


class StatisticsPrintTests(unittest.TestCase):
    def test_print_emits_the_mapping_line_after_the_bam_partition_one_liner(self):
        source = (CORE / "gids_backend.cc").read_text()
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        self.assertIn('"GIDS storage queue mapping partition %u: mode=%s "\n'
                      '            "smid_choices=%llu smid_fallbacks=%llu requests_by_queue=%s\\n"', printer)
        self.assertIn("m_gids_storage_queue_mapping.c_str(),\n"
                      "            m_gids_queue_mapping_smid_choices,\n"
                      "            m_gids_queue_mapping_smid_fallbacks,\n"
                      "            format_u64_csv(m_gids_queue_requests_by_queue).c_str());", printer)
        self.assertLess(printer.index("bam_cq_pos_lock_backoff_cycles=%llu"),
                        printer.index("GIDS storage queue mapping partition %u"))
        self.assertLess(printer.index("GIDS SSD controller admission partition %u"),
                        printer.index("GIDS storage queue mapping partition %u"))

    def test_runtime_stat_block_exports_the_same_counters(self):
        source = (CORE / "gids_backend.cc").read_text()
        stat = function_body(source, "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("storage_queue_mapping = %s", "queue_mapping_smid_choices = %llu",
                    "queue_mapping_smid_fallbacks = %llu", "queue_requests_by_queue = %s"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)
        self.assertLess(stat.index("_bam_queue_lock_max_backoff_cycles = %llu"),
                        stat.index("_storage_queue_mapping = %s"))
        self.assertLess(stat.index("_queue_requests_by_queue = %s"),
                        stat.index("_bam_cid_ticket_fetch_adds = %llu"))

    def test_parser_regex_matches_the_printed_shape(self):
        stdout = ("GIDS storage queue mapping partition 3: mode=bam_smid smid_choices=42 "
                  "smid_fallbacks=1 requests_by_queue=8,0,8,0\n")
        stats = qm.parse_queue_mapping_stats(stdout)
        self.assertEqual(stats["mode"], {3: "bam_smid"})
        self.assertEqual(stats["smid_choices"], {3: 42})
        self.assertEqual(stats["smid_fallbacks"], {3: 1})
        self.assertEqual(stats["requests_by_queue"], {3: [8, 0, 8, 0]})
        # An empty histogram (queue count 0 is normalised to 1, so only a bounded
        # print of nothing) still matches.
        stats = qm.parse_queue_mapping_stats("GIDS storage queue mapping partition 0: mode=page_hash "
                                             "smid_choices=0 smid_fallbacks=0 requests_by_queue=\n")
        self.assertEqual(stats["requests_by_queue"], {0: []})


PARTITION_LINE = ("GIDS backend partition {p}: enabled=1 hit_rate=0.5 accesses=8 storage_reads={reads} "
                  "storage_writebacks=0 cq_poll_attempts={polls} cq_poll_wait_rounds=1 cq_poll_wait_cycles=10 "
                  "bam_queue_lock_acquires={acq} bam_queue_lock_retries={retries} "
                  "bam_queue_lock_backoff_cycles={backoff} bam_queue_lock_max_backoff_cycles={maxb} "
                  "bam_cq_pos_lock_acquires={acq} bam_cq_pos_lock_retries=0 bam_cq_pos_lock_backoff_cycles=0 "
                  "bam_cq_pos_lock_max_backoff_cycles=0 bam_cq_pos_lock_hold_cycles=5 "
                  "storage_issue_queue_selections={sel} stall_cycles=0 max_stall_cycles=0\n")
MAPPING_LINE = ("GIDS storage queue mapping partition {p}: mode={mode} smid_choices={choices} "
                "smid_fallbacks={fallbacks} requests_by_queue={hist}\n")


def fixture_stdout(mode: str, kernels: int = 2) -> str:
    """Two partitions, `kernels` kernel-end statistics blocks; the last block wins."""
    text = ""
    for k in range(1, kernels + 1):
        for p in range(2):
            smid = mode == "bam_smid"
            text += PARTITION_LINE.format(p=p, reads=2 * k, polls=10 * k, acq=4 * k, retries=(3 if smid else 1) * k,
                                          backoff=(64 if smid else 16) * k, maxb=(32 if smid else 8) * k,
                                          sel="1,1,0,0" if smid else "1,0,1,0")
            text += MAPPING_LINE.format(p=p, mode=mode, choices=(6 * k if smid else 0),
                                        fallbacks=(1 * k if smid and p == 1 else 0),
                                        hist="2,2,0,0" if smid else "1,1,1,1")
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_last_value_per_partition_and_totals(self):
        stats = qm.parse_queue_mapping_stats(fixture_stdout("bam_smid"))
        self.assertEqual(stats["mode"], {0: "bam_smid", 1: "bam_smid"})
        self.assertEqual(stats["smid_choices"], {0: 12, 1: 12})
        self.assertEqual(stats["smid_fallbacks"], {0: 0, 1: 2})
        self.assertEqual(stats["smid_choices_total"], 24)
        self.assertEqual(stats["smid_fallbacks_total"], 2)
        self.assertEqual(stats["requests_by_queue_total"], [4, 4, 0, 0])

    def test_default_run_reports_page_hash_with_zero_smid_counters(self):
        stats = qm.parse_queue_mapping_stats(fixture_stdout("page_hash"))
        self.assertEqual(set(stats["mode"].values()), {"page_hash"})
        self.assertEqual(stats["smid_choices_total"], 0)
        self.assertEqual(stats["smid_fallbacks_total"], 0)
        self.assertEqual(stats["requests_by_queue_total"], [2, 2, 2, 2])

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = qm.parse_queue_mapping_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats, {"mode": {}, "smid_choices": {}, "smid_fallbacks": {}, "requests_by_queue": {},
                                 "smid_choices_total": 0, "smid_fallbacks_total": 0, "requests_by_queue_total": []})
        self.assertEqual(qm.parse_contention_stats(""), {})

    def test_contention_counters_sum_max_and_list_reduce_over_partitions(self):
        contention = qm.parse_contention_stats(fixture_stdout("bam_smid"))
        self.assertEqual(contention["bam_queue_lock_acquires"], 16)
        self.assertEqual(contention["bam_queue_lock_retries"], 12)
        self.assertEqual(contention["bam_queue_lock_backoff_cycles"], 256)
        self.assertEqual(contention["bam_queue_lock_max_backoff_cycles"], 64)
        self.assertEqual(contention["cq_poll_attempts"], 40)
        self.assertEqual(contention["storage_issue_queue_selections"], [2, 2, 0, 0])
        self.assertNotIn("hit_rate", contention)

    def test_compare_runs_reports_histogram_difference_and_deltas(self):
        with tempfile.TemporaryDirectory(prefix="gids-queue-mapping-") as temporary:
            root = Path(temporary)
            for name, mode, cycles in (("off", "page_hash", 1000), ("on", "bam_smid", 1100)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(mode))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,gids_total_misses\n"
                    f"bam_pattern,{cycles},5632,4\n")
            report = qm.compare_runs(root / "off", root / "on")
        self.assertEqual((report["off"]["mode"], report["on"]["mode"]), ("page_hash", "bam_smid"))
        self.assertTrue(report["histogram_differs"])
        self.assertEqual(report["off"]["queues_used"], 4)
        self.assertEqual(report["on"]["queues_used"], 2)
        self.assertEqual(report["on"]["smid_choices"], 24)
        self.assertEqual(report["on"]["smid_fallbacks"], 2)
        self.assertEqual(report["tot_sim_cycles_delta"], 100)
        self.assertEqual(report["contention_delta"]["bam_queue_lock_retries"], 8)
        self.assertEqual(report["contention_delta"]["bam_queue_lock_backoff_cycles"], 192)
        self.assertNotIn("storage_issue_queue_selections", report["contention_delta"])

    def test_missing_or_ambiguous_stdout_is_an_error(self):
        with tempfile.TemporaryDirectory(prefix="gids-queue-mapping-") as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            with self.assertRaises(FileNotFoundError):
                qm.find_stdout_log(root)


class CompiledMappingUnitTests(unittest.TestCase):
    """The shipped gids_queue_for_page / gids_ssd_for_storage_page /
    gids_queue_count_for_ssd / gids_queue_base_for_ssd bodies are compiled
    verbatim into a harness with a stand-in class, so the arithmetic under
    test is the simulator's, not a re-implementation."""

    HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <string>
struct mem_fetch {
  unsigned sid;
  unsigned get_sid() const { return sid; }
};
struct gids_backend_t {
  unsigned m_gids_num_queues;
  unsigned m_gids_active_ssds;
  unsigned long long m_gids_storage_pages_per_ssd;
  std::string m_gids_storage_queue_mapping;
  std::string m_gids_storage_data_mapping;
  mutable unsigned long long m_gids_queue_mapping_smid_choices;
  mutable unsigned long long m_gids_queue_mapping_smid_fallbacks;
  gids_backend_t(unsigned queues, unsigned ssds, const char *mapping, const char *data_mapping,
                 unsigned long long pages_per_ssd = 0)
      : m_gids_num_queues(queues), m_gids_active_ssds(ssds), m_gids_storage_pages_per_ssd(pages_per_ssd),
        m_gids_storage_queue_mapping(mapping), m_gids_storage_data_mapping(data_mapping),
        m_gids_queue_mapping_smid_choices(0), m_gids_queue_mapping_smid_fallbacks(0) {}
  unsigned gids_queue_for_page(unsigned long long storage_page, const mem_fetch *data = NULL,
                               unsigned sm_override = ~0U) const;
  unsigned gids_ssd_for_storage_page(unsigned long long storage_page, unsigned long long *local_page) const;
  unsigned gids_queue_count_for_ssd(unsigned ssd_id) const;
  unsigned gids_queue_base_for_ssd(unsigned ssd_id) const;
};
%s
static int failures = 0;
static void expect(unsigned actual, unsigned wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%u wanted %%u\n", label, actual, wanted); }
}
int main() {
  mem_fetch sm[9];
  for (unsigned i = 0; i < 9; ++i) sm[i].sid = i;
  mem_fetch no_sm; no_sm.sid = ~0U;

  // One SSD, four QPs: BaM `get_smid() %% n_qps`, page irrelevant.
  gids_backend_t one(4, 1, "bam_smid", "replicated");
  for (unsigned s = 0; s < 9; ++s) expect(one.gids_queue_for_page(1000 + s, &sm[s]), s %% 4, "one_ssd_sm_mod");
  expect(one.gids_queue_for_page(7, &sm[1], 6), 2, "sm_override_wins");
  expect(one.m_gids_queue_mapping_smid_choices, 10, "one_ssd_choices");
  expect(one.m_gids_queue_mapping_smid_fallbacks, 0, "one_ssd_no_fallback");
  // No request or an L2-generated write-back (sid -1): page rule, counted.
  expect(one.gids_queue_for_page(7), 3, "fallback_null_request_page_rule");
  expect(one.gids_queue_for_page(7, &no_sm), 3, "fallback_unknown_sid_page_rule");
  expect(one.m_gids_queue_mapping_smid_fallbacks, 2, "fallbacks_counted");
  expect(one.m_gids_queue_mapping_smid_choices, 10, "fallbacks_not_choices");

  // Two SSDs striped, 6 QPs (3 per SSD): odd pages live on SSD 1 (QPs 3..5).
  gids_backend_t striped(6, 2, "bam_smid", "striped");
  expect(striped.gids_queue_for_page(4, &sm[7]), 0 + 7 %% 3, "striped_even_page_ssd0");
  expect(striped.gids_queue_for_page(5, &sm[7]), 3 + 7 %% 3, "striped_odd_page_ssd1");
  expect(striped.gids_queue_for_page(5, &sm[3]), 3 + 0, "striped_ssd1_sm3");
  expect(striped.gids_queue_for_page(5), 3 + (5 / 2) %% 3, "striped_fallback_local_page_rule");

  // Two SSDs replicated with 8 pages per SSD, 5 QPs (3 + 2): pages 8..15 on SSD 1 (QPs 3..4).
  gids_backend_t replicated(5, 2, "bam_smid", "replicated", 8);
  expect(replicated.gids_queue_for_page(3, &sm[4]), 4 %% 3, "replicated_ssd0_three_qps");
  expect(replicated.gids_queue_for_page(11, &sm[4]), 3 + 4 %% 2, "replicated_ssd1_two_qps");
  expect(replicated.gids_queue_for_page(11, &sm[5]), 3 + 1, "replicated_ssd1_sm5");
  expect(replicated.gids_queue_for_page(11), 3 + (11 %% 8) %% 2, "replicated_fallback_local_page_rule");

  // Historical modes ignore the request entirely and count nothing.
  gids_backend_t page_hash(4, 2, "page_hash", "striped");
  gids_backend_t storage_page(4, 2, "storage_page", "striped");
  gids_backend_t data_mapping(6, 2, "ssd_data_mapping", "striped");
  for (unsigned p = 0; p < 16; ++p) {
    expect(page_hash.gids_queue_for_page(p, &sm[p %% 9]), p %% 4, "page_hash_ignores_sm");
    expect(page_hash.gids_queue_for_page(p, &sm[p %% 9], 5), p %% 4, "page_hash_ignores_override");
    expect(storage_page.gids_queue_for_page(p, &sm[p %% 9]), p %% 4, "storage_page_ignores_sm");
    expect(data_mapping.gids_queue_for_page(p, &sm[p %% 9]), data_mapping.gids_queue_for_page(p),
           "ssd_data_mapping_ignores_sm");
    expect(data_mapping.gids_queue_for_page(p), (p %% 2) * 3 + (p / 2) %% 3, "ssd_data_mapping_rule");
  }
  expect(page_hash.m_gids_queue_mapping_smid_choices + page_hash.m_gids_queue_mapping_smid_fallbacks +
         storage_page.m_gids_queue_mapping_smid_choices + storage_page.m_gids_queue_mapping_smid_fallbacks +
         data_mapping.m_gids_queue_mapping_smid_choices + data_mapping.m_gids_queue_mapping_smid_fallbacks,
         0, "historical_modes_count_nothing");
  gids_backend_t none(0, 1, "bam_smid", "replicated");
  expect(none.gids_queue_for_page(3, &sm[2]), 0, "zero_queues");
  if (!failures) std::printf("queue_mapping_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_bodies(self):
        source = (CORE / "gids_backend.cc").read_text()
        return "\n".join(function_body(source, signature) for signature in (
            "unsigned gids_backend_t::gids_ssd_for_storage_page(",
            "unsigned gids_backend_t::gids_queue_for_page(unsigned long long storage_page,",
            "unsigned gids_backend_t::gids_queue_count_for_ssd(",
            "unsigned gids_backend_t::gids_queue_base_for_ssd(",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_queue_arithmetic(self):
        with tempfile.TemporaryDirectory(prefix="gids-queue-mapping-") as temporary:
            harness = Path(temporary) / "queue_mapping_unit.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "queue_mapping_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("queue_mapping_unit: ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
