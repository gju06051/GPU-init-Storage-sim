#!/usr/bin/env python3
"""Native-replay address and ownership contracts; not a simulator fidelity gate.

The separate v2 integrated fixtures exercise real ICNT/L2 timing and clean drain.
These tests keep unsupported fallbacks and double-scoreboard returns out of the
implementation and compile the exact sector helper used by the native injector.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"


def source(name):
    return (CORE / name).read_text()


def function_body(text, signature):
    start = text.index("{", text.index(signature))
    depth = 1
    cursor = start + 1
    while depth:
        depth += (text[cursor] == "{") - (text[cursor] == "}")
        cursor += 1
    return text[start + 1:cursor - 1]


class NativeReplayContractTests(unittest.TestCase):
    def test_actual_sector_policy(self):
        compiler = shutil.which("g++")
        if compiler is None:
            self.skipTest("g++ not installed")
        code = r'''
#include <cassert>
#include <cstdint>
#include "gids_native_replay_policy.h"
int main() {
  gids_native_replay_sector_t s;
  for (unsigned sector = 0; sector < 4; ++sector) {
    for (unsigned offset = 0; offset < 32; ++offset) {
      for (unsigned bytes = 1; bytes <= 32 - offset; ++bytes) {
        const std::uint64_t a = 0x100000000ULL + sector * 32 + offset;
        assert(gids_describe_native_replay_sector(a, bytes, 32, 128, &s));
        assert(s.addr == a - offset && s.index == sector);
      }
      assert(!gids_describe_native_replay_sector(sector * 32 + offset,
                                               33 - offset, 32, 128, &s));
    }
  }
  assert(!gids_describe_native_replay_sector(0, 0, 32, 128, &s));
  assert(!gids_describe_native_replay_sector(0, 32, 0, 128, &s));
  assert(!gids_describe_native_replay_sector(0, 32, 32, 127, &s));
  assert(!gids_describe_native_replay_sector(0, 32, 32, 128, nullptr));
  assert(gids_describe_native_replay_sector(UINT64_MAX, 1, 32, 128, &s));
  assert(s.addr == UINT64_MAX - 31 && s.index == 3);
  assert(!gids_describe_native_replay_sector(UINT64_MAX, 2, 32, 128, &s));
}
'''
        with tempfile.TemporaryDirectory(prefix="gids-native-replay-") as tmp:
            binary = Path(tmp) / "sector-contract"
            subprocess.run([compiler, "-std=c++11", "-Wall", "-Werror", "-x",
                            "c++", "-I", str(CORE), "-o", str(binary), "-"],
                           input=code, text=True, check=True, capture_output=True)
            subprocess.run([str(binary)], check=True, capture_output=True)

    def test_child_uses_real_cluster_injection_not_raw_dram(self):
        body = function_body(source("l2cache.cc"),
                             "memory_partition_unit::issue_gids_native_cache_replay(")
        self.assertIn("cluster->icnt_inject_request_packet(mf)", body)
        self.assertIn("cluster->icnt_injection_buffer_full", body)
        self.assertIn("m_gids_native_replay_reqs.size() >= capacity", body)
        self.assertNotIn("m_dram_latency_queue.push", body)
        self.assertIn("GIDS_ORIGIN_GPU_REPLAY", body)
        self.assertIn("static_cast<const warp_inst_t *>(NULL)", body)

    def test_unsupported_modes_fail_closed(self):
        request = function_body(source("l2cache.cc"),
                             "memory_partition_unit::issue_gids_native_cache_replay(")
        for guard in ("is_write", "!sector_valid", "abort();",
                      "validate_gids_native_replay_configuration()"):
            self.assertIn(guard, request)
        configuration = function_body(source("l2cache.cc"),
                             "memory_partition_unit::validate_gids_native_replay_configuration()")
        for guard in ("is_SST_mode()", "n_chiplet != 1", "m_L2_config.disabled()",
                      "m_L2_texure_only", "lrc_enabled",
                      "get_line_sz() != MAX_MEMORY_ACCESS_SIZE", "abort();"):
            self.assertIn(guard, configuration)
        self.assertNotIn("m_gpu->", configuration)
        self.assertNotIn("m_sub_partition[", configuration)

    def test_callback_never_releases_architectural_scoreboard(self):
        body = function_body(source("shader.cc"), "void simt_core_cluster::icnt_cycle()")
        # Children consumed at the cluster; GIDS_NATIVE_CHILD_PATH=sm_ldst
        # children return through their SM's LDST unit instead.
        child_start = body.index(
            "if (mf->is_gids_native_replay() && !mf->gids_child_via_ldst())")
        child_end = body.index("else if", child_start)
        child = body[child_start:child_end]
        self.assertIn("complete_gids_native_cache_replay(mf)", child)
        self.assertNotIn("accept_ldst_unit_response", child)
        self.assertNotIn("scoreboard", child.lower().split("//")[0])
        callback = function_body(source("l2cache.cc"),
                                 "memory_partition_unit::complete_gids_native_cache_replay(")
        self.assertIn("found != m_gids_native_replay_reqs.end()", callback)
        self.assertIn("mf->get_original_mf() == NULL", callback)
        self.assertLess(callback.index("m_gids_native_replay_reqs.erase"),
                        callback.index("complete_native_dram_event"))
        self.assertEqual(callback.count("complete_native_dram_event"), 1)
        self.assertEqual(callback.count("delete mf;"), 1)
        self.assertIn("request.requested_bytes", callback)

    def test_no_storage_reinterception_of_child(self):
        for function in ("gids_native_sidecar_cycle", "simple_dram_model_cycle"):
            body = function_body(source("l2cache.cc"),
                                 f"memory_partition_unit::{function}()")
            self.assertIn("!mf->is_gids_native_replay() && m_gids_backend->handles_request(mf)",
                          " ".join(body.split()))

    def test_parent_return_is_local_backpressured_and_not_a_second_data_packet(self):
        for function in ("gids_native_sidecar_cycle", "simple_dram_model_cycle"):
            body = function_body(source("l2cache.cc"),
                                 f"memory_partition_unit::{function}()")
            local = body[:body.index("else if (gids_return)")]
            self.assertIn("return_gids_native_replay_parent(gids_return)", local)
            self.assertIn("is_gids_native_replay_parent()", local)
            self.assertNotIn("dram_L2_queue_push", local)
        local = function_body(source("l2cache.cc"),
                              "memory_partition_unit::return_gids_native_replay_parent(")
        self.assertIn("is_gids_native_replay_parent()", local)
        self.assertIn("cluster->response_queue_full()", local)
        self.assertIn("cluster->push_response_fifo(gids_return)", local)
        self.assertNotIn("dram_L2_queue_push", local)
        self.assertNotIn("icnt_push", local)
        self.assertIn("gids_return->is_gids_pre_l2_direct()", local)
        self.assertEqual(local.count("m_gids_backend->return_queue_pop()"), 1)

    def test_slot_invalidation_checks_dirty_reserved_and_all_sector_mshrs(self):
        tags = function_body(source("gpu-cache.cc"),
                             "tag_array::gids_addr_safe_to_invalidate(")
        self.assertIn("is_modified_line()", tags)
        self.assertIn("is_reserved_line()", tags)
        cache = function_body(source("gpu-cache.h"),
                              "bool gids_addr_safe_to_invalidate(new_addr_type addr) const {")
        self.assertIn("offset < m_config.get_line_sz()", cache)
        self.assertIn("m_mshrs.probe", cache)

    def test_baseline_fetches_do_not_gain_a_replay_owner(self):
        constructors = source("mem_fetch.cc")
        self.assertEqual(constructors.count("m_gids_native_replay_owner = NULL;"), 2)
        self.assertEqual(constructors.count("m_gids_native_replay_l2_status = 0;"), 2)
        self.assertEqual(constructors.count("m_gids_native_replay_parent = false;"), 2)

    def test_zero_work_native_stats_are_explicit_without_sidecar_output_change(self):
        body = function_body(source("l2cache.cc"),
                             "memory_partition_unit::print_gids_native_replay_stat(FILE *fp) const")
        self.assertIn("m_gids_backend && m_gids_backend->native_replay_config_validated()", body)
        getter = function_body(source("gids_backend.h"),
                               "bool native_replay_config_validated() const")
        self.assertIn("return m_gids_native_replay_config_validated;", getter)
        self.assertIn("bool m_gids_native_replay_config_validated = false;", source("gids_backend.h"))
        self.assertIn("gids_native_replay[%u]_issued", body)
        self.assertIn("gids_native_replay[%u]_pending", body)


if __name__ == "__main__":
    unittest.main()
