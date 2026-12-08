#!/usr/bin/env python3
"""Compile the actual registry; static integration guards are not calibration."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_native_l2_replay_contract import function_body

FRAMEWORK = Path(__file__).resolve().parents[2]
CORE = FRAMEWORK / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
RUNTIME = FRAMEWORK / "gpu-simulator/gpgpu-sim/libcuda/cuda_runtime_api.cc"


class StorageApiRegistryTests(unittest.TestCase):
    def test_compiled_registry_validation_generation_and_retirement(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ not installed")
        with tempfile.TemporaryDirectory(prefix="gids-storage-registry-") as temp:
            binary = Path(temp) / "registry-test"
            subprocess.run(
                [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
                 "-I", str(CORE), str(CORE / "gids_storage_registry.cc"),
                 str(FRAMEWORK / "gids/tests/storage_registry_test.cc"),
                 "-o", str(binary)],
                check=True, capture_output=True, text=True,
            )
            subprocess.run([str(binary)], check=True, capture_output=True, text=True)

    def test_explicit_mode_cannot_reach_legacy_fallback(self):
        body = function_body((CORE / "gids_backend.cc").read_text(),
                             "bool gids_backend_t::gids_addr_range_to_mapping(")
        self.assertIn("m_gids_storage_api_explicit || !m_gids_storage_window_file.empty()", body)
        self.assertIn("m_gids_storage_api_explicit || !m_gids_storage_window_fallback_legacy", body)
        self.assertIn("range_contains_span", body)

    def test_explicit_snapshots_precede_and_bypass_file_throttle(self):
        body = function_body((CORE / "gids_backend.cc").read_text(),
                             "void gids_backend_t::reload_gids_storage_windows_if_needed()")
        explicit = body[:body.index("if (m_gids_storage_window_file.empty())")]
        self.assertIn("snapshot_if_changed", explicit)
        self.assertNotIn("stat(", explicit)
        self.assertNotIn("m_gids_storage_window_reload_cycles", explicit)
        self.assertIn("m_gids_storage_windows.swap(windows)", explicit)
        self.assertIn("prepopulate_gids_cache_from_windows();", explicit)

    def test_runtime_rejects_inflight_or_aborted_not_drained_lifecycle(self):
        source = RUNTIME.read_text()
        body = function_body(source, "int gids_storage_api_mutate(")
        for guard in ("GIDS_STORAGE_API_MODE", "GIDS_ENABLE", "GIDS_CACHE_PAGE_SIZE",
                      "sim->g_sim_active", "!sim->g_stream_manager->empty()",
                      "sim->g_the_gpu->gids_has_pending_work()", "GIDS_STORAGE_BUSY",
                      "pthread_mutex_lock", "pthread_mutex_unlock"):
            self.assertIn(guard, body)
        self.assertNotIn("|| sim->g_sim_done", body)
        for symbol in ("gidsSimStorageApiVersion", "gidsSimStorageRegister",
                       "gidsSimStorageUnregister"):
            self.assertIn(symbol, source)

    def test_explicit_functional_source_and_offset_use_same_registry(self):
        source = (CORE / "gids_backend.cc").read_text()
        for signature in ("unsigned long long gids_backend_t::gids_page_offset(",
                          "bool gids_backend_t::gids_storage_page_source_addr("):
            body = function_body(source, signature)
            self.assertIn("m_gids_storage_api_explicit", body)
            self.assertIn("reload_gids_storage_windows_if_needed()", body)
            self.assertIn("m_gids_storage_windows", body)


if __name__ == "__main__":
    unittest.main()
