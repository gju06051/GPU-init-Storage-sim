#!/usr/bin/env python3
"""Compiled geometry unit and explicit source-wiring contracts (not GPU runs)."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"


class ReviewCoreContractTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "g++ needed for real header unit")
    def test_compiled_capacity_geometry_and_invalid_reserve(self):
        with tempfile.TemporaryDirectory(prefix="gids-v2-geometry-") as temporary:
            binary = Path(temporary) / "geometry"
            subprocess.run(["g++", "-std=c++11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            "-I", str(CORE), str(GIDS / "tests/v2_control_geometry_unit.cc"),
                            "-o", str(binary)], check=True, capture_output=True, text=True)
            subprocess.run([str(binary)], check=True, capture_output=True, text=True)

    def test_production_regions_use_reserved_scalar_and_hash_actual_addresses(self):
        source = (CORE / "gids_backend.cc").read_text()
        spans = source.split("unsigned long long gids_backend_t::gids_control_region_per_queue_span(", 1)[1].split(
            "unsigned long long gids_backend_t::gids_control_region_span(", 1)[0]
        for field in ("sq_depth", "cq_depth", "cid_count"):
            self.assertEqual(spans.count("m_gids_" + field), 1)
            self.assertIn(f"control_layout_depth(m_gids_{field}, m_gids_control_layout_reserve_depth)", spans)
        fingerprint = source.split("unsigned long long gids_backend_t::gids_control_layout_fingerprint() const", 1)[1].split(
            "const char *gids_backend_t::gids_control_addr_layout_name()", 1)[0]
        for expression in ("gids_control_region_per_queue_span(object)", "gids_control_region_span(object)",
                           "gids_control_addr(object, queue, 0)"):
            self.assertIn(expression, fingerprint)

    def test_rmw_checks_real_response_cycle_before_first_write(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn("event->completed_chunks == event->atomic_phase_chunks", source)
        self.assertIn("event->atomic_read_ready_cycle = event->max_completion_cycle;", source)
        self.assertIn("event->completed_chunks < phase_chunks", source)
        self.assertIn("event->atomic_read_ready_cycle > now()", source)
        self.assertIn("GIDS atomic write-before-read-response violation", source)
        self.assertIn("++m_gids_atomic_completed_write_phases;", source)

    def test_dma_assertion_has_token_and_ready_cycle_at_first_issue(self):
        source = (CORE / "gids_backend.cc").read_text()
        first_issue = source.split("if (event->dma_visibility_token && !event->dma_gate_issue_checked)", 1)[1].split(
            "event->dma_gate_issue_checked = true;", 1)[0]
        self.assertIn("++m_gids_dma_cq_gate_checks", first_issue)
        self.assertIn("m_gids_dma_visibility_ready.find(event->dma_visibility_token)", first_issue)
        self.assertIn("ready->second > now()", first_issue)
        self.assertIn("++m_gids_dma_cq_ordering_violations", first_issue)


if __name__ == "__main__":
    unittest.main()
