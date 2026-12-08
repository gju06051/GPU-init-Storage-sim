#!/usr/bin/env python3
"""GIDS_CONTROL_HIERARCHY (control words through the L2 slice): source contracts and evidence keys."""

from pathlib import Path
import re
import unittest


GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
BACKEND = (CORE / "gids_backend.cc").read_text(encoding="utf-8")
HEADER = (CORE / "gids_backend.h").read_text(encoding="utf-8")
L2 = (CORE / "l2cache.cc").read_text(encoding="utf-8")
L2H = (CORE / "l2cache.h").read_text(encoding="utf-8")
SHADER = (CORE / "shader.cc").read_text(encoding="utf-8")
MATRIX = (GIDS / "configs/CONFIG_MATRIX.md").read_text(encoding="utf-8")


class ControlHierarchyContracts(unittest.TestCase):
    def test_knob_default_values_and_abort(self):
        self.assertIn('env_str("GIDS_CONTROL_HIERARCHY", "sidecar")', BACKEND)
        self.assertIn("Unsupported GIDS_CONTROL_HIERARCHY=%s; use sidecar or native_l2_icnt", BACKEND)
        self.assertIn("bool m_gids_native_l2_control = false;", HEADER)

    def test_requires_native_control_path_and_sector_chunks(self):
        self.assertIn("GIDS_CONTROL_HIERARCHY=native_l2_icnt requires GIDS_CONTROL_PATH=native", BACKEND)
        self.assertIn("requires control chunks of at most one", BACKEND)

    def test_default_path_untouched_and_warp_owned_events_only(self):
        # The L2 child is taken only when the knob is on AND the event names a warp.
        self.assertIn("if (m_gids_native_l2_control && event->has_warp_key &&\n        (event->warp_key >> 32) != 0) {", BACKEND)
        # The call also carries the starvation guard's refusal time and, under
        # GIDS_REGION_PLACEMENT=heap, the child's VA.
        self.assertIn("issue_gids_native_control_l2( this, event, addr, chunk_bytes, chunk_is_write, sid, wid, tpc, "
                      "event->native_refused_since, &unsupported, region_placement_heap() ? va : 0);",
                      " ".join(BACKEND.split()))
        # The warp must be on the event's cluster, unless GIDS_NATIVE_CHILD_PATH
        # routes the child through the warp's own SM (and so its cluster).
        self.assertIn("(via_sm || m_gpu->getShaderCoreConfig()->sid_to_cluster(sid) == event->tpc))", BACKEND)
        self.assertIn("via_sm ? m_gpu->getShaderCoreConfig()->sid_to_cluster(sid) : event->tpc;", BACKEND)
        # A chunk the L2 child cannot carry (straddles a sector / warp on another
        # cluster) falls back to the sidecar instead of aborting, and is counted.
        self.assertIn("via_l2 = !unsupported;", BACKEND)
        self.assertEqual(L2.count("    *unsupported = true;\n    return false;"), 2)
        for key in ("_control_l2_unsupported_sector", "_control_l2_unsupported_cluster"):
            self.assertIn(f"gids_native_replay[%u]{key} = %llu", L2)
        self.assertIn("if (m_gids_native_l2_control && !via_l2) ++m_gids_control_l2_sidecar_fallbacks;", BACKEND)
        self.assertIn("if (!via_l2) {\n      accepted = target_partition->issue_gids_native_dram_access(", BACKEND)

    def test_partition_child_is_read_or_write_and_completes_as_control_event(self):
        body = L2[L2.index("bool memory_partition_unit::issue_gids_native_control_l2"):]
        body = body[:body.index("\n}\n") + 3]
        self.assertIn("is_write ? GLOBAL_ACC_W : GLOBAL_ACC_R", body)
        self.assertIn("mf->set_gids_memory_origin(GIDS_ORIGIN_GPU_CONTROL);", body)
        self.assertIn("gids_native_dram_req_t(backend, event, true, bytes)", body)
        self.assertIn("cluster->icnt_inject_request_packet(mf);", body)
        completion = L2[L2.index("void memory_partition_unit::complete_gids_native_cache_replay"):]
        completion = completion[:completion.index("\n}\n") + 3]
        self.assertIn("if (request.control_event) {", completion)
        self.assertIn("mf->get_type() == READ_REPLY || mf->get_type() == WRITE_ACK", completion)
        self.assertIn("request.backend->complete_native_dram_event(request.event, request.control_event,", completion)

    def test_ejection_guards_write_acks(self):
        self.assertIn("if (mf->get_type() == READ_REPLY) m_memory_stats->memlatstat_read_done(mf);", SHADER)

    def test_evidence_keys(self):
        for key in ("_control_hierarchy = %s", "_control_l2_children = %llu", "_control_l2_rejections = %llu",
                    "_control_l2_sidecar_fallbacks = %llu"):
            self.assertIn(key, BACKEND)
        for key in ("_control_l2_issued", "_control_l2_completed", "_control_l2_hits", "_control_l2_misses",
                    "_control_l2_writes", "_control_l2_admission_rejections"):
            self.assertIn(f"gids_native_replay[%u]{key} = %llu", L2)
        self.assertIn("bool issue_gids_native_control_l2(", L2H)

    def test_config_matrix_row(self):
        self.assertRegex(MATRIX, re.compile(r"^\| .*`GIDS_CONTROL_HIERARCHY", re.M))


if __name__ == "__main__":
    unittest.main()
