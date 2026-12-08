#!/usr/bin/env python3
"""Unit tests of fail-closed native result gates; not simulator evidence."""

import json
from pathlib import Path
import unittest

import run_stage1_v2_native_validation as gate


# One final kernel-end snapshot per knob evidence line, as gids_backend_t::print
# writes them, for a profile's knob values (missing knobs at the C++ default).
KNOB_LINE_FIELDS = {
    "GIDS storage queue mapping": {"mode": "page_hash", "smid_choices": "0", "smid_fallbacks": "0",
                                   "requests_by_queue": "0,0,0,0"},
    "GIDS BaM poll model": {"nanosleep_unit": "cycles", "core_clock_hz": "1980000000", "nanosleep_8ns_cycles": "8",
                            "nanosleep_256ns_cycles": "256", "busy_poll_model": "single", "busy_poll_rounds": "0",
                            "busy_poll_reads": "0", "busy_poll_wait_after_visible_cycles": "0",
                            "busy_poll_completions": "0", "busy_poll_pending": "0",
                            "lock_retry_reads_enabled": "0", "lock_retry_reads": "0"},
    "GIDS BaM publish": {"publish_events_enabled": "0", "publish_events": "0", "publish_bytes": "0",
                         "publish_visibility_delay_cycles": "0", "publish_pending": "0"},
    "GIDS BaM stat atomics": {"stat_atomics_enabled": "0", "ctrl_round_robin_enabled": "0", "stat_atomic_events": "0",
                              "stat_atomic_events_by_word": "0,0,0,0,0", "ctrl_counter_value": "0"},
    "GIDS BaM probe grouping": {"probe_grouping": "sector", "page_pin_enabled": "0", "probe_groups_led": "0",
                                "probe_groups_open": "0", "page_pin_hits": "0", "page_pins_live": "0"},
    "GIDS SM request table": {"sm_max_outstanding": "0", "sm_dispatched": "2", "sm_returned": "2",
                              "sm_outstanding_current": "0", "sm_outstanding_max": "1", "sm_admit_fail_cycles": "0",
                              "sm_divergence_stall_cycles": "0", "sm_clamped_cores": "0"},
    "GIDS storage call model": {"storage_call_model": "future", "storage_block_events": "0",
                                "storage_blocked_warp_cycles": "0", "storage_blocked_warps_current": "0",
                                "storage_blocked_warps_max": "0", "storage_warp_outstanding_max": "1",
                                "storage_blocked_cores": "0"},
    "GIDS anchor knobs": {"metadata_atomic_unit_cycles": "0", "metadata_atomic_unit_releases": "0",
                          "metadata_atomic_gate_bytes": "0", "metadata_atomic_unit_handoff": "partition",
                          "metadata_atomic_fifo_enqueues": "0", "metadata_atomic_fifo_handoffs": "0",
                          "metadata_atomic_single_phase": "0", "control_hierarchy": "sidecar",
                          "control_l2_children": "0", "control_l2_rejections": "0",
                          "control_l2_sidecar_fallbacks": "0"},
    "GIDS control issue accounting": {"control_issue_accounting": "none", "control_issue_debt_added": "12",
                                      "control_issue_slots_stolen": "0", "control_issue_debt_outstanding": "0",
                                      "control_issue_debt_max": "0", "control_issue_debt_late": "0",
                                      "control_issue_debt_wait_cycles": "0", "control_issue_debt_expired": "0",
                                      "control_issue_debt_unattributed": "0", "control_issue_stolen_cores": "0",
                                      "partition_control_issue_debt_booked": "12",
                                      "partition_control_issue_debt_unattributed": "0"},
}


def knob_lines(flags, partition=0):
    lines = {title: dict(fields) for title, fields in KNOB_LINE_FIELDS.items()}
    for name, value in flags.items():
        if name in gate.KNOB_ECHOES:
            title, field, _ = gate.KNOB_ECHOES[name]
            lines[title][field] = value
    return "".join(f"{title} partition {partition}: " + " ".join(f"{key}={value}" for key, value in fields.items()) + "\n"
                   for title, fields in lines.items())


def fixture(case=gate.CASES[0], profile="native_l2_v2"):
    row = {field: "0" for field in gate.ZERO_FIELDS}
    row.update({field: str(case.requests) for field in gate.PARENT_FIELDS})
    row.update({"status": "OK", "exit_code": "0", "timed_out": "0", "max_cycle_hit": "0",
                "gids_completion_drain_limit_hit": "0", "summary_recovered_from_logs": "0",
                "final_sim_stats_present": "1", "backend_runtime_stats_present": "1",
                "gids_runtime_stats_present": "1", "tot_sim_cycles": "40000", "sim_cycles": "40000", "l2_accesses": "10",
                "gids_total_accesses": str(case.requests), "gids_total_hits": str(case.software_hits),
                "gids_total_misses": str(case.storage_reads),
                "gids_total_storage_read_requests": str(case.storage_reads),
                "gids_total_storage_read_completions": str(case.storage_reads),
                "gids_total_storage_writeback_requests": "0", "gids_total_storage_writeback_completions": "0",
                "gids_total_hbm_fill_bytes": str(case.storage_reads * 4096),
                "gids_total_dram_cache_fill_native_write_requests": str(case.storage_reads * 64),
                "gids_total_evictions": str(case.min_evictions),
                "gids_total_cache_slot_l2_invalidation_hits": str(case.min_l2_invalidated_hits),
                "gids_total_cache_slot_ref_acquires": str(case.requests),
                "gids_total_cache_slot_ref_releases": str(case.requests),
                "gids_total_bam_second_reads": "0"})
    for field in ("gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions",
                  "gids_total_shader_replay_tokens_created", "gids_total_shader_replay_tokens_completed"):
        row[field] = str(case.requests)
    native = dict(issued=case.requests, completed=case.requests, pending=0, l2_hits=case.min_l2_hits,
                  l2_misses=case.requests - case.min_l2_hits, admission_rejections=0,
                  return_callback_count=case.requests, hierarchy_level="native_l2_icnt",
                  parent_local_returns=case.requests, sector_transport_bytes=case.requests * 32)
    fields = {"traffic_accounting_version": "2", "metadata_atomic_acquires": "4",
              "metadata_atomic_releases": "4", "metadata_atomic_pending": "0", "metadata_atomic_contentions": "2",
              "dma_visibility_started": str(case.storage_reads), "dma_visibility_completed": str(case.storage_reads),
              "dma_visibility_published": str(case.storage_reads), "dma_visibility_pending": "0"}
    fields.update({key.removeprefix("GIDS_").lower(): value
                   for key, value in gate.PROFILE_FLAGS[profile].items() if key not in gate.KNOB_ECHOES})
    for origin in gate.ORIGINS:
        issued = case.requests if origin == "gpu_replay" else case.storage_reads * 64 if origin == "ssd_dma" else 4
        read = issued * 32 if origin != "ssd_dma" else 0
        write = issued * 64 if origin == "ssd_dma" else 0
        for key, value in dict(issued=issued, completed=issued, read_bytes=read,
                               write_bytes=write, completed_bytes=read + write).items():
            fields["traffic_" + origin + "_" + key] = str(value)
    text = "".join(f"gids_native_replay[0]_{key} = {value}\n" for key, value in native.items())
    text += "".join(f"gids_native_sidecar[0]_{key} = {value}\n" for key, value in fields.items())
    text += knob_lines(gate.PROFILE_FLAGS[profile])
    return row, text


class NativeReplayResultGateTests(unittest.TestCase):
    def test_fixtures_with_all_required_evidence(self):
        for case in gate.CASES:
            with self.subTest(case=case.name):
                row, text = fixture(case)
                self.assertEqual(gate.validate(case, row, text)["errors"], [])

    def test_old_binary_missing_native_and_origin_capabilities_fails(self):
        row, text = fixture()
        for prefix in ("gids_native_replay", "gids_native_sidecar"):
            stripped = "\n".join(line for line in text.splitlines() if not line.startswith(prefix))
            self.assertEqual(gate.validate(gate.CASES[0], row, stripped)["status"], "FAIL")

    def test_missing_counter_does_not_become_zero(self):
        row, text = fixture()
        for field in gate.NATIVE_FIELDS:
            with self.subTest(field=field):
                missing = "\n".join(line for line in text.splitlines()
                                    if not line.startswith("gids_native_replay[0]_" + field + " ="))
                self.assertIn("missing_native_counter:0:" + field,
                              gate.native_replay_errors(row, missing, 2))

    def test_pending_or_duplicate_child_callback_fails(self):
        row, text = fixture()
        for field, old, new in (("pending", "0", "1"), ("completed", "2", "1"),
                                ("return_callback_count", "2", "3"), ("l2_hits", "1", "2")):
            with self.subTest(field=field):
                changed = text.replace(f"gids_native_replay[0]_{field} = {old}",
                                       f"gids_native_replay[0]_{field} = {new}")
                self.assertTrue(gate.native_replay_errors(row, changed, 2))

    def test_native_hit_must_be_observed_not_inferred_from_hbm(self):
        row, text = fixture()
        row["gids_total_dram_cache_native_read_requests"] = "9999"
        text = text.replace("_l2_hits = 1", "_l2_hits = 0").replace("_l2_misses = 1", "_l2_misses = 2")
        self.assertIn("required_native_l2_hit_not_observed", gate.native_replay_errors(row, text, 2, 1))

    def test_parent_double_completion_or_retained_ref_fails(self):
        row, text = fixture()
        for key, value in (("gids_total_shader_completion_tokens", "3"),
                           ("gids_total_original_mem_fetch_completions", "3"),
                           ("gids_total_cache_slot_ref_releases", "1"),
                           ("gids_total_normal_l2_mshr_held_cycles_by_gids", "1")):
            with self.subTest(key=key):
                self.assertTrue(gate.native_replay_errors(dict(row, **{key: value}), text, 2))
        for field, old, new in (("parent_local_returns", "2", "3"),
                                ("sector_transport_bytes", "64", "32")):
            changed = text.replace(f"gids_native_replay[0]_{field} = {old}",
                                   f"gids_native_replay[0]_{field} = {new}")
            self.assertTrue(gate.native_replay_errors(row, changed, 2))

    def test_every_missing_or_pending_drain_counter_fails(self):
        row, text = fixture()
        for key in gate.ZERO_FIELDS:
            for value in ("", "1"):
                with self.subTest(key=key, value=value):
                    self.assertTrue(gate.native_replay_errors(dict(row, **{key: value}), text, 2))

    def test_duplicate_native_snapshot_and_nonfinite_counter_fail(self):
        row, text = fixture()
        for changed in (text + "gids_native_replay[0]_issued = 2\n",
                        text.replace("_issued = 2", "_issued = NaN"),
                        text.replace("_issued = 2", "_issued = -1")):
            self.assertTrue(gate.native_replay_errors(row, changed, 2))

    def test_partial_execution_or_wrong_dma_granularity_fails(self):
        row, text = fixture()
        for key, value in (("status", "MAX_CYCLE"), ("timed_out", "1"),
                           ("summary_recovered_from_logs", "1"),
                           ("gids_total_dram_cache_fill_native_write_requests", "1"),
                           ("gids_total_hbm_fill_bytes", "512")):
            with self.subTest(key=key):
                self.assertEqual(gate.validate(gate.CASES[0], dict(row, **{key: value}), text)["status"], "FAIL")

    def test_wrong_origin_bytes_or_unreleased_atomic_fail(self):
        row, text = fixture()
        for key, old, new in (("traffic_gpu_control_completed_bytes", "128", "127"),
                              ("metadata_atomic_releases", "4", "3"),
                              ("dma_visibility_published", "1", "0"),
                              ("control_shared_addresses", "1", "0")):
            with self.subTest(key=key):
                changed = text.replace(f"gids_native_sidecar[0]_{key} = {old}",
                                       f"gids_native_sidecar[0]_{key} = {new}")
                self.assertEqual(gate.validate(gate.CASES[0], row, changed)["status"], "FAIL")

    def test_optional_second_read_cannot_silently_change_physical_requests(self):
        row, text = fixture(gate.CASES[2])
        row["gids_total_bam_second_reads"] = "1"
        self.assertIn("unexpected_ordering_read_in_second_read_disabled_profile",
                      gate.feature_profile_errors(row, text, "native_l2_v2", 8, "full_cold_storage"))

    def test_native_command_explicit_flags_timeout_and_chunk_size(self):
        command = gate.command_for(gate.CASES[0], Path("/tmp/v2-test-not-run"), gate.PROFILE_FLAGS["native_l2_v2"])
        self.assertEqual(command[command.index("--timeout") + 1], "0")
        self.assertEqual(command[command.index("--gids-dram-cache-native-req-bytes") + 1], "64")
        self.assertEqual(command[command.index("--gids-cache-capacity") + 1], "4096")
        for key, value in gate.PROFILE_FLAGS["native_l2_v2"].items():
            self.assertIn(key + "=" + value, command)
        self.assertIn("--gids-bam-second-read", command)
        self.assertEqual(command[command.index("--gids-bam-second-read") + 1], "0")
        self.assertNotIn("GIDS_WORKSPACE_ROOT", " ".join(command))

    def test_legacy_flags_cannot_pass_native_profile(self):
        row, text = fixture()
        text = text.replace("_cache_replay_hierarchy = native_l2_icnt", "_cache_replay_hierarchy = sidecar")
        self.assertIn("runtime_feature_mismatch:0:cache_replay_hierarchy",
                      gate.feature_profile_errors(row, text, "native_l2_v2", 2, "full_cold_storage", 1))


class BamGpuSideProfileTests(unittest.TestCase):
    """The bam_gpu_side profile: native_l2_v2 plus every M2 knob at its BaM value."""

    M2_KNOBS = {"GIDS_STORAGE_QUEUE_MAPPING": ("bam_smid", "page_hash"),
                "GIDS_BAM_NANOSLEEP_UNIT": ("ns", "cycles"),
                "GIDS_BUSY_POLL_MODEL": ("repeat", "single"),
                "GIDS_BAM_LOCK_RETRY_READS": ("1", "0"),
                "GIDS_BAM_PUBLISH_EVENTS": ("1", "0"),
                "GIDS_BAM_STAT_ATOMICS": ("1", "0"),
                "GIDS_BAM_CTRL_ROUND_ROBIN": ("1", "0"),
                "GIDS_BAM_PROBE_GROUPING": ("warp_page", "sector"),
                "GIDS_BAM_PAGE_PIN": ("1", "0")}
    # M3 knobs are echoed and gated like the M2 ones but belong to no shipped
    # profile (their defaults are the historical behaviour); test_sm_request_table,
    # test_storage_call_model, test_bam_kernel_resources and
    # test_control_issue_accounting cover the echo/drain gates themselves.
    M3_KNOBS = {"GIDS_SM_MAX_OUTSTANDING": ("8", "0"), "GIDS_STORAGE_CALL_MODEL": ("blocking", "future"),
                "GIDS_BAM_EXTRA_REGS_PER_THREAD": ("64", "0"), "GIDS_BAM_EXTRA_SHMEM_PER_CTA": ("65536", "0"),
                "GIDS_CONTROL_ISSUE_ACCOUNTING": ("steal_slots", "none")}
    # M4-1: the storage service kind is echoed and drain-gated too (its
    # envelope value is the refactor's bit-identity gate, not a profile value).
    M4_KNOBS = {"GIDS_STORAGE_SERVICE": ("envelope", "legacy"),
                # BaM artifact calibration anchor knobs (echoed on the `GIDS anchor knobs` line).
                "GIDS_METADATA_ATOMIC_UNIT_CYCLES": ("2", "0"),
                "GIDS_METADATA_ATOMIC_GATE_BYTES": ("32", "0"),
                "GIDS_METADATA_ATOMIC_UNIT_HANDOFF": ("fifo", "partition"),
                "GIDS_METADATA_ATOMIC_SINGLE_PHASE": ("1", "0"),
                "GIDS_CONTROL_HIERARCHY": ("native_l2_icnt", "sidecar")}

    def test_profile_is_native_l2_v2_plus_every_m2_knob(self):
        profile = gate.PROFILE_FLAGS["bam_gpu_side"]
        for name, value in gate.PROFILE_FLAGS["native_l2_v2"].items():
            self.assertEqual(profile[name], value, name)
        self.assertEqual({name: value for name, value in profile.items() if name not in gate.PROFILE_FLAGS["native_l2_v2"]},
                         {name: on for name, (on, _) in self.M2_KNOBS.items()})
        self.assertEqual(set(gate.KNOB_ECHOES), set(self.M2_KNOBS) | set(self.M3_KNOBS) | set(self.M4_KNOBS))
        for name in gate.PROFILE_FLAGS:
            if name == "bam_artifact_calibrated":
                continue
            self.assertFalse(set(gate.PROFILE_FLAGS[name]) & (set(self.M3_KNOBS) | set(self.M4_KNOBS)), name)
        # Booleans are spelled 0/1 so they compare with the runtime's %u echo.
        for name, value in profile.items():
            self.assertNotIn(value.lower(), {"true", "false", "yes", "no", "on", "off"}, name)
        # The older profiles never name a knob: their C++ defaults stay in force.
        for name in ("sidecar_baseline", "origin_visibility_v2", "native_l2_v2"):
            self.assertFalse(set(gate.PROFILE_FLAGS[name]) & set(self.M2_KNOBS), name)
        self.assertEqual(gate.NATIVE_PROFILES, ("bam_artifact_calibrated", "bam_gpu_side", "native_l2_v2"))

    def test_calibrated_profile_is_bam_gpu_side_plus_the_fitted_anchor_knobs(self):
        calibrated = gate.PROFILE_FLAGS["bam_artifact_calibrated"]
        extra = {name: value for name, value in calibrated.items() if name not in gate.PROFILE_FLAGS["bam_gpu_side"]}
        for name, value in gate.PROFILE_FLAGS["bam_gpu_side"].items():
            self.assertEqual(calibrated[name], value, name)
        self.assertEqual(extra, gate.CALIBRATED_ANCHOR_KNOBS)
        self.assertEqual(set(extra), {"GIDS_CONTROL_HIERARCHY", "GIDS_METADATA_ATOMIC_GATE_BYTES",
                                      "GIDS_METADATA_ATOMIC_UNIT_CYCLES", "GIDS_METADATA_ATOMIC_UNIT_HANDOFF",
                                      "GIDS_METADATA_ATOMIC_SINGLE_PHASE"})
        self.assertTrue(int(extra["GIDS_METADATA_ATOMIC_UNIT_CYCLES"]) >= 1)
        # The profile values are the campaign fit's hardware-scale knobs, not hand-picked numbers.
        evidence = sorted((gate.REPO / "docs/data").glob("bam_artifact_calibration_*.json"))
        self.assertTrue(evidence, "docs/data/bam_artifact_calibration_<date>.json must exist")
        fit = json.loads(evidence[-1].read_text(encoding="utf-8"))["fit"]
        self.assertEqual(fit["hardware_scale_knobs"], gate.CALIBRATED_ANCHOR_KNOBS)
        self.assertIn("pattern", fit["validation_residual"])
        for case in gate.CASES:
            row, text = fixture(case, "bam_artifact_calibrated")
            result = gate.validate(case, row, text, "bam_artifact_calibrated")
            self.assertEqual(result["errors"], [], case.name)
        row, text = fixture(gate.CASES[0], "bam_gpu_side")
        # Without the anchor-knob echo line the calibrated profile fails closed.
        self.assertEqual(gate.validate(gate.CASES[0], row, text, "bam_artifact_calibrated")["status"], "FAIL")

    def test_command_exports_every_knob_once(self):
        command = gate.command_for(gate.CASES[0], Path("/tmp/v2-test-not-run"), gate.PROFILE_FLAGS["bam_gpu_side"])
        exports = [command[index + 1] for index, token in enumerate(command) if token == "--extra-env"]
        for name, (on, _) in self.M2_KNOBS.items():
            self.assertEqual([export for export in exports if export.startswith(name + "=")], [f"{name}={on}"])

    def test_fixtures_pass_with_profile_evidence_and_fail_closed_without_it(self):
        for case in gate.CASES:
            with self.subTest(case=case.name):
                row, text = fixture(case, "bam_gpu_side")
                result = gate.validate(case, row, text, "bam_gpu_side")
                self.assertEqual(result["errors"], [])
                self.assertEqual(result["feature_profile"], "bam_gpu_side")
        row, text = fixture(gate.CASES[0], "bam_gpu_side")
        for name, (on, off) in self.M2_KNOBS.items():
            title, field, _ = gate.KNOB_ECHOES[name]
            with self.subTest(knob=name):
                # A knob resolved to its default is a mismatch; a knob at default in an
                # old profile is not checked (the cycle gate pins those defaults).
                changed = text.replace(f"{field}={on}", f"{field}={off}")
                self.assertIn(f"runtime_feature_mismatch:0:{field}",
                              gate.feature_profile_errors(row, changed, "bam_gpu_side", 2, "full_cold_storage", 1))
                self.assertEqual([error for error in gate.feature_profile_errors(row, changed, "native_l2_v2", 2,
                                                                                    "full_cold_storage", 1)
                                  if field in error], [])
                without = "".join(line + "\n" for line in text.splitlines() if not line.startswith(title + " partition"))
                self.assertIn(f"missing_knob_evidence:0:{field}",
                              gate.feature_profile_errors(row, without, "bam_gpu_side", 2, "full_cold_storage", 1))
        for drain in ("busy_poll_pending", "publish_pending", "probe_groups_open", "page_pins_live"):
            with self.subTest(drain=drain):
                self.assertIn(f"knob_not_drained:0:{drain}",
                              gate.feature_profile_errors(row, text.replace(f"{drain}=0", f"{drain}=2"), "bam_gpu_side",
                                                          2, "full_cold_storage", 1))
                self.assertTrue(gate.feature_profile_errors(row, text.replace(f"{drain}=0", f"{drain}=-1"), "bam_gpu_side",
                                                            2, "full_cold_storage", 1))
        # A second partition in the v2 ledger without its own knob snapshot fails closed.
        two = text + "".join(line + "\n" for line in text.splitlines() if line.startswith("gids_native_")).replace(
            "gids_native_sidecar[0]_", "gids_native_sidecar[1]_").replace("gids_native_replay[0]_", "gids_native_replay[1]_")
        self.assertIn("missing_knob_evidence:1:mode",
                      gate.feature_profile_errors(row, two, "bam_gpu_side", 2, "full_cold_storage", 1))
        self.assertEqual(gate.validate(gate.CASES[0], row, text, "sidecar_baseline")["errors"],
                         ["unknown_native_feature_profile"])

    def test_knob_snapshot_parser_keeps_the_last_snapshot_and_rejects_malformed_fields(self):
        text = knob_lines(gate.PROFILE_FLAGS["native_l2_v2"]) + knob_lines(gate.PROFILE_FLAGS["bam_gpu_side"])
        lines = gate.knob_partition_stats(text)
        self.assertEqual(lines["GIDS BaM probe grouping"][0]["probe_grouping"], "warp_page")
        self.assertEqual(lines["GIDS storage queue mapping"][0]["requests_by_queue"], "0,0,0,0")
        for bad in ("GIDS BaM publish partition 0: publish_events_enabled\n",
                    "GIDS BaM publish partition 0: a=1 a=2\n"):
            with self.assertRaises(ValueError):
                gate.knob_partition_stats(bad)
        self.assertEqual(gate.knob_partition_stats("GIDS backend partition 0: enabled=1\n"), {})


if __name__ == "__main__":
    unittest.main()
