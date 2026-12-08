#!/usr/bin/env python3
"""Synthetic gate regressions, explicitly not native simulator execution."""
from concurrent.futures import ThreadPoolExecutor
import unittest

import run_stage1_v2_native_validation as old
import stage1_v2_review_validation as gate
from test_stage1_v2_native_validation import fixture as old_fixture

FLAGS = dict(old.PROFILE_FLAGS["native_l2_v2"], GIDS_CONTROL_LAYOUT_RESERVE_DEPTH="4096")


def fixture(mode="full_cold_storage", flags=None):
    flags = FLAGS if flags is None else flags
    row, text = old_fixture(old.CASES[2])
    row.update(gids_config_sq_depth="1024", gids_config_cq_depth="1024", gids_config_cid_count="1024",
               backend_enabled_partitions="1", backend_runtime_print_partitions="1")
    if mode == "cache_api_only":
        row["gids_total_storage_read_requests"] = row["gids_total_storage_read_completions"] = "0"
    native_fields = {match.group(2): match.group(3) for match in old.NATIVE_RE.finditer(text)}
    fields = old.feature_partition_stats(text)[0]
    fields.update({field: "0" for field in gate.REVIEW_FIELDS})
    fields.update(review_accounting_version="1", native_replay_config_validated="1",
                  control_layout_fingerprint="123456789", metadata_atomic_read_phases="4",
                  metadata_atomic_completed_write_phases="4", dma_cq_gate_events="8", dma_cq_gate_checks="8")
    fields.update({field: str(flags[env]) for env, field in gate.ENV_FIELDS.items()})
    if flags["GIDS_METADATA_ATOMIC_SERIALIZATION"] == "0":
        for field in fields:
            if field.startswith("metadata_atomic_") and field != "metadata_atomic_serialization":
                fields[field] = "0"
    if mode != "full_cold_storage" or flags["GIDS_DMA_VISIBILITY"] == "legacy_post_cq":
        for field in fields:
            if field.startswith("dma_cq_") or field.startswith("dma_visibility_"):
                fields[field] = "0"
    if mode == "cache_api_only":
        for field in old.LEDGER_FIELDS:
            fields["traffic_ssd_dma_" + field] = "0"
    if mode == "direct_raw":
        for field in old.NATIVE_FIELDS:
            native_fields[field] = "0"
        for field in old.LEDGER_FIELDS:
            fields["traffic_gpu_replay_" + field] = "0"
    if flags["GIDS_CACHE_REPLAY_HIERARCHY"] == "sidecar":
        fields["native_replay_config_validated"] = "0"
        native_fields = {}
    text = "".join(f"gids_native_sidecar[0]_{key} = {value}\n" for key, value in fields.items())
    text += "".join(f"gids_native_replay[0]_{key} = {value}\n" for key, value in native_fields.items())
    return row, text


def errors(row, text, mode="full_cold_storage", flags=None, depths=None):
    return gate.review_feature_errors(row, text, FLAGS if flags is None else flags, 8, mode,
                                      expected_logical_depths=depths)


class ReviewGateTests(unittest.TestCase):
    def test_ungated_read_write_conserves_phases_without_gate_counts(self):
        flags = dict(FLAGS, GIDS_METADATA_ATOMIC_SERIALIZATION="0", GIDS_METADATA_ATOMIC_TRAFFIC="read_write")
        row, text = fixture(flags=flags)
        for name in ("metadata_atomic_read_phases", "metadata_atomic_completed_write_phases"):
            text = text.replace(f"_{name} = 0", f"_{name} = 4")
        text += "gids_native_sidecar[0]_metadata_atomic_traffic = read_write\n"
        text += "gids_native_sidecar[0]_metadata_atomic_two_phase = 1\n"
        text += "gids_native_sidecar[0]_metadata_atomic_two_phase_events = 4\n"
        self.assertEqual(errors(row, text, flags=flags), [])
        self.assertTrue(errors(row, text.replace("_metadata_atomic_two_phase_events = 4", "_metadata_atomic_two_phase_events = 5"), flags=flags))
        self.assertTrue(errors(row, text.replace("_metadata_atomic_acquires = 0", "_metadata_atomic_acquires = 1"), flags=flags))

    def test_explicit_contract_requires_echo_and_complete_phase_evidence(self):
        row, text = fixture()
        for env, value in (("GIDS_METADATA_ATOMIC_TRAFFIC", "read_write"),
                           ("GIDS_CONTROL_HIERARCHY", "native_l2_icnt"),
                           ("GIDS_CONTROL_ISSUE_ACCOUNTING", "steal_slots"),
                           ("GIDS_CONTROL_RESPONSE_WAKEUP", "1")):
            self.assertTrue(errors(row, text, flags=dict(FLAGS, **{env: value})))

    def test_three_way_fixture_shapes(self):
        for mode in old.scaling.VALID_MODES:
            row, text = fixture(mode)
            self.assertEqual(errors(row, text, mode), [])

    def test_supported_one_factor_ablation_flags(self):
        variations = (dict(GIDS_METADATA_ATOMIC_SERIALIZATION="0"),
                      dict(GIDS_DMA_VISIBILITY="legacy_post_cq"),
                      dict(GIDS_CACHE_REPLAY_HIERARCHY="sidecar"),
                      dict(GIDS_CONTROL_SHARED_ADDRESSES="0", GIDS_METADATA_ATOMIC_SERIALIZATION="0"))
        for variation in variations:
            flags = dict(FLAGS, **variation)
            row, text = fixture(flags=flags)
            self.assertEqual(errors(row, text, flags=flags), [])

    def test_every_new_field_required(self):
        row, text = fixture()
        for field in gate.REVIEW_FIELDS:
            stripped = "\n".join(line for line in text.splitlines() if not line.startswith(f"gids_native_sidecar[0]_{field} ="))
            self.assertIn("missing_review_counter:0:" + field, errors(row, stripped))

    def test_balanced_aggregate_ledgers_do_not_mask_missing_issue_checks(self):
        row, text = fixture()
        for field, old_value, new_value in (("dma_cq_gate_checks", 8, 7),
                                           ("dma_cq_gate_events", 8, 7),
                                           ("metadata_atomic_read_phases", 4, 3),
                                           ("metadata_atomic_completed_write_phases", 4, 3)):
            changed = text.replace(f"_{field} = {old_value}\n", f"_{field} = {new_value}\n")
            self.assertTrue(errors(row, changed), field)

    def test_actual_path_order_violation_counters_fail(self):
        row, text = fixture()
        for field in ("metadata_atomic_ordering_violations", "dma_cq_ordering_violations"):
            self.assertTrue(errors(row, text.replace(f"_{field} = 0\n", f"_{field} = 1\n")))

    def test_direct_requires_eager_capability_but_no_replay(self):
        row, text = fixture("direct_raw")
        self.assertIn("runtime_capability_mismatch:0:native_replay_config_validated",
                      errors(row, text.replace("_native_replay_config_validated = 1", "_native_replay_config_validated = 0"), "direct_raw"))
        changed = text.replace("gids_native_replay[0]_issued = 0", "gids_native_replay[0]_issued = 1")
        self.assertIn("direct_mode_exercised_native_replay:0:issued", errors(row, changed, "direct_raw"))
        for field in ("parent_local_returns", "admission_rejections"):
            changed = text.replace(f"gids_native_replay[0]_{field} = 0", f"gids_native_replay[0]_{field} = 1")
            self.assertIn("direct_mode_exercised_native_replay:0:" + field, errors(row, changed, "direct_raw"))

    def test_entire_idle_partition_missing_cannot_hide_in_equal_sets(self):
        row, text = fixture()
        row.update(backend_enabled_partitions="16", backend_runtime_print_partitions="16")
        active = gate.review_runtime_stats(text)[0]
        idle = dict(active)
        for field in idle:
            if (field.startswith("traffic_") and field != "traffic_accounting_version") or (
                    field.startswith("metadata_atomic_") and field != "metadata_atomic_serialization") or (
                    field.startswith("dma_visibility_") or field.startswith("dma_cq_")):
                idle[field] = "0"
        for pid in range(1, 16):
            text += "".join(f"gids_native_sidecar[{pid}]_{key} = {value}\n" for key, value in idle.items())
            text += f"gids_native_replay[{pid}]_hierarchy_level = native_l2_icnt\n"
            text += "".join(f"gids_native_replay[{pid}]_{field} = 0\n" for field in old.NATIVE_FIELDS)
        self.assertEqual(errors(row, text), [])
        missing = "\n".join(line for line in text.splitlines() if "[15]_" not in line)
        rejected = errors(row, missing)
        self.assertIn("control_snapshot_configured_partition_coverage", rejected)
        self.assertIn("native_snapshot_configured_partition_coverage", rejected)

    def test_invalid_or_missing_configured_partition_counts_fail_closed(self):
        row, text = fixture()
        for field in ("backend_enabled_partitions", "backend_runtime_print_partitions"):
            for value in (None, "0", "2", "NaN"):
                self.assertTrue(errors(dict(row, **{field: value}), text))

    def test_geometry_and_exact_logical_capacity(self):
        row, text = fixture()
        self.assertEqual(errors(row, text, depths=dict(sq=1024, cq=1024, cid=1024)), [])
        self.assertIn("logical_depth_mismatch:sq", errors(row, text, depths=dict(sq=512, cq=1024, cid=1024)))
        self.assertIn("logical_depth_exceeds_physical_layout:sq", errors(row, text, depths=dict(sq=8192, cq=1024, cid=1024)))

    def test_zero_reserve_compatibility(self):
        flags = dict(FLAGS, GIDS_CONTROL_LAYOUT_RESERVE_DEPTH="0")
        row, text = fixture(flags=flags)
        self.assertEqual(errors(row, text, flags=flags), [])

    def test_product_specific_512_byte_dma_pages(self):
        row, text = fixture()
        text = text.replace("_traffic_ssd_dma_issued = 512", "_traffic_ssd_dma_issued = 64")
        text = text.replace("_traffic_ssd_dma_completed = 512", "_traffic_ssd_dma_completed = 64")
        text = text.replace("_traffic_ssd_dma_write_bytes = 32768", "_traffic_ssd_dma_write_bytes = 4096")
        text = text.replace("_traffic_ssd_dma_completed_bytes = 32768", "_traffic_ssd_dma_completed_bytes = 4096")
        self.assertEqual(gate.review_feature_errors(row, text, FLAGS, 8, "full_cold_storage", expected_page_bytes=512), [])
        self.assertIn("ssd_dma_primary_page_byte_conservation", errors(row, text))
        for invalid in (0, 63, "NaN"):
            self.assertTrue(gate.review_feature_errors(row, text, FLAGS, 8, "full_cold_storage", expected_page_bytes=invalid))

    def test_duplicate_nonfinite_fractional_and_negative_fail_closed(self):
        row, text = fixture()
        self.assertIn("duplicate_review_counter:0:dma_cq_gate_checks", errors(row, text + "gids_native_sidecar[0]_dma_cq_gate_checks = 8\n"))
        for value in ("NaN", "Inf", "-1", "1.5"):
            self.assertTrue(errors(row, text.replace("_dma_cq_gate_checks = 8", "_dma_cq_gate_checks = " + value)))

    def test_parallel_profiles_do_not_mutate_shared_registry(self):
        original = {name: dict(value) for name, value in old.PROFILE_FLAGS.items()}
        def check(index):
            flags = dict(FLAGS, GIDS_METADATA_ATOMIC_SERIALIZATION=str(index % 2))
            row, text = fixture(flags=flags)
            return errors(row, text, flags=flags)
        with ThreadPoolExecutor(max_workers=4) as executor:
            self.assertTrue(all(not result for result in executor.map(check, range(100))))
        self.assertEqual(original, old.PROFILE_FLAGS)


if __name__ == "__main__":
    unittest.main()
