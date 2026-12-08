#!/usr/bin/env python3
"""Source-qualified NVMe product profiles must not invent calibration evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import storage_device_profiles as profiles


class StorageDeviceProfileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gids-device-profile-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.loaded = {name: profiles.load_profile(path)
                       for name, path in profiles.PROFILE_PATHS.items()}

    def profile(self, identity="samsung_980pro"):
        return copy.deepcopy(self.loaded[identity])

    def resolve(self, identity="samsung_980pro", **changes):
        args = {"request_bytes": 4096, "core_clock_mhz": 1410, "ssd_count": 1}
        args.update(changes)
        return profiles.resolve_profile(self.loaded[identity], **args)

    def write_profile(self, value, name="test-profile.json"):
        path = self.directory / name
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")
        return path

    def invalid(self, path, value, *, identity="samsung_980pro"):
        profile = self.profile(identity)
        current = profile
        for key in path[:-1]:
            current = current[key]
        current[path[-1]] = value
        with self.assertRaises(ValueError):
            profiles.validate_profile(profile)

    def test_exactly_two_independently_named_nvme_families(self):
        self.assertEqual(set(self.loaded), {"intel_optane_p5800x", "samsung_980pro"})
        self.assertEqual(self.loaded["intel_optane_p5800x"]["media_family"], "optane_3d_xpoint")
        self.assertEqual(self.loaded["samsung_980pro"]["media_family"], "nand_flash")
        for name, profile in self.loaded.items():
            with self.subTest(name=name):
                self.assertEqual(profile["profile_id"], name)
                self.assertEqual(profile["transport"], "nvme_pcie")
                self.assertEqual(profile["scope"], "homogeneous_read_only_effective_envelope")
                self.assertEqual(profile["interface"], {
                    "pcie_generation": 4, "lanes": 4, "capacity_gb": None})

    def test_per_device_envelopes_remain_fixed_for_every_count_one_to_ten(self):
        expected = {"intel_optane_p5800x": {512: 5.1, 4096: 1.5},
                    "samsung_980pro": {512: 0.8, 4096: 0.8}}
        for identity, sizes in expected.items():
            for size, rate in sizes.items():
                for count in range(1, 11):
                    with self.subTest(identity=identity, size=size, count=count):
                        value = self.resolve(identity, request_bytes=size, ssd_count=count)
                        self.assertEqual(value["read_miops_per_ssd"], rate)
                        self.assertAlmostEqual(value["target_miops"], rate * count)
                        self.assertEqual(value["ssd_count"], count)
                        self.assertEqual(value["environment"]["GIDS_ACTIVE_SSDS"], str(count))
                        self.assertEqual(value["environment"]["GIDS_STORAGE_TARGET_MIOPS"], "0")
                        self.assertEqual(value["environment"]["GIDS_STORAGE_READ_TARGET_MIOPS"], "0")
                        self.assertIn("not_array_observation_fit", value["scaling_basis"])
        self.assertEqual(self.resolve("intel_optane_p5800x", request_bytes=512,
                                      ssd_count=10)["target_miops"], 51.0)

    def test_a100_and_h100_clock_conversion_does_not_relabel_device(self):
        expected = {"intel_optane_p5800x": (11000, 15510, 21780),
                    "samsung_980pro": (324000, 456840, 641520)}
        for identity, (ns, a100, h100) in expected.items():
            for clock, cycles in ((1410, a100), (1980, h100)):
                with self.subTest(identity=identity, clock=clock):
                    result = self.resolve(identity, core_clock_mhz=clock)
                    self.assertEqual(result["latency_ns"], ns)
                    self.assertEqual(result["latency_cycles"], cycles)
                    self.assertEqual(result["profile_id"], identity)
                    self.assertEqual(result["environment"]["GIDS_STORAGE_READ_LATENCY"], str(cycles))
                    self.assertEqual(result["environment"]["GIDS_STORAGE_LATENCY"], str(cycles))

    def test_fractional_mhz_uses_ceil_without_truncation(self):
        for clock in ("1410.000001", Decimal("1410.000001"), 1410.000001):
            self.assertEqual(profiles.ns_to_cycles(11000, clock), 15511)
            self.assertEqual(profiles.ns_to_cycles(324000, clock), 456841)
        self.assertEqual(profiles.ns_to_cycles(1, "0.000001"), 1)
        self.assertEqual(profiles.ns_to_cycles(11000, "1410.125"), 15512)
        self.assertEqual(profiles.ns_to_cycles(324000, "1980.125"), 641561)

    def test_clock_requires_integral_hertz_and_bounded_cycles(self):
        for clock in ("1410.0000001", "0.0000001", "1e-7", 2**63):
            with self.subTest(clock=clock), self.assertRaises(ValueError):
                profiles.ns_to_cycles(11000, clock)
        with self.assertRaises(ValueError):
            profiles.ns_to_cycles(2**63 - 1, 1001)
        self.assertEqual(profiles.ns_to_cycles(2**63 - 1, 1000), 2**63 - 1)

    def test_invalid_numeric_runtime_arguments(self):
        bad = (-1, 0, True, False, float("nan"), float("inf"), -float("inf"), None)
        for key in ("request_bytes", "ssd_count", "controller_queue_depth", "core_clock_mhz"):
            for value in bad:
                if key == "controller_queue_depth" and value is None:
                    continue  # None selects the profile's documented experiment QD.
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.resolve(**{key: value})
        for key in ("request_bytes", "ssd_count", "controller_queue_depth"):
            for value in ("1", 1.5, Decimal("1")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.resolve(**{key: value})
        for value in ("NaN", "Infinity", "-Infinity", "nonnumeric", [], {}):
            with self.subTest(clock=value), self.assertRaises(ValueError):
                self.resolve(core_clock_mhz=value)

    def test_unsupported_sizes_and_non_read_operations_fail_closed(self):
        for identity in self.loaded:
            for size in (1, 64, 128, 513, 1024, 8192):
                with self.subTest(identity=identity, size=size), self.assertRaises(ValueError):
                    self.resolve(identity, request_bytes=size)
            for operation in ("write", "mixed", "readwrite", "READ", "", None, True):
                with self.subTest(identity=identity, operation=operation), self.assertRaises(ValueError):
                    self.resolve(identity, operation=operation)

    def test_fixed_qp128_and_controller_uint32_boundaries(self):
        self.assertEqual(self.resolve(ssd_count=128)["ssd_count"], 128)
        with self.assertRaises(ValueError):
            self.resolve(ssd_count=129)
        self.assertEqual(self.resolve(controller_queue_depth=2**32 - 1)["controller_queue_depth"],
                         2**32 - 1)
        with self.assertRaises(ValueError):
            self.resolve(controller_queue_depth=2**32)
        self.invalid(("controller", "queue_depth"), 2**32)

    def test_controller_default_uses_profile_setting_and_override_is_explicit(self):
        raw = self.profile()
        raw.pop("_profile_path")
        raw.pop("_profile_sha256")
        raw["controller"]["queue_depth"] = 128
        for extra in ({}, {"controller_queue_depth": None}):
            result = profiles.resolve_profile(raw, request_bytes=512, core_clock_mhz=1410,
                                              ssd_count=1, **extra)
            self.assertEqual(result["controller_queue_depth"], 128)
            self.assertEqual(result["environment"]["GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH"], "128")
        result = profiles.resolve_profile(raw, request_bytes=512, core_clock_mhz=1410,
                                          ssd_count=1, controller_queue_depth=256)
        self.assertEqual(result["controller_queue_depth"], 256)

    def test_loaded_latency_and_no_hardware_validation_claim(self):
        for identity, profile in self.loaded.items():
            with self.subTest(identity=identity):
                result = self.resolve(identity)
                self.assertEqual(profile["latency"]["semantics"], "loaded_mean_effective_anchor")
                self.assertEqual(result["latency_semantics"], profiles.LATENCY_SEMANTICS)
                self.assertEqual(result["evidence_class"],
                                 "configured_effective_envelope_not_hardware_validation")
                self.assertEqual(profile["controller"]["basis"],
                                 "experiment_setting_not_hardware_maximum")
                self.assertTrue(any("double-count" in line for line in result["limitations"]))
                self.assertEqual(profile["latency"]["source"], "bam_paper")

    def test_samsung_raw_two_device_observation_is_not_linear_envelope(self):
        result = self.resolve(ssd_count=2)
        observation = next(row for row in result["observations"] if row["ssd_count"] == 2)
        self.assertEqual(observation["reported_miops"], 1.52355)
        self.assertEqual(observation["requests"], 262144)
        self.assertEqual(observation["elapsed_us"], 172061)
        self.assertEqual(observation["request_bytes"], 4096)
        self.assertAlmostEqual(observation["requests"] / observation["elapsed_us"],
                               observation["reported_miops"], places=5)
        self.assertEqual(result["target_miops"], 1.6)
        self.assertNotEqual(result["target_miops"], observation["reported_miops"])
        self.assertEqual(result["rate_basis"], "paper_range_upper_envelope_not_raw_observation")
        self.assertEqual(self.profile()["read_points"]["512"]["source"], "bam_paper")
        self.assertTrue(all(row["request_bytes"] == 4096 for row in result["observations"]))

    def test_optane_raw_observations_are_not_imposed_array_caps(self):
        result = self.resolve("intel_optane_p5800x", request_bytes=512, ssd_count=10)
        raw, endpoint = result["observations"]
        self.assertEqual(raw["reported_miops"], 4.90356)
        self.assertEqual(raw["requests"], 262144)
        self.assertEqual(raw["elapsed_us"], 53459.9)
        self.assertEqual(endpoint["reported_miops"], 45.8)
        self.assertEqual(result["target_miops"], 51.0)
        self.assertEqual(result["environment"]["GIDS_STORAGE_TARGET_MIOPS"], "0")

    def test_no_invented_byte_bandwidth_tail_or_write_latency(self):
        for identity, profile in self.loaded.items():
            result = self.resolve(identity)
            with self.subTest(identity=identity):
                self.assertFalse(result["independent_bandwidth_cap"])
                for key in ("read_gbps", "write_gbps", "shared_gbps"):
                    self.assertIsNone(profile["bandwidth"][key])
                for key in ("unloaded_read_ns", "write_ns", "distribution"):
                    self.assertIsNone(profile["latency"][key])
                for key, value in result["environment"].items():
                    if ("BANDWIDTH" in key or "JITTER" in key or "TAIL_EXTRA" in key
                            or "TAIL_PPM" in key or key in {
                                "GIDS_STORAGE_WRITE_LATENCY", "GIDS_STORAGE_WRITE_TARGET_MIOPS",
                                "GIDS_STORAGE_WRITE_MIOPS_PER_SSD"}):
                        self.assertEqual(value, "0", key)
                self.assertEqual(result["environment"]["GIDS_STORAGE_PROFILE_READ_ONLY"], "1")

    def test_write_iops_are_reference_metadata_only(self):
        expected = {"intel_optane_p5800x": {"512": 1.0, "4096": 1.5},
                    "samsung_980pro": {"512": 0.172, "4096": 0.172}}
        for identity, sizes in expected.items():
            for size, rate in sizes.items():
                self.assertEqual(self.loaded[identity]["write_reference_points"][size]["miops"], rate)
            self.assertEqual(self.resolve(identity)["environment"]["GIDS_STORAGE_WRITE_MIOPS_PER_SSD"], "0")

    def test_pmem_dimm_and_other_samsung_models_cannot_replace_identity(self):
        for identity in self.loaded:
            for key, value in (("transport", "pmem_dimm"), ("transport", "byte_addressable"),
                               ("media_family", "persistent_memory_dimm"),
                               ("profile_id", "samsung_pm1735"), ("profile_id", "intel_optane_dimm")):
                with self.subTest(identity=identity, key=key, value=value):
                    self.invalid((key,), value, identity=identity)
        self.invalid(("media_family",), "optane_3d_xpoint")
        self.invalid(("scope",), "mixed_read_write")

    def test_positive_integer_profile_fields_reject_bool_nonfinite_and_fractional(self):
        paths = (("schema_version",), ("controller", "count"), ("controller", "queue_depth"),
                 ("latency", "effective_read_ns"), ("observations", 0, "ssd_count"),
                 ("observations", 0, "request_bytes"), ("observations", 0, "requests"))
        for path in paths:
            for value in (-1, 0, True, False, float("nan"), float("inf"), 1.5, "1", None, 2**63):
                with self.subTest(path=path, value=value):
                    self.invalid(path, value)

    def test_rates_and_observations_reject_invalid_decimal_numbers(self):
        paths = (("read_points", "512", "miops"), ("write_reference_points", "4096", "miops"),
                 ("observations", 0, "reported_miops"), ("observations", 0, "elapsed_us"))
        for path in paths:
            for value in (-1, 0, True, False, float("nan"), float("inf"), -float("inf"),
                          "NaN", "Infinity", "invalid", None, [], {}, 2**63):
                with self.subTest(path=path, value=value):
                    self.invalid(path, value)

    def test_unsupported_hardware_or_uncalibrated_fields_are_rejected(self):
        for path, value in ((("interface", "pcie_generation"), 5), (("interface", "lanes"), True),
                            (("interface", "capacity_gb"), 1000), (("controller", "count"), 2),
                            (("controller", "basis"), "measured_hardware_maximum"),
                            (("latency", "semantics"), "unloaded_media_latency"),
                            (("latency", "unloaded_read_ns"), 25000),
                            (("latency", "write_ns"), 324000),
                            (("latency", "distribution"), {"p99": 324000}),
                            (("bandwidth", "read_gbps"), 3.2768),
                            (("bandwidth", "write_gbps"), 5.0),
                            (("bandwidth", "shared_gbps"), 7.0),
                            (("bandwidth", "basis"), "read_iops_times_request_bytes")):
            with self.subTest(path=path, value=value):
                self.invalid(path, value)

    def test_unknown_fields_missing_fields_and_unsupported_schema_rejected(self):
        for path in ((), ("interface",), ("controller",), ("latency",), ("bandwidth",),
                     ("read_points", "512"), ("write_reference_points", "512"),
                     ("observations", 0), ("sources", "bam_paper")):
            profile = self.profile()
            node = profile
            for key in path:
                node = node[key]
            node["unknown_option"] = True
            with self.subTest(path=path), self.assertRaises(ValueError):
                profiles.validate_profile(profile)
        for field in ("latency", "sources", "observations", "bandwidth", "limitations"):
            profile = self.profile()
            del profile[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                profiles.validate_profile(profile)
        self.invalid(("schema_version",), 2)
        self.invalid(("read_points",), {})
        self.invalid(("write_reference_points",), {})
        self.invalid(("product",), " ")
        self.invalid(("limitations",), [])

    def test_duplicate_json_keys_at_top_level_or_nested_are_rejected(self):
        for raw in ('{"profile_id":"intel_optane_p5800x","profile_id":"samsung_980pro"}',
                    '{"latency":{"effective_read_ns":11000,"effective_read_ns":324000}}'):
            path = self.directory / "duplicate.json"
            path.write_text(raw, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate profile key"):
                profiles.load_profile(path)

    def test_json_nan_and_infinity_constants_are_rejected(self):
        for raw in ('{"value":NaN}', '{"value":Infinity}', '{"value":-Infinity}'):
            path = self.directory / "nonfinite.json"
            path.write_text(raw, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonfinite profile value"):
                profiles.load_profile(path)
        path = self.directory / "overflow.json"
        path.write_text(json.dumps(self.profile()).replace('"effective_read_ns": 324000',
                                                         '"effective_read_ns": 1e999'), encoding="utf-8")
        with self.assertRaises(ValueError):
            profiles.load_profile(path)

    def test_profile_path_and_digest_identify_exact_loaded_bytes(self):
        for identity, original in self.loaded.items():
            path = self.write_profile(original, identity + ".json")
            raw = path.read_bytes()
            loaded = profiles.load_profile(path)
            result = profiles.resolve_profile(loaded, request_bytes=512, core_clock_mhz=1410, ssd_count=1)
            self.assertEqual(loaded["_profile_path"], str(path.resolve()))
            self.assertEqual(loaded["_profile_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["profile_path"], str(path.resolve()))
            self.assertEqual(result["profile_sha256"], hashlib.sha256(raw).hexdigest())
            path.write_bytes(raw + b"\n")
            self.assertNotEqual(profiles.load_profile(path)["_profile_sha256"], result["profile_sha256"])

    def test_mutated_loaded_profile_cannot_keep_original_hash(self):
        loaded = self.profile()
        loaded["controller"]["queue_depth"] = 128
        with self.assertRaisesRegex(ValueError, "changed in memory or on disk"):
            profiles.resolve_profile(loaded, request_bytes=4096, core_clock_mhz=1410, ssd_count=1)

    def test_mutated_disk_profile_requires_reload(self):
        raw = self.profile()
        path = self.write_profile(raw)
        loaded = profiles.load_profile(path)
        raw["controller"]["queue_depth"] = 128
        self.write_profile(raw)
        with self.assertRaisesRegex(ValueError, "changed in memory or on disk"):
            profiles.resolve_profile(loaded, request_bytes=4096, core_clock_mhz=1410, ssd_count=1)
        reloaded = profiles.load_profile(path)
        result = profiles.resolve_profile(reloaded, request_bytes=4096, core_clock_mhz=1410, ssd_count=1)
        self.assertEqual(result["controller_queue_depth"], 128)
        self.assertNotEqual(result["profile_sha256"], loaded["_profile_sha256"])

    def test_loaded_profile_identity_fields_must_be_paired_and_nonempty(self):
        for key in ("_profile_path", "_profile_sha256"):
            for value in ("", None, True, []):
                loaded = self.profile()
                loaded[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    profiles.resolve_profile(loaded, request_bytes=4096, core_clock_mhz=1410,
                                             ssd_count=1)
            loaded = self.profile()
            del loaded[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                profiles.resolve_profile(loaded, request_bytes=4096, core_clock_mhz=1410, ssd_count=1)
        loaded = self.profile()
        loaded["_profile_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            profiles.resolve_profile(loaded, request_bytes=4096, core_clock_mhz=1410, ssd_count=1)

    def test_source_provenance_has_local_hashes_and_stable_paper_version(self):
        for identity, profile in self.loaded.items():
            with self.subTest(identity=identity):
                self.assertEqual(profile["sources"]["bam_paper"]["url"],
                                 "https://arxiv.org/pdf/2203.04910v3")
                self.assertIn("Section 2.2", profile["sources"]["bam_paper"]["location"])
                for source in profile["sources"].values():
                    self.assertTrue(source["url"].startswith("https://"))
                    if "local_path" in source:
                        raw = (profiles.REPO_ROOT / source["local_path"]).read_bytes()
                        self.assertEqual(source["sha256"], hashlib.sha256(raw).hexdigest())
                result = self.resolve(identity)
                self.assertEqual(result["sources"], profile["sources"])
                self.assertEqual(result["observations"], profile["observations"])

    def test_invalid_or_missing_source_references_fail_closed(self):
        for path in (("latency", "source"), ("read_points", "512", "source"),
                     ("write_reference_points", "512", "source"), ("observations", 0, "source")):
            for value in ("absent_source", "", None, True, [], {}):
                with self.subTest(path=path, value=value):
                    self.invalid(path, value)
        self.invalid(("sources",), {})
        self.invalid(("sources", "bam_paper", "url"), "http://arxiv.org/pdf/2203.04910v3")
        self.invalid(("sources", "bam_paper", "url"), "")

    def test_local_artifact_tampering_rejected_without_touching_real_artifacts(self):
        profile = self.profile()
        for name, source in profile["sources"].items():
            if "local_path" in source:
                path = self.directory / (name + ".log")
                path.write_bytes(b"frozen artifact observation\n")
                source["local_path"] = path.name
                source["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch.object(profiles, "REPO_ROOT", self.directory):
            profiles.validate_profile(profile)
            (self.directory / "bam_two_samsung.log").write_bytes(b"tampered artifact\n")
            with self.assertRaisesRegex(ValueError, "local source hash mismatch"):
                profiles.validate_profile(profile)

    def test_local_source_path_escape_hash_format_and_missing_pair_rejected(self):
        for path, value in ((("sources", "bam_one_samsung", "local_path"), "../outside.log"),
                            (("sources", "bam_one_samsung", "sha256"), "A" * 64),
                            (("sources", "bam_one_samsung", "sha256"), "0" * 63),
                            (("sources", "bam_one_samsung", "sha256"), "0" * 64)):
            with self.subTest(path=path, value=value):
                self.invalid(path, value)
        for key in ("local_path", "sha256"):
            profile = self.profile()
            del profile["sources"]["bam_one_samsung"][key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                profiles.validate_profile(profile)

    def test_raw_observation_pairs_and_arithmetic_cannot_be_relabelled(self):
        for value in (1.6, 0.8, 5.1):
            with self.subTest(value=value):
                self.invalid(("observations", 1, "reported_miops"), value)
        for key in ("requests", "elapsed_us"):
            profile = self.profile()
            del profile["observations"][0][key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                profiles.validate_profile(profile)
        self.invalid(("observations",), {"reported_miops": 1.6})

    def test_envelope_range_and_size_classification_are_validated(self):
        for bounds in ([0.8, 0.7], [0.7], [0.7, 0.8, 0.9], "0.7:0.8", [True, 0.8],
                       [0.7, float("inf")], [0.7, float("nan")], [0.9, 1.0]):
            with self.subTest(bounds=bounds):
                self.invalid(("read_points", "512", "reported_range_miops"), bounds)
        self.invalid(("read_points", "512", "basis"), "measured_raw_observation")
        for value in (None, True, [], {}):
            with self.subTest(malformed_basis=value):
                self.invalid(("read_points", "512", "basis"), value)
        profile = self.profile()
        profile["read_points"]["8192"] = profile["read_points"]["512"]
        with self.assertRaises(ValueError):
            profiles.validate_profile(profile)

    def test_inherited_gids_settings_are_removed_without_altering_input(self):
        inherited = {"PATH": "/toolchain/bin", "LD_LIBRARY_PATH": "/toolchain/lib",
                     "CUDA_VISIBLE_DEVICES": "0", "GIDS_STORAGE_TARGET_MIOPS": "999",
                     "GIDS_STORAGE_READ_LATENCY": "20", "GIDS_STORAGE_TAIL_PPM": "999999",
                     "GIDS_ACTIVE_SSDS": "100", "GIDS_FAKE_FUTURE_CONTROL": "1",
                     "GIDS_PROGRESS_FILE": "/previous/experiment.jsonl", "NOT_GIDS": "retain"}
        original = inherited.copy()
        clean = profiles.clean_profile_environment(inherited)
        self.assertEqual(clean, {key: value for key, value in inherited.items()
                                 if not key.startswith("GIDS_")})
        self.assertEqual(inherited, original)
        resolved = self.resolve()
        clean.update(resolved["environment"])
        self.assertEqual(clean["GIDS_STORAGE_READ_LATENCY"], "456840")
        self.assertEqual(clean["GIDS_STORAGE_TARGET_MIOPS"], "0")
        self.assertEqual(clean["LD_LIBRARY_PATH"], "/toolchain/lib")
        self.assertNotIn("GIDS_FAKE_FUTURE_CONTROL", clean)

    def test_every_profile_owned_environment_key_rejects_override_even_equal_value(self):
        result = self.resolve()
        for key, value in result["environment"].items():
            for replacement in (value, "", "999"):
                with self.subTest(key=key, value=replacement), self.assertRaises(ValueError):
                    profiles.reject_profile_overrides([key + "=" + replacement], result)

    def test_extra_environment_keys_are_syntactically_checked(self):
        result = self.resolve()
        for entry in ("missing_equals", "=empty_name", "1BAD=value", "BAD-NAME=value",
                      " BAD=value", "BAD NAME=value", "NAME\n=value"):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                profiles.reject_profile_overrides([entry], result)
        profiles.reject_profile_overrides(["CUDA_VISIBLE_DEVICES=", "SAFE_VALUE=a=b"], result)


if __name__ == "__main__":
    unittest.main()
