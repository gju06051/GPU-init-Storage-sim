#!/usr/bin/env python3
"""Verify the regression cannot silently shrink away the 4 GiB boundary."""

from pathlib import Path
import unittest

import run_stage1_address_preflight as preflight


class AddressPreflightTests(unittest.TestCase):
    def marker(self, **overrides):
        fields = {"storage_base": "0xc0000000", "storage_bytes": "1073741824",
                  "storage_end": "0x100000000", "sink_base": "0x100000000",
                  "indices_base": "0x100000100", "indices": "32",
                  "unique_pages": "32", "total_pages": "262144"}
        fields.update(overrides)
        return preflight.ADDRESS_PREFIX + " ".join(f"{name}={value}" for name, value in fields.items())

    def test_high_address_unique_marker(self):
        self.assertEqual(preflight.address_errors(self.marker()), [])

    def test_missing_duplicate_invalid_and_truncated_markers_fail(self):
        for text in ("", self.marker() + "\n" + self.marker(), self.marker(indices="nan"),
                     preflight.ADDRESS_PREFIX + "indices=32"):
            self.assertTrue(preflight.address_errors(text))

    def test_low_address_indices_do_not_exercise_bug(self):
        self.assertIn("did_not_exercise_above_4gib_indices_and_sink",
                      preflight.address_errors(self.marker(indices_base="0x200000")))

    def test_repeated_pages_or_smaller_allocation_fail(self):
        for field, value in (("unique_pages", "1"), ("indices", "31"),
                             ("storage_bytes", "131072"), ("total_pages", "32")):
            self.assertIn("host_address_shape:" + field,
                          preflight.address_errors(self.marker(**{field: value})))

    def test_corrupt_extent_fails(self):
        self.assertIn("storage_address_extent_mismatch",
                      preflight.address_errors(self.marker(storage_end="0x100000001")))

    def test_command_keeps_full_allocation_and_model_only_reduces_producers(self):
        families = preflight.families
        manifest = families.scaling.load_manifest(families.scaling.DEFAULT_MANIFEST)
        gpu = "bam_a100_pcie4"
        rows = families.build_plan(manifest, ["samsung_980pro"], [gpu], [1, 2],
                                   list(families.MODES), 4096, {gpu: 1410})
        self.assertEqual(len(rows), 6)
        for row, resolved in rows:
            output = Path("/tmp/address-preflight-plan-only")
            full, full_budget = families.command_for(row, resolved, manifest, output, 1, 600)
            command, budget = preflight.command_for(row, resolved, manifest, output, 600)
            expected = list(full)
            families.set_environment(expected, {"GIDS_SCADA_THREADS": "32"})
            self.assertEqual(command, expected)
            self.assertEqual(budget, full_budget)
            self.assertEqual(command[command.index("--gids-cache-capacity") + 1], "1073741824")
            self.assertIn("GIDS_SCADA_LOCALITY_PAGES=" + str(262144 // row.ssd_count), command)
            self.assertIn("GIDS_STORAGE_READ_LATENCY=456840", command)


if __name__ == "__main__":
    unittest.main()
