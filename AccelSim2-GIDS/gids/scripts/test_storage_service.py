#!/usr/bin/env python3
"""M4-1 storage service interface: compiled contracts, evidence-line parsing, source pins.

The compiled harness (gids/tests/storage_service_unit.cc) links the shipped
gids_storage_service.cc and gids_ssd_model.cc and checks the ps<->cycle
tie-break, the envelope's bit-for-bit agreement with the inline
ssd_array_model arithmetic, refusal, trace replay, hybrid drift counters and
the interface defaults.  The Python tests pin the knob's name/default/values
and abort message in gids_backend.cc, the CMake source list, and the
evidence-line parser on a real snapshot of the M4-1 envelope demo.
"""

from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import unittest

import storage_service_stats as stats


GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
BACKEND = CORE / "gids_backend.cc"

ENVELOPE_LINE = (
    "GIDS storage service partition 0: storage_service=envelope service_name=envelope "
    "storage_service_submitted=1 storage_service_refused=0 storage_service_completed=1 "
    "storage_service_parked=0 storage_service_parked_max=1 storage_service_late_visibility=0 "
    "storage_service_late_visibility_cycles=0 storage_service_prediction_mismatches=0 "
    "storage_service_core_clock_hz=1980000000 service_submitted=15 service_refused=0 "
    "service_completed=15 service_pending=0 service_now_ps=120345959 "
    "service_core_clock_hz=1980000000 service_iops_unit_bytes=512\n"
)


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled storage-service harness")
class CompiledStorageServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-storage-service-unit-")
        cls.binary = Path(cls.temporary.name) / "storage_service_unit"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        "-I", str(CORE), str(GIDS / "tests/storage_service_unit.cc"),
                        str(CORE / "gids_storage_service.cc"), str(CORE / "gids_ssd_model.cc"),
                        "-o", str(cls.binary)], check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_shipped_service_contracts_hold(self):
        result = subprocess.run([str(self.binary)], capture_output=True, text=True,
                                preexec_fn=no_core_dump)
        self.assertEqual(result.returncode, 0, result.stderr)
        for marker in ("ps_cycle ok", "envelope_inline hz=1980000000 ok", "envelope_refusal ok",
                       "trace ok", "hybrid ok", "interface_defaults ok"):
            self.assertIn(marker, result.stdout)


class StorageServiceSourceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = BACKEND.read_text(encoding="utf-8")

    def test_knob_name_default_and_values(self):
        self.assertIn('env_str("GIDS_STORAGE_SERVICE", "legacy")', self.backend)
        for value in stats.ENV_VALUES:
            self.assertIn(f'strcmp(value, "{value}") == 0', self.backend)
        self.assertIn("Unsupported GIDS_STORAGE_SERVICE=%s; use legacy, envelope, trace", self.backend)
        self.assertEqual(stats.ENV_DEFAULT, "legacy")

    def test_backend_pulls_completions_by_time_not_at_submit(self):
        # The interface returns nothing at submit; the backend advances the
        # service to its own clock and pops completions whose done time passed.
        self.assertIn("->advance_to(", self.backend)
        self.assertIn("->pop_completion(", self.backend)
        self.assertIn("->submit(", self.backend)

    def test_cmake_lists_the_service_source(self):
        cmake = (CORE / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("gids_storage_service.cc", cmake)

    def test_header_documents_the_boundary_conversion(self):
        header = (CORE / "gids_storage_service.h").read_text(encoding="utf-8")
        self.assertIn("int64_t cycles_to_ps(uint64_t cycle, uint64_t core_clock_hz);", header)
        self.assertIn("uint64_t ps_to_cycle(int64_t ps, uint64_t core_clock_hz);", header)
        for name in ("gids_envelope_storage_service_t", "gids_trace_storage_service_t",
                     "gids_hybrid_storage_service_t"):
            self.assertIn(f"class {name} : public gids_storage_service_t", header)


class EvidenceLineParsingTests(unittest.TestCase):
    def test_parses_real_envelope_snapshot(self):
        parsed = stats.parse_storage_service_stats(ENVELOPE_LINE)
        fields = parsed["partitions"][0]
        self.assertEqual(fields["storage_service"], "envelope")
        self.assertEqual(fields["service_name"], "envelope")
        self.assertEqual(fields["storage_service_core_clock_hz"], 1980000000)
        self.assertEqual(stats.service_fields(fields)["service_completed"], 15)
        # One partition's line out of sixteen: the process-global totals (15)
        # cannot equal that partition's own share (1), and the checker says so.
        self.assertEqual(stats.check_invariants(parsed),
                         ["service_submitted_ne_partition_sum", "service_completed_ne_partition_sum"])

    def test_invariants_hold_when_every_partition_is_present(self):
        def line(partition, own):
            return (ENVELOPE_LINE.replace("partition 0:", f"partition {partition}:")
                    .replace("storage_service_submitted=1", f"storage_service_submitted={own}")
                    .replace("storage_service_completed=1", f"storage_service_completed={own}")
                    .replace("service_submitted=15", "service_submitted=15")
                    .replace("service_completed=15", "service_completed=15"))
        parsed = stats.parse_storage_service_stats(line(0, 7) + line(1, 8))
        self.assertEqual(sorted(parsed["partitions"]), [0, 1])
        self.assertEqual(stats.check_invariants(parsed), [])

    def test_last_snapshot_wins(self):
        earlier = ENVELOPE_LINE.replace("service_now_ps=120345959", "service_now_ps=1")
        parsed = stats.parse_storage_service_stats(earlier + ENVELOPE_LINE)
        self.assertEqual(parsed["partitions"][0]["service_now_ps"], 120345959)

    def test_rejects_unknown_service_and_missing_fields(self):
        with self.assertRaises(ValueError):
            stats.parse_fields(ENVELOPE_LINE.split(": ", 1)[1].replace("service_name=envelope",
                                                                       "service_name=mqsim"))
        with self.assertRaises(ValueError):
            stats.parse_fields("storage_service=envelope service_name=envelope")

    def test_legacy_line_names_the_inline_service(self):
        legacy = ENVELOPE_LINE.replace("storage_service=envelope service_name=envelope",
                                       "storage_service=legacy service_name=inline")
        parsed = stats.parse_storage_service_stats(legacy)
        self.assertEqual(parsed["partitions"][0]["service_name"], "inline")


if __name__ == "__main__":
    unittest.main()
