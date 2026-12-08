#!/usr/bin/env python3
"""CPU-only tests for the BaM-compatible shim headers (gids/include/bam_compat).

The shim is compiled with the same -Werror -pedantic host build as the storage
API header test, against a fake CUDA runtime and a fake gidsSimStorage* ABI.
Fake device memory is host memory, so the device records and the typed read
path run on the host and BaM constructor semantics (find_range, storage
offsets, GIDS_BAM_SSD_IMAGE initialisation, validation, trapping writes) are
asserted directly. Nothing here models GPU timing or the simulator's cache;
the nvcc compile of the BaM benchmarks is the build stage's job.
"""

from pathlib import Path
import os
import resource
import shutil
import subprocess
import tempfile
import unittest


GIDS = Path(__file__).resolve().parent.parent
SHIM = GIDS / "include/bam_compat"
SHIM_HEADERS = ["bafs_ptr.h", "buffer.h", "ctrl.h", "event.h", "host_util.h", "nvm_admin.h",
                "nvm_cmd.h", "nvm_ctrl.h", "nvm_error.h", "nvm_io.h", "nvm_parallel_queue.h",
                "nvm_queue.h", "nvm_types.h", "nvm_util.h", "page_cache.h", "queue.h", "util.h"]
SHIM_ENVIRONMENT = ["GIDS_STORAGE_API_MODE", "GIDS_CACHE_PAGE_SIZE", "GIDS_PAGE_SIZE",
                    "GIDS_CACHE_CAPACITY_BYTES", "GIDS_CACHE_PAGES", "GIDS_SQ_DEPTH",
                    "GIDS_NUM_QUEUES", "GIDS_BAM_COMPAT_STRICT", "GIDS_BAM_COMPAT_COUNT_ACCESSES",
                    "GIDS_BAM_SSD_IMAGE", "GIDS_BAM_ALLOW_ASYNC_PROXY"]


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@unittest.skipUnless(shutil.which("g++"), "g++ required for bam_compat header tests")
class BamCompatHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-bam-compat-header-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.binary = Path(cls.temporary.name) / "bam_compat_header_unit"
        command = ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", "-rdynamic",
                   "-I", str(GIDS / "tests/bam_compat_stubs"),
                   "-I", str(SHIM),
                   "-I", str(GIDS / "include"),
                   str(GIDS / "tests/bam_compat_header_unit.cc"),
                   "-ldl", "-o", str(cls.binary)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError("bam_compat header test compilation failed:\n" + result.stderr)

    def run_case(self, scenario):
        environment = os.environ.copy()
        for name in SHIM_ENVIRONMENT:
            environment.pop(name, None)
        environment.pop("LD_PRELOAD", None)
        with tempfile.TemporaryDirectory(prefix="gids-bam-compat-image-") as scratch:
            result = subprocess.run([str(self.binary), scenario, scratch], capture_output=True,
                                    text=True, env=environment, timeout=60,
                                    preexec_fn=no_core_dump)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_every_bam_header_name_is_shadowed(self):
        present = sorted(path.name for path in SHIM.glob("*.h"))
        for name in SHIM_HEADERS:
            self.assertIn(name, present)
        # The shim never includes BaM's own tree or the libnvm/libcu++ headers.
        for path in SHIM.glob("*.h"):
            text = path.read_text()
            self.assertNotIn("SwarmIO", text, path.name)
            self.assertNotIn("#include <simt/atomic>", text, path.name)
            self.assertNotIn('"cuda.h"', text, path.name)

    def test_constructor_signatures_match_array_and_bfs_main(self):
        result = self.run_case("ctor_signatures")
        self.assertIn("Finish Making Page Cache", result.stdout)
        self.assertIn("simulator-owned", result.stdout)
        # The fake runtime has no gidsSimStorageFlush: flush_cache warns once and returns.
        self.assertEqual(result.stderr.count("this runtime has no gidsSimStorageFlush"), 1)

    def test_find_range_treats_count_as_exclusive_end_index(self):
        self.run_case("find_range")

    def test_reads_follow_ssd_image_and_every_bam_ptr_expression_shape(self):
        result = self.run_case("reads")
        self.assertNotIn("no GIDS_BAM_SSD_IMAGE segment covers", result.stderr)

    def test_ssd_image_spec_parsing_segments_skip_overlap_and_missing_files(self):
        self.run_case("image_parsing")

    def test_range_storage_offset_is_page_start_times_page_size(self):
        result = self.run_case("range_offsets")
        self.assertIn("supplies 800 of 8192 bytes", result.stderr)
        self.assertIn("no GIDS_BAM_SSD_IMAGE segment covers", result.stderr)

    def test_environment_mismatches_throw_by_default(self):
        self.run_case("validation_strict")

    def test_strict_zero_downgrades_mismatches_to_warnings(self):
        result = self.run_case("validation_lenient")
        self.assertIn("GIDS_BAM_COMPAT_STRICT=0", result.stderr)
        self.assertIn("GIDS_SQ_DEPTH=32", result.stderr)
        self.assertIn("GIDS_CACHE_PAGE_SIZE=4096", result.stderr)
        self.assertIn("GIDS_NUM_QUEUES=8", result.stderr)
        for spelling in ("false", "No", "OFF", " off "):
            self.assertIn(f"GIDS_BAM_COMPAT_STRICT={spelling}):", result.stderr)

    def test_booleans_accept_the_simulator_spellings_and_reject_the_rest(self):
        self.run_case("env_bool")
        # The shim mirrors gids_env_parse.h because it cannot include it; keep the token sets identical.
        simulator = (GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_env_parse.h").read_text()
        shim = (SHIM / "gids_bam_compat.h").read_text()
        for tokens in ('true_tokens[] = {"1", "true", "yes", "on"}', 'false_tokens[] = {"0", "false", "no", "off"}'):
            self.assertIn(tokens, simulator)
            self.assertIn(tokens, shim)
        # Controller parses both booleans eagerly so a typo fails before any validation.
        self.assertIn("gids_bam_compat::check_environment_booleans();", (SHIM / "ctrl.h").read_text())

    def test_controller_device_mirror_is_a_pod_record(self):
        ctrl = (SHIM / "ctrl.h").read_text()
        self.assertIn("struct ControllerDeviceRecord", ctrl)
        self.assertIn("static_assert(std::is_trivially_copyable<ControllerDeviceRecord>::value", ctrl)
        self.assertIn("cudaMemcpy(d_ctrl_ptr, &mirror, sizeof(mirror), cudaMemcpyHostToDevice)", ctrl)
        self.assertNotIn("cudaMemcpy(d_ctrl_ptr, this, sizeof(Controller)", ctrl)

    def test_writes_atomics_and_raw_queue_paths_trap(self):
        self.run_case("write_traps")

    def test_range_destructor_releases_storage_and_never_throws(self):
        result = self.run_case("dtor_release")
        self.assertIn("range_t release at storage offset 8192 failed", result.stderr)

    def test_access_counters_only_with_opt_in(self):
        result = self.run_case("count_accesses")
        self.assertIn("#Accesses:5", result.stdout)


if __name__ == "__main__":
    unittest.main()
