#!/usr/bin/env python3
"""CPU-only ownership/type tests against the actual public GIDS storage header.

The CUDA and registry test doubles exercise failure handling, not GPU timing,
native dispatch, the real registry implementation, or hardware storage I/O.
"""

from pathlib import Path
import os
import resource
import shutil
import subprocess
import tempfile
import unittest


GIDS = Path(__file__).resolve().parent.parent


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@unittest.skipUnless(shutil.which("g++"), "g++ required for storage header tests")
class StorageApiHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="gids-storage-header-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.binary = Path(cls.temporary.name) / "storage_api_header_unit"
        cls.missing_binary = Path(cls.temporary.name) / "storage_api_missing_abi"
        for binary, flags in ((cls.binary, []),
                              (cls.missing_binary, ["-DGIDS_TEST_MISSING_ABI"])):
            command = ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                       "-rdynamic", *flags,
                       "-I", str(GIDS / "tests/stubs"),
                       "-I", str(GIDS / "include"),
                       str(GIDS / "tests/storage_api_header_unit.cc"),
                       "-ldl", "-o", str(binary)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError("Header test compilation failed:\n" + result.stderr)

    def run_case(self, scenario, missing=False):
        environment = os.environ.copy()
        environment.pop("GIDS_STORAGE_API_MODE", None)
        # Do not let a user's preload provide the deliberately absent fake ABI.
        environment.pop("LD_PRELOAD", None)
        binary = self.missing_binary if missing else self.binary
        result = subprocess.run([str(binary), scenario], capture_output=True, text=True,
                                env=environment, timeout=15, preexec_fn=no_core_dump)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_runtime_rejected_before_allocation(self):
        self.run_case("missing_abi", missing=True)

    def test_mode_and_version_checked_before_allocation(self):
        self.run_case("mode_version")

    def test_zero_overflow_double_allocation_and_idempotent_release(self):
        self.run_case("invalid_allocation")

    def test_readonly_view_and_ordinary_cuda_memory_stay_separate(self):
        self.run_case("mixed_memory")

    def test_upload_bounds_offsets_and_copy_error(self):
        self.run_case("upload_bounds")

    def test_malloc_error_does_not_register(self):
        self.run_case("malloc_failure")

    def test_allocation_sync_failure_rolls_back_without_registration(self):
        self.run_case("allocate_sync_failure")

    def test_failed_sync_cleanup_retains_retryable_unregistered_ownership(self):
        self.run_case("allocate_sync_cleanup_failure")

    def test_native_upload_drains_before_storage_allocation(self):
        self.run_case("allocate_after_native_upload")

    def test_storage_upload_drains_before_another_storage_allocation(self):
        self.run_case("allocate_after_storage_upload")

    def test_registry_busy_after_sync_is_not_ignored_or_retried(self):
        self.run_case("allocate_busy_after_sync")

    def test_registration_error_frees_backing_memory(self):
        self.run_case("register_failure")

    def test_failed_registration_cleanup_keeps_retryable_ownership(self):
        self.run_case("register_cleanup_failure")

    def test_sync_error_preserves_ownership_and_retry_order(self):
        self.run_case("sync_failure")

    def test_busy_unregister_preserves_ownership(self):
        self.run_case("unregister_failure")

    def test_mode_change_does_not_lose_registered_allocation(self):
        self.run_case("release_mode_change")

    def test_failed_free_retry_does_not_unregister_twice(self):
        self.run_case("free_failure_retry")

    def test_destructor_performs_no_hidden_cuda_work(self):
        self.run_case("explicit_destructor")

    def test_all_abi_error_statuses_are_mapped(self):
        self.run_case("status_mapping")

    def test_legacy_helper_fails_closed_only_in_explicit_mode(self):
        self.run_case("legacy_helper_guard")


if __name__ == "__main__":
    unittest.main()
