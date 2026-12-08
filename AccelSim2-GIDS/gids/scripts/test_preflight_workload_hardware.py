#!/usr/bin/env python3
"""Safety and incomplete-host behavior for paired-workload capability capture."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

import preflight_workload_hardware as preflight


class HardwarePreflightTests(unittest.TestCase):
    def test_missing_program_is_recorded_without_execution(self):
        with mock.patch.object(preflight.shutil, "which", return_value=None), \
                mock.patch.object(preflight.subprocess, "run") as run:
            result = preflight.probe(["nvidia-smi", "--version"], 2)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["error"], "executable_not_found")
        self.assertIsNone(result["returncode"])
        run.assert_not_called()

    def test_subprocess_is_bounded_without_shell_or_stdin(self):
        completed = subprocess.CompletedProcess([], 0, "version\n", "")
        with mock.patch.object(preflight.shutil, "which", return_value="/usr/bin/findmnt"), \
                mock.patch.object(preflight.subprocess, "run", return_value=completed) as run:
            injected_path = "/tmp/$(touch marker); spaces --help"
            result = preflight.probe(["findmnt", "--target", injected_path], 3.5)
        argv = run.call_args.args[0]
        self.assertEqual(argv, ["/usr/bin/findmnt", "--target", injected_path])
        self.assertIs(run.call_args.kwargs["shell"], False)
        self.assertEqual(run.call_args.kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(run.call_args.kwargs["timeout"], 3.5)
        self.assertIs(run.call_args.kwargs["check"], False)
        self.assertEqual(result["stdout"], "version\n")

    def test_timeout_preserves_partial_bytes_output(self):
        exception = subprocess.TimeoutExpired(["nvidia-smi"], 2,
                                              output=b"partial \xff", stderr=b"waiting")
        with mock.patch.object(preflight.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(preflight.subprocess, "run", side_effect=exception):
            result = preflight.probe(["nvidia-smi"], 2)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["error"], "command_timeout")
        self.assertIn("partial", result["stdout"])
        self.assertEqual(result["stderr"], "waiting")

    def test_os_error_and_nonzero_exit_are_evidence_not_exceptions(self):
        with mock.patch.object(preflight.shutil, "which", return_value="/bin/tool"), \
                mock.patch.object(preflight.subprocess, "run", side_effect=PermissionError("denied")):
            result = preflight.probe(["tool"], 1)
        self.assertEqual(result["status"], "error")
        self.assertIn("PermissionError", result["error"])
        with mock.patch.object(preflight.shutil, "which", return_value="/bin/tool"), \
                mock.patch.object(preflight.subprocess, "run", return_value=
                                  subprocess.CompletedProcess([], 7, "", "driver error")):
            result = preflight.probe(["tool"], 1)
        self.assertEqual(result["returncode"], 7)
        self.assertEqual(result["error"], "nonzero_exit")

    def test_invalid_timeouts_never_execute(self):
        for timeout in (0, -1, 61, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), mock.patch.object(preflight.subprocess, "run") as run:
                with self.assertRaises(ValueError):
                    preflight.probe(["tool"], timeout)
                run.assert_not_called()

    def test_gpu_csv_fields_and_unknown_compute_capability(self):
        result = {"status": "ok", "stdout": '0, NVIDIA A100, 40960, 8.0, 550.1\n'}
        devices, errors = preflight.gpu_inventory(result, preflight.GPU_FIELDS)
        self.assertFalse(errors)
        self.assertEqual(devices[0]["memory_total_mib"], 40960)
        self.assertEqual(devices[0]["compute_capability"], "8.0")
        result["stdout"] = '1, NVIDIA V100, 16384, 470.1\n'
        devices, errors = preflight.gpu_inventory(result, preflight.GPU_FALLBACK_FIELDS)
        self.assertFalse(errors)
        self.assertIsNone(devices[0]["compute_capability"])

    def test_bad_structured_outputs_are_recorded(self):
        for contents in ("not json", "{}", '{"blockdevices": {}}'):
            rows, errors = preflight.json_inventory({"status": "ok", "stdout": contents},
                                                    "blockdevices")
            self.assertEqual(rows, [])
            self.assertTrue(errors)
        for contents in ("wrong column count", "bad-index, GPU, bad-memory, 8.0, driver"):
            rows, errors = preflight.gpu_inventory({"status": "ok", "stdout": contents},
                                                   preflight.GPU_FIELDS)
            self.assertEqual(rows, [])
            self.assertTrue(errors)

    def test_all_missing_tools_still_produce_nonmeasurement_snapshot(self):
        with mock.patch.object(preflight.shutil, "which", return_value=None), \
                mock.patch.object(preflight.subprocess, "run") as run:
            snapshot = preflight.collect(1)
        self.assertEqual(snapshot["evidence_kind"], preflight.EVIDENCE_KIND)
        self.assertEqual(snapshot["gpu_devices"], [])
        self.assertEqual(snapshot["block_devices"], [])
        self.assertFalse(snapshot["calibration_ready"])
        self.assertFalse(snapshot["hardware_validation_passed"])
        self.assertIsNone(snapshot["hardware_mse"])
        self.assertEqual(snapshot["measurement_samples"], [])
        self.assertEqual(snapshot["tools"]["cufile"]["status"], "not_validated")
        self.assertEqual(len(snapshot["errors"]), len(snapshot["probes"]))
        run.assert_not_called()

    def test_old_gpu_and_lsblk_query_fallbacks_preserve_failed_evidence(self):
        def response(argv, timeout):
            result = {"argv": argv, "status": "ok", "returncode": 0,
                      "stdout": "", "stderr": "", "error": None,
                      "resolved_executable": "/bin/" + argv[0]}
            if argv[0] == "nvidia-smi" and "compute_cap" in argv[1]:
                result.update(status="error", returncode=1, error="nonzero_exit")
            elif argv[0] == "nvidia-smi" and argv[1].startswith("--query-gpu"):
                result["stdout"] = "0, GPU, 1024, driver\n"
            elif argv[0] == "lsblk" and "MOUNTPOINTS" in argv[-1]:
                result.update(status="error", returncode=1, error="nonzero_exit")
            elif argv[0] == "lsblk":
                result["stdout"] = '{"blockdevices": [{"name": "nvme0n1", "type": "disk", "size": 1000}]}'
            return result
        with mock.patch.object(preflight, "probe", side_effect=response):
            snapshot = preflight.collect(2)
        self.assertEqual(snapshot["gpu_devices"][0]["model"], "GPU")
        self.assertIsNone(snapshot["gpu_devices"][0]["compute_capability"])
        self.assertEqual(snapshot["block_devices"][0]["name"], "nvme0n1")
        self.assertIn("gpu_query", snapshot["probes"])
        self.assertIn("gpu_query_without_compute_cap", snapshot["probes"])
        self.assertIn("block_devices_single_mountpoint", snapshot["probes"])
        self.assertEqual(len(snapshot["errors"]), 2)

    def test_test_file_only_stats_regular_file_and_does_not_read_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data;$(touch nope)"
            path.write_bytes(b"existing data")
            with mock.patch.object(Path, "open", side_effect=AssertionError("content read")):
                result = preflight.inspect_test_file(path)
            self.assertEqual(result["size_bytes"], 13)
            self.assertFalse(result["contents_read"])
            self.assertFalse(result["dataset_identity_validated"])
            self.assertIsNone(result["checksum"])

    def test_test_file_rejects_directories_symlinks_and_device_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertRaises(ValueError):
                preflight.inspect_test_file(directory)
            real = directory / "real"
            real.write_bytes(b"data")
            symlink = directory / "alias"
            symlink.symlink_to(real)
            with self.assertRaises(ValueError):
                preflight.inspect_test_file(symlink)
            parent_alias = directory / "parent_alias"
            parent_alias.symlink_to(directory, target_is_directory=True)
            with self.assertRaises(ValueError):
                preflight.inspect_test_file(parent_alias / "real")
            for mode in (stat.S_IFBLK, stat.S_IFCHR, stat.S_IFIFO, stat.S_IFSOCK):
                with self.subTest(mode=mode), \
                        mock.patch.object(Path, "is_symlink", return_value=False), \
                        mock.patch.object(Path, "lstat", return_value=mock.Mock(st_mode=mode)):
                    with self.assertRaises(ValueError):
                        preflight.inspect_test_file(real)

    def test_mount_query_keeps_literal_path_and_does_not_request_secrets(self):
        record = {"path": "/tmp/$(bad); data", "contents_read": False}
        with mock.patch.object(preflight.shutil, "which", return_value=None), \
                mock.patch.object(preflight, "probe", wraps=preflight.probe) as probe:
            snapshot = preflight.collect(1, record)
        arguments = [call.args[0] for call in probe.call_args_list]
        mount = next(argv for argv in arguments if argv[0] == "findmnt")
        self.assertEqual(mount[mount.index("--target") + 1], record["path"])
        self.assertEqual(mount[-1], "TARGET,SOURCE,FSTYPE")
        self.assertNotIn("OPTIONS", mount[-1])
        self.assertEqual(snapshot["test_file"]["mount_associations"], [])

    def test_inventory_commands_do_not_launch_benchmarks_or_request_serials(self):
        with mock.patch.object(preflight.shutil, "which", return_value=None), \
                mock.patch.object(preflight, "probe", wraps=preflight.probe) as probe:
            preflight.collect(1)
        commands = [call.args[0] for call in probe.call_args_list]
        allowed = {"nvidia-smi", "lsblk", preflight.sys.executable, "ncu", "nvcc", "fio"}
        for command in commands:
            self.assertIn(command[0], allowed)
            if command[0] in ("ncu", "nvcc", "fio", preflight.sys.executable):
                self.assertEqual(command[1:], ["--version"])
            self.assertNotIn("serial", " ".join(command).lower())
            self.assertNotIn("uuid", " ".join(command).lower())

    def test_exclusive_json_output_does_not_overwrite_or_follow_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            preflight.write_new_json(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                preflight.write_new_json(path, {"a": 2})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})
            link = Path(temporary) / "dangling.json"
            target = Path(temporary) / "must_not_exist.json"
            link.symlink_to(target)
            with self.assertRaises(FileExistsError):
                preflight.write_new_json(link, {"a": 3})
            self.assertFalse(target.exists())

    def test_cli_rejects_existing_output_before_any_probe(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            path.write_text("preserve me")
            with mock.patch.object(preflight, "collect") as collect, \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_info:
                preflight.main(["--output", str(path)])
            self.assertEqual(exit_info.exception.code, 2)
            collect.assert_not_called()
            self.assertEqual(path.read_text(), "preserve me")

    def test_cli_snapshot_success_does_not_imply_hardware_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            with mock.patch.object(preflight.shutil, "which", return_value=None), \
                    redirect_stdout(io.StringIO()):
                returncode = preflight.main(["--output", str(path), "--command-timeout-seconds", "1"])
            self.assertEqual(returncode, 0)
            snapshot = json.loads(path.read_text())
            self.assertFalse(snapshot["calibration_ready"])
            self.assertTrue(snapshot["errors"])


if __name__ == "__main__":
    unittest.main()
