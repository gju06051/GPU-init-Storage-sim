#!/usr/bin/env python3
"""Bounded host-execution tests; they never run the GPU simulator.

Set GIDS_TEST_SYSTEMD_SUPERVISOR=1 to also test a real transient user service.
Only service names created by this test are stopped/reset during cleanup.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import launch_stage1_campaign as supervisor


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / "job"

    def args(self, code="print('finished')", **changes):
        values = dict(out_dir=str(self.directory), cwd=str(self.root), backend="detached",
                      heartbeat_seconds=0.05, shutdown_grace_seconds=0.25,
                      progress_root=[], command=["--", sys.executable, "-c", code])
        values.update(changes)
        return argparse.Namespace(**values)

    def wait_state(self, states, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = supervisor.probe(self.directory)
            if result["state"] in states:
                return result
            time.sleep(0.03)
        self.fail("timed out waiting for " + repr(states) + ": " + repr(result))

    def test_identity_has_boot_start_and_group_and_rejects_bad_pid(self):
        identity = supervisor.process_identity(os.getpid())
        self.assertTrue(supervisor.identity_live(identity))
        self.assertTrue(identity["boot_id"])
        self.assertGreater(identity["start_ticks"], 0)
        for invalid in (None, True, -1, 0, "1"):
            self.assertIsNone(supervisor.process_identity(invalid))

    def test_identity_rejects_pid_reuse_boot_change_and_group_change(self):
        identity = supervisor.process_identity(os.getpid())
        for key, value in (("start_ticks", identity["start_ticks"] + 1),
                           ("boot_id", "different-boot"), ("pgid", -1), ("sid", -1)):
            self.assertFalse(supervisor.identity_live({**identity, key: value}))

    def test_atomic_json_never_leaves_temporary_files(self):
        path = self.root / "result.json"
        supervisor.atomic_json(path, {"old": 1})
        supervisor.atomic_json(path, {"new": 2})
        self.assertEqual(supervisor.read_object(path), {"new": 2})
        self.assertEqual([p.name for p in self.root.iterdir()], ["result.json"])

    def test_invalid_json_does_not_replace_previous_atomic_result(self):
        path = self.root / "result.json"
        supervisor.atomic_json(path, {"valid": 1})
        with self.assertRaises(ValueError):
            supervisor.atomic_json(path, {"bad": float("nan")})
        self.assertEqual(supervisor.read_object(path), {"valid": 1})
        self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_progress_truncated_end_is_diagnostic_not_pass(self):
        path = self.root / "gids_progress.jsonl"
        record = {"sequence": 2, "cycle": 100, "reason": "end", "signal": 0,
                  "partitions": [{"transactions_completed": 10, "sq_admission_blocks": 1},
                                 {"transactions_completed": 11, "sq_admission_blocks": 2}]}
        path.write_bytes(json.dumps(record).encode() + b'\n{"partial":')
        result = supervisor.last_progress(path)
        self.assertEqual(result["cycle"], 100)
        self.assertEqual(result["partition_totals"]["transactions_completed"], 21)
        self.assertTrue(result["truncated_last_line"])
        self.assertEqual(result["evidence_class"], "diagnostic_partial")
        self.assertNotIn("PASS", json.dumps(result))

    def test_progress_missing_and_nonfinite_are_diagnostic_errors(self):
        path = self.root / "gids_progress.jsonl"
        self.assertIn("error", supervisor.last_progress(path))
        path.write_text('{"partitions": [], "cycle": NaN}\n')
        self.assertIn("error", supervisor.last_progress(path))

    def test_progress_inventory_deduplicates_roots_and_never_accepts(self):
        path = self.root / "gids_progress.jsonl"
        path.write_text('{"partitions": [], "cycle": 0}\n')
        value = supervisor.progress_inventory([str(self.root), str(self.root)])
        self.assertEqual(len(value["snapshots"]), 1)
        self.assertEqual(value["acceptance_status"], "NOT_EVALUATED")

    def test_invalid_intervals_and_empty_command_rejected_before_creation(self):
        for value in (0, -1, float("nan"), float("inf")):
            for name in ("heartbeat_seconds", "shutdown_grace_seconds"):
                with self.assertRaises(ValueError):
                    supervisor.launch(self.args(**{name: value}))
                self.assertFalse(self.directory.exists())
        with self.assertRaises(ValueError):
            supervisor.launch(self.args(command=[]))
        self.assertFalse(self.directory.exists())

    def test_existing_output_refused_without_overwriting(self):
        self.directory.mkdir()
        sentinel = self.directory / "status.json"
        sentinel.write_text("user-owned")
        with self.assertRaises(FileExistsError):
            supervisor.launch(self.args())
        self.assertEqual(sentinel.read_text(), "user-owned")

    def test_auto_requires_systemd_no_silent_weaker_fallback(self):
        with patch.object(supervisor, "systemd_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "explicitly choose"):
                supervisor.launch(self.args(backend="auto"))
        self.assertFalse(self.directory.exists())

    def test_zero_exit_captures_logs_and_is_not_acceptance(self):
        supervisor.launch(self.args("import sys; print('out'); print('err', file=sys.stderr)"))
        result = self.wait_state({"exited"})
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["execution_status"], "EXITED_ZERO")
        self.assertEqual(result["acceptance_status"], "NOT_EVALUATED")
        self.assertEqual((self.directory / "child.stdout.log").read_text().strip(), "out")
        self.assertEqual((self.directory / "child.stderr.log").read_text().strip(), "err")
        self.assertNotIn("PASS", json.dumps(result))

    def test_nonzero_exit_is_final_and_preserved_without_retry(self):
        supervisor.launch(self.args("import sys; print('failure'); sys.exit(7)"))
        result = self.wait_state({"exited"})
        self.assertEqual(result["exit_code"], 7)
        self.assertEqual(result["execution_status"], "EXITED_NONZERO")
        self.assertEqual(supervisor.read_object(self.directory / "launch.json")["restart_policy"], "never")
        with self.assertRaises(ValueError):
            supervisor.supervise(self.directory)
        self.assertEqual(supervisor.probe(self.directory)["exit_code"], 7)

    def test_missing_child_executable_is_final_supervisor_error(self):
        supervisor.launch(self.args(command=[str(self.root / "missing")]))
        result = self.wait_state({"supervisor_error"})
        self.assertIn("FileNotFoundError", result["error"])
        self.assertIsNone(result["exit_code"])

    def test_detached_job_survives_launcher_parent_exit(self):
        # The CLI is the process's immediate launcher and exits first. Its pipes
        # must close immediately instead of remaining held by the long child.
        started = time.monotonic()
        result = subprocess.run([sys.executable, str(supervisor.SCRIPT), "launch", "--out-dir", str(self.directory),
            "--cwd", str(self.root), "--backend", "detached", "--heartbeat-seconds", "0.05", "--",
            sys.executable, "-c", "import time; time.sleep(0.7); print('survived-parent')"],
            capture_output=True, text=True, timeout=3, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(time.monotonic() - started, 0.7)
        final = self.wait_state({"exited"})
        self.assertEqual(final["exit_code"], 0)
        self.assertEqual((self.directory / "child.stdout.log").read_text().strip(), "survived-parent")
        manifest = supervisor.read_object(self.directory / "launch.json")
        self.assertFalse(supervisor.identity_live(manifest["launcher"]))

    def test_duplicate_active_supervisor_refused(self):
        supervisor.launch(self.args("import time; time.sleep(0.4)"))
        self.wait_state({"running"})
        with self.assertRaisesRegex(RuntimeError, "already holds"):
            supervisor.supervise(self.directory)
        self.assertEqual(self.wait_state({"exited"})["exit_code"], 0)

    def test_dead_supervisor_is_reported_without_fabricated_exit_code(self):
        # Child is bounded and reaped by init after supervisor's intentional death.
        supervisor.launch(self.args("import time; time.sleep(0.3)"))
        result = self.wait_state({"running"})
        identity = result["supervisor"]
        self.assertTrue(supervisor.identity_live(identity))
        os.kill(identity["pid"], signal.SIGKILL)
        time.sleep(0.35)
        result = supervisor.probe(self.directory)
        self.assertEqual(result["execution_status"], "INTERRUPTED_SUPERVISOR_LOST")
        self.assertIsNone(result["exit_code"])
        self.assertFalse(result["supervisor_live"])
        with self.assertRaisesRegex(ValueError, "refusing to signal"):
            supervisor.stop(self.directory)

    def test_stop_signals_only_matching_owned_child_group(self):
        supervisor.launch(self.args("import time; time.sleep(5)"))
        self.wait_state({"running"})
        self.assertTrue(supervisor.stop(self.directory)["stop_requested"])
        result = self.wait_state({"cancelled"})
        self.assertEqual(result["execution_status"], "CANCELLED")
        self.assertEqual(result["exit_code"], -signal.SIGTERM)
        self.assertTrue(result["signals_received"][0]["forwarded_term_to_owned_group"])
        self.assertFalse(supervisor.stop(self.directory)["stop_requested"])

    def test_reused_or_nonleader_identity_never_gets_signalled(self):
        identity = supervisor.process_identity(os.getpid())
        with patch.object(supervisor.os, "killpg") as kill:
            self.assertFalse(supervisor.signal_owned_child({**identity, "start_ticks": -1}, signal.SIGTERM))
            self.assertFalse(supervisor.signal_owned_child({**identity, "pgid": -1}, signal.SIGTERM))
            kill.assert_not_called()

    def test_stale_heartbeat_is_distinct_from_current_running(self):
        self.directory.mkdir()
        supervisor.atomic_json(self.directory / "launch.json", {"heartbeat_seconds": 0.1})
        supervisor.atomic_json(self.directory / "status.json", {"state": "running", "supervisor":
            supervisor.process_identity(os.getpid()), "heartbeat_epoch": time.time() - 50})
        self.assertEqual(supervisor.probe(self.directory)["execution_status"], "HEARTBEAT_STALE")

    def test_invalid_unit_name_never_probes_an_unrelated_service(self):
        with patch.object(supervisor.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                supervisor.unit_status("user-owned.service")
            run.assert_not_called()

    @unittest.skipUnless(os.environ.get("GIDS_TEST_SYSTEMD_SUPERVISOR") == "1", "explicit real-systemd host test")
    def test_real_systemd_job_escapes_launcher_cgroup_and_records_failure(self):
        self.assertTrue(supervisor.systemd_available())
        supervisor.launch(self.args("import time,sys; time.sleep(0.3); print('service'); sys.exit(7)", backend="systemd"))
        manifest = supervisor.read_object(self.directory / "launch.json")
        unit = manifest["systemd_unit"]
        def cleanup():
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, check=False)
            subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True, check=False)
        self.addCleanup(cleanup)
        final = self.wait_state({"exited"})
        self.assertEqual(final["exit_code"], 7)
        self.assertEqual(final["execution_status"], "EXITED_NONZERO")
        self.assertNotEqual(final["supervisor"]["cgroup"], manifest["launcher"]["cgroup"])
        self.assertIn(unit, final["supervisor"]["cgroup"])
        self.assertEqual(final["child"]["cgroup"], final["supervisor"]["cgroup"])
        self.assertEqual((self.directory / "child.stdout.log").read_text().strip(), "service")
        self.assertEqual(manifest["backend"], "systemd")

    @unittest.skipUnless(os.environ.get("GIDS_TEST_SYSTEMD_SUPERVISOR") == "1", "explicit real-systemd host test")
    def test_real_systemd_stop_also_terminates_owned_new_session_descendant(self):
        code = ("import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c',"
                "'import time; time.sleep(10)'],start_new_session=True); "
                "print(p.pid,flush=True); time.sleep(10)")
        supervisor.launch(self.args(code, backend="systemd"))
        manifest = supervisor.read_object(self.directory / "launch.json")
        unit = manifest["systemd_unit"]
        def cleanup():
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, check=False)
            subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True, check=False)
        self.addCleanup(cleanup)
        deadline = time.monotonic() + 3
        text = ""
        while not text and time.monotonic() < deadline:
            if (self.directory / "child.stdout.log").exists():
                text = (self.directory / "child.stdout.log").read_text().strip()
            time.sleep(0.02)
        descendant = supervisor.process_identity(int(text))
        self.assertTrue(supervisor.identity_live(descendant))
        self.assertEqual(descendant["sid"], descendant["pid"])
        self.assertIn(unit, descendant["cgroup"])
        self.assertEqual(supervisor.stop(self.directory)["scope"], "owned_systemd_cgroup")
        self.wait_state({"cancelled"})
        self.assertFalse(supervisor.identity_live(descendant))


if __name__ == "__main__":
    unittest.main()
