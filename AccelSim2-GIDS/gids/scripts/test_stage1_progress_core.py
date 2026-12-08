#!/usr/bin/env python3
"""Compile the real host-only observer against a tiny C++11 GPU test target.

These tests exercise signal/write ordering and configuration failures without
building or running the full simulator. Integrated timing equivalence remains a
separate runtime test; this mock is not calibration or clean-drain evidence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import unittest


DRIVER = r'''
#include "gids_progress.h"
#include <string>
#include <thread>

struct fake_gpu {
  bool enabled;
  unsigned long long total, current;
  fake_gpu(bool active) : enabled(active), total(0), current(0) {}
  bool gids_enabled() const { return enabled; }
  unsigned long long gids_progress_cycle(bool active) const {
    return total + (active ? current : 0);
  }
  void print_gids_progress(FILE *fp, const char *reason, double elapsed,
                           int signal_number, unsigned long long sequence,
                           bool active) const {
    fprintf(fp, "{\"schema_version\":1,\"evidence_class\":\"diagnostic_partial\","
                "\"partial\":true,\"sequence\":%llu,\"reason\":\"%s\","
                "\"cycle\":%llu,\"kernel_cycle\":%llu,\"wall_seconds\":%.6f,"
                "\"signal\":%d,\"partitions\":[]}\n",
            sequence, reason, gids_progress_cycle(active), active ? current : 0,
            elapsed, signal_number);
  }
};

struct slow_gpu : fake_gpu {
  std::atomic<bool> writing;
  bool slow;
  slow_gpu() : fake_gpu(true), writing(false), slow(false) {}
  void print_gids_progress(FILE *fp, const char *reason, double elapsed,
                           int signal_number, unsigned long long sequence,
                           bool active) {
    if (!slow) {
      fake_gpu::print_gids_progress(fp, reason, elapsed, signal_number, sequence, active);
      return;
    }
    fprintf(fp, "{\"schema_version\":1,\"evidence_class\":\"diagnostic_partial\","
                "\"partial\":true,\"sequence\":%llu,\"reason\":\"%s\","
                "\"cycle\":%llu,\"kernel_cycle\":%llu,\"wall_seconds\":%.6f,"
                "\"signal\":%d,\"partitions\":[],\"padding\":\"",
            sequence, reason, gids_progress_cycle(active), active ? current : 0,
            elapsed, signal_number);
    writing.store(true);
    // Force many stdio buffer flushes while the main thread starts exit.
    const std::string chunk(1024, 'x');
    for (unsigned i = 0; i < 128; ++i) {
      fprintf(fp, "%s", chunk.c_str());
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    fprintf(fp, "\"}\n");
  }
};

gids_progress_observer *exit_observer = NULL;
void close_exit_observer() { exit_observer->shutdown(); }

long progress_file_size() {
  FILE *file = fopen(getenv("GIDS_PROGRESS_FILE"), "r");
  if (!file) return -1;
  fseek(file, 0, SEEK_END);
  const long size = ftell(file);
  fclose(file);
  return size;
}

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "complete";
  if (mode == "concurrent_shutdown" || mode == "normal_exit_race") {
    slow_gpu gpu;
    gids_progress_observer observer;
    observer.initialize(&gpu);
    observer.begin(&gpu);
    gpu.current = 1;
    gpu.slow = true;
    exit_observer = &observer;
    if (mode == "normal_exit_race") atexit(close_exit_observer);
    std::thread writer([&]() { observer.end(&gpu); });
    while (!gpu.writing.load()) std::this_thread::yield();
    if (mode == "normal_exit_race") {
      writer.detach();
      // The normal-exit callback must wait for the entire 128-KiB record.
      exit(0);
    }
    observer.shutdown();
    observer.shutdown();
    writer.join();
    const long closed_size = progress_file_size();
    observer.begin(&gpu);
    observer.checkpoint(&gpu);
    observer.end(&gpu);
    if (progress_file_size() != closed_size || observer.enabled()) return 10;
    puts("shutdown_complete");
    return 0;
  }
  fake_gpu gpu(mode != "native_interrupt");
  gids_progress_observer observer;
  observer.initialize(&gpu);
  if (mode == "native_interrupt") raise(SIGINT);
  observer.begin(&gpu);
  for (unsigned i = 0; i < 5; ++i) {
    ++gpu.current;
    if (i == 3 && mode == "interrupt") raise(SIGINT);
    if (i == 3 && mode == "terminate") raise(SIGTERM);
    if (i == 3 && mode == "signal_flag_only") {
      const long before_signal = progress_file_size();
      raise(SIGINT);
      // The handler must return without exiting or writing a snapshot. The
      // next simulator safe point owns both the interrupt record and exit.
      if (progress_file_size() != before_signal) return 9;
      puts("signal_handler_returned");
      fflush(stdout);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    observer.checkpoint(&gpu);
    if (i == 1 && mode == "forced_kill") {
      puts("snapshot_flushed");
      fflush(stdout);
      std::this_thread::sleep_for(std::chrono::seconds(60));
    }
  }
  observer.end(&gpu);
  gpu.total += gpu.current;
  if (mode == "idle_interrupt") {
    raise(SIGINT);
    observer.checkpoint(&gpu);
  }
  gpu.current = 0;
  observer.begin(&gpu);
  for (unsigned i = 0; i < 3; ++i) {
    ++gpu.current;
    observer.checkpoint(&gpu);
  }
  observer.end(&gpu);
  printf("normal_completion total=%llu current=%llu\n", gpu.total, gpu.current);
  return 0;
}
'''


class ProgressCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("C++11 g++ is required for observer tests")
        cls.build = tempfile.TemporaryDirectory(prefix="gids-progress-core-")
        cls.addClassCleanup(cls.build.cleanup)
        directory = Path(cls.build.name)
        source = directory / "observer_driver.cc"
        source.write_text(DRIVER, encoding="utf-8")
        cls.binary = directory / "observer_driver"
        include = Path(__file__).resolve().parents[2] / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
        subprocess.run([
            compiler, "-std=c++11", "-Wall", "-Wextra", "-Werror", "-pthread",
            "-I", str(include), str(source), "-o", str(cls.binary),
        ], check=True, capture_output=True, text=True)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="gids-progress-case-")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "progress.jsonl"

    def environment(self, overrides=None):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("GIDS_PROGRESS_")}
        env.update(GIDS_PROGRESS_FILE=str(self.path), GIDS_PROGRESS_INTERVAL_MS="0",
                   GIDS_PROGRESS_INTERVAL_CYCLES="2")
        for key, value in (overrides or {}).items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        return env

    def records(self):
        records = [json.loads(line) for line in self.path.read_text().splitlines()] \
            if self.path.exists() else []
        self.assertEqual([r["sequence"] for r in records], list(range(1, len(records) + 1)))
        self.assertEqual([r["cycle"] for r in records], sorted(r["cycle"] for r in records))
        for row in records:
            self.assertIs(row["partial"], True)
            self.assertEqual(row["evidence_class"], "diagnostic_partial")
            self.assertGreaterEqual(row["cycle"], row["kernel_cycle"])
            self.assertIn(row["signal"], (0, signal.SIGINT, signal.SIGTERM))
        return records

    def run_driver(self, mode="complete", overrides=None, expected=0):
        result = subprocess.run([str(self.binary), mode], env=self.environment(overrides),
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, expected, result.stderr)
        return self.records(), result

    def test_fixed_cycle_cadence_across_kernel_reset(self):
        records, _ = self.run_driver()
        self.assertEqual([r["cycle"] for r in records if r["reason"] == "periodic"],
                         [2, 4, 6, 8])
        self.assertEqual([r["cycle"] for r in records if r["reason"] == "end"], [5, 8])

    def test_shutdown_waits_for_whole_concurrent_record_and_is_idempotent(self):
        records, result = self.run_driver("concurrent_shutdown")
        self.assertEqual(result.stdout, "shutdown_complete\n")
        self.assertEqual([r["reason"] for r in records], ["start", "end"])
        self.assertEqual(len(records[-1]["padding"]), 128 * 1024)
        self.assertTrue(self.path.read_bytes().endswith(b"\n"))

    def test_normal_exit_callback_preserves_whole_inflight_record(self):
        records, _ = self.run_driver("normal_exit_race")
        self.assertEqual([r["reason"] for r in records], ["start", "end"])
        self.assertEqual(len(records[-1]["padding"]), 128 * 1024)
        self.assertTrue(self.path.read_bytes().endswith(b"\n"))

    def test_sigint_flushes_partial_before_exit(self):
        records, result = self.run_driver("interrupt", expected=130)
        self.assertEqual((records[-1]["reason"], records[-1]["signal"], records[-1]["cycle"]),
                         ("interrupt", signal.SIGINT, 4))
        self.assertNotIn("normal_completion", result.stdout)
        self.assertNotIn("end", [r["reason"] for r in records])

    def test_sigterm_flushes_partial_before_exit(self):
        records, result = self.run_driver("terminate", expected=143)
        self.assertEqual((records[-1]["reason"], records[-1]["signal"]),
                         ("interrupt", signal.SIGTERM))
        self.assertNotIn("normal_completion", result.stdout)

    def test_signal_handler_returns_to_safe_point(self):
        records, result = self.run_driver("signal_flag_only", expected=130)
        self.assertEqual(result.stdout, "signal_handler_returned\n")
        self.assertEqual(records[-1]["reason"], "interrupt")
        self.assertEqual(sum(r["reason"] == "interrupt" for r in records), 1)

    def test_idle_interrupt_does_not_double_count_last_kernel(self):
        records, _ = self.run_driver("idle_interrupt", expected=130)
        self.assertEqual((records[-1]["cycle"], records[-1]["kernel_cycle"]), (5, 0))

    def test_forced_kill_preserves_preceding_partial(self):
        process = subprocess.Popen([str(self.binary), "forced_kill"],
                                   env=self.environment(), stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(process.stdout.readline(), "snapshot_flushed\n")
            process.kill()
            process.communicate(timeout=5)
            self.assertEqual(process.returncode, -signal.SIGKILL)
            records = self.records()
            self.assertEqual((records[-1]["reason"], records[-1]["cycle"]), ("periodic", 2))
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)

    def test_missing_opt_in_produces_no_file(self):
        records, _ = self.run_driver(overrides={"GIDS_PROGRESS_FILE": None})
        self.assertEqual(records, [])
        self.assertFalse(self.path.exists())

    def test_empty_opt_in_produces_no_file(self):
        records, _ = self.run_driver(overrides={"GIDS_PROGRESS_FILE": ""})
        self.assertEqual(records, [])
        self.assertFalse(self.path.exists())

    def test_native_signal_behavior_unchanged(self):
        records, _ = self.run_driver("native_interrupt", expected=-signal.SIGINT)
        self.assertEqual(records, [])
        self.assertFalse(self.path.exists())

    def test_wall_periodic_records(self):
        records, _ = self.run_driver(overrides={"GIDS_PROGRESS_INTERVAL_MS": "1",
                                               "GIDS_PROGRESS_CHECK_CYCLES": "1",
                                               "GIDS_PROGRESS_INTERVAL_CYCLES": "0"})
        self.assertTrue(any(r["reason"] == "periodic" for r in records))

    def test_zero_intervals_keep_start_end(self):
        records, _ = self.run_driver(overrides={"GIDS_PROGRESS_INTERVAL_CYCLES": "0"})
        self.assertEqual([r["reason"] for r in records], ["start", "end", "end"])

    def test_observer_does_not_change_mock_simulated_state(self):
        _, observed = self.run_driver()
        _, disabled = self.run_driver(overrides={"GIDS_PROGRESS_FILE": None})
        self.assertEqual(observed.stdout, disabled.stdout)

    def test_malformed_intervals_fail_closed(self):
        for value in ("", "-1", "+1", " 1", "1.0", "12x"):
            with self.subTest(value=value):
                self.run_driver(overrides={"GIDS_PROGRESS_INTERVAL_MS": value}, expected=2)

    def test_interval_overflows_fail_closed(self):
        for key, value in (("GIDS_PROGRESS_INTERVAL_MS", "4294967296"),
                           ("GIDS_PROGRESS_INTERVAL_CYCLES", "18446744073709551616")):
            with self.subTest(key=key):
                self.run_driver(overrides={key: value}, expected=2)

    def test_zero_check_cadence_fails_closed(self):
        self.run_driver(overrides={"GIDS_PROGRESS_CHECK_CYCLES": "0"}, expected=2)

    def test_detail_configuration_is_validated(self):
        self.run_driver(overrides={"GIDS_PROGRESS_DETAIL": "compact"})
        self.run_driver(overrides={"GIDS_PROGRESS_DETAIL": "unknown"}, expected=2)
        self.run_driver(overrides={"GIDS_PROGRESS_DETAIL_EVERY": "0"}, expected=2)

    def test_observer_cost_survives_completion_and_interrupt(self):
        for mode, status in (("complete", 0), ("terminate", 143)):
            records, result = self.run_driver(mode, expected=status)
            line = next(s for s in result.stderr.splitlines() if s.startswith("GIDS progress observer:"))
            values = dict(s.split("=",1) for s in line.split()[3:])
            self.assertEqual(int(values['records']), len(records))
            self.assertEqual(int(values['bytes']), self.path.stat().st_size)
            self.assertGreaterEqual(float(values['cpu_seconds']),0)
            self.assertGreaterEqual(float(values['wall_seconds']),0)

    def test_open_failure_is_visible(self):
        _, result = self.run_driver(overrides={
            "GIDS_PROGRESS_FILE": str(Path(self.directory.name) / "missing/progress.jsonl")},
            expected=2)
        self.assertIn("cannot open", result.stderr)

    @unittest.skipUnless(Path("/dev/full").exists(), "/dev/full is required")
    def test_flush_failure_is_visible(self):
        _, result = self.run_driver(overrides={"GIDS_PROGRESS_FILE": "/dev/full"}, expected=2)
        self.assertIn("cannot flush", result.stderr)


if __name__ == "__main__":
    unittest.main()
