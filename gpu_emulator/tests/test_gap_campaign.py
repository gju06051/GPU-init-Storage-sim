"""The A100 campaign must stop before using an occupied GPU or accepting a failed command."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "a100/gap_probes_a100.sh"


class CampaignFailureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.build = self.root / "build"
        self.build.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = dict(os.environ, PATH=str(self.bin) + ":" + os.environ["PATH"],
                        STEPS="inst", A100_GPU_UUID="GPU-test")
        self.program(self.build / "inst_lat", "exit 0")
        self.program(self.bin / "nvidia-smi", "exit 0")

    def program(self, path, body):
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def run_campaign(self):
        return subprocess.run(["bash", str(SCRIPT), str(self.build), str(self.root / "out")],
                              env=self.env, capture_output=True, text=True)

    def test_command_failure_propagates(self):
        self.program(self.build / "inst_lat", "exit 7")
        self.assertEqual(self.run_campaign().returncode, 7)
        self.assertIn("rc=7", (self.root / "out/campaign.log").read_text())
        self.assertNotIn(" done\n", (self.root / "out/campaign.log").read_text())

    def test_failed_gpu_query_is_not_free_gpu(self):
        self.program(self.bin / "nvidia-smi", "exit 1")
        self.assertEqual(self.run_campaign().returncode, 3)
        self.assertFalse((self.root / "out/inst_lat.out").exists())

    def test_occupied_gpu_is_not_used(self):
        self.program(self.bin / "nvidia-smi", 'echo "GPU-test, 12345, other-user"')
        self.assertEqual(self.run_campaign().returncode, 3)
        self.assertFalse((self.root / "out/inst_lat.out").exists())

    def test_arrival_during_measurement_marks_last_row(self):
        self.env["GAP_TEST_MARKER"] = str(self.root / "arrived")
        self.program(self.build / "inst_lat", 'touch "$GAP_TEST_MARKER"')
        self.program(self.bin / "nvidia-smi",
                     'if [ -e "$GAP_TEST_MARKER" ]; then echo "GPU-test, 12345, other-user"; fi')
        self.assertEqual(self.run_campaign().returncode, 3)
        log = (self.root / "out/campaign.log").read_text()
        self.assertIn("last measurement suspect", log)
        self.assertIn("GPU busy, stopping", log)

    def test_existing_results_are_not_appended(self):
        self.assertEqual(self.run_campaign().returncode, 0)
        original = (self.root / "out/campaign.log").read_text()
        self.assertEqual(self.run_campaign().returncode, 2)
        self.assertEqual((self.root / "out/campaign.log").read_text(), original)


if __name__ == "__main__":
    unittest.main()
