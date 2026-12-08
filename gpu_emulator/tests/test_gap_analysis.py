"""Keep simulator host event time out of hardware cycle comparisons."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

A100 = Path(__file__).resolve().parents[1] / "a100"
sys.path.insert(0, str(A100))
spec = importlib.util.spec_from_file_location("gap_analysis", A100 / "analyze_gap_probes.py")
gap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gap)


class HitTimingTest(unittest.TestCase):
    def row(self):
        return {"label": "x", "config": {"probe_iters": 4, "probe_warps": 1, "preload": True},
                "result": {"probe_bam_cycles_per_step": 400, "bam_bad_words": 0,
                           "emulator_during_measure": False, "bam_ms": [123456], "sm_cycles_per_ns": 1.4}}

    def test_simulator_uses_kernel_log_and_scales_clock64(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "stdout.log"
            log.write_text("kernel_name = _probe_kernelILb1E\nkernel_launch_uid = 2\ngpu_sim_cycle = 480\n")
            value = gap.hit(self.row(), simulator=True, log=log)
        self.assertEqual(value["warp_mean_cycles_per_step"], 100)
        self.assertEqual(value["kernel_cycles_per_step"], 120)

    def test_hardware_uses_last_pass_matching_warp_samples(self):
        row = self.row()
        row["result"]["bam_ms"] = [1, 2, 3]
        value = gap.hit(row)
        self.assertEqual(value["warp_mean_cycles_per_step"], 400)
        self.assertEqual(value["kernel_cycles_per_step"], 3 * 1e6 * 1.4 / 4)


if __name__ == "__main__":
    unittest.main()
