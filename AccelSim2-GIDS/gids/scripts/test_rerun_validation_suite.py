#!/usr/bin/env python3
"""rerun_validation_suite.py: a row's command keeps everything but its --out-dir, and --gids-env lands before the
BaM program's own flags (run_bam_benchmark.py reads its options up to "--")."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_validation_suite as rvs  # noqa: E402


class WithOutDir(unittest.TestCase):
    CMD = ["python3", "run_bam_benchmark.py", "cache", "--profile", "bam_artifact_calibrated", "--out-dir", "/old/row",
           "--device-profile", "bam_a100_pcie4:gids_optane_4kb_read", "--", "-k", "1", "-t", "1048576"]

    def test_out_dir_replaced(self):
        cmd = rvs.with_out_dir(self.CMD, Path("/new/row"), [])
        self.assertEqual(cmd[cmd.index("--out-dir") + 1], "/new/row")
        self.assertEqual(len(cmd), len(self.CMD))

    def test_gids_env_before_program_flags(self):
        cmd = rvs.with_out_dir(self.CMD, Path("/new/row"), ["GIDS_BAM_STAT_ATOMICS=0", "GIDS_X=1"])
        sep = cmd.index("--")
        self.assertEqual(cmd[sep - 4:sep], ["--gids-env", "GIDS_BAM_STAT_ATOMICS=0", "--gids-env", "GIDS_X=1"])
        self.assertEqual(cmd[sep:], self.CMD[self.CMD.index("--"):])

    def test_no_separator(self):
        cmd = rvs.with_out_dir(self.CMD[:self.CMD.index("--")], Path("/new/row"), ["GIDS_BAM_STAT_ATOMICS=0"])
        self.assertEqual(cmd[-2:], ["--gids-env", "GIDS_BAM_STAT_ATOMICS=0"])


if __name__ == "__main__":
    unittest.main()
