"""Exercise the A100 BaM campaign CLI without launching a simulator."""
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_uarch_campaign as campaign


def cli(*args):
    output = io.StringIO()
    with patch.object(sys, "argv", ["run_uarch_campaign.py", *args]), redirect_stdout(output):
        result = campaign.main()
    return result, output.getvalue()


class UarchCampaignTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.results = self.root / "results"
        self.stack.enter_context(patch.object(campaign, "RESULTS", self.results))

    def test_gpu2_reference_uses_own_build_label_and_effective_options(self):
        profile = campaign.CAMPAIGN["gpu2_emulator"]
        with patch.object(campaign, "run_jobs", return_value=0) as run:
            self.assertEqual(cli("--gpu2-emulator", "--configs", "4k", "--ssds", "1,4",
                                 "--tiers", "fixture", "--only", "bfs_ring512_impl4")[0], 0)
        args, planned, config_path = run.call_args.args
        self.assertEqual(args.label, profile["build_label"])
        self.assertEqual(args.build_label, profile["build_label"])
        self.assertEqual({row["ssds"] for row in planned}, {1, 4})
        saved = json.loads((config_path.parent / "sources.json").read_text())
        self.assertEqual(saved["simulator"]["options"], {**campaign.SIM["options"], **profile["options"]})
        self.assertTrue(all(f"{key} {value}\n" in config_path.read_text() for key, value in profile["options"].items()))
        self.assertFalse((self.results / campaign.LABEL).exists())

    def test_copy_service_selects_dedicated_runtime_and_preserves_reference(self):
        profile = campaign.CAMPAIGN["gpu2_emulator"]
        with patch.object(campaign, "run_jobs", return_value=0) as run:
            self.assertEqual(cli("--gpu2-copy-service", "--configs", "4k", "--ssds", "4",
                                 "--tiers", "fixture", "--only", "reduction_impl3")[0], 0)
        args, _, config = run.call_args.args
        self.assertTrue(args.gpu2_emulator)
        self.assertEqual(args.build_label, profile["copy_service"]["build_label"])
        self.assertEqual(args.label, args.build_label)
        self.assertIn("-gpgpu_nvme_emu_a100_copy_service 1", config.read_text())
        self.assertNotIn("-gpgpu_nvme_emu_a100_copy_service", campaign.simulator_options(True))

    def test_list_default_and_full_ssd_matrix_without_writing_results(self):
        cases = [((), [4], 344), (("--ssds", "1,2,4,10"), [1, 2, 4, 10], 1376)]
        for options, counts, expected_total in cases:
            with self.subTest(counts=counts):
                rc, listing = cli("--list", *options)
                lines = listing.splitlines()
                self.assertEqual(rc, 0)
                self.assertTrue(lines[-1].startswith(f"{expected_total} runs,"))
                rows = [tuple(line.split()[:3]) for line in lines[:-1]]
                self.assertEqual(len(rows), expected_total)
                self.assertEqual(len(set(rows)), expected_total)
                self.assertEqual({point for point, _, _ in rows},
                                 {f"{page}-{n}ssd" for page in campaign.PAGES for n in counts})
                self.assertFalse(self.results.exists())

    def test_rejects_unsupported_and_duplicate_ssd_counts_before_writing(self):
        for value in ("5", "1,1", "1,"):
            with self.subTest(value=value):
                errors = io.StringIO()
                with redirect_stderr(errors), self.assertRaises(SystemExit) as exc:
                    cli("--ssds", value)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--ssds", errors.getvalue())
                self.assertFalse(self.results.exists())

    def test_framework_launch_verify_resume_and_detect_changed_settings(self):
        # Exercise the real verifier with a one-element BFS bundle and simulator log.
        fw_name = "15_cugraph_bfs__bfs"
        fw_dir = self.root / "benchmarks/results/15_cugraph_bfs/gids/test/bundle_bfs"
        fw_dir.mkdir(parents=True)
        (fw_dir / "image.bin").write_bytes(b"image")
        (fw_dir / "params.txt").write_text("workload=bfs\n")
        distances = np.array([3], dtype=np.int32)
        np.savez(fw_dir / "expected.npz", distances=distances)
        config_dir = self.root / "configs"
        for name in ("gpu_config", "vm_profile"):
            relative = campaign.SIM[name]
            target = config_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(campaign.CONFIG_DIR / relative, target)
        build = self.root / "AccelSim2-GIDS/gpu-simulator/build/test/gpgpu-sim"
        build.mkdir(parents=True)
        (build / "libcudart.so").write_bytes(b"test simulator")
        program = self.root / "framework"
        program.write_bytes(b"test workload")
        self.stack.enter_context(patch.multiple(campaign, ROOT=self.root, CONFIG_DIR=config_dir))
        self.stack.enter_context(patch.object(campaign.signal, "signal"))
        self.stack.enter_context(patch.dict(campaign.FW, passes=3, cache_bytes=32 << 20))
        self.stack.enter_context(patch.dict(campaign.SSD, queues_per_ssd=8, queue_depth=64,
                                            max_queue_pairs=128,
                                            service_overrides=dict(miops=2.5, ps_per_byte=200, latency_ns=9000)))

        def simulate(cmd, env, timeout):
            args = dict(flag[2:].split("=", 1) for flag in cmd[cmd.index("--") + 2:])
            out = Path(args["out"])
            counters = "".join(f"gids_nvme_device[{i}] reads=1 writes=0 completed=1\n"
                               for i in range(int(args["ctrls"])))
            (out.parent / "stdout.log").write_text(
                "kernel_name = bfs\nkernel_launch_uid = 1\ngpu_sim_cycle = 57\n" + counters
                + "GPGPU-Sim: *** exit detected ***\n")
            # The 10-drive case deliberately omits its final pass.
            written = int(args["passes"]) - int(args["ctrls"] == "10")
            for i in range(written):
                distances.tofile(out / f"pass{i}_distances.bin")
            return 0

        launch = self.stack.enter_context(patch.object(campaign, "run_group", side_effect=simulate))
        options = ("--label", "test", "--build-label", "test", "--simdev", str(program), "--jobs", "1",
                   "--no-numa", "--tiers", "fixture", "--configs", "2k", "--only", fw_name)
        for n in [1, 4, 10, 1]:
            rc, _ = cli(*options, "--ssds", str(n))
            self.assertEqual(rc, 0)
        self.assertEqual(launch.call_count, 3)
        base = self.results / "test"
        effective = (base / "config/a100.gpgpusim.config").read_text()
        self.assertIn((config_dir / campaign.SIM["gpu_config"]).read_text(), effective)
        self.assertIn("-vm_mode full\n" + (config_dir / campaign.SIM["vm_profile"]).read_text(), effective)
        self.assertIn("-gpgpu_nvme_fetch_ns 900\n", effective)
        status = json.loads((base / "STATUS.json").read_text())
        self.assertEqual(len(status), 3)
        for n in [1, 4, 10]:
            key = f"2k-{n}ssd/fixture/{fw_name}"
            rec = json.loads((base / key / "record.json").read_text())
            self.assertEqual((rec["ssds"], rec["page"], rec["page_label"]), (n, 2048, "2k"))
            self.assertEqual(rec["kernels"][0]["cycles"], 57)
            self.assertEqual(rec["ssd_env"], {
                "GPU_UBENCH_SSD_PROFILE": "optane", "GPU_UBENCH_SSD_QUEUES": "128",
                "GPU_UBENCH_SSD_MIOPS": "2.5", "GPU_UBENCH_SSD_PS_PER_BYTE": "200",
                "GPU_UBENCH_SSD_LAT_NS": "9000"})
            for arg in ("--queues=8", "--qdepth=64", "--page=2048", "--passes=3", "--cache=33554432",
                        f"--ctrls={n}", str(base / "config/a100.gpgpusim.config")):
                self.assertIn(arg, rec["command"])
            self.assertEqual(set(rec["verification"]["checks"]), {"pass0", "pass1", "pass2"})
            self.assertEqual(rec["status"], "FAIL" if n == 10 else "PASS")
            self.assertEqual(status[key]["state"], rec["status"])
        self.assertIn("3 runs: FAIL 1, PASS 2", cli("--label", "test", "--status")[1])
        errors = io.StringIO()
        with patch.dict(campaign.SSD, queue_depth=128), redirect_stderr(errors), self.assertRaises(SystemExit):
            cli(*options, "--ssds", "2")
        self.assertIn("settings differ", errors.getvalue())
        self.assertFalse((base / "2k-2ssd").exists())
        self.assertEqual(launch.call_count, 3)


if __name__ == "__main__":
    unittest.main()
