"""Check per-program argument spellings against the archived BaM campaign."""
import json
from pathlib import Path
import unittest

from bam_campaign_rows import render_bam_rows


CAMPAIGNS = Path(__file__).resolve().parents[1] / "configs/campaigns"
ROW_PLAN = CAMPAIGNS / "bam_a100/bam_rows.json"


class BamCampaignRowsTests(unittest.TestCase):
    def test_original_argv_environment_and_file_preparation(self):
        archive = json.loads((CAMPAIGNS / "uarch_20261121_bam_rows.json").read_text())
        for cfg in archive["configs"]:
            with self.subTest(page=cfg["page_size"]):
                expected = [(r["name"], r["program"], r["argv"], r["env"], r["prepare"])
                            for r in archive["rows"] if r["config"] == cfg["name"]]
                self.assertEqual(render_bam_rows(
                    ROW_PLAN, page=cfg["page_size"], ssds=cfg["ssds"], queues=cfg["queues_per_ssd"],
                    qdepth=cfg["queue_depth"], ssd_env={"GPU_UBENCH_SSD_PROFILE": cfg["ssd_profile"],
                                                       "GPU_UBENCH_SSD_QUEUES": "1024"}), expected)

    def test_drive_count_and_queue_settings_reach_every_program(self):
        for page in (4096, 2048, 1024, 512):
            for ssds in (1, 2, 4, 10):
                rows = render_bam_rows(ROW_PLAN, page=page, ssds=ssds, queues=3,
                                       qdepth=64, ssd_env={"GPU_UBENCH_SSD_QUEUES": "128",
                                                           "GPU_UBENCH_SSD_PROFILE": "ideal"})
                for name, program, argv, env, _ in rows:
                    with self.subTest(page=page, ssds=ssds, name=name):
                        args = [part for arg in argv for part in arg.split("=", 1)]
                        ctrl_flag = "-k" if program == "cache" else "--n_ctrls"
                        queue_flag = "-q" if "-q" in args else "--num_queues"
                        depth_flag = "-d" if "-d" in args else "--queue_depth"
                        for flag, n in ((ctrl_flag, ssds), (queue_flag, 3), (depth_flag, 64)):
                            self.assertEqual(args[args.index(flag) + 1], str(n))
                        self.assertEqual(env["GPU_UBENCH_SSD_QUEUES"], "128")
                        self.assertEqual(env["GPU_UBENCH_SSD_PROFILE"], "ideal")


if __name__ == "__main__":
    unittest.main()
