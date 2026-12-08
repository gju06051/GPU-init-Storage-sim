"""The far-L2 campaign stops on a busy GPU, and its analysis splits warps by L2 side and follows the far side."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

A100 = Path(__file__).resolve().parents[1] / "a100"
sys.path.insert(0, str(A100))
spec = importlib.util.spec_from_file_location("far_l2", A100 / "analyze_far_l2.py")
far_l2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(far_l2)


def write_l2map(path):
    # SMs 0 and 1 see lines 0-1 near and 2-3 far; SMs 2 and 3 the reverse.
    lines = []
    for sm in range(4):
        near = sm < 2
        cycles = [200, 200, 380, 380] if near else [380, 380, 200, 200]
        lines.append(f"L2MAP_LINES sm={sm} pass=0 cycles={','.join(str(c) for c in cycles)}")
    path.write_text("\n".join(lines) + "\n")


def record(target, op, sms, cycles, iters, ns=None, offset=0):
    r = {"target": target, "op": op, "lanes_per_warp": 32, "warps": len(sms), "block": 128, "iters": iters,
         "offset_bytes": offset, "ops_per_ns": 1.0, "sm_cycles_per_ns": 1.4, "warp_sm": sms,
         "warp_cycles": [c * iters for c in cycles]}
    if ns is not None:
        r["warp_ns"] = ns
    return r


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        write_l2map(self.d / "l2map.out")

    def test_sides_and_home(self):
        side_of = far_l2.sides(self.d)
        self.assertEqual(side_of, {0: "a", 1: "a", 2: "b", 3: "b"})
        home = far_l2.homes([record("bam64", "add_dep", [0, 1, 2, 3], [600, 600, 800, 800], 8)], side_of)
        self.assertEqual(home[("bam64", 0)]["near"], "a")

    def test_far_side_rate_before_and_after_the_near_side_finishes(self):
        side_of = far_l2.sides(self.d)
        home = {("bam64", 0): {"near": "a"}}
        # Near warps finish at 80 ns; far warps do one of 8 chunks by then, the other 7 by 150 ns.
        near_ns = [0, 10, 20, 30, 40, 50, 60, 70, 80]
        far_ns = [0, 80, 90, 100, 110, 120, 130, 140, 150]
        r = record("bam64", "red", [0, 1, 2, 3], [100, 100, 500, 500], 8, ns=[near_ns, near_ns, far_ns, far_ns])
        row = far_l2.probe_rows([r], side_of, home)[0]
        self.assertAlmostEqual(row["far_over_near"], 5.0)
        p = row["progress"]
        self.assertAlmostEqual(p["far_done_by_near_end"], 1 / 8)
        self.assertAlmostEqual(p["rate_before"], 2 / 80)  # one iteration per far warp in 80 ns
        self.assertAlmostEqual(p["rate_after"], 14 / 70)
        self.assertGreater(p["after_over_before"], 1)

    def test_gap_rows_carry_the_spin(self):
        side_of = far_l2.sides(self.d)
        r = record("bam64", "pair_gap_weak", [0, 1, 2, 3], [700, 700, 2500, 2500], 8)
        r["gap_cycles"] = 500
        row = far_l2.probe_rows([r], side_of, {("bam64", 0): {"near": "a"}})[0]
        self.assertEqual(row["gap_cycles"], 500)
        md = far_l2.markdown({}, [], [], [], side_of, gap=[row])
        self.assertIn("| bam64 | pair_gap_weak | 4 | 128 | 0 | 500 |  | 700 | 2500 | 2000 | 3.57 |", md)
        self.assertNotIn("hit path", md)

    def test_page_rows_give_the_far_side_per_far_warp(self):
        side_of = far_l2.sides(self.d)
        r = record("bam64", "pair_page_weak", [0, 1, 2, 3, 3], [700, 700, 2400, 2400, 2400], 8)
        r["label"] = "page_r1"
        row = far_l2.probe_rows([r], side_of, {("bam64", 0): {"near": "a"}})[0]
        md = far_l2.markdown({}, [], [], [], side_of, page=[row])
        self.assertIn("| bam64 | pair_page_weak | 5 | 128 | 0 | page_r1 | 700 | 2400 | 3 | 800 | 3.43 |", md)
        self.assertNotIn("Gap sweep", md)


class SimModeTest(unittest.TestCase):
    def test_config_sides_address_homes_and_clock64(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            config = d / "gpgpusim.config"
            config.write_text("-gpgpu_n_clusters 4\n-gpgpu_n_cores_per_cluster 1\n-gpgpu_l2_far_sms 2-3\n"
                              "-gpgpu_l2_numa_home_stride 8192\n")
            (d / "cell").mkdir()
            rows = []
            for off in (0, 8192):  # the second placement's home is side b
                r = record("bam64", "pair_acqrel_weak", [0, 1, 2, 3], [100, 100, 700, 700], 8, offset=off)
                r["gpu"] = "GPGPU-Sim_vGPGPU-Sim Simulator Version 4.2.0"
                r["warp_cycles"] = [c * 4 for c in r["warp_cycles"]]  # GPGPU-Sim's clock64: 4 a cycle
                r["target_base"] = hex(0xc0000000 + off)
                rows.append(json.dumps(r))
            (d / "cell/atomic.jsonl").write_text("\n".join(rows) + "\n")
            out = d / "summary.json"
            subprocess.run([sys.executable, str(A100 / "analyze_far_l2.py"), "--sim", str(d), "--config", str(config),
                            "--json", str(out)], check=True)
            matrix = json.loads(out.read_text())["matrix"]
            self.assertEqual([m["near"] for m in matrix], ["a", "b"])
            self.assertAlmostEqual(matrix[0]["far_over_near"], 7.0)
            self.assertAlmostEqual(matrix[1]["far_over_near"], 1 / 7)
            self.assertAlmostEqual(matrix[0]["a"]["mean"], 100.0)
            # pair_page_weak records, and the other cells of their run, get the page table, not the matrix's
            (d / "page").mkdir()
            r = json.loads(rows[0])
            r["op"] = "pair_page_weak"
            (d / "page/atomic.jsonl").write_text(json.dumps(r) + "\n")
            md = d / "summary.md"
            subprocess.run([sys.executable, str(A100 / "analyze_far_l2.py"), "--sim", str(d), "--config", str(config),
                            "--md", str(md)], check=True)
            text = md.read_text()
            page = text[text.index("### Page reads"):]
            self.assertIn(f"| bam64 | pair_page_weak | 4 | 128 | 0 | {d.name}/page | 100 | 700 | 2 | 350 | 7.00 |", page)
            self.assertIn(f"| bam64 | pair_acqrel_weak | 4 | 128 | 8 | {d.name}/cell | 700 | 100 | 2 | 50 | 0.14 |", page)
            self.assertEqual(text.count("pair_page_weak"), 1)
            self.assertNotIn("### Matrix", text)
            # a hit cell's label names its run as well
            (d / "hit_indep_p32_w4").mkdir()
            hit = {"device": {"name": "GPGPU-Sim"}, "config": {"probe_warps": 4, "probe_spread": True,
                                                                "probe_chase": False},
                   "result": {"probe_warp_cycles_per_step": [400, 400, 2000, 2000], "probe_warp_sm": [0, 1, 2, 3],
                              "probe_bam_cycles_per_step": 4000}}
            (d / "hit_indep_p32_w4/cache_bench.jsonl").write_text(json.dumps(hit) + "\n")
            subprocess.run([sys.executable, str(A100 / "analyze_far_l2.py"), "--sim", str(d), "--config", str(config),
                            "--json", str(out)], check=True)
            hits = json.loads(out.read_text())["hit"]
            self.assertEqual([(h["label"], h["slow_side"]) for h in hits], [(f"{d.name}/hit_indep_p32_w4", "b")])
            self.assertAlmostEqual(hits[0]["b"]["mean"], 500.0)  # clock64: 4 a cycle


class CampaignTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.build = self.root / "build"
        (self.build / "default").mkdir(parents=True)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = dict(os.environ, PATH=str(self.bin) + ":" + os.environ["PATH"], STEPS="env",
                        A100_GPU_UUID="GPU-test")
        self.program(self.build / "default/env_probe", "exit 0")
        self.program(self.bin / "nvidia-smi", "exit 0")

    def program(self, path, body):
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def run_campaign(self):
        return subprocess.run(["bash", str(A100 / "far_l2_a100.sh"), str(self.build), str(self.root / "out")],
                              env=self.env, capture_output=True, text=True)

    def test_busy_gpu_stops_before_the_command(self):
        self.program(self.build / "default/env_probe", f"touch {self.root}/ran")
        self.program(self.bin / "nvidia-smi", 'case "$*" in *compute-apps*) echo "GPU-test, 1234, python";; esac')
        self.assertEqual(self.run_campaign().returncode, 3)
        self.assertFalse((self.root / "ran").exists())
        self.assertIn("GPU busy", (self.root / "out/campaign.log").read_text())

    def test_failure_propagates_and_refuses_reuse(self):
        self.program(self.build / "default/env_probe", "exit 5")
        self.assertEqual(self.run_campaign().returncode, 5)
        self.assertEqual(self.run_campaign().returncode, 2)  # the same OUT_DIR again

    def test_runs_to_done(self):
        result = self.run_campaign()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "out/campaign.log").read_text().rstrip().endswith("done"))

    def test_the_gap_step_runs_each_spin_three_times(self):
        self.program(self.build / "default/atomic_probe", f'echo "$*" >> {self.root}/calls')
        self.env.update(STEPS="gap", GAPS="0 500")
        result = self.run_campaign()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertEqual(len(calls), 9)
        self.assertEqual(sum("--ops=pair_acqrel_weak" in c for c in calls), 3)
        self.assertEqual(sum("--gap-cycles=500" in c for c in calls), 3)
        self.assertIn("--label=g500_r3", calls[-1])

    def test_the_page_step_runs_the_probes_and_both_hit_builds_three_times(self):
        self.program(self.build / "default/atomic_probe", f'echo "probe $*" >> {self.root}/calls')
        for v in ("nostats", "nopage"):
            (self.build / v).mkdir()
            self.program(self.build / v / "cache_bench", f'echo "{v} $*" >> {self.root}/calls')
        self.env.update(STEPS="page")
        result = self.run_campaign()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertEqual(len(calls), 12)
        self.assertEqual(sum("--ops=pair_acqrel_weak" in c for c in calls), 3)
        self.assertEqual(sum("--ops=pair_page_weak" in c for c in calls), 3)
        for v in ("nostats", "nopage"):
            hit = [c for c in calls if c.startswith(v + " ")]
            self.assertEqual(len(hit), 3)
            self.assertTrue(all("--probe-warps=352 --probe-spread=1" in c and f"hit_{v}.jsonl" in c for c in hit))
        self.assertIn("--label=indep_p32_w352_r3", calls[-1])


class FrameworksCompareTest(unittest.TestCase):
    """compare_far_l2_frameworks: sets of runs against a reference set and the A100's kernel time, per mode."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("cmp_fw", A100 / "compare_far_l2_frameworks.py")
        self.cmp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cmp)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.cmp.RESULTS, self.cmp.BENCH = root / "results", root / "benchmarks"
        self.us = self.cmp.SM_GHZ * 1e3  # cycles a microsecond

    def device(self, label, case, variant, cold, warm, status="PASS"):
        d = self.cmp.RESULTS / label / f"{case}__{variant}"
        d.mkdir(parents=True)
        kernels = [{"kernel": "_Z4stepv", "uid": "1", "cycles": cold}, {"kernel": "_Z4stepv", "uid": "2", "cycles": warm}]
        (d / "record.json").write_text(json.dumps({"case": case, "variant": variant, "status": status,
                                                   "kernels": kernels, "pass_cycles": [cold, warm]}))

    def gids(self, label, case, variants):
        d = self.cmp.BENCH / "results" / case / "gids" / f"20261011T000000Z_{label}"
        d.mkdir(parents=True)
        kernels = [{"kernel": k, "uid": str(i), "cycles": c} for i, (k, c) in
                   enumerate([("first", 10), ("second", 20), ("first", 30), ("second", 40)])]
        rows = [{"case": case, "variant": v, "mode": "direct", "status": "PASS", "kernels": kernels} for v in variants]
        rows.append({"case": case, "variant": variants[0], "mode": "bam", "status": "PASS", "kernels": kernels[:2]})
        (d / "result.json").write_text(json.dumps({"rows": rows}))

    def test_sets_against_the_reference_and_the_a100(self):
        us = self.us
        self.device("off", "01_a", "x", 100 * us, 100 * us)
        self.device("on", "01_a", "x", 100 * us, 120 * us)
        self.device("off", "02_b", "y", 200 * us, 200 * us)
        self.device("on", "02_b", "y", 200 * us, 200 * us)
        self.device("on", "03_c", "z", 1, 1, status="FAIL")  # left out
        a100_kernels = {"01_a_x": {"step": 200.0}, "02_b_y": {"step": 500.0}}
        rows, s = self.cmp.compare([("off", self.cmp.runs("off")), ("on", self.cmp.runs("on"))], a100_kernels)
        by = {r["variant"]: r for r in rows}
        self.assertAlmostEqual(by["x"]["off"]["ratio"], 1.0)  # both passes' kernels: 200 us each side
        self.assertAlmostEqual(by["x"]["on"]["ratio"], 1.1)
        self.assertAlmostEqual(by["x"]["on"]["kernels_vs_ref"], 1.1)
        self.assertAlmostEqual(by["x"]["on"]["warm_vs_ref"], 1.2)
        self.assertFalse(by["x"]["on"]["same_cycles"])
        self.assertTrue(by["y"]["on"]["same_cycles"])
        self.assertAlmostEqual(by["y"]["off"]["ratio"], 0.8)
        self.assertEqual(s["on"]["warm_vs_ref"]["moved_1pct"], 1)
        self.assertEqual(s["on"]["same_cycles"], 1)
        self.assertAlmostEqual(s["on"]["validation"]["rel_mse"], (0.1 ** 2 + 0.2 ** 2) / 2)
        self.assertNotIn("z", by)
        self.assertIn("| `on` | 2 |", self.cmp.markdown({"bam": (["off", "on"], rows, s)}))

    def test_the_models_counters_as_last_printed(self):
        self.device("on", "01_a", "x", 10, 20)
        (self.cmp.RESULTS / "on" / "01_a__x" / "stdout.log").write_text(
            "L2_numa_copy_holds = 3\n\tL1D_total_cache_ivall_orphans = 5\n"
            "L2_numa_copy_holds = 7\nL2_numa_copy_hold_cycles = 900\n\tL1D_total_cache_ivall_orphans = 6\n")
        c = self.cmp.runs("on")[("01_a", "x")]["counters"]
        self.assertEqual(c, {"holds": 7, "hold_cycles": 900, "orphans": 6})

    def test_a_later_label_replaces_an_earlier_ones_variants(self):
        self.gids("base", "01_a", ["x", "y"])
        self.device("rerun", "01_a", "y", 5, 7)
        got = self.cmp.runs("base,rerun")
        self.assertEqual(got[("01_a", "x")]["warm"], 70)  # run_gids.py's direct row, its two passes
        self.assertEqual(got[("01_a", "y")]["warm"], 7)  # the rerun's

    def test_run_gids_kernels_split_into_passes(self):
        self.gids("base", "01_a", ["x"])
        runs = self.cmp.gids_direct_runs("base")
        self.assertEqual(list(runs), [("01_a", "x")])
        self.assertEqual(runs[("01_a", "x")]["warm"], 70)
        self.assertAlmostEqual(runs[("01_a", "x")]["kernel_us"]["first"], 40 / self.us)


if __name__ == "__main__":
    unittest.main()
