#!/usr/bin/env python3
"""BaM artifact-log calibration tooling: parser, comparison arithmetic, launcher device profiles."""

import json
from pathlib import Path
import tempfile
import unittest

import compare_bam_artifact_run as compare
import parse_bam_aoe_logs as logs
import run_bam_benchmark as launcher
import run_bam_artifact_calibration_campaign as campaign


GIDS = Path(__file__).resolve().parent.parent
LOGS = GIDS / "calibration/artifact_logs/bam_asplosaoe"

CACHE_LOG = """\
sudo ./bin/nvm-cache-bench -k 1 -p 2097152 -P 4096 -n 1 -t 1048576 -b 64 -d 1024 -q 135 -T 1 -e 8589934592 --gpu=0 -r 0
SQs: 135\tCQs: 135\tn_qps: 135
0000:6E:00.0
#READ IOs: 32768\t#Accesses:1048576\t#Misses:1048576\tMiss Rate:1\t#Hits: 0\tHit Rate:0\tCLSize:4096
Itr:0 type: 0 Elapsed Time: 21351.4\tNumber of Read Ops: 16777216\tData Size (bytes): 134217728Read Ops/sec: 7.85766e+08\tEffective Bandwidth(GB/S): 5.85441
ID:0 \ttype:0 \tn_warps:32768 \tn_pages_per_warp: 1 \tn_elems_per_page:512 \tios: 16777216 \tIOPs: 785765697.813752 \tdata:134217728 \tbandwidth: 5.854411 GBps \ttime: 21351.423264
#READ IOs: 0\t#Accesses:1048576\t#Misses:0\tMiss Rate:0\t#Hits: 1048576\tHit Rate:1\tCLSize:4096
Itr:1 type: 0 Elapsed Time: 738.304\tNumber of Read Ops: 16777216\tData Size (bytes): 134217728Read Ops/sec: 2.2724e+10\tEffective Bandwidth(GB/S): 169.307
ID:1 \ttype:0 \tn_warps:32768 \tn_pages_per_warp: 1 \tn_elems_per_page:512 \tios: 16777216 \tIOPs: 22723993868.146492 \tdata:134217728 \tbandwidth: 169.306948 GBps \ttime: 738.304019
"""


class ParserTests(unittest.TestCase):
    def test_cache_log_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nvm_cache_bench.log"
            path.write_text(CACHE_LOG, encoding="utf-8")
            row = logs.parse_log(path)
        self.assertEqual(row["binary"], "nvm-cache-bench")
        self.assertEqual(row["host"], "optane_host")
        self.assertEqual(row["options"]["t"], "1048576")
        self.assertEqual(row["options"]["q"], "135")
        self.assertEqual([e["itr"] for e in row["elapsed"]], [0, 1])
        self.assertEqual(row["elapsed"][1]["elapsed_us"], "738.304")
        self.assertEqual(row["page_cache_stats"][1]["hits"], 1048576)
        self.assertEqual(row["cache_rows"][1]["n_warps"], "32768")
        self.assertEqual(logs.reproducibility(row)["shim"], "runs")

    def test_vendored_logs_parse_and_match_swarmio_copies(self):
        rows = {p.name: logs.parse_log(p) for p in LOGS.glob("*.log")}
        self.assertEqual(len(rows), 15)
        for name in ("nvm_block_bench_1_intel.log", "nvm_block_bench_1_sam.log", "nvm_block_bench_2_sam.log"):
            vendored = GIDS.parent.parent / "third_party/bam/asplosaoe" / name
            self.assertEqual(rows[name]["sha256"], logs.sha256(vendored), name)
        self.assertEqual(rows["nvm_array_bench_1_intel.log"]["elapsed"][-1]["elapsed_us"], "3572.74")
        self.assertEqual(len(rows["nvm_pattern_bench.log"]["pattern_rows"]), 11)
        self.assertEqual(rows["nvm_bfs_bench_1_intel.log"]["host"], "optane_host")
        self.assertEqual(rows["nvm_bfs_bench_1_intel.log"]["reproducibility"]["shim"] if "reproducibility" in rows["nvm_bfs_bench_1_intel.log"] else logs.reproducibility(rows["nvm_bfs_bench_1_intel.log"])["shim"], "runs_but_dataset_missing")

    def test_dollar_arithmetic_in_command_lines(self):
        options = logs.parse_args_list("--threads=$((1024*1024*128)) --pages=$((1024*1024)) -S 1 --random=false")
        self.assertEqual(options["threads"], "134217728")
        self.assertEqual(options["pages"], "1048576")
        self.assertEqual(options["S"], "1")
        self.assertEqual(options["random"], "false")


class CompareArithmeticTests(unittest.TestCase):
    def test_reference_iterations_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nvm_cache_bench.log"
            path.write_text(CACHE_LOG, encoding="utf-8")
            row = logs.parse_log(path)
        iterations = compare.reference_iterations(row)
        self.assertEqual([i["label"] for i in iterations], ["Itr0", "Itr1"])
        self.assertEqual(iterations[1]["warps"], 32768)
        self.assertEqual(iterations[1]["iterations_per_warp"], 16)
        # 738.304 us at 1410 MHz over 32768 x 16 warp-iterations on 108 SMs.
        hw_cycles = 738.304e-6 * 1.41e9
        self.assertAlmostEqual(hw_cycles / (32768 * 16 / 108), 214.5, delta=0.5)

    def test_config_facts(self):
        facts = compare.config_facts("-gpgpu_n_clusters 22\n-gpgpu_n_cores_per_cluster 1\n-gpgpu_clock_domains 1410:1410:1410:1512\n")
        self.assertEqual(facts, {"sms": 22, "core_clock_mhz": 1410.0})

    def test_per_kernel_cycles(self):
        stdout = "kernel_name = k1 \nkernel_launch_uid = 1 \nfoo\ngpu_sim_cycle = 100\nkernel_name = k2 \nkernel_launch_uid = 2 \ngpu_sim_cycle = 250\n"
        self.assertEqual([k["gpu_sim_cycle"] for k in compare.per_kernel_cycles(stdout)], [100, 250])


class DeviceProfileTests(unittest.TestCase):
    def test_profiles_resolve_from_manifests(self):
        device = launcher.load_device_profile("bam_a100_pcie4:gids_optane_4kb_read")
        self.assertEqual(device.core_clock_mhz, 1410)
        self.assertEqual(device.latency_cycles(), 15510)
        self.assertEqual(device.per_ssd_miops, 1.5)
        self.assertTrue(device.gpgpusim_config.name.startswith("a100_"))
        with self.assertRaises(ValueError):
            launcher.load_device_profile("bam_a100_pcie4")
        with self.assertRaises(ValueError):
            launcher.load_device_profile("nope:bam_optane_512b_read")

    def test_apply_sets_runner_options_and_keeps_data_mapping_replicated(self):
        device = launcher.load_device_profile("bam_a100_pcie4:bam_samsung_4kb_read")
        mapping = launcher.Mapping(benchmark="array", family="array", page_size=4096, n_pages=16, cache_capacity_bytes=65536,
                                   queue_depth=1024, num_queues_per_controller=128, n_ctrls=2, total_queue_pairs=256,
                                   threads=64, block_threads=None, memalloc=None, impl_type=None, ssd_image=None,
                                   bam_args=[], resolved_bam_settings={}, max_cycle=1, notes=[])
        command = ["--gpgpusim-config", "old", "--latencies", "1", "--gids-target-miops", "0", "--queue-limits", "8"]
        applied = launcher.apply_device_profile(command, mapping, device)
        self.assertEqual(command[command.index("--latencies") + 1], str(device.latency_cycles()))
        self.assertEqual(command[command.index("--gids-target-miops") + 1], repr(0.8 * 2))
        self.assertEqual(command[command.index("--queue-limits") + 1], "1024")
        self.assertIn("GIDS_STORAGE_DATA_MAPPING=replicated", command)
        self.assertNotIn("GIDS_STORAGE_QUEUE_MAPPING", " ".join(command))
        self.assertEqual(applied["GIDS_STORAGE_READ_LATENCY"], str(device.latency_cycles()))



class CampaignPlanTests(unittest.TestCase):
    def test_plan_rows_are_unique_bounded_and_one_wave(self):
        rows = campaign.build_plan(Path("/tmp/x"), 60)
        names = [r["name"] for r in rows]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(rows), 59)
        for r in rows:
            if r["kind"] == "shim":
                self.assertIn(str(campaign.WAVE_THREADS), " ".join(r["command"]))
                self.assertIn("--gpgpusim-config", r["command"])
                self.assertEqual(r["command"][r["command"].index("--gpgpusim-config") + 1], str(campaign.CFG_22SM))
            else:
                self.assertIn("--request-scale-divisor", r["command"])
        # The pattern payload is the suite's (generated on first use), so a fresh
        # checkout does not depend on another test having built the suite's rows.
        import run_bam_artifact_suite as suite
        self.assertEqual(campaign.PAYLOAD, suite.payload(1441792))
        self.assertTrue(campaign.PAYLOAD.with_suffix(".dst").is_file(), "pattern payload must exist under gpu_benchmark/generated_inputs")

    def test_control_l2_rows_pair_the_hierarchy_knob_with_a_unit_value(self):
        rows = {r["name"]: r for r in campaign.build_plan(Path("/tmp/x"), 60)}
        ctl = [r for r in rows.values() if r.get("env", {}).get("GIDS_CONTROL_HIERARCHY") == "native_l2_icnt"]
        self.assertEqual(sorted(r["bench"] for r in ctl).count("array"), 2)
        # cache and pattern sweep the same unit values under the L2 hierarchy, with and without the sector gate
        by_bench = {}
        for r in ctl:
            self.assertIn("GIDS_METADATA_ATOMIC_UNIT_CYCLES", r["env"], r["name"])
            self.assertEqual(r["profile"], "bam_gpu_side", r["name"])
            key = (r["env"]["GIDS_METADATA_ATOMIC_UNIT_CYCLES"], r["env"].get("GIDS_METADATA_ATOMIC_GATE_BYTES", "0"))
            by_bench.setdefault(r["bench"], set()).add(key)
        self.assertTrue(by_bench["pattern"] <= by_bench["cache"])  # cache also has the early unit-4 row
        self.assertIn(("2", "0"), by_bench["cache"])
        self.assertIn(("2", "32"), by_bench["cache"])
        self.assertTrue({("8", "0"), ("64", "32")} <= by_bench["cache"])

    def test_hit_ratio_is_the_geometric_mean_of_hot_launches_only(self):
        row = {"launches": [{"reference_label": "Itr0", "per_sm_throughput_ratio_sim_over_reference": 0.2},
                            {"reference_label": "Itr1", "per_sm_throughput_ratio_sim_over_reference": 0.5}]}
        self.assertAlmostEqual(campaign.hit_ratio(row), 0.5)
        row = {"launches": [{"reference_label": "P0", "per_sm_throughput_ratio_sim_over_reference": 0.2},
                            {"reference_label": "P1", "per_sm_throughput_ratio_sim_over_reference": 0.25},
                            {"reference_label": "P2", "per_sm_throughput_ratio_sim_over_reference": 1.0}]}
        self.assertAlmostEqual(campaign.hit_ratio(row), 0.5)
        self.assertIsNone(campaign.hit_ratio({"launches": [{"reference_label": "P0", "per_sm_throughput_ratio_sim_over_reference": 0.2}]}))

    def test_hardware_scale_unit_rescales_the_22sm_proxy_to_108_sms(self):
        self.assertEqual((campaign.SWEEP_SMS, campaign.ARTIFACT_SMS), (22, 108))
        self.assertEqual(campaign.hardware_scale_unit(5), 1)   # 1.02 cycles: the artifact-implied ~1 same-sector RMW per cycle
        self.assertEqual(campaign.hardware_scale_unit(8), 2)
        self.assertEqual(campaign.hardware_scale_unit(2), 1)   # never below one cycle
        self.assertEqual(campaign.hardware_scale_unit(64), 13)

    def test_unit_sweep_covers_the_anchor_implied_value(self):
        # >= 0.7 G same-word atomics/s at 1410 MHz ~ 2 cycles per RMW.
        self.assertIn(2, campaign.UNIT_SWEEP)
        self.assertIn(1, campaign.UNIT_SWEEP)


if __name__ == "__main__":
    unittest.main()


class HitPathDiagnosticTests(unittest.TestCase):
    """run_bam_hit_path_diagnostic.py: prepopulated warm-iteration rows, the FIFO hand-off refit."""

    def test_plan_rows_and_build_passthrough(self):
        import run_bam_hit_path_diagnostic as diag
        rows = diag.build_plan(Path("/tmp/diag-test"), 60, Path("/tmp/some-build/gpgpu-sim"))
        names = [r["name"] for r in rows]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual({r["bench"] for r in rows}, {"cache", "pattern"})
        for r in rows:
            self.assertEqual(r["env"]["GIDS_CACHE_PREPOPULATE_WINDOWS"], "1", r["name"])
            self.assertEqual(r["profile"], "bam_artifact_calibrated")
            separator = r["command"].index("--")
            self.assertEqual(r["command"][separator - 2:separator], ["--gpgpu-build", "/tmp/some-build/gpgpu-sim"])
            self.assertEqual(r["config"], str(diag.suite.CFG_22SM) if r["sms"] == 22 else None, r["name"])
            self.assertIn("-t" if r["bench"] == "cache" else "--threads", r["command"])
            self.assertIn(str(r["sms"] * 2048), r["command"])
            if r["name"].endswith("_fifo"):
                self.assertEqual(r["env"]["GIDS_METADATA_ATOMIC_UNIT_HANDOFF"], "fifo", r["name"])
        # The no-gate rows must also drop the gate-bytes key (the runtime refuses gate bytes without the gate).
        for r in rows:
            if r["overrides"].get("GIDS_METADATA_ATOMIC_SERIALIZATION") == "0":
                self.assertEqual(r["overrides"]["GIDS_METADATA_ATOMIC_GATE_BYTES"], "0", r["name"])
        # Without --gpgpu-build nothing is inserted.
        plain = diag.build_plan(Path("/tmp/diag-test"), 60)
        self.assertTrue(all("--gpgpu-build" not in r["command"] for r in plain))

    def test_metric_matches_the_artifact_normalisation(self):
        import run_bam_hit_path_diagnostic as diag
        # Artifact Itr1: 738.3 us at 1410 MHz over 32,768 warps x 16 on 108 SMs = 214 per warp-iteration per SM.
        self.assertAlmostEqual(diag.per_warp_iteration_per_sm(219136, 108), 214.0, places=6)
        self.assertAlmostEqual(diag.per_warp_iteration_per_sm(229376, 22), 224.0, places=6)

    def test_fit_picks_the_fifo_108_row_closest_to_the_artifact(self):
        import run_bam_hit_path_diagnostic as diag
        rows = [
            {"name": "sm108_calibrated", "bench": "cache", "sms": 108, "overrides": {}, "status": "PASS",
             "ratio_to_artifact_itr1": [2.17, 2.15]},
            {"name": "sm108_unit1_fifo", "bench": "cache", "sms": 108, "status": "PASS",
             "overrides": {"GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo"}, "ratio_to_artifact_itr1": [1.10, 1.08]},
            {"name": "sm108_unit2_fifo", "bench": "cache", "sms": 108, "status": "PASS",
             "overrides": {"GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo", "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "2"},
             "ratio_to_artifact_itr1": [2.0, 2.0]},
            {"name": "sm22_unit1_fifo", "bench": "cache", "sms": 22, "status": "PASS",
             "overrides": {"GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo"}, "ratio_to_artifact_itr1": [0.6, 0.6]},
            {"name": "sm108_unit1_fifo_1phase", "bench": "cache", "sms": 108, "status": "PASS",
             "overrides": {"GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo", "GIDS_METADATA_ATOMIC_SINGLE_PHASE": "1"},
             "ratio_to_artifact_itr1": [1.30, 1.30]},
            {"name": "pattern_sm108_unit1_fifo", "bench": "pattern", "sms": 108, "status": "PASS",
             "overrides": {"GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo"},
             "pattern_hit": {"launches": 10, "mean_ratio": 0.48, "sim_cycles_per_warp_iteration_per_sm": [47.0] * 10,
                             "reference_cycles_per_warp_iteration_per_sm": 97.0}},
        ]
        fit = diag.fit({"rows": rows})
        self.assertEqual(fit["best_setting"], "fifo:native_l2_icnt:unit1:gate32")
        self.assertEqual(set(fit["settings"]), {"fifo:native_l2_icnt:unit1:gate32", "fifo:native_l2_icnt:unit2:gate32",
                                                "fifo:1phase:native_l2_icnt:unit1:gate32"})
        self.assertEqual(fit["validation_residual_row"], "pattern_sm108_unit1_fifo")
        # When the single-phase row is the closest, the profile gains that knob and the pattern row follows.
        one_phase = next(r for r in rows if r["name"] == "sm108_unit1_fifo_1phase")
        one_phase["ratio_to_artifact_itr1"] = [1.02, 1.01]
        rows.append({"name": "pattern_sm108_unit1_fifo_1phase", "bench": "pattern", "sms": 108, "status": "PASS",
                     "overrides": {"GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo", "GIDS_METADATA_ATOMIC_SINGLE_PHASE": "1"},
                     "pattern_hit": {"launches": 10, "mean_ratio": 0.5, "sim_cycles_per_warp_iteration_per_sm": [48.5] * 10,
                                     "reference_cycles_per_warp_iteration_per_sm": 97.0}})
        refit = diag.fit({"rows": rows})
        self.assertEqual(refit["best_setting"], "fifo:1phase:native_l2_icnt:unit1:gate32")
        self.assertEqual(refit["hardware_scale_knobs"]["GIDS_METADATA_ATOMIC_SINGLE_PHASE"], "1")
        self.assertAlmostEqual(refit["validation_residual"]["pattern"], 0.5)
        one_phase["ratio_to_artifact_itr1"] = [1.30, 1.30]
        rows.pop()
        self.assertEqual(fit["hardware_scale_knobs"],
                         {"GIDS_CONTROL_HIERARCHY": "native_l2_icnt", "GIDS_METADATA_ATOMIC_GATE_BYTES": "32",
                          "GIDS_METADATA_ATOMIC_UNIT_CYCLES": "1", "GIDS_METADATA_ATOMIC_UNIT_HANDOFF": "fifo"})
        self.assertAlmostEqual(fit["validation_residual"]["pattern"], 0.48)
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "bam_artifact_calibration_test.json"
            evidence = diag.write_calibration_evidence({"rows": rows}, out)
            self.assertEqual(json.loads(out.read_text())["fit"]["best_setting"], "fifo:native_l2_icnt:unit1:gate32")
            self.assertEqual(evidence["supersedes"], "bam_artifact_calibration_20260917.json")
            self.assertEqual(evidence["evidence_class"], "BAM_ARTIFACT_INTEGRATED_CALIBRATION_INPUT_NOT_HELD_OUT_ACCURACY")


class SuitePlanTests(unittest.TestCase):
    def test_gpgpu_build_passthrough(self):
        import run_bam_artifact_suite as suite
        rows = suite.with_gpgpu_build(suite.build_plan(Path("/tmp/suite-test"), 60), Path("/tmp/b/gpgpu-sim"))
        for r in rows:
            separator = r["command"].index("--")
            self.assertEqual(r["command"][separator - 2:separator], ["--gpgpu-build", "/tmp/b/gpgpu-sim"], r["name"])
            self.assertEqual(r["gpgpu_build"], "/tmp/b/gpgpu-sim")

    def test_every_artifact_benchmark_has_a_row_and_names_are_unique(self):
        import run_bam_artifact_suite as suite
        rows = suite.build_plan(Path("/tmp/suite-test"), 60)
        names = [r["name"] for r in rows]
        self.assertEqual(len(names), len(set(names)))
        benches = {r["bench"] for r in rows}
        self.assertEqual(benches, {"array", "bfs", "block", "cache", "cc", "iodepth-block", "pagerank", "pattern",
                                   "readwrite", "reduction", "scan", "sssp", "sssp_float", "vectoradd"})
        artifact = [r for r in rows if r["kind"] == "artifact"]
        self.assertTrue(all(r["reference_log"] for r in artifact))
        # Every calibrated row runs the profile as-is since the 108-SM refit; the 22-SM rows only change the config.
        for r in rows:
            if r["name"].endswith("_sm22_calibrated"):
                self.assertEqual(r["env"], {}, r["name"])
                self.assertEqual(r["config"], str(suite.CFG_22SM))
            if "_sm108_" in r["name"]:
                self.assertEqual(r["env"], {}, r["name"])
                self.assertIsNone(r["config"], r["name"])
        for r in rows:
            self.assertIn("--", r["command"])
            self.assertIn(r["profile"], ("bam_artifact_calibrated", "native_l2_v2"))
