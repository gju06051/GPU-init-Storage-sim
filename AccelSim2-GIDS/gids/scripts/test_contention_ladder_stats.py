#!/usr/bin/env python3
"""contention_ladder_stats: the fixed-work ladder arithmetic of pattern
impl_type 7 (64-thread blocks, COARSE pages per warp, 11 launches), the row
collected from a run_bam_benchmark.py output directory (summary counters,
reduced `GIDS backend partition N:` contention counters, the five M2 knob
evidence blocks, launcher verdict and wall seconds), the per-profile trend
directions and the merged evidence file's class and shape.

The simulator-level rows are the ladder under
results/bam_compat_m2_20260915/ladder/<profile>/ (docs/data/
bam_compat_contention_ladder_20260915.json); these tests pin the collector on
synthetic fixtures so a re-analysis of those directories is deterministic.
"""
import json
from pathlib import Path
import tempfile
import unittest

import contention_ladder_stats as ladder


def backend_line(partition: int, **overrides: int) -> str:
    values = {
        "accesses": 512, "hits": 480, "misses": 32, "cache_probes": 64, "busy_waits": 4,
        "max_waiters_per_page": 2, "storage_reads": 32, "storage_writebacks": 0, "evictions": 0,
        "uop_match_page": 64, "uop_cache_probe": 40, "uop_ref_acquire": 40, "uop_ref_release": 40,
        "bam_refcount_acquires": 40, "bam_refcount_releases": 40, "bam_state_fetch_adds": 40,
        "bam_tlb_lookups": 40, "bam_metadata_atomic_ops": 80, "metadata_requests": 120,
        "bam_warp_groups": 64, "bam_warp_leaders": 64, "bam_warp_coalesced_lanes": 1984,
        "bam_warp_divergent_groups": 0, "bam_queue_lock_acquires": 32, "bam_queue_lock_retries": 5,
        "bam_queue_lock_backoff_cycles": 250, "bam_queue_lock_max_backoff_cycles": 60,
        "bam_cq_pos_lock_acquires": 32, "bam_cq_pos_lock_retries": 3, "bam_cq_pos_lock_backoff_cycles": 90,
        "bam_cq_pos_lock_max_backoff_cycles": 45, "bam_cq_pos_lock_hold_cycles": 320,
        "cq_poll_attempts": 40, "cq_poll_wait_rounds": 8, "cq_poll_wait_cycles": 400,
        "bam_busy_state_polls": 0, "bam_busy_poll_cycles": 0, "polling_warp_reentries": 0,
        "polling_warp_cycles": 0, "waiting_warp_events": 4, "control_memory_requests": 700,
        "control_memory_write_requests": 300, "control_memory_bytes": 5600,
    }
    values.update(overrides)
    body = " ".join(f"{key}={value}" for key, value in values.items())
    return (f"GIDS backend partition {partition}: enabled=1 {body} control_kind_requests=1,2,3 "
            f"storage_issue_queue_selections=8,8,8,8\n")


def knob_lines(partition: int, on: bool) -> str:
    flag = int(on)
    return (
        f"GIDS storage queue mapping partition {partition}: mode={'bam_smid' if on else 'page_hash'} "
        f"smid_choices={96 * flag} smid_fallbacks=0 requests_by_queue=16,16,0,0\n"
        f"GIDS BaM poll model partition {partition}: nanosleep_unit={'ns' if on else 'cycles'} "
        f"core_clock_hz=1980000000 nanosleep_8ns_cycles={16 if on else 8} nanosleep_256ns_cycles={507 if on else 256} "
        f"busy_poll_model={'repeat' if on else 'single'} busy_poll_rounds={30 * flag} busy_poll_reads={30 * flag} "
        f"busy_poll_wait_after_visible_cycles={700 * flag} busy_poll_completions={4 * flag} busy_poll_pending=0 "
        f"lock_retry_reads_enabled={flag} lock_retry_reads={5 * flag}\n"
        f"GIDS BaM publish partition {partition}: publish_events_enabled={flag} publish_events={128 * flag} "
        f"publish_bytes={1408 * flag} publish_visibility_delay_cycles={20000 * flag} publish_pending=0\n"
        f"GIDS BaM stat atomics partition {partition}: stat_atomics_enabled={flag} ctrl_round_robin_enabled={flag} "
        f"stat_atomic_events={1088 * flag} stat_atomic_bytes={8704 * flag} "
        f"stat_atomic_events_by_word={32 * flag},{512 * flag},{32 * flag},{480 * flag},{32 * flag} "
        f"stat_atomic_serialized_waits={900 * flag} stat_atomic_serialized_wait_cycles={123456 * flag} "
        f"ctrl_counter_events={32 * flag} ctrl_counter_value={32 * flag} ctrl_round_robin_selections=0 "
        f"stat_atomic_skipped_pinned={40 * flag} stat_atomic_skipped_follower={280 * flag}\n"
        f"GIDS BaM probe grouping partition {partition}: probe_grouping={'warp_page' if on else 'sector'} "
        f"page_pin_enabled={flag} probe_groups_led={64 * flag} probe_group_followers={448 * flag} "
        f"probe_group_cross_partition_followers=0 probe_group_max_sectors={8 * flag} "
        f"probe_group_follower_wait_cycles={448 * flag} probe_group_release_events={60 * flag} "
        f"probe_group_release_skips={4 * flag} probe_groups_open=0 probe_groups_closed_by_count={64 * flag} "
        f"probe_groups_closed_by_warp_exit=0 page_pin_hits={20 * flag} "
        f"page_pin_switches={40 * flag} page_pin_exit_releases={64 * flag} page_pin_release_deferrals={100 * flag} "
        f"page_pin_stale_hits=0 page_pinned_evictions_blocked=0 page_pins_live=0 page_pin_skipped_no_inst=0 "
        f"page_pin_deferred_releases={3 * flag} page_pin_releases_pending=0\n"
    )


def gate_lines(partition: int) -> str:
    """The runtime-stat block's RMW gate counters (not on the backend one-liner)."""
    return (f"gids_native_backend[{partition}]_metadata_atomic_acquires = 100\n"
            f"gids_native_backend[{partition}]_metadata_atomic_contentions = 6\n"
            f"gids_native_backend[{partition}]_metadata_atomic_wait_cycles = 900\n")


def fixture_stdout(on: bool, partitions: int = 2) -> str:
    text = "GPGPU-Sim: *** exit detected ***\n"
    for partition in range(partitions):
        text += backend_line(partition) + knob_lines(partition, on) + gate_lines(partition)
    return text


def launch_block(uid: int, cycles: int, partition: int, *, accesses: int, hits: int, misses: int,
                 events: int, by_word: str, groups: int, pin_hits: int) -> str:
    """One kernel-end block as the simulator prints it: the launch uid, its own
    cycle count and the cumulative evidence lines of one partition."""
    return (f"kernel_launch_uid = {uid} \n"
            f"gpu_sim_cycle = {cycles}\n"
            f"gpu_tot_sim_cycle = {cycles * uid}\n"
            + backend_line(partition, accesses=accesses, hits=hits, misses=misses, storage_reads=misses,
                           busy_waits=0, control_memory_requests=100 * uid)
            + f"GIDS BaM stat atomics partition {partition}: stat_atomics_enabled=1 ctrl_round_robin_enabled=1 "
              f"stat_atomic_events={events} stat_atomic_bytes={8 * events} "
              f"stat_atomic_events_by_word={by_word} "
              f"stat_atomic_serialized_waits={events // 2} stat_atomic_serialized_wait_cycles={100 * events} "
              f"ctrl_counter_events=4 ctrl_counter_value=4 ctrl_round_robin_selections=4 "
              f"stat_atomic_skipped_pinned={2 * pin_hits} stat_atomic_skipped_follower={7 * groups}\n"
            + f"GIDS BaM probe grouping partition {partition}: probe_grouping=warp_page page_pin_enabled=1 "
              f"probe_groups_led={groups} probe_group_followers={7 * groups} "
              f"probe_group_cross_partition_followers=0 probe_group_max_sectors=8 "
              f"probe_group_follower_wait_cycles={10 * groups} probe_group_release_events=0 "
              f"probe_group_release_skips=0 probe_groups_open=0 probe_groups_closed_by_count={groups} "
              f"probe_groups_closed_by_warp_exit=0 page_pin_hits={pin_hits} "
              f"page_pin_switches={groups - pin_hits} page_pin_exit_releases=0 page_pin_release_deferrals=0 "
              f"page_pin_stale_hits=0 page_pinned_evictions_blocked=0 page_pins_live=0 page_pin_skipped_no_inst=0 "
              f"page_pin_deferred_releases=0 page_pin_releases_pending=0\n")


def per_launch_stdout() -> str:
    """Two launches on one partition: launch 1 fills 4 pages (16 groups, 12 pin
    hits -> 4 acquire_page sequences: 4 access + 4 x (miss, read_io, ctrl) = 16
    RMWs), launch 2 is all hits (16 more groups, 12 pin hits -> 4 acquires:
    4 access + 4 hit = 8 RMWs). Counters are cumulative as printed."""
    text = launch_block(1, 5000, 0, accesses=128, hits=96, misses=4, events=16, by_word="4,4,4,0,4",
                        groups=16, pin_hits=12)
    text += launch_block(2, 1000, 0, accesses=256, hits=224, misses=4, events=24, by_word="4,8,4,4,4",
                         groups=32, pin_hits=24)
    return text + "GPGPU-Sim: *** exit detected ***\n"


def write_run(root: Path, name: str, threads: int, on: bool, cycles: int, wall: float,
              status: str = "PASS") -> Path:
    run_dir = root / name
    raw = run_dir / "raw" / "canonical" / "bam_pattern" / "row"
    raw.mkdir(parents=True)
    (raw / "stdout.log").write_text(fixture_stdout(on))
    (run_dir / "raw" / "summary.csv").write_text(
        "name,tot_sim_cycles,kernel_launches,gids_total_accesses,gids_total_hits,gids_total_misses,"
        "gids_total_storage_read_requests,gids_total_storage_read_completions,gids_total_busy_waits\n"
        f"bam_pattern,{cycles},11,1024,960,64,64,64,8\n")
    (run_dir / "verdict.json").write_text(json.dumps(
        {"status": status, "wall_seconds": wall, "errors": [] if status == "PASS" else ["max_cycle_hit"]}))
    (run_dir / "mapping.json").write_text(json.dumps({
        "manifest_row": {"command": f"gpu_benchmark/benchmarks/prepare/bin/bam_pattern --impl_type 7 --threads {threads}"},
        "mapping": {"resolved_bam_settings": {"page_size": 1024, "threads": threads}},
        "runner_command": ["python3", "runner.py", "--extra-env", "GIDS_BAM_STAT_ATOMICS=1",
                           "--extra-env", "GIDS_STORAGE_QUEUE_MAPPING=bam_smid", "--gids-storage-api", "explicit"],
    }))
    (root / f"{name}_launcher.log").write_text(
        f"COMMAND: python3 run_bam_benchmark.py pattern --profile x -- --threads {threads}\n{{\n  \"benchmark\": \"pattern\"\n}}\n"
        "BAM_COMPAT_VERDICT status=PASS\n")
    return run_dir


class LadderShapeTests(unittest.TestCase):
    def test_fixed_work_rungs_of_the_ladder(self):
        # 64-thread blocks, two warps per block: threads x COARSE = 2048 keeps 64 warp-pages per launch.
        for threads, coarse in ((128, 16), (512, 4), (2048, 1)):
            shape = ladder.ladder_shape(threads, coarse)
            self.assertEqual(shape["ctas"], threads // 64)
            self.assertEqual(shape["warps"], threads // 32)
            self.assertEqual(shape["warp_pages_per_launch"], 64)
            self.assertEqual(shape["warp_pages_per_run"], 64 * 11)
            self.assertEqual(shape["launches"], 11)
        self.assertEqual((ladder.PATTERN_BLOCK_THREADS, ladder.WARP_SIZE, ladder.PATTERN_LAUNCHES), (64, 32, 11))

    def test_partial_blocks_round_up_like_main_cu(self):
        # numblocks = (numthreads + blocksize - 1) / blocksize; n_warps = blocksize * numblocks / 32.
        shape = ladder.ladder_shape(100, 1)
        self.assertEqual((shape["ctas"], shape["warps"], shape["warp_pages_per_launch"]), (2, 4, 4))
        with self.assertRaises(ValueError):
            ladder.ladder_shape(0, 1)
        with self.assertRaises(ValueError):
            ladder.ladder_shape(128, 0)

    def test_rung_spec_parsing(self):
        self.assertEqual(ladder.parse_rung("512:4=/tmp/run"), (512, 4, Path("/tmp/run")))
        for bad in ("512=/tmp/run", "512:4", "a:b=/tmp/run"):
            with self.assertRaises(ValueError):
                ladder.parse_rung(bad)


class RowTests(unittest.TestCase):
    def test_row_carries_shape_verdict_summary_and_knob_blocks(self):
        with tempfile.TemporaryDirectory(prefix="gids-ladder-") as temporary:
            run_dir = write_run(Path(temporary), "t512", 512, True, 2_000_000, 321.5)
            row = ladder.describe_rung("bam_gpu_side", 512, 4, run_dir)
        self.assertEqual((row["profile"], row["threads"], row["coarse"], row["warps"], row["ctas"]),
                         ("bam_gpu_side", 512, 4, 16, 8))
        self.assertEqual(row["warp_pages_per_launch"], 64)
        self.assertEqual((row["status"], row["wall_seconds"], row["errors"]), ("PASS", 321.5, []))
        self.assertEqual(row["tot_sim_cycles"], 2_000_000)
        self.assertEqual(row["kernel_launches"], 11)
        self.assertEqual((row["gids_total_accesses"], row["gids_total_hits"], row["gids_total_misses"]),
                         (1024, 960, 64))
        self.assertEqual(row["gids_total_storage_read_requests"], 64)
        self.assertIsNone(row["gids_total_storage_writeback_requests"])  # column absent -> None, not 0
        # Partition counters summed over the two partitions; *_max_* keys maxed.
        self.assertEqual(row["storage_reads"], 64)
        self.assertEqual(row["bam_queue_lock_backoff_cycles"], 500)
        self.assertEqual(row["bam_queue_lock_max_backoff_cycles"], 60)
        self.assertEqual(row["bam_cq_pos_lock_max_backoff_cycles"], 45)
        self.assertEqual(row["max_waiters_per_page"], 2)
        self.assertEqual(row["busy_waits"], 8)
        self.assertEqual(row["cache_probes"], 128)
        self.assertEqual(row["uop_ref_acquire"], 80)
        self.assertEqual(row["bam_warp_groups"], 128)
        # Knob evidence blocks.
        self.assertEqual((row["queue_mapping_mode"], row["smid_choices"], row["smid_fallbacks"]), ("bam_smid", 192, 0))
        self.assertEqual(row["requests_by_queue"], [32, 32, 0, 0])
        self.assertEqual(row["queues_used"], 2)
        self.assertEqual(row["storage_issue_queue_selections"], [16, 16, 16, 16])
        self.assertEqual((row["nanosleep_unit"], row["busy_poll_model"], row["lock_retry_reads_enabled"]),
                         ("ns", "repeat", True))
        self.assertEqual((row["busy_poll_rounds"], row["busy_poll_reads"], row["lock_retry_reads"]), (60, 60, 10))
        self.assertEqual((row["publish_events_enabled"], row["publish_events"], row["publish_bytes"]), (True, 256, 2816))
        self.assertEqual((row["stat_atomics_enabled"], row["stat_atomic_events"], row["stat_atomic_serialized_waits"],
                          row["stat_atomic_serialized_wait_cycles"]), (True, 2176, 1800, 246912))
        self.assertEqual(row["stat_atomic_events_by_word"],
                         {"ctrl_counter": 64, "access_cnt": 1024, "miss_cnt": 64, "hit_cnt": 960, "read_io_cnt": 64})
        self.assertEqual(row["ctrl_counter_value"], 32)
        # Two partitions: the pin and follower skips are summed.
        self.assertEqual((row["stat_atomic_skipped_pinned"], row["stat_atomic_skipped_follower"]), (80, 560))
        self.assertEqual((row["probe_grouping"], row["page_pin_enabled"]), ("warp_page", True))
        self.assertEqual((row["probe_groups_led"], row["probe_followers"], row["page_pin_hits"],
                          row["page_pin_exit_releases"]), (128, 896, 40, 128))
        self.assertEqual(row["coalescing"]["warp_groups"], 128)
        self.assertEqual(row["coalescing"]["lanes_per_group"], 32.0)
        self.assertEqual(row["bam_command"], "gpu_benchmark/benchmarks/prepare/bin/bam_pattern --impl_type 7 --threads 512")
        self.assertEqual(row["feature_environment"], ["GIDS_BAM_STAT_ATOMICS=1", "GIDS_STORAGE_QUEUE_MAPPING=bam_smid"])
        self.assertEqual(row["launcher_command"], "python3 run_bam_benchmark.py pattern --profile x -- --threads 512")
        self.assertEqual(row["page_size"], 1024)
        # RMW gate counters: the metadata_gate block plus top-level copies for the trend table.
        self.assertEqual(row["metadata_gate"], {"metadata_atomic_acquires": 200, "metadata_atomic_contentions": 12,
                                                "metadata_atomic_wait_cycles": 1800})
        self.assertEqual((row["metadata_atomic_acquires"], row["metadata_atomic_contentions"],
                          row["metadata_atomic_wait_cycles"]), (200, 12, 1800))
        # acquire_page sequences = warp_page groups led minus pin hits (128 - 40); the
        # RMW count per acquire follows; the fixture has no kernel-end blocks.
        self.assertEqual((row["probe_sequences"], row["probe_cross_partition_followers"]), (128, 0))
        self.assertEqual(row["acquire_page_sequences"], 88)
        self.assertAlmostEqual(row["stat_atomic_events_per_acquire_page"], 2176 / 88, places=4)
        self.assertEqual(row["launches_detail"], [])
        self.assertEqual(row["launch_summary"], {"launch_1": None, "hit_launches": None})
        self.assertIsNone(row["launch_1_cycles"])
        self.assertIsNone(row["hit_launch_stat_atomic_events_per_acquire_page"])

    def test_per_launch_decomposition_diffs_the_cumulative_kernel_end_lines(self):
        launches = ladder.per_launch(per_launch_stdout())
        self.assertEqual([entry["launch"] for entry in launches], [1, 2])
        self.assertEqual([entry["cycles"] for entry in launches], [5000, 1000])
        first, second = launches
        self.assertEqual((first["accesses"], first["hits"], first["misses"], first["storage_reads"]), (128, 96, 4, 4))
        self.assertEqual((second["accesses"], second["hits"], second["misses"], second["storage_reads"]),
                         (128, 128, 0, 0))
        self.assertEqual((first["stat_atomic_events"], second["stat_atomic_events"]), (16, 8))
        self.assertEqual(first["stat_atomic_events_by_word"],
                         {"ctrl_counter": 4, "access_cnt": 4, "miss_cnt": 4, "hit_cnt": 0, "read_io_cnt": 4})
        self.assertEqual(second["stat_atomic_events_by_word"],
                         {"ctrl_counter": 0, "access_cnt": 4, "miss_cnt": 0, "hit_cnt": 4, "read_io_cnt": 0})
        self.assertEqual((first["probe_groups_led"], first["page_pin_hits"], first["acquire_page_sequences"]),
                         (16, 12, 4))
        self.assertEqual((second["probe_groups_led"], second["page_pin_hits"], second["acquire_page_sequences"]),
                         (16, 12, 4))
        self.assertEqual((first["stat_atomic_events_per_acquire_page"],
                          second["stat_atomic_events_per_acquire_page"]), (4.0, 2.0))
        self.assertEqual((first["stat_atomic_skipped_follower"], second["stat_atomic_skipped_follower"]), (112, 112))
        self.assertEqual((first["control_memory_requests"], second["control_memory_requests"]), (100, 100))
        summary = ladder.launch_summary(launches)
        self.assertEqual((summary["launch_1"]["cycles"], summary["launch_1"]["misses"],
                          summary["launch_1"]["stat_atomic_events_per_acquire_page"]), (5000, 4, 4.0))
        hits = summary["hit_launches"]
        self.assertEqual((hits["count"], hits["cycles_min"], hits["cycles_max"], hits["cycles_sum"]), (1, 1000, 1000, 1000))
        self.assertEqual((hits["misses"], hits["stat_atomic_events"], hits["acquire_page_sequences"],
                          hits["stat_atomic_events_per_acquire_page"]), (0, 8, 4, 2.0))
        self.assertEqual(hits["stat_atomic_events_by_word"],
                         {"ctrl_counter": 0, "access_cnt": 4, "miss_cnt": 0, "hit_cnt": 4, "read_io_cnt": 0})
        self.assertEqual(ladder.per_launch("no kernel-end blocks here\n"), [])
        self.assertEqual(ladder.launch_summary([]), {"launch_1": None, "hit_launches": None})

    def test_row_carries_the_per_launch_decomposition(self):
        with tempfile.TemporaryDirectory(prefix="gids-ladder-") as temporary:
            run_dir = write_run(Path(temporary), "t128", 128, True, 6000, 10.0)
            stdout = next(run_dir.rglob("stdout.log"))
            stdout.write_text(per_launch_stdout() + stdout.read_text())
            row = ladder.describe_rung("bam_gpu_side", 128, 16, run_dir)
        self.assertEqual(len(row["launches_detail"]), 2)
        self.assertEqual((row["launch_1_cycles"], row["hit_launch_cycles_min"], row["hit_launch_cycles_max"],
                          row["hit_launch_cycles_sum"]), (5000, 1000, 1000, 1000))
        self.assertEqual(row["hit_launch_stat_atomic_events_per_acquire_page"], 2.0)
        # The final (exit) block still supplies the whole-run counters.
        self.assertEqual(row["stat_atomic_events"], 2176)

    def test_default_profile_row_echoes_the_historical_defaults(self):
        with tempfile.TemporaryDirectory(prefix="gids-ladder-") as temporary:
            run_dir = write_run(Path(temporary), "t128", 128, False, 1_000_000, 100.0)
            row = ladder.describe_rung("native_l2_v2", 128, 16, run_dir)
        self.assertEqual((row["queue_mapping_mode"], row["nanosleep_unit"], row["busy_poll_model"],
                          row["lock_retry_reads_enabled"], row["publish_events_enabled"],
                          row["stat_atomics_enabled"], row["ctrl_round_robin_enabled"], row["probe_grouping"],
                          row["page_pin_enabled"]),
                         ("page_hash", "cycles", "single", False, False, False, False, "sector", False))
        for key in ("busy_poll_rounds", "lock_retry_reads", "publish_events", "stat_atomic_events",
                    "stat_atomic_serialized_wait_cycles", "probe_groups_led", "page_pin_hits", "smid_choices"):
            self.assertEqual(row[key], 0, key)

    def test_failed_run_keeps_its_verdict(self):
        with tempfile.TemporaryDirectory(prefix="gids-ladder-") as temporary:
            run_dir = write_run(Path(temporary), "t2048", 2048, True, 3_000_000, 900.0, status="FAIL")
            row = ladder.describe_rung("bam_gpu_side", 2048, 1, run_dir)
        self.assertEqual((row["status"], row["errors"]), ("FAIL", ["max_cycle_hit"]))


class TrendAndMergeTests(unittest.TestCase):
    def test_direction_classification(self):
        self.assertEqual(ladder.direction([1, 2, 3]), "increasing")
        self.assertEqual(ladder.direction([3, 2, 1]), "decreasing")
        self.assertEqual(ladder.direction([2, 2, 2]), "flat")
        self.assertEqual(ladder.direction([1, 3, 2]), "non_monotonic")
        self.assertEqual(ladder.direction([1, None, 2]), "n/a")
        self.assertEqual(ladder.direction([1]), "n/a")

    def test_rows_and_merge_write_the_evidence_file(self):
        with tempfile.TemporaryDirectory(prefix="gids-ladder-") as temporary:
            root = Path(temporary)
            rungs = [(threads, coarse, write_run(root, f"on_t{threads}", threads, True, cycles, wall))
                     for threads, coarse, cycles, wall in ((128, 16, 1_000_000, 100.0), (2048, 1, 3_000_000, 300.0),
                                                           (512, 4, 2_000_000, 200.0))]
            runtime = root / "libcudart.so"
            runtime.write_bytes(b"runtime")
            runtime_sha256 = ladder.sha256_file(runtime)
            on_rows = ladder.write_rows("bam_gpu_side", rungs, root / "on_rows.json", "run_bam_benchmark.py ...",
                                        runtime)
            off_rungs = [(threads, coarse, write_run(root, f"off_t{threads}", threads, False, 500_000, 50.0))
                         for threads, coarse in ((128, 16), (512, 4), (2048, 1))]
            ladder.write_rows("native_l2_v2", off_rungs, root / "off_rows.json", None)
            document = ladder.merge([root / "on_rows.json", root / "off_rows.json"], root / "merged.json",
                                    runtime, "2026-09-15", ["bam_gpu_side counters scale with threads"],
                                    ["no hardware anchor"], "feat/bam-compat-gpu-side",
                                    {"bam_gpu_side_p512": root / "on_rows.json",
                                     "bam_gpu_side_first": root / "on_rows.json"},
                                    {"bam_gpu_side_first": "first ladder, superseded by `rows`"})
            written = json.loads((root / "merged.json").read_text())
        self.assertEqual(on_rows["evidence_class"], ladder.EVIDENCE_CLASS)
        self.assertEqual(on_rows["ladder"], {"threads": [128, 512, 2048], "coarse": [16, 4, 1],
                                             "warp_pages_per_launch": [64], "fixed_work": True, "page_size": [1024]})
        self.assertEqual(on_rows["exact_commands"],
                         {f"t{threads}": f"python3 run_bam_benchmark.py pattern --profile x -- --threads {threads}"
                          for threads in (128, 512, 2048)})
        self.assertEqual(on_rows["runtime"], {"path": str(runtime), "sha256": runtime_sha256})
        self.assertEqual({row["runtime_sha256"] for row in on_rows["rows"]}, {runtime_sha256})
        self.assertEqual([row["threads"] for row in on_rows["rows"]], [128, 512, 2048])
        self.assertEqual(written["evidence_class"], "BAM_COMPAT_MECHANISM_SENSITIVITY_NOT_HARDWARE_CALIBRATION")
        self.assertFalse(written["hardware_calibration"])
        self.assertIsNone(written["hardware_mse"])
        self.assertEqual(written["runtime"]["sha256"], runtime_sha256)
        self.assertEqual(len(runtime_sha256), 64)
        self.assertEqual(written["runtime"]["path"], str(runtime))  # outside the repository: verbatim
        self.assertEqual(ladder.repo_relative(ladder.REPO / "docs/data/x.json"), "docs/data/x.json")
        self.assertIsNone(ladder.repo_relative(None))
        self.assertIn("gitignored", written["raw_results_root"])
        self.assertEqual(sorted(written["profiles"]), ["bam_gpu_side", "native_l2_v2"])
        self.assertEqual(len(written["rows"]), 6)
        self.assertEqual(written["observations"], ["bam_gpu_side counters scale with threads"])
        self.assertEqual(written["open_issues"], ["no hardware anchor"])
        self.assertEqual(len(written["bam_commands"]), 3)
        trends = written["trends"]
        self.assertEqual(trends["bam_gpu_side"]["threads"], [128, 512, 2048])
        self.assertEqual(trends["bam_gpu_side"]["tot_sim_cycles"],
                         {"values": [1_000_000, 2_000_000, 3_000_000], "direction": "increasing"})
        self.assertEqual(trends["native_l2_v2"]["tot_sim_cycles"]["direction"], "flat")
        self.assertEqual(trends["native_l2_v2"]["stat_atomic_events"], {"values": [0, 0, 0], "direction": "flat"})
        self.assertEqual(document["trends"], trends)
        supplementary = written["supplementary"]["bam_gpu_side_p512"]
        self.assertEqual(supplementary["rows_file"], str(root / "on_rows.json"))
        self.assertEqual([row["threads"] for row in supplementary["rows"]], [128, 512, 2048])
        self.assertEqual(supplementary["trends"]["bam_gpu_side"]["tot_sim_cycles"]["direction"], "increasing")
        # A block without a note is not superseded; its runtime provenance comes from the rows.
        self.assertEqual((supplementary["note"], supplementary["superseded"]), (None, False))
        self.assertEqual((supplementary["runtime_sha256"], supplementary["profiles"]), ([runtime_sha256], ["bam_gpu_side"]))
        superseded = written["supplementary"]["bam_gpu_side_first"]
        self.assertEqual((superseded["note"], superseded["superseded"]), ("first ladder, superseded by `rows`", True))
        # CLI: the note must name a supplementary block.
        with tempfile.TemporaryDirectory(prefix="gids-ladder-") as temporary:
            with self.assertRaises(SystemExit):
                ladder.main(["merge", str(root / "on_rows.json"), "--out", str(Path(temporary) / "x.json"),
                             "--date", "2026-09-16", "--supplementary-note", "missing=text"])

    def test_sectioned_rows_from_the_host_local_collector_normalize_and_merge(self):
        # The ladder directory's collector writes a bare list of rows with
        # "summary" / "backend" / knob sections; the merge must read them
        # side by side with this module's flat rows.
        sectioned = {
            "profile": "native_l2_v2", "threads": 512, "n_warps": 16, "coarse_pages_per_warp": 4,
            "warp_pages_per_launch": 64, "page_size": 1024, "status": "PASS", "errors": [],
            "wall_seconds_verdict": 279.1, "wall_seconds_launcher": 279.3,
            "launcher_command": "python3 run_bam_benchmark.py pattern --profile native_l2_v2 ...",
            "bam_command": "gpu_benchmark/benchmarks/prepare/bin/bam_pattern --threads 512",
            "summary": {"tot_sim_cycles": 2000615, "gids_total_accesses": 22528, "gids_total_misses": 64},
            "backend": {"busy_waits": 448, "storage_reads": 64, "bam_queue_lock_retries": 0, "cache_probes": 22528},
            "queue_mapping": {"mode": "page_hash", "smid_choices": 0, "requests_by_queue": [16, 16, 16, 16]},
            "poll_model": {"busy_poll_model": "single", "busy_poll_rounds": 0, "lock_retry_reads": 0},
            "publish": {"publish_events": 0},
            "stat_atomics": {"stat_atomic_events": 0, "stat_atomic_events_by_word": [0, 0, 0, 0, 0]},
            "probe_grouping": {"probe_grouping": "sector", "probe_groups_led": 0, "probe_group_followers": 0,
                               "probe_group_follower_wait_cycles": 0, "page_pin_hits": 0},
        }
        flat = ladder.normalize_row(sectioned)
        self.assertEqual((flat["coarse"], flat["warps"], flat["ctas"], flat["warp_pages_per_run"], flat["launches"]),
                         (4, 16, 8, 704, 11))
        self.assertEqual(flat["wall_seconds"], 279.1)
        self.assertEqual((flat["tot_sim_cycles"], flat["busy_waits"], flat["storage_reads"]), (2000615, 448, 64))
        self.assertEqual((flat["queue_mapping_mode"], flat["probe_followers"], flat["probe_follower_wait_cycles"]),
                         ("page_hash", 0, 0))
        self.assertEqual(flat["stat_atomic_events_by_word"],
                         {"ctrl_counter": 0, "access_cnt": 0, "miss_cnt": 0, "hit_cnt": 0, "read_io_cnt": 0})
        self.assertNotIn("backend", flat)
        # A flat row passes through unchanged.
        self.assertEqual(ladder.normalize_row({"profile": "x", "threads": 1, "tot_sim_cycles": 2}),
                         {"profile": "x", "threads": 1, "tot_sim_cycles": 2})
        with tempfile.TemporaryDirectory(prefix="gids-ladder-") as temporary:
            root = Path(temporary)
            (root / "sectioned.json").write_text(json.dumps([sectioned, {**sectioned, "threads": 128, "n_warps": 4,
                                                                         "coarse_pages_per_warp": 16}]))
            rungs = [(threads, coarse, write_run(root, f"on_t{threads}", threads, True, 1_000_000 * threads, 1.0))
                     for threads, coarse in ((128, 16), (512, 4))]
            ladder.write_rows("bam_gpu_side", rungs, root / "flat.json", None)
            document = ladder.merge([root / "sectioned.json", root / "flat.json"], root / "merged.json", None,
                                    "2026-09-16", [], [], "feat/bam-compat-gpu-side")
        self.assertEqual([(row["profile"], row["threads"]) for row in document["rows"]],
                         [("bam_gpu_side", 128), ("bam_gpu_side", 512), ("native_l2_v2", 128), ("native_l2_v2", 512)])
        self.assertEqual(document["profiles"]["native_l2_v2"]["ladder"],
                         {"threads": [128, 512], "coarse": [16, 4], "warp_pages_per_launch": [64], "fixed_work": True,
                          "page_size": [1024]})
        self.assertEqual(document["profiles"]["native_l2_v2"]["metadata"], {})
        self.assertEqual(document["profiles"]["bam_gpu_side"]["metadata"], {"exact_commands": {
            "t128": "python3 run_bam_benchmark.py pattern --profile x -- --threads 128",
            "t512": "python3 run_bam_benchmark.py pattern --profile x -- --threads 512"}, "runtime": None})
        self.assertEqual(document["profiles"]["native_l2_v2"]["launcher_commands"],
                         [sectioned["launcher_command"]] * 2)
        self.assertEqual(document["trends"]["native_l2_v2"]["busy_waits"], {"values": [448, 448], "direction": "flat"})
        self.assertEqual(document["trends"]["bam_gpu_side"]["tot_sim_cycles"]["direction"], "increasing")
        self.assertIsNone(document["runtime"])

    def test_trend_keys_name_the_collected_counters(self):
        collected = set(ladder.CONTENTION_KEYS) | set(ladder.SUMMARY_FIELDS) | set(ladder.POLL_MODEL_FIELDS) \
            | set(ladder.PUBLISH_FIELDS) | set(ladder.STAT_ATOMIC_FIELDS) \
            | {"probe_" + name for name in ladder.GROUPING_TOTALS if not name.startswith("pin")} \
            | {"page_" + name for name in ladder.GROUPING_TOTALS if name.startswith("pin")} | {"wall_seconds"} \
            | set(ladder.DERIVED_FIELDS)
        self.assertTrue(set(ladder.TREND_KEYS) <= collected, set(ladder.TREND_KEYS) - collected)


if __name__ == "__main__":
    unittest.main()
