"""Pure-Python checks of the BaM CLI -> GIDS runner mapping; no simulator runs."""

import contextlib
import csv
import io
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import run_bam_benchmark as launcher

native = launcher.native


def option(command, name):
    return command[command.index(name) + 1]


def extra_env(command):
    return dict(item.split("=", 1) for index, item in enumerate(command)
                if index and command[index - 1] == "--extra-env")


class ArgumentParsingTests(unittest.TestCase):
    def test_array_family_short_long_attached_and_equals_forms(self):
        bench = launcher.BENCHMARKS["array"]
        values, given = launcher.parse_bam_arguments(
            bench, ["-p", "256", "-P4096", "--queue_depth", "128", "--num_queues=4", "-k", "2", "--random", "off"])
        self.assertEqual((values["pages"], values["page_size"], values["queue_depth"], values["num_queues"],
                          values["n_ctrls"], values["random"]), (256, 4096, 128, 4, 2, False))
        self.assertEqual(given, {"pages", "page_size", "queue_depth", "num_queues", "n_ctrls", "random"})

    def test_graph_family_reuses_the_same_letters_differently(self):
        bench = launcher.BENCHMARKS["bfs"]
        values, _ = launcher.parse_bam_arguments(bench, ["-p", "8192", "-P", "2", "-M", "1048576"])
        self.assertEqual((values["page_size"], values["STRIDE"], values["maxPCSize"]), (8192, 2, 1048576))
        self.assertNotIn("pages", values)

    def test_constructor_defaults_not_help_strings(self):
        array_values, _ = launcher.parse_bam_arguments(launcher.BENCHMARKS["array"], [])
        self.assertEqual((array_values["threads"], array_values["queue_depth"], array_values["num_queues"],
                          array_values["pages"], array_values["page_size"]), (64, 16, 1, 1024, 4096))
        graph_values, _ = launcher.parse_bam_arguments(launcher.BENCHMARKS["bfs"], [])
        self.assertEqual((graph_values["threads"], graph_values["queue_depth"], graph_values["num_queues"],
                          graph_values["maxPCSize"], graph_values["gpu"], graph_values["memalloc"],
                          graph_values["TileSize"]), (1024, 1024, 128, 8589934592, 8, 2, 0))
        cc_values, _ = launcher.parse_bam_arguments(launcher.BENCHMARKS["cc"], [])
        self.assertEqual((cc_values["gpu"], cc_values["binelems"]), (0, 64))

    def test_strtoul_base_zero_and_range_checks(self):
        self.assertEqual(launcher.parse_bam_integer("0x1000"), 4096)
        self.assertEqual(launcher.parse_bam_integer("010"), 8)
        self.assertEqual(launcher.parse_bam_integer("4096"), 4096)
        for bad in ("-1", "12abc", "", "1e3"):
            with self.assertRaises(launcher.BamArgumentError):
                launcher.parse_bam_integer(bad)
        bench = launcher.BENCHMARKS["array"]
        for argv in (["-d", "1"], ["-d", "65537"], ["-q", "0"], ["--memalloc", "7"], ["-p", "0"]):
            with self.subTest(argv=argv):
                with self.assertRaises(launcher.BamArgumentError):
                    launcher.parse_bam_arguments(bench if argv[0] != "--memalloc" else launcher.BENCHMARKS["bfs"], argv)

    def test_unknown_missing_positional_and_help(self):
        bench = launcher.BENCHMARKS["array"]
        for argv in (["--pages"], ["-Z", "1"], ["--not_an_option", "1"], ["stray"], ["--help"], ["-h"]):
            with self.subTest(argv=argv):
                with self.assertRaises(launcher.BamArgumentError):
                    launcher.parse_bam_arguments(bench, argv)

    def test_family_specific_flags(self):
        with self.assertRaises(launcher.BamArgumentError):
            launcher.parse_bam_arguments(launcher.BENCHMARKS["bfs"], ["--pages", "16"])
        with self.assertRaises(launcher.BamArgumentError):
            launcher.parse_bam_arguments(launcher.BENCHMARKS["array"], ["--maxPCSize", "16"])
        with self.assertRaises(launcher.BamArgumentError):
            launcher.parse_bam_arguments(launcher.BENCHMARKS["pagerank"], ["-P", "2"])
        values, _ = launcher.parse_bam_arguments(launcher.BENCHMARKS["sssp"], ["-w", "8192", "-s", "1"])
        self.assertEqual((values["woffset"], values["src"]), (8192, 1))
        with self.assertRaises(launcher.BamArgumentError):
            launcher.parse_bam_arguments(launcher.BENCHMARKS["sssp"], ["-s", "0"])

    def test_vectoradd_b_is_input_b_not_block_size(self):
        values, given = launcher.parse_bam_arguments(launcher.BENCHMARKS["vectoradd"], ["-b", "/data/b.bel"])
        self.assertEqual(values["input_b"], "/data/b.bel")
        self.assertNotIn("blk_size", values)
        self.assertEqual(given, {"input_b"})

    def test_unknown_benchmark(self):
        self.assertNotIn("nonexistent", launcher.BENCHMARKS)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            launcher.build_parser().parse_args(["nonexistent"])


class MappingTests(unittest.TestCase):
    def test_array_defaults_and_derived_capacity(self):
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["array"], [])
        self.assertEqual((mapping.page_size, mapping.n_pages, mapping.cache_capacity_bytes, mapping.queue_depth,
                          mapping.num_queues_per_controller, mapping.n_ctrls, mapping.total_queue_pairs),
                         (4096, 1024, 4194304, 16, 1, 1, 1))
        self.assertEqual(mapping.bam_args, ["--gpu", "0"])
        self.assertEqual(mapping.ssd_image, "")

    def test_array_manifest_example_row(self):
        argv = ["--num_elems", "65536", "--reqs", "4096", "--pages", "256", "--page_size", "4096",
                "-k", "1", "-d", "128", "-q", "4"]
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["array"], argv)
        self.assertEqual((mapping.cache_capacity_bytes, mapping.queue_depth, mapping.total_queue_pairs),
                         (256 * 4096, 128, 4))
        self.assertEqual(mapping.block_threads, 64)
        self.assertEqual(mapping.threads, 64)

    def test_pattern_smoke_row_total_threads_and_dst_image(self):
        # bam_compat_smoke_20260915/pattern: impl_type 3 (SEQUENTIAL_WARP_PC) and 7 (RANDOM_WARP_PC) read one
        # 4096 B page per warp; -t is the total thread count (block size 64 is hard-coded), so 128 threads are
        # 4 warps = 4 pages = 4 storage reads. The payload is a raw .dst (16-byte header + 65536 u64).
        argv = ["-a", "gpu_benchmark/generated_inputs/bam_compat/seq_u64_n65536", "-A", "0", "--impl_type", "3",
                "--memalloc", "6", "--n_elems", "65536", "--threads", "128", "-p", "4096", "-M", "1048576",
                "-d", "128", "-q", "4", "-k", "1"]
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["pattern"], argv)
        self.assertEqual((mapping.page_size, mapping.n_pages, mapping.cache_capacity_bytes, mapping.queue_depth,
                          mapping.total_queue_pairs, mapping.threads, mapping.block_threads, mapping.impl_type,
                          mapping.memalloc), (4096, 256, 1048576, 128, 4, 128, None, 3, 6))
        self.assertEqual(mapping.ssd_image,
                         f"0={launcher.GENERATED_INPUTS / 'seq_u64_n65536.dst'}:16")
        self.assertEqual(option(mapping.bam_args, "--input_a"), str(launcher.GENERATED_INPUTS / "seq_u64_n65536"))
        self.assertTrue(any("blocksize is hard-coded to 64" in note for note in mapping.notes))
        self.assertFalse(any("not BAFS_DIRECT" in note for note in mapping.notes))
        self.assertFalse(any("bound it for simulation" in note for note in mapping.notes))
        self.assertIsNone(launcher.estimate_cycles(launcher.BENCHMARKS["pattern"], mapping))

    def test_graph_defaults_multiply_controllers_and_force_gpu_zero(self):
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-k", "2"])
        self.assertEqual((mapping.page_size, mapping.n_pages, mapping.cache_capacity_bytes), (4096, 2097152, 8589934592))
        self.assertEqual((mapping.queue_depth, mapping.num_queues_per_controller, mapping.n_ctrls,
                          mapping.total_queue_pairs), (1024, 128, 2, 256))
        self.assertEqual(option(mapping.bam_args, "--gpu"), "0")
        self.assertTrue(any("--gpu 8 replaced" in note for note in mapping.notes))
        self.assertTrue(any("bound it for simulation" in note for note in mapping.notes))

    def test_launch_bounds_default_threads_128_for_bfs_and_sssp(self):
        for name in ("bfs", "sssp"):
            mapping = launcher.resolve_mapping(launcher.BENCHMARKS[name], [])
            self.assertEqual(mapping.threads, 128, name)
            self.assertEqual(option(mapping.bam_args, "--threads"), "128")
        explicit = launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["--threads", "64"])
        self.assertEqual(explicit.threads, 64)
        with self.assertRaises(launcher.BamArgumentError):
            launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-t", "256"])

    def test_launch_bounds_only_for_bounded_impl_types(self):
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["cc"], ["-v", "4"]).threads, 1024)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["cc"], ["-v", "27"]).threads, 128)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["pagerank"], []).threads, 1024)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["sssp_float"], []).threads, 1024)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["vectoradd"], ["-v", "2"]).threads, 64)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["vectoradd"], ["-v", "0"]).threads, 1024)
        with self.assertRaises(launcher.BamArgumentError):
            launcher.resolve_mapping(launcher.BENCHMARKS["cache"], ["-b", "128"])
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["cache"], ["-b", "32"]).block_threads, 32)

    def test_float32_page_count_matches_bam(self):
        self.assertEqual(launcher.bam_float32_ceil_div(8589934592, 4096), 2097152)
        self.assertEqual(launcher.bam_float32_ceil_div(1048576, 4096), 256)
        self.assertEqual(launcher.bam_float32_ceil_div(4097, 4096), 2)
        # (float)16777217 == 16777216.0f, so BaM sizes 4096 pages where exact math says 4097.
        self.assertEqual(launcher.bam_float32_ceil_div(16777217, 4096), 4096)
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-M", "16777217"])
        self.assertEqual(mapping.n_pages, 4096)
        self.assertTrue(any("float32" in note for note in mapping.notes))

    def test_ssd_image_derivation_and_offset_alignment(self):
        bfs = launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-f", "/data/g.bel", "-l", "8192", "-m", "6"])
        self.assertEqual(bfs.ssd_image, "8192=/data/g.bel.dst:16")
        sssp = launcher.resolve_mapping(launcher.BENCHMARKS["sssp"],
                                        ["-f", "/data/g.bel", "-l", "0", "-w", "1048576", "-m", "6", "-s", "1"])
        self.assertEqual(sssp.ssd_image, "0=/data/g.bel.dst:16;1048576=/data/g.bel.val:16")
        # pattern/reduction/scan/vectoradd open input_a + ".dst" (and input_b + ".dst"), not the flag value.
        reduction = launcher.resolve_mapping(launcher.BENCHMARKS["reduction"], ["-a", "/data/a.bel", "-A", "4096"])
        self.assertEqual(reduction.ssd_image, "4096=/data/a.bel.dst:16")
        pattern = launcher.resolve_mapping(launcher.BENCHMARKS["pattern"], ["-a", "/data/a", "-A", "0"])
        self.assertEqual(pattern.ssd_image, "0=/data/a.dst:16")
        scan = launcher.resolve_mapping(launcher.BENCHMARKS["scan"], ["-a", "/data/a", "-A", "8192"])
        self.assertEqual(scan.ssd_image, "8192=/data/a.dst:16")
        vectoradd = launcher.resolve_mapping(launcher.BENCHMARKS["vectoradd"],
                                             ["-a", "/data/a", "-A", "0", "-b", "/data/b", "-B", "1048576"])
        self.assertEqual(vectoradd.ssd_image, "0=/data/a.dst:16;1048576=/data/b.dst:16")
        for name in ("pattern", "reduction", "scan", "vectoradd"):
            self.assertEqual(launcher.BENCHMARKS[name].input_suffixes, (".dst",), name)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], [], ssd_image="none").ssd_image, "")
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], [], ssd_image="7=/x:16").ssd_image, "7=/x:16")
        with self.assertRaises(launcher.BamArgumentError):
            launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-f", "/data/g.bel", "-l", "100"])

    def test_relative_input_paths_become_absolute(self):
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-f", "rel/g.bel"])
        self.assertEqual(option(mapping.bam_args, "--input"), str(Path.cwd() / "rel/g.bel"))
        self.assertTrue(any("memalloc 2" in note for note in mapping.notes))
        workspace = launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-f", "gpu_benchmark/x/g.bel", "-l", "0"])
        self.assertEqual(option(workspace.bam_args, "--input"), str(launcher.FRAMEWORK / "gpu_benchmark/x/g.bel"))
        self.assertEqual(workspace.ssd_image, f"0={launcher.FRAMEWORK}/gpu_benchmark/x/g.bel.dst:16")

    def test_missing_input_files_follow_the_suffixes_bam_appends(self):
        with tempfile.TemporaryDirectory() as directory:
            stem = str(Path(directory) / "g.bel")
            Path(stem + ".col").write_bytes(b"")
            bfs = launcher.BENCHMARKS["bfs"]
            self.assertEqual(launcher.missing_input_files(bfs, {"input": stem}), [stem + ".dst"])
            Path(stem + ".dst").write_bytes(b"")
            self.assertEqual(launcher.missing_input_files(bfs, {"input": stem}), [])
            sssp = launcher.BENCHMARKS["sssp"]
            self.assertEqual(launcher.missing_input_files(sssp, {"input": stem}), [stem + ".val"])  # deduplicated
            a = str(Path(directory) / "a")
            reduction = launcher.BENCHMARKS["reduction"]
            self.assertEqual(launcher.missing_input_files(reduction, {"input_a": a}), [a + ".dst"])
            Path(a + ".dst").write_bytes(b"")
            self.assertEqual(launcher.missing_input_files(reduction, {"input_a": a}), [])
            vectoradd = launcher.BENCHMARKS["vectoradd"]
            self.assertEqual(launcher.missing_input_files(vectoradd, {"input_a": a, "input_b": a + "b"}),
                             [a + "b.dst"])
            self.assertEqual(launcher.missing_input_files(vectoradd, {"input_a": None, "input_b": None}), [])

    def test_num_queues_is_clamped_to_bam_max_queues(self):
        self.assertEqual(launcher.MAX_QUEUES, 1024)
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], ["-q", "4096", "-k", "2"])
        self.assertEqual((mapping.num_queues_per_controller, mapping.total_queue_pairs), (1024, 2048))
        self.assertEqual(option(mapping.bam_args, "--num_queues"), "1024")
        self.assertEqual(mapping.resolved_bam_settings["num_queues"], 1024)
        self.assertTrue(any("clamped to 1024" in note and "MAX_QUEUES" in note for note in mapping.notes))
        exact = launcher.resolve_mapping(launcher.BENCHMARKS["array"], ["-q", "1024"])
        self.assertEqual(exact.total_queue_pairs, 1024)
        self.assertFalse(any("clamped" in note for note in exact.notes))

    def test_max_cycle_default_and_override_live_in_the_mapping(self):
        self.assertEqual(launcher.DEFAULT_MAX_CYCLE, 200_000_000)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["array"], []).max_cycle, 200_000_000)
        self.assertEqual(launcher.resolve_mapping(launcher.BENCHMARKS["array"], [], max_cycle=7).max_cycle, 7)
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                launcher.resolve_mapping(launcher.BENCHMARKS["array"], [], max_cycle=bad)

    def test_cycle_estimate_is_array_family_only(self):
        # 64 threads x 2048 reqs = 131072 accesses took 7,682,876 cycles in the smoke; 128/access is the budget figure.
        array = launcher.BENCHMARKS["array"]
        mapping = launcher.resolve_mapping(array, ["--reqs", "2048"])
        self.assertEqual(launcher.estimate_cycles(array, mapping), 64 * 2048 * 128)
        self.assertGreaterEqual(launcher.estimate_cycles(array, mapping), 7_682_876)
        # Threads round up to whole blocks as in array/main.cu (g_size * b_size).
        rounded = launcher.resolve_mapping(array, ["--reqs", "1", "-t", "65", "-b", "64"])
        self.assertEqual(launcher.estimate_cycles(array, rounded), 128 * 1 * 128)
        self.assertLessEqual(launcher.estimate_cycles(array, launcher.resolve_mapping(array, ["--reqs", "512"])),
                             launcher.DEFAULT_MAX_CYCLE)
        self.assertIsNone(launcher.estimate_cycles(launcher.BENCHMARKS["bfs"],
                                                   launcher.resolve_mapping(launcher.BENCHMARKS["bfs"], [])))

    def test_manifest_cycle_budget_parses_both_spellings(self):
        self.assertEqual(launcher.manifest_cycle_budget({"note": "plain prose"}), launcher.DEFAULT_MAX_CYCLE)
        self.assertEqual(launcher.manifest_cycle_budget({"note": "run with --max-cycle 20000000 please"}), 20_000_000)
        self.assertEqual(launcher.manifest_cycle_budget({"note": "n_ctrls=1 max_cycle=300"}), 300)
        self.assertEqual(launcher.manifest_cycle_budget({"note": "--max-cycle=5 and max_cycle=5"}), 5)
        with self.assertRaises(ValueError):
            launcher.manifest_cycle_budget({"name": "x", "note": "--max-cycle 5 but max_cycle=6"})

    def test_blocked_benchmarks_are_documented(self):
        # M5: every BaM artifact benchmark runs; nothing is blocked any more.
        self.assertEqual({name for name, bench in launcher.BENCHMARKS.items() if bench.blocked}, set())
        # vectoradd stores array C through bam_ref assignment (storage_span writes);
        # block / iodepth-block / readwrite choose read, write or mixed at run time
        # (None: the gate follows readwrite_plan for readwrite, is skipped otherwise);
        # everything else is read-only.
        self.assertEqual({name for name, bench in launcher.BENCHMARKS.items() if bench.writes_storage},
                         {"vectoradd"})
        self.assertEqual({name for name, bench in launcher.BENCHMARKS.items() if bench.writes_storage is None},
                         {"block", "iodepth-block", "readwrite"})
        self.assertEqual({name for name, bench in launcher.BENCHMARKS.items() if bench.raw_queue},
                         {"block", "iodepth-block", "readwrite"})
        self.assertEqual(launcher.BENCHMARKS["readwrite"].raw_payload, "copy")

    def test_readwrite_plan_dump_for_writes_and_nvme_copy_for_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "payload.bin"
            payload.write_bytes(bytes(range(256)) * 32)  # 8 KiB
            out = Path(directory) / "out"
            argv = ["-f", str(payload), "-l", "4096", "-p", "2", "-P", "4096", "-t", "64", "-b", "64"]
            write_map = launcher.resolve_mapping(launcher.BENCHMARKS["readwrite"], argv + ["-o", "1"])
            self.assertEqual(write_map.ssd_image, "")  # a write run starts from a zeroed emulated SSD
            self.assertTrue(any("raw window starts zeroed" in note for note in write_map.notes))
            read_map0 = launcher.resolve_mapping(launcher.BENCHMARKS["readwrite"], argv + ["-o", "0"])
            self.assertEqual(read_map0.ssd_image, f"4096={payload}:0")  # the raw file, no EMOGI header skip
            plan = launcher.readwrite_plan(launcher.BENCHMARKS["readwrite"], write_map, out)
            self.assertEqual((plan["access_type"], plan["writes_storage"], plan["bytes"], plan["loffset"]), (1, True, 8192, 4096))
            self.assertEqual(plan["dump_spec"], f"{out / 'raw_after_write.bin'}:{4096 + 8192}")
            # verification: a dump holding the file at -l passes, a corrupted one names the byte
            out.mkdir()
            Path(plan["dump"]).write_bytes(b"\0" * 4096 + payload.read_bytes())
            self.assertEqual(launcher.verify_readwrite(plan), [])
            Path(plan["dump"]).write_bytes(b"\0" * 4096 + b"\xff" + payload.read_bytes()[1:])
            self.assertTrue(launcher.verify_readwrite(plan)[0].startswith("readwrite_data_mismatch:first_differing_byte=0"))
            read_map = launcher.resolve_mapping(launcher.BENCHMARKS["readwrite"], argv + ["-o", "0"])
            plan = launcher.readwrite_plan(launcher.BENCHMARKS["readwrite"], read_map, out)
            self.assertEqual((plan["access_type"], plan["writes_storage"], plan["nvme_output"]), (0, False, str(payload) + ".nvme"))
            self.assertEqual(launcher.verify_readwrite(plan), ["readwrite_nvme_output_missing"])
            Path(plan["nvme_output"]).write_bytes(payload.read_bytes())
            self.assertEqual(launcher.verify_readwrite(plan), [])

    def test_raw_queue_mapping_sets_direct_io_and_the_raw_window(self):
        # The artifact's block command line (nvm_block_bench_1_intel.log) at 1/16 of the threads.
        argv = ["--threads", "16384", "--blk_size", "64", "--reqs", "1", "--pages", "16384", "--queue_depth", "1024",
                "--page_size", "512", "--num_blks", "2097152", "--gpu", "0", "--n_ctrls", "1", "--num_queues", "128",
                "--random", "true", "-S", "1"]
        mapping = launcher.resolve_mapping(launcher.BENCHMARKS["block"], argv)
        self.assertEqual(mapping.page_size, 512)
        # num_blks requests of page_size dominate the sequential span (16384 threads x 512 B).
        self.assertEqual(mapping.raw_device_bytes, 2097152 * 512)
        samsung = launcher.resolve_mapping(launcher.BENCHMARKS["block"], [a for a in argv if a != "-S" and a != "1"][:-0] +
                                           ["--page_size", "4096"])
        self.assertEqual(samsung.raw_device_bytes, 2097152 * 4096)  # block/main.cu: assignment[tid] * req_size
        self.assertTrue(any("raw-queue API on direct-IO mode" in note for note in mapping.notes))
        command = launcher.runner_command(launcher.BENCHMARKS["block"], mapping, Path("/tmp/m.tsv"), "row",
                                          Path("/tmp/out"), "bam_gpu_side")
        self.assertEqual(option(command, "--gids-direct-io-mode"), "1")
        env = extra_env(command)
        self.assertEqual(env["GIDS_DIRECT_IO_REQUEST_BYTES"], "512")
        self.assertEqual(env["GIDS_DIRECT_IO_QUEUE_POLICY"], "bam_round_robin")
        self.assertEqual(env["GIDS_DIRECT_IO_PRODUCER_RESIDENCY"], "0")
        self.assertEqual(env["GIDS_BAM_RAW_DEVICE_BYTES"], str(2097152 * 512))
        self.assertEqual(env["GIDS_BAM_RAW_PAYLOAD"], "first_word")
        readwrite = launcher.resolve_mapping(launcher.BENCHMARKS["readwrite"], ["--pages", "64", "--page_size", "4096",
                                                                                "--threads", "64"])
        rw_command = launcher.runner_command(launcher.BENCHMARKS["readwrite"], readwrite, Path("/tmp/m.tsv"), "row",
                                             Path("/tmp/out"), "bam_gpu_side")
        self.assertEqual(extra_env(rw_command)["GIDS_BAM_RAW_PAYLOAD"], "copy")
        # A page-cache API benchmark never turns direct IO on.
        array = launcher.resolve_mapping(launcher.BENCHMARKS["array"], [])
        array_command = launcher.runner_command(launcher.BENCHMARKS["array"], array, Path("/tmp/m.tsv"), "row",
                                                Path("/tmp/out"), "bam_gpu_side")
        self.assertNotIn("--gids-direct-io-mode", array_command)
        self.assertNotIn("GIDS_BAM_RAW_DEVICE_BYTES", extra_env(array_command))
        with self.assertRaises(ValueError):
            launcher.parse_gids_env(["GIDS_DIRECT_IO_MODE=1"])

    def test_config_overrides_reach_the_runner(self):
        # Extra gpgpusim.config lines (address translation) pass through unchanged;
        # without them the runner command carries no override option at all.
        array = launcher.resolve_mapping(launcher.BENCHMARKS["array"], [])
        plain = launcher.runner_command(launcher.BENCHMARKS["array"], array, Path("/tmp/m.tsv"), "row",
                                        Path("/tmp/out"), "native_l2_v2")
        self.assertNotIn("--config-overrides", plain)
        lines = "-vm_mode full;-vm_page_size 2097152"
        vm = launcher.runner_command(launcher.BENCHMARKS["array"], array, Path("/tmp/m.tsv"), "row",
                                     Path("/tmp/out"), "native_l2_v2", config_overrides=lines)
        self.assertEqual(option(vm, "--config-overrides"), lines)
        self.assertEqual([a for a in vm if a not in ("--config-overrides", lines)], plain)

    def test_write_path_gate(self):
        row = {"gids_total_storage_writeback_completions": "0"}
        self.assertIn("no_storage_writeback_for_writing_benchmark", launcher.validate_run(row, "", True))
        self.assertNotIn("unexpected_storage_writeback_in_read_only_benchmark", launcher.validate_run(row, "", False))
        row["gids_total_storage_writeback_completions"] = "3"
        self.assertIn("unexpected_storage_writeback_in_read_only_benchmark", launcher.validate_run(row, "", False))
        self.assertNotIn("no_storage_writeback_for_writing_benchmark", launcher.validate_run(row, "", True))
        self.assertFalse({e for e in launcher.validate_run(row, "", None) if "writeback" in e})


class RunnerCommandTests(unittest.TestCase):
    def command(self, name, argv, **kwargs):
        bench = launcher.BENCHMARKS[name]
        mapping = launcher.resolve_mapping(bench, argv, max_cycle=kwargs.pop("max_cycle", launcher.DEFAULT_MAX_CYCLE))
        out = Path("/tmp/not-executed-bam-test")
        return mapping, launcher.runner_command(bench, mapping, out / "row_manifest.tsv", f"bam_{name}", out,
                                                kwargs.pop("profile", "native_l2_v2"), **kwargs)

    def test_options_follow_the_mapping(self):
        mapping, command = self.command("array", ["--pages", "256", "-d", "128", "-q", "4", "-k", "2"])
        self.assertEqual(command[:2], [sys.executable, str(native.RUNNER)])
        self.assertEqual(option(command, "--gids-storage-api"), "explicit")
        self.assertEqual(option(command, "--gids-page-size"), "4096")
        self.assertEqual(option(command, "--gids-cache-capacity"), str(256 * 4096))
        self.assertEqual(option(command, "--gids-num-queues"), "8")
        for name in ("--gids-sq-depth", "--gids-cq-depth", "--gids-cid-count"):
            self.assertEqual(option(command, name), "128")
        self.assertEqual(option(command, "--manifest"), "/tmp/not-executed-bam-test/row_manifest.tsv")
        self.assertEqual(option(command, "--benchmarks"), "bam_array")
        self.assertEqual(option(command, "--gids-storage-window-file"), "")
        self.assertEqual(option(command, "--out-dir"), "/tmp/not-executed-bam-test/raw")
        # command_for's 2,000,000 is far too small for BaM; the launcher default replaces it and the drain guard.
        self.assertEqual(option(command, "--max-cycle"), "200000000")
        self.assertEqual(option(command, "--gids-completion-drain-max-extra-cycle"), "200000000")
        self.assertEqual(command.count("--max-cycle"), 1)
        environment = extra_env(command)
        self.assertEqual((environment["GIDS_ACTIVE_SSDS"], environment["GIDS_NUM_CONTROLLERS"],
                          environment["GIDS_QUEUE_PAIRS_PER_SSD"]), ("2", "2", "4"))
        self.assertNotIn("GIDS_BAM_SSD_IMAGE", environment)
        self.assertEqual(command.count("--extra-env"), len(environment), "no duplicate exports")

    def test_profile_env_image_and_overrides(self):
        _, command = self.command("bfs", ["-f", "/d/g.bel", "-l", "0", "-m", "6", "-M", "1048576"],
                                  profile="sidecar_baseline", timeout=600, max_cycle=50_000_000,
                                  gids_env={"GIDS_STORAGE_READ_LATENCY": "1234", "GIDS_NEW_KNOB": "on"})
        environment = extra_env(command)
        self.assertEqual(environment["GIDS_CACHE_REPLAY_HIERARCHY"], "sidecar")
        self.assertEqual(environment["GIDS_DMA_VISIBILITY"], "legacy_post_cq")
        self.assertEqual(environment["GIDS_BAM_SSD_IMAGE"], "0=/d/g.bel.dst:16")
        self.assertEqual(environment["GIDS_STORAGE_READ_LATENCY"], "1234")
        self.assertEqual(environment["GIDS_NEW_KNOB"], "on")
        self.assertEqual(option(command, "--timeout"), "600")
        self.assertEqual(option(command, "--max-cycle"), "50000000")
        self.assertEqual(option(command, "--gids-completion-drain-max-extra-cycle"), "50000000")
        self.assertEqual(option(command, "--gids-cache-capacity"), "1048576")
        self.assertEqual(option(command, "--gids-num-queues"), "128")
        self.assertEqual(option(command, "--gids-sq-depth"), "1024")

    def test_bam_gpu_side_profile_exports_every_m2_knob_and_gids_env_overrides(self):
        profile = native.PROFILE_FLAGS["bam_gpu_side"]
        knobs = {"GIDS_STORAGE_QUEUE_MAPPING": "bam_smid", "GIDS_BAM_NANOSLEEP_UNIT": "ns",
                 "GIDS_BUSY_POLL_MODEL": "repeat", "GIDS_BAM_LOCK_RETRY_READS": "1", "GIDS_BAM_PUBLISH_EVENTS": "1",
                 "GIDS_BAM_STAT_ATOMICS": "1", "GIDS_BAM_CTRL_ROUND_ROBIN": "1", "GIDS_BAM_PROBE_GROUPING": "warp_page",
                 "GIDS_BAM_PAGE_PIN": "1"}
        self.assertEqual({name: profile[name] for name in knobs}, knobs)
        self.assertEqual({name: profile[name] for name in native.PROFILE_FLAGS["native_l2_v2"]},
                         native.PROFILE_FLAGS["native_l2_v2"])
        self.assertFalse(set(knobs) & launcher.RESERVED_ENV, "every knob stays overridable through --gids-env")
        argv = ["--impl_type", "7", "--memalloc", "6", "--n_elems", "65536", "--threads", "128", "--page_size", "4096",
                "-M", "1048576", "-d", "128", "-q", "4", "--input_a", "/d/seq_u64_n65536"]
        _, command = self.command("pattern", argv, profile="bam_gpu_side")
        environment = extra_env(command)
        for name, value in profile.items():
            self.assertEqual(environment[name], value, name)
        self.assertEqual(command.count("--extra-env"), len(environment), "no duplicate exports")
        _, plain = self.command("pattern", argv)
        self.assertFalse(set(knobs) & set(extra_env(plain)), "native_l2_v2 leaves the knobs at their C++ defaults")
        # --gids-env replaces the profile's export in place instead of adding a second one.
        _, overridden = self.command("pattern", argv, profile="bam_gpu_side",
                                     gids_env={"GIDS_BAM_PAGE_PIN": "0", "GIDS_BAM_PROBE_GROUPING": "sector",
                                               "GIDS_BAM_CTRL_ROUND_ROBIN": "0"})
        environment = extra_env(overridden)
        self.assertEqual((environment["GIDS_BAM_PAGE_PIN"], environment["GIDS_BAM_PROBE_GROUPING"],
                          environment["GIDS_BAM_CTRL_ROUND_ROBIN"]), ("0", "sector", "0"))
        self.assertEqual(environment["GIDS_STORAGE_QUEUE_MAPPING"], "bam_smid")
        self.assertEqual(overridden.count("--extra-env"), len(environment))
        self.assertEqual(sum(1 for item in overridden if item.startswith("GIDS_BAM_PAGE_PIN=")), 1)

    def test_reserved_environment_is_rejected(self):
        for item in ("GIDS_NUM_QUEUES=4", "GIDS_CACHE_CAPACITY_BYTES=1", "GIDS_CACHE_PAGES=2", "GIDS_STORAGE_API_MODE=legacy",
                     "GIDS_BAM_SSD_IMAGE=x", "NOT_GIDS=1", "GIDS_MISSING_EQUALS"):
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    launcher.parse_gids_env([item])
        self.assertEqual(launcher.parse_gids_env(["GIDS_A=1", "GIDS_B=x=y"]), {"GIDS_A": "1", "GIDS_B": "x=y"})

    def test_gpgpu_build_option_parses_and_defaults_to_none(self):
        parser = launcher.build_parser()
        launcher_argv, bam_argv = launcher.split_launcher_argv(
            ["cache", "--gpgpu-build", "gpu-simulator/build/other/gpgpu-sim", "--", "-t", "64"])
        self.assertEqual(bam_argv, ["-t", "64"])
        self.assertEqual(parser.parse_args(launcher_argv).gpgpu_build, Path("gpu-simulator/build/other/gpgpu-sim"))
        self.assertIsNone(parser.parse_args(["cache"]).gpgpu_build)

    def test_unknown_profile_and_bad_cycle(self):
        with self.assertRaises(ValueError):
            self.command("array", [], profile="no_such_profile")
        with self.assertRaises(ValueError):
            self.command("array", [], max_cycle=0)
        bench = launcher.BENCHMARKS["array"]
        mapping = launcher.resolve_mapping(bench, [])
        mapping.max_cycle = -5  # a mapping edited after resolution is still rejected
        with self.assertRaises(ValueError):
            launcher.runner_command(bench, mapping, Path("/tmp/x/m.tsv"), "bam_array", Path("/tmp/x"), "native_l2_v2")


class ManifestTests(unittest.TestCase):
    def test_row_and_file(self):
        bench = launcher.BENCHMARKS["bfs"]
        mapping = launcher.resolve_mapping(
            bench, ["-f", "/data/ring.bel", "-l", "0", "--impl_type", "4", "--memalloc", "6", "--repeat", "1"])
        row = launcher.manifest_row(bench, mapping, "bam_bfs")
        self.assertEqual(row["name"], "bam_bfs")
        self.assertTrue(row["command"].startswith("gpu_benchmark/benchmarks/prepare/bin/bam_bfs "))
        self.assertIn("--gpu 0", row["command"])
        self.assertIn("--threads 128", row["command"])
        self.assertIn("--input /data/ring.bel", row["command"])
        self.assertIn("--memalloc 6", row["command"])
        # The row carries the budget it was launched with, and manifest_cycle_budget reads it back.
        self.assertIn(f"max_cycle={launcher.DEFAULT_MAX_CYCLE}", row["note"])
        self.assertEqual(launcher.manifest_cycle_budget(row), launcher.DEFAULT_MAX_CYCLE)
        budgeted = launcher.manifest_row(bench, launcher.resolve_mapping(bench, [], max_cycle=12345), "bam_bfs")
        self.assertEqual(launcher.manifest_cycle_budget(budgeted), 12345)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.tsv"
            launcher.write_manifest(path, row)
            with path.open(newline="") as source:
                rows = list(csv.DictReader(source, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(tuple(rows[0]), launcher.MANIFEST_FIELDS)
        self.assertEqual(rows[0]["command"], row["command"])
        with self.assertRaises(ValueError):
            launcher.write_manifest(Path(directory) / "x.tsv", dict(row, note="tab\there"))

    @staticmethod
    def checked_in_rows():
        manifest = launcher.FRAMEWORK / "gpu_benchmark/benchmarks/prepare/gids_bam_compat_manifest.tsv"
        with manifest.open(newline="") as source:
            rows = list(csv.DictReader(source, delimiter="\t"))
        resolved = []
        for row in rows:
            command = row["command"].split()
            bench = launcher.BENCHMARKS[command[0].removeprefix(launcher.MANIFEST_BIN_PREFIX)]
            resolved.append((row, bench, launcher.resolve_mapping(bench, command[1:])))
        return resolved

    def test_checked_in_manifest_rows_parse_with_the_launcher(self):
        rows = self.checked_in_rows()
        self.assertEqual(tuple(rows[0][0]), launcher.MANIFEST_FIELDS)
        names = {row["name"] for row, _, _ in rows}
        self.assertTrue({"bam_array", "bam_bfs"} <= names)
        for row, bench, mapping in rows:
            self.assertEqual(mapping.resolved_bam_settings["gpu"], 0)
            self.assertLessEqual(mapping.cache_capacity_bytes, 64 << 20, row["name"])
            self.assertFalse(bench.blocked, row["name"])
            self.assertFalse(any("clamped" in note for note in mapping.notes), row["name"])

    def test_checked_in_manifest_rows_fit_the_default_budget_or_declare_one(self):
        """Every row either provably fits DEFAULT_MAX_CYCLE (array family estimate) or states its own budget."""
        for row, bench, mapping in self.checked_in_rows():
            with self.subTest(row=row["name"]):
                budget = launcher.manifest_cycle_budget(row)
                estimate = launcher.estimate_cycles(bench, mapping)
                if estimate is None:
                    self.assertRegex(row["note"], launcher.MANIFEST_MAX_CYCLE_RE,
                                     "graph rows are launch-bound and must declare --max-cycle N in the note")
                else:
                    self.assertLessEqual(estimate, budget)
                self.assertLessEqual(budget, launcher.DEFAULT_MAX_CYCLE,
                                     "a checked-in row must not need more than the launcher default")

    def test_array_row_is_the_smoke_size(self):
        [(row, _, mapping)] = [entry for entry in self.checked_in_rows() if entry[0]["name"] == "bam_array"]
        self.assertEqual((mapping.resolved_bam_settings["reqs"], mapping.threads), (512, 64))
        self.assertIn("--reqs 512", row["command"])

    def test_bfs_row_uses_the_gitignored_generated_inputs(self):
        [(row, bench, mapping)] = [entry for entry in self.checked_in_rows() if entry[0]["name"] == "bam_bfs"]
        stem = mapping.resolved_bam_settings["input"]
        self.assertEqual(Path(stem).parent, launcher.GENERATED_INPUTS)
        self.assertEqual(Path(stem).name, "ring_v256_d4_s1.bel")
        self.assertIn("make bam_compat_inputs first", row["note"])
        self.assertEqual(mapping.ssd_image, f"0={stem}.dst:16")
        self.assertEqual(bench.input_suffixes, (".col", ".dst"))
        git = shutil.which("git")
        if git is None:
            self.skipTest("git required to check .gitignore")
        probe = subprocess.run([git, "check-ignore", "-q", str(launcher.GENERATED_INPUTS / "ring_v256_d4_s1.bel.dst")],
                               cwd=launcher.FRAMEWORK, capture_output=True, text=True)
        if probe.returncode == 128:
            self.skipTest("not inside a git work tree: " + probe.stderr)
        self.assertEqual(probe.returncode, 0, "generated_inputs must stay gitignored: " + probe.stderr)

    def test_make_bam_compat_inputs_generates_the_bfs_row_graph(self):
        prepare = launcher.FRAMEWORK / "gpu_benchmark/benchmarks/prepare"
        makefile = (prepare / "Makefile").read_text()
        self.assertIn("bam_compat_inputs:", makefile)
        # Per-benchmark $(eval) rules replaced the global directive (the comment may still name it).
        self.assertIsNone(re.search(r"^\.SECONDEXPANSION\s*:", makefile, re.M), "no .SECONDEXPANSION target")
        for bench in ("array", "cache", "pattern", "reduction", "scan", "bfs", "cc", "sssp", "sssp_float",
                      "pagerank", "vectoradd"):
            self.assertRegex(makefile, rf"BAM_COMPAT_BENCHMARKS\s*:=.*\b{bench}\b")
        for probe in ("gids_ptx_atomic_probe", "gids_cudart_api_probe", "gids_storage_atomic_guard_probe",
                      "gids_ptx_intrinsic_probe"):
            self.assertIn(f"$(BIN_DIR)/{probe}: $(SRC_DIR)/{probe}.cu", makefile)
        # The guard probe includes the legacy TSV shim, so editing it must retrigger the build.
        self.assertIn("$(BIN_DIR)/gids_storage_atomic_guard_probe: $(SRC_DIR)/gids_storage_atomic_guard_probe.cu"
                      " $(SRC_DIR)/gids_sim_alloc.hpp $(GIDS_API_HEADERS)", makefile)
        make = shutil.which("make")
        if make is None:
            self.skipTest("make required for the dry run")
        # -n -B prints the recipe even when the files exist; nothing is executed or created.
        result = subprocess.run([make, "-n", "-B", "bam_compat_inputs"], cwd=prepare, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"make_emogi_graph\.py --out \S*generated_inputs/bam_compat/ring_v256_d4_s1"
                                        r" --vertices 256 --degree 4 --seed 1")
        # Probe sources land with their own milestones; dry-run only the ones present.
        probes = [probe for probe in ("gids_ptx_atomic_probe", "gids_cudart_api_probe",
                                      "gids_storage_atomic_guard_probe", "gids_ptx_intrinsic_probe")
                  if (prepare / "src" / f"{probe}.cu").is_file()]
        self.assertIn("gids_ptx_atomic_probe", probes)
        result = subprocess.run([make, "-n", "-B", "bin/bam_bfs", *(f"bin/{probe}" for probe in probes)], cwd=prepare,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"-I\S*gids/include/bam_compat -I\S*gids/include -ldl -I\S*/benchmarks/bfs "
                                        r"\S*/benchmarks/bfs/main\.cu -o bin/bam_bfs")
        for probe in probes:
            self.assertRegex(result.stdout, rf"--cudart shared .*src/{probe}\.cu -o bin/{probe}")


class ValidationTests(unittest.TestCase):
    def fixture(self):
        row = {name: "0" for name in native.ZERO_FIELDS}
        row.update(status="OK", exit_code="0", timed_out="0", max_cycle_hit="0", summary_recovered_from_logs="0",
                   gids_completion_drain_limit_hit="0", final_sim_stats_present="1",
                   backend_runtime_stats_present="1", gids_runtime_stats_present="1", tot_sim_cycles="12345",
                   kernel_launches="3", gids_total_accesses="64", gids_total_hits="60", gids_total_misses="4")
        for start, end in launcher.CONSERVATION_PAIRS:
            row[start] = row[end] = "4"
        text = "gids_storage_api[0]_mode = explicit\nGIDS_BAM_RESULT ok=1\nGPGPU-Sim: *** exit detected ***\n"
        return row, text

    def test_clean_run_passes_and_reports(self):
        row, text = self.fixture()
        self.assertEqual(launcher.validate_run(row, text), [])
        results = launcher.collect_results(row, text)
        self.assertEqual(results["result_lines"], ["GIDS_BAM_RESULT ok=1"])
        self.assertEqual(results["summary"]["tot_sim_cycles"], "12345")
        line = launcher.verdict_line("array", "PASS", results, [])
        self.assertTrue(line.startswith("BAM_COMPAT_VERDICT status=PASS benchmark=array cycles=12345"))

    def test_each_gate_fails_closed(self):
        cases = {
            "missing_normal_exit_marker": lambda row, text: (row, text.replace(launcher.EXIT_MARKER, "")),
            "incomplete_summary_status:TIMEOUT": lambda row, text: (dict(row, status="TIMEOUT"), text),
            "incomplete_execution:timed_out": lambda row, text: (dict(row, timed_out="1"), text),
            "incomplete_execution:max_cycle_hit": lambda row, text: (dict(row, max_cycle_hit="1"), text),
            "missing_final_stats:gids_runtime_stats_present": lambda row, text: (dict(row, gids_runtime_stats_present="0"), text),
            "zero_simulated_cycles": lambda row, text: (dict(row, tot_sim_cycles="0"), text),
            "no_kernel_launched": lambda row, text: (dict(row, kernel_launches="0"), text),
            "not_drained_or_legacy:" + native.ZERO_FIELDS[0]: lambda row, text: (dict(row, **{native.ZERO_FIELDS[0]: "2"}), text),
            "not_conserved:gids_total_storage_read_requests": lambda row, text: (dict(row, gids_total_storage_read_requests="5"), text),
            "missing_explicit_routing_capability": lambda row, text: (row, text.replace("explicit", "legacy")),
            "missing_metric:final_sim_stats_present": lambda row, text: ({k: v for k, v in row.items() if k != "final_sim_stats_present"}, text),
        }
        for expected, mutate in cases.items():
            with self.subTest(expected=expected):
                row, text = mutate(*self.fixture())
                self.assertIn(expected, launcher.validate_run(row, text))


class ReferenceGateTests(unittest.TestCase):
    """--ref-json: BaM's printed result against make_emogi_graph.py's .ref.json.

    The pre-fix bfs impl_type 9 smoke (bam_compat_smoke_20260915/bfs/impl9)
    passed every drain/conservation gate while its frontier compaction was
    silently wrong (2 iterations instead of 5), which only the printed
    `run ...: iteration N` line revealed.
    """

    REFERENCE = {"schema_version": 1, "vertex_count": 512,
                 "bfs": {"source": 0, "levels": 4, "reachable": 256, "distances": []},
                 "cc": {"component_count": 2, "labels": []}}
    BFS_TEXT = ("Vertex: 512, Edge: 4032\n"
                "run   0: src          0, iteration   5, time 85000.000000 ms\n"
                "#READ IOs / #Accesses / #Misses / #Hits: simulator-owned\n"
                "BFS-0 Graph:/x/ring_v512_d4_s1.bel \t Impl: 9 \t SSD: 1 \t CL: 4096 \t AvgTime 85000.000000 ms\n"
                "GPGPU-Sim: *** exit detected ***\n")
    CC_TEXT = "total cc iterations: 3\ntotal components: 2\ntotal cc iterations: 3\ntotal components: 2\n"

    def test_bfs_iterations_are_levels_plus_one(self):
        self.assertEqual(launcher.reference_expectation("bfs", self.REFERENCE),
                         {"source": 0, "bfs_iterations": 5})
        self.assertEqual(launcher.validate_reference("bfs", self.REFERENCE, self.BFS_TEXT), [])
        results = launcher.collect_results({}, self.BFS_TEXT)
        self.assertEqual(results["bfs_runs"], [{"src": 0, "iterations": 5}])
        self.assertEqual(results["cc_components"], [])

    def test_bfs_wrong_iteration_count_fails(self):
        text = self.BFS_TEXT.replace("iteration   5", "iteration   2")
        self.assertEqual(launcher.validate_reference("bfs", self.REFERENCE, text),
                         ["result_mismatch:bfs_iterations expected=5 actual=2"])

    def test_bfs_missing_run_line_fails_and_other_sources_are_not_checked(self):
        # BaM prints the run line only when iter > 1; a run from another
        # source (--src, or the --repeat walk) has a different depth.
        self.assertEqual(launcher.validate_reference("bfs", self.REFERENCE, "GPGPU-Sim: *** exit detected ***\n"),
                         ["result_missing:bfs_run_line_for_source_0"])
        text = self.BFS_TEXT + "run   1: src        256, iteration   7, time 1.0 ms\n"
        self.assertEqual(launcher.validate_reference("bfs", self.REFERENCE, text), [])
        only_other = text.replace("run   0: src          0, iteration   5, time 85000.000000 ms\n", "")
        self.assertEqual(launcher.validate_reference("bfs", self.REFERENCE, only_other),
                         ["result_missing:bfs_run_line_for_source_0"])

    def test_cc_component_count_gate(self):
        self.assertEqual(launcher.reference_expectation("cc", self.REFERENCE), {"cc_components": 2})
        self.assertEqual(launcher.validate_reference("cc", self.REFERENCE, self.CC_TEXT), [])
        self.assertEqual(launcher.collect_results({}, self.CC_TEXT)["cc_components"], [2, 2])
        self.assertEqual(launcher.validate_reference("cc", self.REFERENCE, self.CC_TEXT.replace("components: 2\n", "components: 3\n", 1)),
                         ["result_mismatch:cc_components expected=2 actual=3"])
        self.assertEqual(launcher.validate_reference("cc", self.REFERENCE, "total cc iterations: 3\n"),
                         ["result_missing:cc_total_components_line"])

    def test_load_reference_checks_benchmark_and_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "g.ref.json"
            path.write_text(json.dumps(self.REFERENCE))
            self.assertEqual(launcher.load_reference(path, "bfs")["bfs"]["levels"], 4)
            self.assertEqual(launcher.load_reference(path, "cc")["cc"]["component_count"], 2)
            for bench in ("array", "sssp", "pagerank"):
                with self.assertRaises(ValueError):
                    launcher.load_reference(path, bench)
            with self.assertRaises(ValueError):
                launcher.load_reference(Path(directory) / "absent.json", "bfs")
            path.write_text(json.dumps({"bfs": {"source": 0, "levels": "4"}}))
            with self.assertRaises(ValueError):
                launcher.load_reference(path, "bfs")
            path.write_text("not json")
            with self.assertRaises(ValueError):
                launcher.load_reference(path, "bfs")

    def test_generated_reference_matches_the_gate_contract(self):
        # make_emogi_graph.py's .ref.json is the producer; keep both ends in step.
        import make_emogi_graph as generator
        with tempfile.TemporaryDirectory() as directory:
            stem = Path(directory) / "ring"
            with contextlib.redirect_stdout(io.StringIO()):
                generator.main(["--vertices", "64", "--degree", "3", "--seed", "1", "--out", str(stem)])
            reference = launcher.load_reference(Path(f"{stem}.ref.json"), "bfs")
            expectation = launcher.reference_expectation("bfs", reference)
            self.assertEqual(expectation["source"], 0)
            self.assertEqual(expectation["bfs_iterations"],
                             max(d for d in reference["bfs"]["distances"] if d != reference["bfs"]["unreachable"]) + 1)
            launcher.load_reference(Path(f"{stem}.ref.json"), "cc")


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        return subprocess.run([sys.executable, str(launcher.SCRIPT), *argv], capture_output=True, text=True)

    def test_async_proxy_never_advertises_request_completion(self):
        for args, opt_in in [((), '0'), (('--gids-env', 'GIDS_BAM_ALLOW_ASYNC_PROXY=1'), '1')]:
            result = self.run_cli('iodepth-block', '--dry-run', *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout[:result.stdout.index('\nDRY_RUN')])
            self.assertEqual(report['async_contract'], {
                'mode': 'traffic_proxy' if opt_in == '1' else 'request_raw',
                'runtime_verified': False,
                'request_level_completion': False, 'cid_generation_ownership': False,
                'payload_completion_guarantee': False, 'legacy_proxy_opt_in': opt_in})

    def test_async_request_gate_rejects_missing_incomplete_or_proxy_counters(self):
        good = ('GIDS async API: submitted=2 completed=2 consumed=2 live=0 pending=0 '
                'invalid=0 busy=7 leaks=0 reaped=0 cancelled=0 conflicts=0 dma_issued_bytes=1024 dma_completed_bytes=1024\n')
        self.assertEqual(launcher.validate_async_completion(good, 512), [])
        for text in ('', good.replace('consumed=2', 'consumed=1'),
                     good.replace('live=0', 'live=1'), good.replace('invalid=0', 'invalid=1'),
                     good.replace('dma_completed_bytes=1024', 'dma_completed_bytes=512'),
                     good + 'ASYNC_TRAFFIC_PROXY_ONLY'):
            self.assertTrue(launcher.validate_async_completion(text, 512), text)

    def test_dry_run_prints_mapping_without_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "evidence"
            result = self.run_cli("array", "--out-dir", str(out), "--dry-run", "--",
                                  "--pages", "256", "-d", "128", "-q", "4")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(out.exists())
            report = json.loads(result.stdout[:result.stdout.index("\nDRY_RUN")])
            self.assertEqual(report["mapping"]["cache_capacity_bytes"], 256 * 4096)
            self.assertEqual(report["mapping"]["total_queue_pairs"], 4)
            self.assertEqual(report["mapping"]["max_cycle"], launcher.DEFAULT_MAX_CYCLE)
            self.assertEqual(option(report["runner_command"], "--max-cycle"), str(launcher.DEFAULT_MAX_CYCLE))
            self.assertIn("cudaEventElapsedTime", report["timing_note"])
            self.assertEqual(report["runner_command"][1], str(native.RUNNER))

    def test_dry_run_max_cycle_override_and_estimate_warning(self):
        result = self.run_cli("array", "--dry-run", "--max-cycle", "1000", "--", "--reqs", "512")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout[:result.stdout.index("\nDRY_RUN")])
        self.assertEqual(report["mapping"]["max_cycle"], 1000)
        self.assertEqual(option(report["runner_command"], "--max-cycle"), "1000")
        self.assertEqual(option(report["runner_command"], "--gids-completion-drain-max-extra-cycle"), "1000")
        self.assertTrue(any("exceed --max-cycle 1000" in note for note in report["mapping"]["notes"]))
        clean = self.run_cli("array", "--dry-run", "--", "--reqs", "512")
        clean_report = json.loads(clean.stdout[:clean.stdout.index("\nDRY_RUN")])
        self.assertFalse(any("exceed --max-cycle" in note for note in clean_report["mapping"]["notes"]))

    def test_allow_blocked_dry_run_records_the_reason(self):
        # Nothing is blocked any more; --allow-blocked is accepted and changes nothing.
        result = self.run_cli("block", "--dry-run", "--allow-blocked")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout[:result.stdout.index("\nDRY_RUN")])
        self.assertFalse(any(note.startswith("BLOCKED") for note in report["mapping"]["notes"]))
        self.assertTrue(report["raw_queue"])
        result = self.run_cli("scan", "--dry-run", "--", "-a", "/data/a", "-A", "0")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout[:result.stdout.index("\nDRY_RUN")])
        self.assertFalse(any(note.startswith("BLOCKED") for note in report["mapping"]["notes"]))
        self.assertEqual(report["mapping"]["ssd_image"], "0=/data/a.dst:16")

    def test_dry_run_records_the_reference_and_rejects_it_for_other_benchmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "g.ref.json"
            path.write_text(json.dumps(ReferenceGateTests.REFERENCE))
            (Path(directory) / "g.bel.col").write_bytes(b"")
            result = self.run_cli("bfs", "--dry-run", "--ref-json", str(path), "--",
                                  "-f", str(Path(directory) / "g.bel"), "-l", "0", "-m", "6")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(result.stdout[:result.stdout.index("\nDRY_RUN")])
            self.assertEqual(report["reference"]["path"], str(path.resolve()))
            self.assertEqual(len(report["reference"]["sha256"]), 64)
            plain = self.run_cli("bfs", "--dry-run", "--", "-f", str(Path(directory) / "g.bel"), "-l", "0")
            self.assertIsNone(json.loads(plain.stdout[:plain.stdout.index("\nDRY_RUN")])["reference"])
            for argv in (["array", "--dry-run", "--ref-json", str(path)],
                         ["bfs", "--dry-run", "--ref-json", str(Path(directory) / "absent.json"), "--",
                          "-f", str(Path(directory) / "g.bel"), "-l", "0"]):
                with self.subTest(argv=argv):
                    refused = self.run_cli(*argv)
                    self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
                    self.assertIn("--ref-json", refused.stderr)

    def test_cli_accepts_bam_gpu_side_profile_and_records_it(self):
        result = self.run_cli("pattern", "--dry-run", "--profile", "bam_gpu_side", "--gids-env", "GIDS_BAM_PAGE_PIN=0",
                              "--", "--impl_type", "7", "--memalloc", "6", "--n_elems", "65536", "--threads", "128",
                              "-p", "4096", "-M", "1048576", "-d", "128", "-q", "4", "--input_a", "/d/seq")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout[:result.stdout.index("\nDRY_RUN")])
        self.assertEqual(report["profile"], "bam_gpu_side")
        environment = extra_env(report["runner_command"])
        self.assertEqual(environment["GIDS_STORAGE_QUEUE_MAPPING"], "bam_smid")
        self.assertEqual(environment["GIDS_BAM_PROBE_GROUPING"], "warp_page")
        self.assertEqual(environment["GIDS_BAM_PAGE_PIN"], "0")
        self.assertIn("bam_gpu_side", self.run_cli("array", "--help").stdout)

    def test_cli_rejects_bad_inputs_without_launching(self):
        cases = (["nonexistent", "--dry-run"],
                 ["bfs", "--dry-run", "--", "--pages", "4"],
                 ["bfs", "--dry-run", "--", "-t", "512"], ["array", "--dry-run", "--gids-env", "GIDS_NUM_QUEUES=2"],
                 ["array", "--dry-run", "--timeout", "-1"], ["array", "--dry-run", "--profile", "bogus"],
                 ["array", "--dry-run", "--max-cycle", "0"])
        for argv in cases:
            with self.subTest(argv=argv):
                result = self.run_cli(*argv)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_main_refuses_to_launch_without_binary_or_inputs(self):
        original = launcher.BIN_DIR
        with tempfile.TemporaryDirectory() as directory:
            bins = Path(directory) / "bin"
            bins.mkdir()
            launcher.BIN_DIR = bins
            try:
                out = Path(directory) / "out"
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(launcher.main(["array", "--out-dir", str(out)]), 2)
                    self.assertFalse(out.exists(), "no evidence directory for a refused launch")
                    (bins / "bam_bfs").write_text("")
                    self.assertEqual(launcher.main(["bfs", "--out-dir", str(out), "--",
                                                    "-f", str(Path(directory) / "missing.bel"), "-l", "0", "-m", "6"]), 2)
                    self.assertFalse(out.exists())
                    # BaM exit(1)s on a missing input whatever --memalloc says, so the check does not depend on -m 6.
                    self.assertEqual(launcher.main(["bfs", "--out-dir", str(out), "--",
                                                    "-f", str(Path(directory) / "missing.bel"), "-l", "0"]), 2)
                    # pattern opens <input_a>.dst: the flag value alone does not satisfy the check.
                    (bins / "bam_pattern").write_text("")
                    (Path(directory) / "a").write_bytes(b"")
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        self.assertEqual(launcher.main(["pattern", "--out-dir", str(out), "--",
                                                        "-a", str(Path(directory) / "a"), "-A", "0"]), 2)
                    self.assertIn(str(Path(directory) / "a.dst"), stderr.getvalue())
                    self.assertFalse(out.exists())
                    hint = io.StringIO()
                    with contextlib.redirect_stderr(hint):
                        self.assertEqual(launcher.main(["bfs", "--out-dir", str(out), "--",
                                                        "-f", str(launcher.GENERATED_INPUTS / "absent.bel"), "-l", "0"]), 2)
                    self.assertIn("make -C gpu_benchmark/benchmarks/prepare bam_compat_inputs", hint.getvalue())
            finally:
                launcher.BIN_DIR = original

    def test_split_launcher_argv(self):
        self.assertEqual(launcher.split_launcher_argv(["bfs", "--dry-run", "--", "-p", "4096"]),
                         (["bfs", "--dry-run"], ["-p", "4096"]))
        self.assertEqual(launcher.split_launcher_argv(["bfs"]), (["bfs"], []))


if __name__ == "__main__":
    unittest.main()
