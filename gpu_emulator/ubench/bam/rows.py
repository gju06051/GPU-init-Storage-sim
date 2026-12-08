"""The rows run_bam_suite.py runs, and the environment of a row's program.

- suite rows: AccelSim2-GIDS/gids/scripts/run_bam_artifact_suite.py
  build_plan(), same BaM arguments.
- artifact rows: the commands of the BaM artifact logs
  (AccelSim2-GIDS/gids/calibration/artifact_logs/bam_asplosaoe). Their
  references are the logs' result lines (numbers verbatim, other fields
  trimmed) parsed with the same parser as our output, so every run of the log
  can be compared with our run of the same index.
"""
import json
import os

from .. import BUILD, ROOT
from . import inputs
from .output import parse_output
from .plan import GIB, image_spec, plan

WAVE_22, WAVE_108 = 22 * 2048, 108 * 2048


def suite_rows():
    """run_bam_artifact_suite.py build_plan(), BaM arguments unchanged (inputs named, not created)."""
    rows = []
    p1, p5, p64k = (inputs.payload(n, make=False) for n in (1441792, 7208960, 65536))
    ring512 = inputs.graph("ring_v512_d4_s1", 512, "u32", make=False)
    ring512f = inputs.graph("ring_v512_d4_s1_f32", 512, "f32", make=False)

    def row(name, bench, ssd, args, ref=None, kind="functional"):
        rows.append({"group": "suite", "name": name, "bench": bench, "ssd": ssd, "args": args, "ref": ref,
                     "kind": kind})

    block_common = ["--blk_size=64", "--reqs=1", "--queue_depth=1024", "--num_blks=2097152", "--gpu=0",
                    "--num_queues=128", "--random=true"]
    row("block_optane_ssd1_t16384", "block", "optane",
        ["--threads=16384", "--pages=16384", "--page_size=512", "--n_ctrls=1", "-S", "1"] + block_common, kind="artifact")
    row("block_samsung_ssd1_t16384", "block", "samsung980",
        ["--threads=16384", "--pages=16384", "--page_size=4096", "--n_ctrls=1"] + block_common, kind="artifact")
    row("block_samsung_ssd2_t16384", "block", "samsung980",
        ["--threads=16384", "--pages=16384", "--page_size=4096", "--n_ctrls=2"] + block_common, kind="artifact")
    for depth in (1, 2, 3, 4):
        row(f"iodepth_optane_t4096_n{depth}", "iodepth-block", "optane",
            ["--threads=4096", "--pages=4096", "--page_size=512", "--n_ctrls=1", "--blk_size=64", f"--reqs={depth}",
             "--queue_depth=1024", "--num_blks=2097152", "--gpu=0", "--num_queues=128", "--random=true"], kind="ladder")
    cache_args = ["-k", "1", "-p", "65536", "-P", "4096", "-n", "1", "-b", "64", "-d", "1024", "-q", "135", "-T", "0",
                  "-e", "8589934592", "--gpu", "0", "-r", "0"]
    pattern_args = ["--memalloc", "6", "--impl_type", "3", "--blk_size", "128", "--queue_depth", "1024",
                    "--num_queues", "135", "--page_size", "4096", "--n_ctrls", "1", "-M", "268435456", "--gpu", "0"]
    array_args = ["--blk_size", "64", "--reqs", "1", "--pages", "1048576", "--queue_depth", "1024", "--page_size",
                  "512", "--gpu", "0", "--n_ctrls", "1", "--num_queues", "128", "--random", "false"]
    row("cache_wave1_sm22_calibrated", "cache", "optane", cache_args + ["-t", str(WAVE_22)], kind="artifact")
    row("pattern_wave1_sm22_calibrated", "pattern", "optane",
        ["--input_a", p1, "--threads", str(WAVE_22), "--n_elems", "1441792"] + pattern_args, kind="artifact")
    row("array_optane_wave1_sm22_calibrated", "array", "optane", ["--threads", str(WAVE_22)] + array_args,
        kind="artifact")
    row("cache_wave1_sm108_calibrated", "cache", "optane", cache_args + ["-t", str(WAVE_108)], kind="artifact")
    row("cache_full_sm108_calibrated", "cache", "optane", cache_args + ["-t", "1048576"], kind="artifact")
    row("pattern_wave1_sm108_calibrated", "pattern", "optane",
        ["--input_a", p5, "--threads", str(WAVE_108), "--n_elems", "7208960"] + pattern_args, kind="artifact")
    row("array_optane_wave1_sm108_calibrated", "array", "optane", ["--threads", str(WAVE_108)] + array_args,
        kind="artifact")
    row("array_optane_full_sm108_calibrated", "array", "optane", ["--threads", "1048576"] + array_args,
        kind="artifact")
    graph_common = ["--memalloc", "6", "--repeat", "1", "--threads", "128", "--gpu", "0", "--queue_depth", "128",
                    "--num_queues", "4", "--maxPCSize", "1048576"]
    for impl in (4, 8, 9):
        row(f"bfs_ring512_impl{impl}", "bfs", "optane",
            ["--input", ring512 + ".bel", "--loffset", "0", "--impl_type", str(impl)] + graph_common,
            ref=ring512 + ".ref.json")
    row("cc_ring512_impl4", "cc", "optane",
        ["--input", ring512 + ".bel", "--loffset", "0", "--impl_type", "4"] + graph_common, ref=ring512 + ".ref.json")
    for impl in (4, 5):
        row(f"sssp_ring512_impl{impl}", "sssp", "optane",
            ["--input", ring512 + ".bel", "--loffset", "0", "--woffset", "1048576", "--impl_type", str(impl), "--src",
             "1"] + graph_common)
    row("sssp_float_ring512_impl4", "sssp_float", "optane",
        ["--input", ring512f + ".bel", "--loffset", "0", "--woffset", "1048576", "--impl_type", "4", "--src", "1"]
        + graph_common)
    for impl in (4, 10):
        row(f"pagerank_ring512_impl{impl}", "pagerank", "optane",
            ["--input", ring512 + ".bel", "--loffset", "0", "--impl_type", str(impl)] + graph_common)
    small_pc = ["--memalloc", "6", "--n_elems", "65536", "--threads", "64", "-p", "4096", "-M", "4194304", "-d",
                "128", "-q", "4"]
    row("reduction_impl3", "reduction", "optane", ["--input_a", p64k, "-A", "0", "--impl_type", "3"] + small_pc)
    row("scan_impl3", "scan", "optane", ["--input_a", p64k, "-A", "0", "--impl_type", "3"] + small_pc)
    row("vectoradd_impl3", "vectoradd", "optane",
        ["--input_a", p64k, "--input_b", p64k, "-A", "0", "-B", "1048576", "--impl_type", "3"] + small_pc)
    row("pattern_random_warp_pc_impl7", "pattern", "optane",
        ["--input_a", p64k, "--memalloc", "6", "--n_elems", "65536", "--threads", "128", "--impl_type", "7", "-p",
         "4096", "-M", "1048576", "-d", "128", "-q", "4"])
    rw = inputs.rw_pattern(make=False)
    for access, tag in ((1, "write"), (0, "read")):
        row(f"readwrite_{tag}", "readwrite", "optane",
            ["-f", rw, "-l", "4096", "-o", str(access), "-p", "8", "-P", "4096", "-t", "64", "-b", "64", "-q", "4",
             "-d", "128"])
    return rows


PATTERN_IOPS = (797566000.672973, 49799391758.371330, 50451116401.548798, 50334868706.078766, 49989322239.155258,
                49610899066.537041, 50257667401.372787, 50373558369.068062, 50373558369.068062, 50027482318.761513,
                50296238429.055405)
# Result lines of the artifact logs (nvm_*.log), numbers verbatim.
ARTIFACT_OUTPUT = {
    "nvm_block_bench_1_intel.log": "Elapsed Time: 53459.9\tNumber of Ops: 262144\nOps/sec: 4.90356e+06",
    "nvm_block_bench_1_sam.log": "Elapsed Time: 328288\tNumber of Ops: 262144\nOps/sec: 798519",
    "nvm_block_bench_2_sam.log": "Elapsed Time: 172061\tNumber of Ops: 262144\nOps/sec: 1.52355e+06",
    "nvm_array_bench_1_intel.log": "#READ IOs: 16384\nElapsed Time: 3572.74\tNumber of Read Ops: 1048576",
    "nvm_array_bench_1_sam.log": "#READ IOs: 262144\nElapsed Time: 525437\tNumber of Read Ops: 134217728",
    "nvm_array_bench_2_sam.log": "#READ IOs: 262144\nElapsed Time: 385223\tNumber of Read Ops: 134217728",
    "nvm_cache_bench.log": ("#READ IOs: 32768\nItr:0 type: 0 Elapsed Time: 21351.4\tNumber of Read Ops: 16777216\n"
                            "#READ IOs: 0\nItr:1 type: 0 Elapsed Time: 738.304\tNumber of Read Ops: 16777216"),
    "nvm_pattern_bench.log": "\n".join(f"#READ IOs: {131072 if k == 0 else 0}\nP:{k} ios: 67108864 \t IOPs: {x:f}"
                                       for k, x in enumerate(PATTERN_IOPS)),
    "nvm_bfs_bench_1_intel.log": ("run   0: src   13229860, iteration  15, time 11719.943359 ms\n#READ IOs: 16634480\n"
                                  "run   1: src   13229860, iteration  15, time 11738.077148 ms\n#READ IOs: 16632603"),
    "nvm_cc_bench_1_intel.log": ("total cc iterations: 4\ntotal components: 71164263\ntotal time: 10821.237305 ms\n"
                                 "#READ IOs: 16524764\ntotal cc iterations: 4\ntotal components: 71164263\n"
                                 "total time: 10806.666992 ms\n#READ IOs: 16502729"),
}


def artifact_rows():
    """The BaM artifact logs' commands, with their results as references."""
    rows = []

    def row(name, bench, ssd, args, log, note=""):
        rows.append({"group": "artifact", "name": name, "bench": bench, "ssd": ssd, "args": args, "ref": None,
                     "kind": "artifact", "artifact_log": log, "artifact": parse_output(bench, ARTIFACT_OUTPUT[log]),
                     "note": note})

    block = ["--blk_size=64", "--reqs=1", "--pages=262144", "--queue_depth=1024", "--num_blks=2097152", "--gpu=0",
             "--num_queues=128", "--random=true", "--threads=262144"]
    row("artifact_block_1_intel", "block", "optane", block + ["--page_size=512", "--n_ctrls=1", "-S", "1"],
        "nvm_block_bench_1_intel.log")
    row("artifact_block_1_sam", "block", "samsung980", block + ["--page_size=4096", "--n_ctrls=1"],
        "nvm_block_bench_1_sam.log")
    row("artifact_block_2_sam", "block", "samsung980", block + ["--page_size=4096", "--n_ctrls=2"],
        "nvm_block_bench_2_sam.log")
    array = ["--blk_size=64", "--reqs=1", "--pages=1048576", "--queue_depth=1024", "--gpu=0", "--num_queues=128",
             "--random=false"]
    row("artifact_array_1_intel", "array", "optane", array + ["--threads=1048576", "--page_size=512", "--n_ctrls=1",
                                                              "-S", "1"], "nvm_array_bench_1_intel.log")
    row("artifact_array_1_sam", "array", "samsung980", array + ["--threads=134217728", "--page_size=4096",
                                                                "--n_ctrls=1"], "nvm_array_bench_1_sam.log")
    row("artifact_array_2_sam", "array", "samsung980", array + ["--threads=134217728", "--page_size=4096",
                                                                "--n_ctrls=2"], "nvm_array_bench_2_sam.log")
    row("artifact_cache", "cache", "optane",
        ["-k", "1", "-p", "2097152", "-P", "4096", "-n", "1", "-t", "1048576", "-b", "64", "-d", "1024", "-q", "135",
         "-T", "1", "-e", "8589934592", "--gpu=0", "-r", "0"], "nvm_cache_bench.log")
    gap = os.path.join(inputs.PUBLIC, "GAP-kron", "GAP-kron.bel")
    moliere = os.path.join(inputs.PUBLIC, "MOLIERE_2016", "MOLIERE_2016.bel")
    row("artifact_pattern", "pattern", "optane",
        [f"--input_a={gap}", "--memalloc=6", "--threads=4194304", "--n_elems=137438953472", "--impl_type=3",
         "--blk_size=128", "--queue_depth=1024", "--num_queues=135", "--page_size=4096", "--n_ctrls=1"],
        "nvm_pattern_bench.log",
        note="payload: pattern data, not GAP-kron (with --memalloc=6 BaM reads only the input's 16-byte header)")
    row("artifact_bfs_1_intel", "bfs", "optane",
        ["-f", moliere, "-l", "240518168576", "--impl_type", "20", "--memalloc", "6", "--src", "13229860", "--n_ctrls",
         "1", "-p", "4096", "--gpu", "0", "--threads", "128", "-C", "8", "-M", str(8 * GIB), "-S", "1"],
        "nvm_bfs_bench_1_intel.log")
    row("artifact_cc_1_intel", "cc", "optane",
        ["-f", gap, "-l", "0", "--impl_type", "20", "--memalloc", "6", "--src", "58720242", "--n_ctrls", "1", "-p",
         "4096", "--gpu", "0", "--threads", "128", "-M", str(8 * GIB), "-P", "128", "-C", "8", "-S", "1"],
        "nvm_cc_bench_1_intel.log")
    return rows


def custom_rows(path):
    """Rows of a JSON-lines file, one {"name", "bench", "ssd", "args"[, "env", "kind"]} per line
    ('#' lines are comments): BaM programs with arguments of our own, e.g. SSD-count sweeps.
    "env" holds GPU_UBENCH_* variables of that row only, e.g. a faster SSD envelope."""
    rows = []
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        r = json.loads(line)
        missing = [k for k in ("name", "bench", "ssd", "args") if k not in r]
        if missing:
            raise SystemExit(f"{path}:{n}: custom row without {missing}")
        bad = [k for k in r.get("env", {}) if not k.startswith("GPU_UBENCH_")]
        if bad:
            raise SystemExit(f"{path}:{n}: env may only set GPU_UBENCH_* variables, not {bad}")
        rows.append({"group": "custom", "ref": None, "kind": "functional", **r})
    return rows


def select(only=None, names=None, make=True, extra=None):
    """Rows of a group (suite, artifact, custom from EXTRA, or all of them),
    filtered by comma-separated name substrings; with MAKE the inputs these
    rows need are created."""
    rows = (suite_rows() if only in (None, "suite") else []) + (artifact_rows() if only in (None, "artifact") else [])
    if extra:
        rows += custom_rows(extra) if only in (None, "custom") else []
    elif only == "custom":
        raise SystemExit("--only custom needs --extra-rows FILE")
    if names:
        keys = [k for k in names.split(",") if k]
        rows = [r for r in rows if any(k in r["name"] for k in keys)]
    if make:
        inputs.make([f for r in rows for f in plan(r)["pending"] + ([r["ref"]] if r.get("ref") else [])
                     if not os.path.exists(f)])
    return rows


def binary(bench, build=BUILD, overrides=None):
    """The program of BENCH: an override (--binary BENCH=PATH), else BUILD/bam/BENCH."""
    path = (overrides or {}).get(bench) or os.path.join(build, "bam", bench)
    return os.path.abspath(path if os.path.isabs(path) else os.path.join(ROOT, path))


def row_env(row, p, *, emu_sms=2, lat_model=None, backing="gpu", report=None, image=None, image_save=None):
    """GPU_UBENCH_* variables of a row's program (run_bam_suite.py and profile.py)."""
    env = {"GPU_UBENCH_SSD_PROFILE": row["ssd"],
           "GPU_UBENCH_SSD_QUEUES": "1024",  # grant what --num_queues asks (the simulator's GIDS_QUEUE_PAIRS_PER_SSD)
           "GPU_UBENCH_SSD_DATA": p["data"], "GPU_UBENCH_EMU_SMS": str(emu_sms)}
    if lat_model:
        env["GPU_UBENCH_SSD_LAT_MODEL"] = lat_model
    if backing and backing != "gpu":
        env["GPU_UBENCH_SSD_BACKING"] = backing
    if report:
        env["GPU_UBENCH_REPORT"] = report
    if p["data"] == "copy":
        env["GPU_UBENCH_SSD_IMAGE"] = image or image_spec(p["segs"])
    if image_save:
        env["GPU_UBENCH_SSD_IMAGE_SAVE"] = image_save
    env.update(row.get("env") or {})  # a custom row's own envelope
    return env
