"""Collect what this folder's simulator tables are made of.
usage: collect_sim.py <repository root> <hit_probe run folder> <artifact run folder>

Writes
  ../a100_october/cache_hit_pass.csv  the A100's second-iteration times of BaM's cache command (statistics off, GPU 2,
                                      2026-10-09), from the bundled gpu_emulator/docs/data/a100_20261009/*/rows.jsonl
  ../sim/cache_hit_pass.csv           the same command in the simulator: cycles of its two launches and the L1 sectors
                                      of the second one (the all-hit pass) by kind
  ../sim/probe_cycles.csv             local_probe in the simulator: cycles of every launch
  ../sim/runs.json                    each run's runtime, program, config, options and command line
  ../sim/artifact_runs.csv            SSD-bound runs of BaM's artifact commands (the campaign's GPU 2 emulator profile 'emu',
                                      or no emulator 'phys') before and after, and with each new option alone

The run folders are not in the repository. Every run used one frozen copy of the bam_a100 campaign profile, ../sim/profile.config
(sha256 60b0619b..., the canonical A100 config of the commit before this change + vm/ampere_a100 + the campaign's
options), the cache and probe runs with no SSD emulator on the GPU and a near-instant SSD, plus the options listed in
runs.json.
  before  this change's simulator source built from the main checkout, the new options off, the default sm_90 build of
          cache (cache/main_off_t*; probe sim/mainoffprobe_t*, mainoffnone_t*, mainoff_all_t*). cache/repo_t6912 is the
          runtime of the commit before, and runs/cache_full_fast_nostats_phys that runtime on BaM's artifact command
          (-p 2097152)
  after   the same source with -gpgpu_l1_store_interval 2.05, -gpgpu_cctl_ivall_keep_local 1, -gpgpu_local_mem_map 0,
          and cache built with SIM_SM80_READ_APPS=cache, whose sidecar turns load hoisting off. cache/wt3_t* and
          sim/wt3probe_t* ran on a build of the source in a second checkout (the binary's path strings differ);
          cache/main_on_t6912, cache/main_on_p2m_t1048576 (BaM's artifact command), sim/mainonnone_t* and
          sim/mainon_all_t* on the main checkout's build
The artifact runs (runs/<case>_<variant>[_<tag>]) keep their own SSD profiles; 'before' ran on the runtime of
0815f0a1 or 880604ad (the same model for these programs), 'after' on the main checkout's build.
A probe process's first launch carries a cold start (page walks, first fills: about 2,000 cycles), so the probe rows
keep each launch's place in its process (launch 0 is the first) and its repetition."""
import csv, json, re, statistics as st, sys
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent
ROOT, HIT, ART = (Path(p).resolve() for p in sys.argv[1:4])
FIXED = "-gpgpu_nvme_post_ns 0"                      # the launchers' own options end here; what follows is the model's
STATS = {"local_read_sectors": "[LOCAL_ACC_R][TOTAL_ACCESS]", "local_read_hits": "[LOCAL_ACC_R][HIT]",
         "local_write_sectors": "[LOCAL_ACC_W][TOTAL_ACCESS]", "global_read_sectors": "[GLOBAL_ACC_R][TOTAL_ACCESS]"}


def kernels(log):
    """Per launch: its cycles and the L1 totals printed after it (cumulative over the launches so far)."""
    out = []
    for block in re.split(r"(?=kernel_launch_uid = \d+)", log)[1:]:
        cyc = re.search(r"\ngpu_sim_cycle = (\d+)", block)
        if not cyc: continue
        k = {"cycles": int(cyc.group(1))}
        for name, key in STATS.items():
            m = re.search(r"Total_core_cache_stats_breakdown" + re.escape(key) + r" = (\d+)", block)
            k[name] = int(m.group(1)) if m else 0
        out.append(k)
    return out


def record(cell, model, note=""):
    s = json.load(open(cell / "start.json")); e = json.load(open(cell / "exit.json"))
    argv = s["cmd"][s["cmd"].index("--") + 1:] if "--" in s.get("cmd", []) else s["argv"]
    return {"run": cell.name, "model": model, "note": note, "runtime_sha256": s["runtime_sha256"],
            "program": Path(s.get("program", argv[0])).name, "program_sha256": s["program_sha256"],
            "config_sha256": s["config_sha256"], "model_options": s["options"].split(FIXED)[-1].strip(";"),
            "arguments": " ".join(argv[1:]), "returncode": e["returncode"], "wall_s": round(float(e["wall_s"]))}


runs, cache_rows, probe_rows = [], [], []
CACHE = [("main_off_t", "before", ""), ("wt3_t", "after", ""),
         ("repo_t6912", "before", "the runtime of the commit before this change"),
         ("main_on_t6912", "after", "the main checkout's build"),
         ("main_on_p2m_t", "after", "the main checkout's build, BaM's artifact command")]
cells = [(c, model, note) for prefix, model, note in CACHE for c in sorted((HIT / "cache").glob(prefix + "*"))]
cells.append((ART / "runs/cache_full_fast_nostats_phys", "before", "the runtime of the commit before this change, BaM's artifact command"))
for cell, model, note in cells:
    if not (cell / "exit.json").exists(): continue
    r = record(cell, model, note); k = kernels((cell / "stdout.log").read_text(errors="replace"))
    if r["returncode"] != 0 or len(k) != 2: continue
    runs.append(r)
    threads = int(re.search(r"-t (\d+)", r["arguments"]).group(1)); pages = int(re.search(r"-p (\d+)", r["arguments"]).group(1))
    hit = {name: k[1][name] - k[0][name] for name in STATS}
    cache_rows.append({"model": model, "run": cell.name, "threads": threads, "cache_pages": pages,
                       "cold_pass_cycles": k[0]["cycles"], "hit_pass_cycles": k[1]["cycles"], **{"hit_" + n: v for n, v in hit.items()}})
PROBE = [("mainoffprobe_t", "before"), ("mainoffnone_t", "before"), ("mainoff_all_t", "before"),
         ("wt3probe_t", "after"), ("mainonnone_t", "after"), ("mainon_all_t", "after")]
for prefix, model in PROBE:
    for cell in sorted((HIT / "sim").glob(prefix + "*")):
        if not (cell / "exit.json").exists(): continue
        r = record(cell, model); log = (cell / "stdout.log").read_text(errors="replace")
        lines = [l.split(",") for l in log.splitlines() if re.match(r"^[a-z0-9_]+,\d+,\d+,\d+,", l)]
        k = kernels(log)
        if r["returncode"] != 0 or len(k) != len(lines): continue
        runs.append(r)
        probe_rows += [{"model": model, "run": cell.name, "launch": i, "config": c, "threads": int(n), "iters": int(it), "rep": int(rep),
                        "kernel_cycles": x["cycles"]} for i, ((c, n, it, rep, *_), x) in enumerate(zip(lines, k))]

# SSD-bound artifact runs: before, after (all three options), and each option alone
LAUNCHER = ("-gpgpu_max_cycle", "-liveness_message_freq", "-gpgpu_pc_sample_period", "-gpgpu_uarch_trace", "-trace_enabled",
            "-trace_components", "-gpgpu_nvme_emu_resident_ctas 0", "-gpgpu_nvme_fetch_ns 0", "-gpgpu_nvme_post_ns 0")
ARTIFACT = [("array_optane_16384", "emu", "memfix"), ("array_optane_16384", "phys", ""), ("array_optane_full", "emu", ""),
            ("block_smoke", "emu", ""), ("block_optane_t4096", "emu", ""), ("block_optane_t16384", "emu", ""), ("cache_smoke", "emu", "")]
AFTER = {"storepath": "after", "storepath_si": "store interval only", "storepath_kl": "keep local only", "storepath_lm": "stack layout only"}
art_rows = []
for case, variant, tag in ARTIFACT:
    for name, model in [(f"{case}_{variant}" + (f"_{tag}" if tag else ""), "before")] + [(f"{case}_{variant}_{t}", m) for t, m in AFTER.items()]:
        cell = ART / "runs" / name
        if not (cell / "exit.json").exists(): continue
        s = json.load(open(cell / "start.json")); e = json.load(open(cell / "exit.json"))
        log = (cell / "stdout.log").read_text(errors="replace")
        cyc = re.findall(r"kernel_launch_uid = \d+\s*\n(?:.*\n)*?gpu_sim_cycle = (\d+)", log)
        insn = re.findall(r"gpu_tot_sim_insn = (\d+)", log)
        if int(e["returncode"]) != 0 or not cyc: continue
        art_rows.append({"case": case, "variant": variant, "model": model, "run": name, "runtime_sha256": s["runtime_sha256"],
                         "program_sha256": s["program_sha256"], "config_sha256": s["config_sha256"],
                         "model_options": ";".join(o for o in s["options"].split(";") if o and not o.startswith(LAUNCHER)),
                         "kernel_cycles": ";".join(cyc), "instructions": insn[-1] if insn else "", "wall_s": round(float(e["wall_s"]))})

# A100, October: the 6,912-221,184-thread rows are single runs of the sweep; 1,048,576 threads is BaM's artifact command
a100 = []
for folder, names in (("orig_sweep_no_stats", [f"cache_T1_w{w}" for w in (2, 8, 16, 32, 64)]),
                      ("bam_no_stats", ["artifact_cache"]), ("v_bam_nostats_r1", ["artifact_cache"]),
                      ("v_bam_nostats_r2", ["artifact_cache"]), ("v_bam_nostats_r3", ["artifact_cache"])):
    source = f"gpu_emulator/docs/data/a100_20261009/{folder}/rows.jsonl"
    for row in map(json.loads, open(ROOT / source)):
        if row["name"] not in names: continue
        cmd = " ".join(row["cmdline"][1:])
        assert "-T 1" in cmd and row["rc"] == 0 and "GPU-fixture-A" in row["env"]["CUDA_VISIBLE_DEVICES"]
        a100.append({"threads": int(re.search(r"-t (\d+)", cmd).group(1)), "cache_pages": int(re.search(r"-p (\d+)", cmd).group(1)),
                     "cold_pass_us": row["metrics"]["itr0_us"], "hit_pass_us": row["metrics"]["itr1_us"],
                     "run_id": row["run_id"], "row": row["name"], "source": source})


def write(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"{path.relative_to(OUT)}: {len(rows)} rows")


write(OUT / "a100_october/cache_hit_pass.csv", sorted(a100, key=lambda r: (r["threads"], r["run_id"])))
write(OUT / "sim/cache_hit_pass.csv", sorted(cache_rows, key=lambda r: (r["model"] != "before", r["threads"], r["run"])))
write(OUT / "sim/probe_cycles.csv", probe_rows)
write(OUT / "sim/artifact_runs.csv", art_rows)
(OUT / "sim/runs.json").write_text(json.dumps(runs, indent=1) + "\n")
print(f"sim/runs.json: {len(runs)} runs; A100 1,048,576 threads: median {st.median(r['hit_pass_us'] for r in a100 if r['threads'] == 1048576):.1f} us")
