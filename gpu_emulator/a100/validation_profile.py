#!/usr/bin/env python3
"""Profile benchmarks' BaM ports (and the hit probe) on the emulated A100 for the emulator-vs-simulator
validation (docs/a100_results_20261009.md#emulator-vs-simulator-validation), one profiler run per variant:

  ncu    direct mode, every kernel of the warm pass: application replay (one program run per metric pass),
         caches as the program leaves them, NVTX 'direct pass 1/'; profiling/metrics/validation.txt
  range  bam mode, GPU-wide totals over the emulator's life (app-range replay; the emulator included,
         an emulator-only baseline is a separate run); profiling/metrics/validation_range.txt
  nsys   bam or direct mode: per-kernel durations and GPU metrics

The bundles come from an earlier run (run_ubench.py --label L, hit_probe.py --label L), the program and its
options are those runs' (2 passes, 4 KiB pages, 64 MiB cache, 16 queues, QD 1024, 128 threads, Optane,
2 emulator SMs), with --grid-sms. Everything goes through profiling/profile.py into one --out directory.

    a100/validation_profile.py --tool ncu --mode direct --source frameworks --label a100_20261009_v_r1 \\
        --gpu GPU-... --out results/a100_20261009/vprof_fw_direct
"""
import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EMU = os.path.normpath(os.path.join(HERE, ".."))
BENCH = os.path.normpath(os.path.join(EMU, "../benchmarks"))
sys.path.insert(0, os.path.join(BENCH, "bam"))
import bundle  # noqa: E402
import probes  # noqa: E402


def busy(gpu):
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    uuid = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    return [l for l in out.splitlines() if uuid and uuid in l]


def jobs(a):
    """(name, case, variant, mode, bundle dir) of every variant of the source in the run labelled a.label."""
    out = []
    if a.source == "frameworks":
        for case in a.cases or [c for c in bundle.CASES if c != probes.PROBE]:
            runs = sorted(glob.glob(os.path.join(BENCH, "results", case, "ubench", f"*_{a.label}")))
            if not runs:
                print(f"== {case}: no run_ubench.py run labelled {a.label}", flush=True)
                continue
            for variant in bundle.CASES[case]:
                out.append((f"{case}_{variant}_{a.mode}", case, variant, a.mode, os.path.join(runs[-1], f"bundle_{variant}")))
    else:
        runs = sorted(glob.glob(os.path.join(BENCH, "results", probes.PROBE, f"*_{a.label}")))
        if not runs:
            sys.exit(f"no hit_probe.py run labelled {a.label}")
        for variant, cfg in probes.CONFIGS.items():
            if a.mode == "bam" and cfg["sw"]:
                continue  # the software-path variants run in direct mode only
            out.append((f"probe_{variant}_{a.mode}", probes.PROBE, variant, a.mode,
                        os.path.join(runs[-1], "ubench", f"bundle_{variant}")))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, choices=["ncu", "range", "nsys"])
    ap.add_argument("--mode", required=True, choices=["bam", "direct"])
    ap.add_argument("--source", default="frameworks", choices=["frameworks", "hitprobe"])
    ap.add_argument("--label", required=True, help="the run_ubench.py / hit_probe.py run whose bundles to use")
    ap.add_argument("--cases", nargs="*", default=[])
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid-sms", type=int, default=106)
    ap.add_argument("--clock", default="none")
    ap.add_argument("--binary", default=os.path.join(BENCH, "build/ubench/bam_workloads"))
    ap.add_argument("--metrics", default=None, help="default: validation (ncu) or validation_range (range)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per profiler run")
    a = ap.parse_args()
    if a.tool == "ncu" and a.mode == "bam":
        sys.exit("ncu kernel/application replay cannot run beside the persistent emulator kernel: use --tool range")
    work = os.path.join(a.out, "program_out")
    os.makedirs(work, exist_ok=True)
    failed = 0
    for name, case, variant, mode, bdir in jobs(a):
        if not os.path.isdir(bdir):
            print(f"== {name}: no bundle {bdir}", flush=True)
            failed += 1
            continue
        others = busy(a.gpu)
        if others:
            print("another process on the GPU: stopped", *others, sep="\n", flush=True)
            sys.exit(3)
        prog = [os.path.abspath(a.binary), f"--bundle={bdir}", f"--out={work}", f"--mode={mode}", "--passes=2",
                "--page=4096", f"--cache={64 << 20}", "--queues=16", "--qdepth=1024", "--block=128", "--timeout=600",
                f"--grid-sms={a.grid_sms}"]
        if mode == "bam":
            prog += ["--ssd=optane", "--emu-sms=2", "--emu-series-cap=0"]
        cmd = [sys.executable, os.path.join(EMU, "profiling/profile.py"), a.tool, "--gpu", a.gpu, "--out", a.out,
               "--append", "--name", name, "--clock", a.clock, "--timeout", str(a.timeout)]
        if a.tool == "ncu":
            cmd += ["--metrics", a.metrics or "validation", "--replay", "application", "--cache-control", "none",
                    "--nvtx-include", "direct pass 1/"]
        elif a.tool == "range":
            cmd += ["--metrics", a.metrics or "validation_range"]
        print(f"== {name}", flush=True)
        r = subprocess.run(cmd + ["--"] + prog, cwd=EMU)
        failed += r.returncode != 0
    print(f"{failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
