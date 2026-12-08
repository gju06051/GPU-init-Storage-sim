#!/usr/bin/env python3
"""Run GPU I/O software with the simulator playing the SSD.

Example (after bootstrap.py simulator):
  python scripts/run_simulator.py --out results/array -- \
    gpu_emulator/build/sim/simbam/array --threads 64 --blk_size 64 \
    --reqs 1 --pages 64 --queue_depth 16 --page_size 512 --num_elems 4096 \
    --gpu 0 --n_ctrls 1 --num_queues 4 --random false

CUDA event times in these binaries are host wall time. Use the recorded
kernel cycles and configured GPU clock for performance comparisons.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD = ROOT / "AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim"
DEFAULT_CONFIG = ROOT / "AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config"
DEFAULT_IO_CONFIG = ROOT / "AccelSim2-GIDS/gids/configs/io_software/page_read.json"
IO_BIN = ROOT / "gpu_emulator/build/io_software"
NVME_RE = re.compile(r"gids_nvme_device\[(\d+)\] ([^\n]+)")
PROBE = ROOT / "AccelSim2-GIDS/gids/ubench/run_sim_probe.sh"
KERNEL_RE = re.compile(
    r"^kernel_name = ([^\n]*?\S)[ \t]*\n"
    r"kernel_launch_uid = ([\d ]+)[ \t]*\n"
    r"(?:(?!kernel_name = |kernel_launch_uid = )[^\n]*\n)*?"
    r"gpu_sim_cycle = (\d+)",
    re.MULTILINE,
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_io_config(path, mode_override=None):
    cfg = json.loads(path.read_text())
    required = {"software_mode", "workload", "pages", "passes", "cache_pages"}
    if not isinstance(cfg, dict) or not required <= cfg.keys() <= required | {"prefetch_pages"}:
        raise ValueError(f"{path}: expected {sorted(required)} and optional prefetch_pages")
    if cfg["software_mode"] not in ("bam", "agile") or cfg["workload"] != "page_read":
        raise ValueError(f"{path}: expected bam or agile and workload page_read")
    if mode_override:
        cfg["software_mode"] = mode_override
    cfg.setdefault("prefetch_pages", 0)
    for key in ("pages", "passes", "cache_pages", "prefetch_pages"):
        minimum = 0 if key == "prefetch_pages" else 1
        if type(cfg[key]) is not int or not minimum <= cfg[key] <= 0xffffffff:
            raise ValueError(f"{path}: invalid {key}")
    # The upstream AGILE structures use a 32-bit slot byte offset and starting LBA.
    if cfg["software_mode"] == "agile" and (cfg["cache_pages"] > 1 << 20 or cfg["pages"] > 1 << 29):
        raise ValueError(f"{path}: workload exceeds AGILE's addressable cache or SSD range")
    if cfg["prefetch_pages"] >= cfg["pages"]:
        raise ValueError(f"{path}: prefetch_pages must be smaller than pages")
    if cfg["software_mode"] == "bam" and cfg["prefetch_pages"]:
        raise ValueError(f"{path}: prefetch_pages requires AGILE")
    return cfg


def software_command(cfg):
    binary = IO_BIN / cfg["software_mode"] / cfg["workload"]
    if not binary.is_file() or not Path(f"{binary}.build.json").is_file():
        raise ValueError(f"build this workload with scripts/bootstrap.py io-software --software-mode {cfg['software_mode']}")
    return [binary, "--pages", cfg["pages"], "--passes", cfg["passes"],
            "--cache-pages", cfg["cache_pages"], "--prefetch-pages", cfg["prefetch_pages"]]


def inspect_page_reads(log, cfg):
    """Check the device output and recover per-pass deltas from cumulative SSD counters."""
    errors = []
    mode = cfg["software_mode"]
    markers = re.findall(r"^GDIO_SOFTWARE_RESULT ([^\n]*)$", log, re.MULTILINE)
    report = None
    if len(markers) == 1:
        try:
            report = json.loads(markers[0])
        except ValueError:
            pass
    expected = {key: cfg[key] for key in ("pages", "passes", "cache_pages", "prefetch_pages")}
    expected.update(mode=mode, checked_words=32 * cfg["pages"] * cfg["passes"], mismatches=0)
    if report != expected or any(type(report[k]) is not type(expected[k]) for k in expected):
        errors.append("page_read_output_mismatch")

    kernels = list(KERNEL_RE.finditer(log))
    passes = []
    counters = ("reads", "writes", "bytes", "completed", "sq_doorbells", "cq_doorbells")
    previous = dict.fromkeys(counters, 0)
    controller_name = "gd_io_bam" if mode == "bam" else "agile"
    if len(kernels) != cfg["passes"]:
        errors.append("page_read_pass_count")
    for i, kernel in enumerate(kernels):
        stop = kernels[i + 1].start() if i + 1 < len(kernels) else len(log)
        snapshot = NVME_RE.search(log, kernel.end(), stop)
        if not snapshot or mode + "_page_read" not in kernel[1] or int(kernel[3]) == 0:
            errors.append(f"missing_page_read_measurement:{i}")
            break
        fields = dict(re.findall(r"(\w+)=(\S+)", snapshot[2]))
        try:
            cumulative = {key: int(fields[key]) for key in counters}
        except (KeyError, ValueError):
            errors.append(f"invalid_page_read_counters:{i}")
            break
        delta = {key: cumulative[key] - previous[key] for key in counters}
        # Every page is distinct within a pass. At most cache_pages can survive
        # from the previous pass, and both supported caches retain a fitting set.
        minimum_fills = cfg["pages"] if i == 0 else max(0, cfg["pages"] - cfg["cache_pages"])
        if (fields.get("name") != controller_name or min(delta.values()) < 0 or
                delta["writes"] or delta["reads"] != delta["completed"] or
                delta["reads"] < minimum_fills or delta["bytes"] < 4096 * minimum_fills or
                (i > 0 and minimum_fills == 0 and delta["reads"])):
            errors.append(f"unexpected_page_read_io:{i}")
        passes.append({"pass": i, "cycles": int(kernel[3]), **delta})
        previous = cumulative
    return report, passes, errors


def bam_build_profile(program):
    """Return the recorded range-counter mode and optional PTX scheduling override."""
    sidecar = Path(str(program[0]) + ".build.json")
    if not sidecar.is_file():
        return None, None
    record = json.loads(sidecar.read_text())
    settings = record.get("settings", {})
    patches = settings.get("BAM_PATCHES")
    if patches is None:
        patches = record.get("bam_patches_sha256")  # framework workload build
    mode = None
    if patches is not None:
        mode = "off" if any(Path(word).name == "no_stats.patch" for word in patches.split()) else "on"
    hoist = settings.get("SIM_PTX_HOIST_MEM")
    if hoist in (None, ""):
        return mode, None
    if str(hoist) not in ("0", "1"):
        raise ValueError(f"invalid SIM_PTX_HOIST_MEM in {sidecar}: {hoist!r}")
    def option(long, short, default=None):
        value = default
        args = iter(program[1:])
        for arg in args:
            if arg in (long, short):
                value = next(args, None)
            elif arg.startswith(long + "="):
                value = arg.partition("=")[2]
            elif arg.startswith(short) and not arg.startswith("--"):
                value = arg[len(short):]
        return value.strip() if value else ""

    # Older sidecars only set the override for the coalesced BFS implementation.
    access = settings.get("SIM_SPILL_ACCESS", "graph_impl4")
    if access == "sequential_cache":
        # BaM cache defaults to random=1 and type=0. Only its sequential
        # operator[] path runs the model; the bam_ptr path uses different code.
        zero = r"\+?(?:0[xX])?0+"
        active = (re.fullmatch(zero, option("--random", "-r", "1"))
                  and re.fullmatch(zero, option("--type", "-T", "0")))
    elif access == "graph_impl4":
        active = re.fullmatch(r"\+?(?:0[xX])?0*4", option("--impl_type", "-v"))
    else:
        active = False
    if not active:
        return mode, None
    return mode, int(hoist)


def clean_environment(overrides=None):
    # No inherited legacy interception/cost knobs or stale SSD-image settings.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GIDS_", "GPU_UBENCH_"))}
    env.update(GIDS_BACKEND="native", GIDS_ENABLE="0",
               GPU_UBENCH_SSD_PROFILE="optane", GPU_UBENCH_SSD_QUEUES="1024",
               GPU_UBENCH_SSD_DATA="pattern", GPU_UBENCH_SSD_BACKING="gpu")
    for key, value in (overrides or {}).items():
        if not key.startswith("GPU_UBENCH_SSD_"):
            raise ValueError(f"not a device-code SSD setting: {key}")
        env[key] = str(value)
    return env


def inspect_log(text, returncode, storage=True):
    kernels = [{"kernel": n, "uid": u.strip(), "cycles": int(c)}
               for n, u, c in KERNEL_RE.findall(text)]
    controllers = {}
    for cid, fields in NVME_RE.findall(text):
        controllers[cid] = dict(re.findall(r"(\w+)=(\S+)", fields))
    errors = []
    if returncode != 0:
        errors.append(f"process_exit:{returncode}")
    if "GPGPU-Sim: *** exit detected ***" not in text:
        errors.append("missing_simulator_exit")
    if not kernels:
        errors.append("no_kernel_cycles")
    if "break due to reaching the maximum" in text:
        errors.append("simulation_limit_reached")
    if storage and not controllers:
        errors.append("no_device_code_nvme_controller")
    for cid, values in controllers.items():
        try:
            if int(values["reads"]) + int(values["writes"]) != int(values["completed"]):
                errors.append(f"nvme_not_drained:{cid}")
        except (KeyError, ValueError):
            errors.append(f"invalid_nvme_counters:{cid}")
    return kernels, controllers, errors


def run(program, out, *, build=DEFAULT_BUILD, config=DEFAULT_CONFIG,
        timeout=7200, max_cycles=200_000_000, storage=True, ssd_env=None,
        fetch_ns=900, post_ns=1700, io_config=None):
    out, build, config = Path(out).resolve(), Path(build).resolve(), Path(config).resolve()
    program = [str(Path(program[0]).resolve()), *map(str, program[1:])]
    for path in (Path(program[0]), build / "libcudart.so", config):
        if not path.is_file():
            raise ValueError(f"missing input: {path}; see docs/getting-started/README.md")
    if timeout <= 0 or max_cycles <= 0:
        raise ValueError("timeout and max_cycles must be positive")
    if min(fetch_ns, post_ns) < 0:
        raise ValueError("fetch/post turnaround must be nonnegative")
    env = clean_environment(ssd_env)
    counter_mode, hoist = bam_build_profile(program)
    options = [f"-gpgpu_max_cycle {max_cycles}", f"-gpgpu_nvme_fetch_ns {fetch_ns}",
               f"-gpgpu_nvme_post_ns {post_ns}"]
    # Explicit non-default configuration files supply their own PTX schedule.
    if storage and config == DEFAULT_CONFIG and hoist is not None:
        options.append(f"-gpgpu_ptx_hoist_mem {hoist}")
    command = ["bash", str(PROBE), str(build), str(config), str(out),
               "-o", ";".join(options),
               "--", *program]
    record = {"schema_version": 1, "execution": "bam_device_code", "program": program,
              "command": command, "config": str(config), "config_sha256": sha256(config),
              "bam_range_statistics": counter_mode,
              "binary_sha256": sha256(program[0]), "runtime_sha256": sha256(build / "libcudart.so"),
              "ssd_environment": {k: v for k, v in env.items() if k.startswith("GPU_UBENCH_")},
              "max_cycles": max_cycles, "timeout_s": timeout,
              "device_model": "emulator_compatible_functional_dma",
              "fetch_ns": fetch_ns, "post_ns": post_ns,
              "timing_scope": "simulated kernel cycles; CUDA event wall times are not GPU timings",
              "correctness": "not_checked", "status": "RUNNING"}
    if io_config is not None:
        mode = io_config["software_mode"]
        sidecar = json.loads(Path(program[0] + ".build.json").read_text())
        binary_hash = sidecar.get("binary_sha256") if mode == "agile" else sidecar.get("settings", {}).get("BINARY_SHA256")
        if binary_hash != record["binary_sha256"]:
            raise ValueError(f"{mode} binary does not match its build record; rebuild io-software")
        record.update(execution=mode + "_device_code", io_config=io_config, software_build=sidecar)
    out.mkdir(parents=True, exist_ok=False)
    (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    started = time.monotonic()
    with (out / "launcher.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            rc = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            rc = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
    text = (out / "stdout.log").read_text(errors="replace") if (out / "stdout.log").exists() else ""
    kernels, controllers, errors = inspect_log(text, rc, storage)
    record.update(returncode=rc, wall_s=time.monotonic() - started, kernels=kernels,
                  kernel_cycles=sum(k["cycles"] for k in kernels), controllers=controllers,
                  errors=errors, status="FAIL" if errors else "RAN")
    if io_config is not None:
        report, passes, extra_errors = inspect_page_reads(text, io_config)
        errors.extend(extra_errors)
        record.update(verified_output=report, passes=passes, correctness="failed" if errors else "verified",
                      status="FAIL" if errors else "PASS")
    effective = out / "gpgpusim.config"
    record["effective_config_sha256"] = sha256(effective) if effective.is_file() else None
    (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--build", type=Path, default=DEFAULT_BUILD)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--io-config", type=Path, help="GPU I/O software and matched workload JSON")
    p.add_argument("--software-mode", choices=("bam", "agile"), help="select the implementation for the I/O workload")
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--max-cycles", type=int, default=200_000_000)
    p.add_argument("--fetch-ns", type=int, default=900, help="emulator-compatible controller fetch turnaround")
    p.add_argument("--post-ns", type=int, default=1700, help="emulator-compatible completion turnaround")
    p.add_argument("--direct", action="store_true", help="ordinary GPU memory; no NVMe controller required")
    p.add_argument("--ssd-profile", default="optane")
    p.add_argument("--data", choices=("none", "pattern", "copy"), default="pattern")
    p.add_argument("--image", help="SSD image mapping; use absolute paths")
    p.add_argument("--ssd-env", action="append", default=[], metavar="GPU_UBENCH_SSD_NAME=VALUE")
    p.add_argument("program", nargs=argparse.REMAINDER)
    a = p.parse_args()
    program = a.program[1:] if a.program[:1] == ["--"] else a.program
    try:
        ssd = dict(item.split("=", 1) for item in a.ssd_env)
        io_config = None
        if a.io_config or a.software_mode:
            if program or a.direct or a.data != "pattern" or a.image or "GPU_UBENCH_SSD_IMAGE" in ssd:
                p.error("the I/O workload requires its own executable and a PATTERN SSD")
            io_config = load_io_config(a.io_config or DEFAULT_IO_CONFIG, a.software_mode)
            program = software_command(io_config)
        elif not program:
            p.error("select --software-mode, --io-config or a program after --")
        ssd.update(GPU_UBENCH_SSD_PROFILE=a.ssd_profile, GPU_UBENCH_SSD_DATA=a.data)
        if a.image:
            ssd["GPU_UBENCH_SSD_IMAGE"] = a.image
        if a.data == "copy" and not a.image:
            p.error("--data copy requires --image")
        result = run(program, a.out, build=a.build, config=a.config, timeout=a.timeout,
                     max_cycles=a.max_cycles, storage=not a.direct, ssd_env=ssd,
                     fetch_ns=a.fetch_ns, post_ns=a.post_ns, io_config=io_config)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(f"{result['status']}: {a.out / 'result.json'}; kernel_cycles={result['kernel_cycles']}")
    if result["errors"]:
        print(", ".join(result["errors"]))
    return 1 if result["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
