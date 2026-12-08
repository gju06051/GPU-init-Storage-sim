"""run_suite.py and run_bam_suite.py end to end, with fake programs and the fake nvidia-smi."""
import os
import re
import subprocess
import sys

from conftest import ROOT
from ubench import runio

FAKE_PROG = r'''#!PYTHON
"""Stand-in for the gpu_emulator programs and BaM's (tests only): records, BaM output, emulator reports."""
import json, os, sys
name, args = os.path.basename(sys.argv[0]), sys.argv[1:]
opt = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
dev = {"name": "NVIDIA A100-SXM4-80GB", "pci_bus_id": "0000:41:00.0", "sms": 108, "max_threads_per_sm": 2048,
       "driver_version": 12020, "runtime_version": 12030}
emu = {"profile": "optane", "lat_ns": 11000, "latency_ns": 11000, "completed": 100, "write_commands": 0,
       "post_lag_mean_ns": 1000, "emu_ctas": int(opt.get("emu-sms", 2)), "device_miops": 1.0,
       "device_window_ms": 1.0, "inflight": {"mean": 10, "truncated": False, "samples": 10, "zero_frac": 0}}
git = "fake"


def emit(recs):
    for r in recs:
        print(json.dumps(r))
        if "out" in opt:
            with open(opt["out"], "a") as f:
                f.write(json.dumps(r) + "\n")


if name == "env_probe":
    stall = int(os.environ.get("FAKE_STALL_NS", "64"))
    once = os.environ.get("FAKE_STALL_ONCE")  # a stall in the first call only (an isolated GPU pause)
    if once:
        stall = 64 if os.path.exists(once) else 250000
        open(once, "a").close()
    emit([{"bench": "env_probe", "git": git, "device": dev, "eager_module_loading": True,
           "globaltimer": {"min_step_ns": 32, "sm_cycles_per_ns": 1.41}, "stalls": {"max_gap_ns": stall},
           "nanosleep": {"8": {"mean_ns": 800}}, "sm_exclusivity": {"ok": True}}])
    sys.exit(1 if stall > 100000 else 0)  # as the real one: exit 1 on a problem
elif name == "queue_bench":
    emit([{"bench": "queue_bench", "label": opt.get("label", ""), "git": git, "device": dev, "emu": emu,
           "config": {"path": opt.get("path", "raw"), "io": int(opt.get("io", 4096)), "threads": int(opt["threads"]),
                      "queues_per_ctrl": 128, "sq_entries": 1024},
           "result": {"miops": 1.0, "elapsed_ms": 1.2, "bad_data_words": 0, "sm_cycles_per_ns": 1.41}}])
    sys.exit(int(os.environ.get("FAKE_QUEUE_RC", "0")))
elif name == "cache_bench":
    emit([{"bench": "cache_bench", "label": opt.get("label", ""), "git": git, "device": dev, "emu": emu,
           "config": {"mode": opt["mode"], "api": opt.get("api", "seq_read"), "row": 4096, "dist": opt["dist"],
                      "working_set": 1 << 27, "cache": 1 << 28, "page": 4096, "preload": True},
           "result": {"bam_ms_median": 1.0, "direct_ms_median": 0.5, "bam_bad_words": 0, "sm_cycles_per_ns": 1.41}}])
elif name == "atomic_probe":
    emit([{"bench": "atomic_probe", "git": git, "pci_bus_id": "0000:41:00.0", "sm_cycles_per_ns": 1.41,
           "target": "same", "n_targets": 1, "op": op, "lanes_per_warp": 1, "warps": 6912, "ops_per_ns": 2.0,
           "ops_per_ns_per_target": 2.0} for op in ("red", "add")])
elif name == "page_probe" and opt.get("test") == "reach":
    emit([{"bench": "page_probe", "test": "reach", "git": git, "device": dev, "alloc": a, "layout": "range",
           "sm": 0, "label": opt.get("label", ""), "ranges": [16, 17, 1024, 3072],
           "cycles_per_access": [250.0, 258.0, 288.0, 627.0]} for a in opt.get("alloc", "64k").split(",")])
elif name == "page_probe":
    emit([{"bench": "page_probe", "git": git, "device": dev, "alloc": a, "page_size": a if a != "managed" else "2m",
           "delta_s64k": 10.0 if a == "64k" else 0.0, "delta_s2m": 10.0, "delta_s4k": 0.0}
          for a in opt.get("alloc", "2m,64k,managed").split(",")])
else:  # BaM's programs: their output, and auto_emu's emulator report
    report = {"emu": dict(emu, completed=10), "git": git, "device": dev,
              "env": {k: v for k, v in os.environ.items() if k.startswith(("GPU_UBENCH_", "CUDA_"))}}
    if name == "block":
        print("Elapsed Time: 100\tNumber of Ops: 10\tData Size (bytes): 5120\nOps/sec: 100000\tBW")
    elif name == "readwrite":
        inp = args[args.index("-f") + 1]
        data = open(inp, "rb").read()
        if args[args.index("-o") + 1] == "1":  # write the file to the device; the emulator saves the image
            prefix = os.environ["GPU_UBENCH_SSD_IMAGE_SAVE"]
            open(prefix + ".r0", "wb").write(data + bytes(65536 - len(data)))
            report["saved_image"] = f"4096={prefix}.r0:0"
            report["emu"]["write_commands"] = 8
            print("Completed:100%   Time:75.776")
        else:  # read the device (the saved image) back into <input>.nvme, which BaM opens without O_CREAT
            region = os.environ["GPU_UBENCH_SSD_IMAGE"].split("=", 1)[1].rsplit(":", 1)[0]
            with open(inp + ".nvme", "r+b") as f:
                f.write(open(region, "rb").read(len(data)))
            print("Read Completed:100%   Read Time:96.256")
    with open(os.environ["GPU_UBENCH_REPORT"], "a") as f:
        f.write(json.dumps(report) + "\n")
'''


def build(tmp_path):
    b = tmp_path / "build"
    (b / "bam").mkdir(parents=True)
    for n in ("env_probe", "queue_bench", "cache_bench", "atomic_probe", "page_probe", "bam/block", "bam/readwrite"):
        (b / n).write_text(FAKE_PROG.replace("#!PYTHON", "#!" + sys.executable))
        (b / n).chmod(0o755)
    return str(b)


def run(path, *args, **env):
    p = subprocess.run([sys.executable, os.path.join(ROOT, path), *args], capture_output=True, text=True,
                       env=dict(os.environ, **env))
    return p.returncode, p.stdout, p.stderr


def load(d, name):
    return runio.load_jsonl(os.path.join(d, name))


def test_run_suite(fake_smi, tmp_path):
    out, b = str(tmp_path / "run"), build(tmp_path)
    rc, stdout, err = run("scripts/run_suite.py", "smoke", "--build", b, "--out", out, "--gpu", "1", "--repeat", "2")
    assert rc == 0, stdout + err
    queue = load(out, "queue.jsonl")
    assert len(queue) == 12 and [r["rep"] for r in queue] == [0] * 6 + [1] * 6
    r = queue[0]
    assert r["cmd_id"] == "0002" and r["gpu_state"]["before"]["sm_mhz"] == 1410
    assert re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{4}", r["run_id"]) and {x["run_id"] for x in queue} == {r["run_id"]}
    assert r["env"]["CUDA_VISIBLE_DEVICES"].startswith("GPU-bbbb") and r["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert any(w.startswith("stale_binary: built from fake") for w in r["warnings"])
    assert len(load(out, "atomic.jsonl")) == 4 and len(load(out, "env.jsonl")) == 2
    manifest = load(out, "manifest.jsonl")
    assert len(manifest) == 24 and all(m["ok"] for m in manifest) and manifest[0]["name"] == "env/env_probe"
    files = os.listdir(out)
    assert not [f for f in files if f.endswith(".part.jsonl")]
    assert len([f for f in files if f.startswith("environment_")]) == 1 and "commands.txt" in files
    rc, summary, _ = run("scripts/summarize.py", out)
    assert rc == 0 and "atomic_probe at the full GPU (6912 warps)" in summary
    rc, _, err = run("scripts/run_suite.py", "atomic", "--build", b, "--out", out, "--gpu", "1")
    assert rc == 1 and "not empty" in err
    rc, _, err = run("scripts/run_suite.py", "atomic", "--build", b, "--out", out, "--gpu", "1", "--append")
    assert rc == 0 and len({x["run_id"] for x in load(out, "atomic.jsonl")}) == 2  # two runs, told apart


def test_a_failing_program_fails_the_run(fake_smi, tmp_path):
    out = str(tmp_path / "run")
    rc, stdout, _ = run("scripts/run_suite.py", "smoke", "--build", build(tmp_path), "--out", out, "--gpu", "1",
                        FAKE_QUEUE_RC="1")
    assert rc == 1 and "FAILED: exit 1 (data check failed)" in stdout
    bad = [m for m in load(out, "manifest.jsonl") if not m["ok"]]
    assert len(bad) == 6 and all(m["name"] == "queue/queue_bench" and m["rc"] == 1 for m in bad)
    assert len(load(out, "queue.jsonl")) == 6  # the records are kept


def test_env_probe_problems_stop_the_run_unless_forced(fake_smi, tmp_path):
    b = build(tmp_path)
    rc, stdout, err = run("scripts/run_suite.py", "atomic", "--build", b, "--out", str(tmp_path / "a"), "--gpu", "1",
                          FAKE_STALL_NS="250000")
    assert rc == 1 and "env_probe: stalls: GPU stalls up to 250 us" in err
    assert len(load(str(tmp_path / "a"), "env.jsonl")) == 3 and not load(str(tmp_path / "a"), "atomic.jsonl")
    rc, stdout, err = run("scripts/run_suite.py", "atomic", "--build", b, "--out", str(tmp_path / "b"), "--gpu", "1",
                          "--force", FAKE_STALL_NS="250000")
    assert rc == 0
    assert all(r["forced"][0].startswith("env_probe: stalls") for r in load(str(tmp_path / "b"), "atomic.jsonl"))


def test_commands_file(fake_smi, tmp_path):
    b, out = build(tmp_path), str(tmp_path / "c")
    cmds = tmp_path / "cmds.txt"
    cmds.write_text("# an experiment\nqueue queue_bench --path=bam --threads=32 --label=x  # low load\n"
                    "atomic atomic_probe --warps=full\npages page_probe --alloc=2m,64k\n"
                    "reach page_probe --test=reach --alloc=64k --label=z\n"
                    "exp cache_bench --mode=elem --dist=uniform --label=y\n")
    rc, stdout, err = run("scripts/run_suite.py", "commands", "--commands", str(cmds), "--build", b, "--out", out,
                          "--gpu", "1")
    assert rc == 0, stdout + err
    q = load(out, "queue.jsonl")
    assert len(q) == 1 and q[0]["config"]["path"] == "bam" and q[0]["label"] == "x"
    assert len(load(out, "atomic.jsonl")) == 2
    assert [r["page_size"] for r in load(out, "pages.jsonl")] == ["2m", "64k"]
    # summarize.py finds records in files named after any suite (exp.jsonl)
    rc, stdout, err = run("scripts/summarize.py", out)
    assert rc == 0 and "page_probe: GPU page size" in stdout and "cache_bench (median" in stdout and "\ny " in stdout, \
        stdout + err
    assert "page_probe --test=reach" in stdout and "627.0" in stdout, stdout
    bad = tmp_path / "bad.txt"
    bad.write_text("queue nosuch --x=1\n")
    rc, _, err = run("scripts/run_suite.py", "commands", "--commands", str(bad), "--build", b, "--out",
                     str(tmp_path / "d"), "--gpu", "1")
    assert rc != 0 and "want '<suite> <program>" in err


def test_env_probe_retry_after_an_isolated_pause(fake_smi, tmp_path):
    b, out = build(tmp_path), str(tmp_path / "r")
    rc, stdout, err = run("scripts/run_suite.py", "atomic", "--build", b, "--out", out, "--gpu", "1",
                          FAKE_STALL_ONCE=str(tmp_path / "stalled"))
    assert rc == 0, stdout + err  # the retry passed: the suite did not fail
    manifest = load(out, "manifest.jsonl")
    assert [m["name"] for m in manifest] == ["env/env_probe", "env/env_probe", "atomic/atomic_probe"]
    assert manifest[0]["rc"] == 1 and all(m["ok"] for m in manifest)


def test_run_bam_suite(fake_smi, tmp_path):
    b, out = build(tmp_path), str(tmp_path / "bam")
    rc, stdout, err = run("scripts/run_bam_suite.py", "--rows", "block_optane_ssd1,readwrite", "--build", b, "--out",
                          out, "--gpu", "1", "--lat-model", "sum", "--emu-sms", "3")
    assert rc == 0, stdout + err
    rows = {r["name"]: r for r in load(out, "rows.jsonl")}
    assert [rows[n]["verdict"] for n in ("block_optane_ssd1_t16384", "readwrite_write", "readwrite_read")] == [
        "RAN", "VERIFIED", "VERIFIED"]
    rr = rows["readwrite_read"]
    assert rr["env"]["GPU_UBENCH_SSD_IMAGE"] == f"4096={out}/readwrite_write_image.r0:0"
    assert rr["env"]["GPU_UBENCH_EMU_SMS"] == "3" and rr["lat_model"] == "sum"
    assert rr["binary"] == os.path.join(b, "bam", "readwrite") and len(rr["binary_sha256"]) == 64
    assert rr["checks"][0]["check"] == "read-back = written file" and rr["run_id"] and rr["cmd_id"] == "0003"
    assert rows["readwrite_write"]["emu_total"]["write_commands"] == 8
    assert os.path.exists(os.path.join(out, "rw_pattern_32k.bin.nvme"))  # BaM's output stays in the run directory
    assert len(load(out, "manifest.jsonl")) == 3 and os.path.exists(os.path.join(out, "commands.txt"))
    rc, stdout, _ = run("scripts/run_bam_suite.py", "--rows", "readwrite_read", "--build", b, "--out",
                        str(tmp_path / "alone"), "--gpu", "1")
    assert rc == 0 and load(str(tmp_path / "alone"), "rows.jsonl")[0]["verdict"] == "NOT_RUNNABLE"
