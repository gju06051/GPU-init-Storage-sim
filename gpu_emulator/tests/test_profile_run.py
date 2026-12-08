"""profile.py runs with fake ncu/nsys (no profiler, no GPU): records, reports, extraction, re-extraction."""
import importlib.util
import os
import shutil
import sys

import pytest

import nsight
from conftest import ROOT
from test_runners import build
from ubench import runio

FAKE_NCU = r'''#!PYTHON
import os, subprocess, sys
args = sys.argv[1:]
if "--version" in args:
    print("NVIDIA (R) Nsight Compute Command Line Profiler\nVersion 2024.1.0.0 (build 1)"); sys.exit(0)
if "-i" in args:
    rep = args[args.index("-i") + 1]
    if open(rep).read() == "bad":
        print("==ERROR== cannot read report", file=sys.stderr); sys.exit(1)
    nvtx = lambda n: '"pid ""<default domain>:%s:none:none:none:none:none:none"""' % n
    print('"ID","Kernel Name","NVTX Push/Pop","gpu__time_duration.sum","smsp__inst_executed.sum",'
          '"lts__t_sectors_op_read.sum","device__attribute_display_name"')
    print('"","","","usecond","inst","sector",""')
    print('"0","row_kernel",%s,"2","1,000","100","NVIDIA A100"' % nvtx("bam pass 0"))
    print('"1","row_kernel",%s,"1","500","50","NVIDIA A100"' % nvtx("direct pass 0"))
    sys.exit(0)
rep = args[args.index("--export") + 1]
prog = next(i for i, a in enumerate(args) if os.path.isfile(a) and os.access(a, os.X_OK) and not a.endswith("ncu"))
passes = 2 if args[args.index("--replay-mode") + 1] == "app-range" else 1
for p in range(passes):
    print("==PROF== Connected to process %d (%s)" % (100 + p, args[prog]), flush=True)
    subprocess.run(args[prog:], check=False)
if os.environ.get("FAKE_NCU_FAIL"):
    print("==ERROR== profiling failed"); sys.exit(1)
open(rep, "w").write("bad" if os.environ.get("FAKE_NCU_BAD") else "report")
'''

FAKE_NSYS = r'''#!PYTHON
import os, sqlite3, subprocess, sys
args = sys.argv[1:]
if "--version" in args:
    print("NVIDIA Nsight Systems version 2024.5.1.113-245134619542v0"); sys.exit(0)
if args[:2] == ["profile", "--help"]:
    print("  --gpu-metrics-devices=<ids>  Collect GPU Metrics from specified devices."); sys.exit(0)
if args[:2] == ["profile", "--gpu-metrics-devices=help"]:  # the fake GPUs' buses (conftest.FAKE_GPUS)
    print("Possible --gpu-metrics-devices values are:")
    print("\t0: NVIDIA A100-SXM4-80GB PCI[0000:01:00.0]\n\t1: NVIDIA A100-SXM4-80GB PCI[0000:41:00.0]"); sys.exit(0)
if args[0] == "profile":
    out = args[args.index("-o") + 1]
    assert any(a.startswith("--gpu-metrics-devices=1") for a in args), args
    prog = next(i for i, a in enumerate(args) if os.path.isfile(a) and os.access(a, os.X_OK))
    subprocess.run(args[prog:], check=False)
    open(out + ".nsys-rep", "w").write("report"); sys.exit(0)
if args[0] == "export":
    out = args[args.index("-o") + 1]
    c = sqlite3.connect(out)
    c.executescript("""
        create table StringIds(id integer, value text);
        create table CUPTI_ACTIVITY_KIND_KERNEL(start integer, end integer, shortName integer, gridX integer,
                                                blockX integer, deviceId integer);
        create table NVTX_EVENTS(start integer, end integer, text text, textId integer);
        create table TARGET_INFO_GPU_METRICS(typeId integer, metricId integer, metricName text);
        create table GPU_METRICS(timestamp integer, typeId integer, metricId integer, value real);
        insert into StringIds values (1, 'row_kernel'), (2, 'emulator_kernel');
        insert into CUPTI_ACTIVITY_KIND_KERNEL values (1000000, 5000000, 1, 10, 128, 0), (0, 9000000, 2, 2, 256, 0);
        insert into NVTX_EVENTS values (900000, 5100000, 'bam pass 0', null);
        insert into TARGET_INFO_GPU_METRICS values (1, 1, 'SM Active [Throughput %]');""")
    c.executemany("insert into GPU_METRICS values (?, 1, 1, 50.0)", [(t,) for t in range(0, 9000000, 100000)])
    c.commit()
'''


def load_profile():
    spec = importlib.util.spec_from_file_location("ub_profile_py", os.path.join(ROOT, "profiling", "profile.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tools(tmp_path, monkeypatch):
    d = tmp_path / "tools"
    d.mkdir()
    for name, src in (("ncu", FAKE_NCU), ("nsys", FAKE_NSYS)):
        (d / name).write_text(src.replace("#!PYTHON", "#!" + sys.executable))
        (d / name).chmod(0o755)
        monkeypatch.setenv(name.upper(), str(d / name))
    monkeypatch.setattr(nsight, "find_tools", lambda name: [(nsight.tool_version(str(d / name)), str(d / name))])
    return d


def profile(monkeypatch, *argv):
    """profile.main() with ARGV: its exit code (0 when it returns)."""
    prof = load_profile()
    monkeypatch.setattr(sys, "argv", ["profile.py", *argv])
    try:
        prof.main()
    except SystemExit as e:
        return e.code, prof
    return 0, prof


def test_profile_runs(fake_smi, tools, tmp_path, monkeypatch, capsys):
    b, out = build(tmp_path), str(tmp_path / "prof")
    common = ["--gpu", "1", "--build", b, "--out", out]
    code, prof = profile(monkeypatch, "ncu", *common, "--name", "hit_row", "--", "cache_bench", "--mode=row",
                         "--dist=uniform")
    assert code == 0
    code, _ = profile(monkeypatch, "range", *common, "--append", "--emu-sms", "3", "--", "queue_bench", "--threads=0")
    assert code == 0
    code, _ = profile(monkeypatch, "range", *common, "--append", "--name", "range_block", "--", "bam/block", "-S", "1")
    assert code == 0
    code, _ = profile(monkeypatch, "nsys", *common, "--append", "--", "cache_bench", "--mode=row", "--dist=zipf")
    assert code == 0
    recs = {r["name"]: r for r in load(out)}
    hit = recs["hit_row"]
    assert hit["report"] == "hit_row.ncu-rep" and hit["log"] == "hit_row.log" and hit["tool_errors"] == []
    assert hit["rows"][0]["metrics"]["gpu__time_duration.sum"] == 2000.0  # usecond -> nanosecond
    assert hit["rows"][0]["metrics"]["smsp__inst_executed.sum"] == 1000.0 and hit["units"]["gpu__time_duration.sum"] \
        == "nsecond"
    assert hit["rows"][0]["attrs"]["device__attribute_display_name"] == "NVIDIA A100"
    assert hit["program"]["bench"] == "cache_bench" and hit["run_id"] and hit["gpu_state"]["after"]["sm_mhz"] == 1410
    q = recs["queue_bench"]
    assert q["command"][-3:] == ["--threads=0", "--emu-sms=3", "--profile-range=run"]
    assert q["program"]["emu"]["emu_ctas"] == 3 and "emu_reports" not in q
    blk = recs["range_block"]
    assert blk["bam_output"]["app_runs"] == 2 and blk["bam_output"]["miops"] == 0.1  # the last application run
    assert len(blk["emu_reports"]) == 1 and blk["emu_report"] == "range_block.emu.jsonl"
    assert blk["env"]["GPU_UBENCH_PROFILE_RANGE"] == "run"
    ns = recs["cache_bench"]
    assert ns["summary"]["kernels"]["row_kernel"]["count"] == 1 and ns["summary"]["sanity"]["ok"]
    assert any("--gpu-metrics-devices=1" == a for a in ns["command"])
    assert len(load(out, "manifest.jsonl")) == 4
    text = capsys.readouterr().out
    assert "Nsight Compute, app-range" in text and "nsys cache_bench" in text

    # a copied run directory re-extracts through the relative report paths, atomically
    moved = str(tmp_path / "moved")
    shutil.copytree(out, moved)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    code, prof = profile(monkeypatch, "summarize", moved, "--reextract", "--format", "md")
    assert code == 0 and "### Nsight Compute, hit path" in capsys.readouterr().out
    assert load(moved)[0]["rows"][0]["metrics"]["gpu__time_duration.sum"] == 2000.0
    assert not [f for f in os.listdir(moved) if ".tmp" in f]


def test_profile_failures_are_recorded(fake_smi, tools, tmp_path, monkeypatch):
    b, out = build(tmp_path), str(tmp_path / "prof")
    monkeypatch.setenv("FAKE_NCU_BAD", "1")
    code, _ = profile(monkeypatch, "ncu", "--gpu", "1", "--build", b, "--out", out, "--", "cache_bench",
                      "--mode=row", "--dist=uniform")
    assert code == 1
    rec = load(out)[0]
    assert rec["extract_error"].startswith("RuntimeError: ncu -i") and rec["rows"] == []
    monkeypatch.delenv("FAKE_NCU_BAD")
    monkeypatch.setenv("FAKE_NCU_FAIL", "1")
    code, _ = profile(monkeypatch, "ncu", "--gpu", "1", "--build", b, "--out", out, "--append", "--", "cache_bench",
                      "--mode=row", "--dist=uniform")
    assert code == 1
    rec = load(out)[-1]
    assert rec["report"] is None and rec["rc"] == 1  # the bad report of the first run was deleted, not attached
    notes = [m["note"] for m in load(out, "manifest.jsonl")]
    assert notes[0].startswith("RuntimeError") and notes[1] == "rc=1"


def load(d, name="profile.jsonl"):
    return runio.load_jsonl(os.path.join(d, name))
