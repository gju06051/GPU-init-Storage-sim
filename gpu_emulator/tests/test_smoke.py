"""The runners' offline modes as subprocesses, with the fake nvidia-smi."""
import os
import subprocess
import sys

from conftest import ROOT


def run(path, *args, env=None):
    p = subprocess.run([sys.executable, os.path.join(ROOT, path), *args], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout, p.stderr


def test_run_suite_dry_run_creates_nothing(fake_smi, tmp_path):
    out = tmp_path / "run"
    rc, stdout, err = run("scripts/run_suite.py", "smoke", "--dry-run", "--out", str(out), "--gpu", "41:00.0",
                          "--emu-sms", "3")
    assert rc == 0, err
    assert not out.exists()
    lines = [l for l in stdout.splitlines() if l.startswith("+ ")]
    assert len(lines) == 1 + 6 + 4 + 1  # env_probe, queue, cache, atomic
    assert all("CUDA_VISIBLE_DEVICES=GPU-bbbbbbbb" in l and "CUDA_DEVICE_ORDER=PCI_BUS_ID" in l for l in lines)
    assert all("--emu-sms=3" in l for l in lines if "queue_bench" in l or "cache_bench" in l)
    assert not any("--emu-sms" in l for l in lines if "atomic_probe" in l)


def test_ncu_cache_is_retired():
    rc, _, err = run("scripts/run_suite.py", "ncu-cache")
    assert rc != 0 and "profile.py suite hit" in err


def test_run_bam_suite_list_and_dry_run(fake_smi, tmp_path):
    rc, out, err = run("scripts/run_bam_suite.py", "--list")
    assert rc == 0, err
    assert out.count("\nsuite ") + out.startswith("suite") >= 29 and "artifact_cc_1_intel" in out
    rc, out, _ = run("scripts/run_bam_suite.py", "--list", "--rows", "readwrite_read")
    assert "NOT RUNNABLE: needs readwrite_write in the same run" in out
    rc, out, err = run("scripts/run_bam_suite.py", "--dry-run", "--rows", "readwrite", "--out", str(tmp_path / "r"),
                       "--lat-model", "sum", "--backing", "host", "--binary", "readwrite=build/bam/readwrite")
    assert rc == 0, err and not (tmp_path / "r").exists()
    cmds = [l for l in out.splitlines() if l.startswith("+ ")]
    assert len(cmds) == 2
    assert all(f"-f {tmp_path / 'r'}/rw_pattern_32k.bin" in c for c in cmds)  # .nvme output in the run directory
    assert all("GPU_UBENCH_SSD_LAT_MODEL=sum" in c and "GPU_UBENCH_SSD_BACKING=host" in c for c in cmds)
    rc, out, _ = run("scripts/run_bam_suite.py", "--dry-run", "--rows", "readwrite_read")
    assert rc == 0 and "NOT_RUNNABLE readwrite_read" in out and "readwrite_write that passed" in out


def test_inherited_variables_are_dropped(fake_smi, tmp_path):
    env = dict(os.environ, GPU_UBENCH_SSD_LAT_NS="1234")
    rc, out, err = run("scripts/run_bam_suite.py", "--dry-run", "--rows", "block_optane", env=env)
    assert rc == 0 and "GPU_UBENCH_SSD_LAT_NS would be dropped" in err
    assert "env -u GPU_UBENCH_SSD_LAT_NS" in out
    rc, out, err = run("scripts/run_bam_suite.py", "--dry-run", "--rows", "block_optane", "--inherit-env", env=env)
    assert rc == 0 and "-u GPU_UBENCH_SSD_LAT_NS" not in out


def test_profile_help():
    rc, out, _ = run("profiling/profile.py", "--help")
    assert rc == 0 and "summarize DIR" in out
    rc, out, _ = run("profiling/profile.py", "nsys", "--help")
    assert rc == 0 and "--lock-clocks" in out and "--binary" in out
