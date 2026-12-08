"""Offline tests of the gpu_emulator Python tooling: no GPU, no profiler, no
build; committed data under docs/data and a fake nvidia-smi.

    cd gpu_emulator && python3 -m pytest tests -q
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "data", "a100_20261009")
for p in (ROOT, os.path.join(ROOT, "profiling")):
    if p not in sys.path:
        sys.path.insert(0, p)

# nvidia-smi as the tests see it: two A100s, index 1 on bus 41:00.0.
FAKE_GPUS = [("0", "GPU-aaaaaaaa-0000-0000-0000-000000000000", "00000000:01:00.0"),
             ("1", "GPU-bbbbbbbb-1111-1111-1111-111111111111", "00000000:41:00.0")]
FAKE_SMI = r'''#!PYTHON
"""Fake nvidia-smi for the tests: --query-gpu, --query-compute-apps, -q, topo, -lgc/-rgc."""
import os, sys
GPUS = GPUS_LIST
args = sys.argv[1:]
target = args[args.index("-i") + 1] if "-i" in args else None
def match(g):
    if target is None:
        return True
    t = target.lower()
    return t in (g[0], g[1].lower()) or g[2].lower().endswith(t[-7:])
if "-lgc" in args or "-rgc" in args:
    print("Insufficient Permissions", file=sys.stderr); sys.exit(4)
if "-q" in args:
    print("Driver Version : 535.104.05\nCUDA Version : 12.2\nGPU " + GPUS[1][2] + "\n    Clocks\n"); sys.exit(0)
if "topo" in args:
    print("GPU0 X"); sys.exit(0)
if any(a.startswith("--query-compute-apps") for a in args):
    for line in os.environ.get("FAKE_SMI_APPS", "").split(";"):
        if line:
            print(line)
    sys.exit(0)
q = next(a for a in args if a.startswith("--query-gpu=")).split("=", 1)[1].split(",")
vals = {"name": "NVIDIA A100-SXM4-80GB", "memory.total": "81920", "memory.free": "81000",
        "memory.used": os.environ.get("FAKE_SMI_USED", "4"), "driver_version": "535.104.05", "clocks.sm": "1410",
        "clocks.mem": "1593", "clocks_throttle_reasons.active": "0x0000000000000000", "power.draw": "61.2",
        "temperature.gpu": "33", "pstate": "P0", "mig.mode.current": "Disabled"}
for g in GPUS:
    if match(g):
        row = {"index": g[0], "uuid": g[1], "pci.bus_id": g[2], **vals}
        print(", ".join(row[f] for f in q))
'''


@pytest.fixture
def fake_smi(tmp_path, monkeypatch):
    """A fake nvidia-smi first on PATH (for subprocesses and ubench.gpu)."""
    d = tmp_path / "fakebin"
    d.mkdir()
    exe = d / "nvidia-smi"
    exe.write_text(FAKE_SMI.replace("#!PYTHON", "#!" + sys.executable).replace("GPUS_LIST", repr(FAKE_GPUS)))
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{d}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return exe
