"""The GPU check runner must distinguish expected faults from unrelated failures."""
import json
import struct
import subprocess
import sys
from pathlib import Path

from conftest import ROOT
from scripts.check_emulator import outcome


def test_negative_probe_requires_the_specific_error():
    r = {"rc": 2, "timed_out": False, "stdout": "emu: unsupported request error=3 dev=0", "stderr": ""}
    assert outcome(r, "lba", "unused")
    assert not outcome(r, "opcode", "unused")
    assert not outcome(dict(r, timed_out=True), "lba", "unused")
    assert not outcome(dict(r, rc=0), "lba", "unused")
    assert not outcome(dict(r, stdout="", stderr="missing library"), "lba", "unused")


def test_isolation_checks_entire_saved_images(tmp_path):
    prefix = tmp_path / "ssd"
    for dev, val in enumerate((0xaaaaaaaa, 0xbbbbbbbb)):
        Path(f"{prefix}.d{dev}.r0").write_bytes(struct.pack("<Q", val) * 64 + bytes(65536 - 512))
    record = {"bench": "emu_validate", "bad_words": 0,
              "emu": {"n_devices": 2, "completed": 5, "inflight_at_stop": 0, "image_scope": "per_device"}}
    r = {"rc": 0, "timed_out": False, "stdout": json.dumps(record), "stderr": ""}
    assert outcome(r, "isolation", prefix)
    Path(f"{prefix}.d1.r0").write_bytes(Path(f"{prefix}.d0.r0").read_bytes())
    assert not outcome(r, "isolation", prefix)


def test_gpu_check_dry_run(fake_smi, tmp_path):
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, str(Path(ROOT) / "scripts/check_emulator.py"),
                        "--dry-run", "--gpu", "1", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert not out.exists()
    assert r.stdout.count("\n+ ") == 8
