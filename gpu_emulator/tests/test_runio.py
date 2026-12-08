"""Run directories, commands (process groups, decoding), JSONL files and the session."""
import argparse
import json
import os
import re
import sys
import time

import pytest

from ubench import runio


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def wait_dead(pid, s=5.0):
    end = time.time() + s
    while alive(pid) and time.time() < end:
        time.sleep(0.05)
    return not alive(pid)


def test_timeout_kills_the_whole_process_group(tmp_path):
    pidfile = tmp_path / "pid"
    r = runio.run_cmd(["bash", "-c", f"sleep 60 & echo $! > {pidfile}; echo started; wait"], timeout=1)
    assert r["timed_out"] and r["rc"] != 0 and "started" in r["stdout"]
    assert r["wall_s"] < 10
    assert wait_dead(int(pidfile.read_text()))  # the grandchild, not only bash


def test_children_ignoring_sigterm_get_sigkill(tmp_path):
    # Generous timeouts: it failed once on a machine loaded by ~30 simulator processes.
    pidfile = tmp_path / "pid"
    r = runio.run_cmd(["bash", "-c", f"trap '' TERM; sleep 60 & echo $! > {pidfile}; wait"], timeout=5, grace=0.5)
    assert r["timed_out"] and r["wall_s"] < 20, r
    pid = int(pidfile.read_text())
    assert wait_dead(pid, 15), open(f"/proc/{pid}/stat").read() if os.path.exists(f"/proc/{pid}/stat") else pid


def test_output_is_decoded_with_replacement():
    r = runio.run_cmd([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ok \\xff\\xfe'); "
                                             "sys.stderr.buffer.write(b'\\x80'); sys.exit(3)"])
    assert r["rc"] == 3 and not r["timed_out"] and r["stdout"].startswith("ok ") and "�" in r["stderr"]


def test_missing_program():
    r = runio.run_cmd(["/nonexistent/program"])
    assert r["rc"] == 127 and "cannot run" in r["stderr"]


def test_load_jsonl_skips_partial_lines(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n\n[1, 2]\n{"b": 2}\n{"c": 3, "d"')
    warned = []
    assert runio.load_jsonl(str(p), warn=warned.append) == [{"a": 1}, {"b": 2}]
    assert len(warned) == 2 and ":3:" in warned[0] and ":5:" in warned[1]
    assert runio.load_jsonl(str(tmp_path / "missing.jsonl")) == []


def test_atomic_rewrite(tmp_path):
    p = str(tmp_path / "x.jsonl")
    runio.append_jsonl(p, [{"a": 1}])
    runio.write_jsonl(p, [{"b": 2}, {"c": 3}])
    assert runio.load_jsonl(p) == [{"b": 2}, {"c": 3}]
    runio.write_json(str(tmp_path / "e.json"), {"x": 1})
    assert json.load(open(tmp_path / "e.json")) == {"x": 1}
    assert sorted(os.listdir(tmp_path)) == ["e.json", "x.jsonl"]  # no temporary files left


def test_rundir(tmp_path, monkeypatch):
    monkeypatch.setattr(runio, "RESULTS", str(tmp_path / "results"))
    rd = runio.RunDir(label="smoke", dry_run=True)
    assert rd.path.startswith(str(tmp_path / "results")) and rd.path.endswith("_smoke")
    assert not os.path.exists(tmp_path / "results")  # a dry run creates nothing
    rd = runio.RunDir(label="smoke")
    assert os.path.isdir(rd.path) and len(rd.run_id) == len("20260927_120000_abcd")
    out = tmp_path / "out"
    runio.RunDir(str(out))
    (out / "rows.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit):
        runio.RunDir(str(out))
    with pytest.raises(SystemExit):
        runio.RunDir(str(out), dry_run=True)
    assert runio.RunDir(str(out), append=True).path == str(out)


def test_env_delta_and_shell_line():
    d = runio.env_delta({"A": "1", "B": "x y"}, base={"A": "1", "C": "3"})
    assert d == {"B": "x y", "C": None}
    assert runio.shell_line(["prog", "--x=1"], d) == "env -u C B='x y' prog --x=1"


def args(**kw):
    ns = argparse.Namespace(gpu="1", out=None, append=False, label=None, dry_run=False, timeout=30, force=False,
                            repeat=1, emu_sms=None, lock_clocks=None, require_lock=False, inherit_env=False)
    ns.__dict__.update(kw)
    return ns


PROG = ("import json, os, sys; out = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--out=')][0]; "
        "rec = {'bench': 'queue_bench', 'git': 'g', 'device': {'pci_bus_id': '0000:41:00.0'}, "
        "'result': {'bad_data_words': 0}}; open(out, 'a').write(json.dumps(rec) + '\\n'); print(json.dumps(rec))")


def test_session_dry_run_creates_nothing(fake_smi, tmp_path, capsys):
    s = runio.Session(args(dry_run=True, out=str(tmp_path / "run")), script="t", label="t")
    assert s.run("x", ["prog", "--a=1"], env={"GPU_UBENCH_EMU_SMS": 2}) is None
    assert s.finish() == 0
    assert not os.path.exists(tmp_path / "run")
    out = capsys.readouterr().out
    assert "CUDA_VISIBLE_DEVICES=GPU-bbbbbbbb" in out and "GPU_UBENCH_EMU_SMS=2 prog --a=1" in out


def test_session_records_manifest_and_environment(fake_smi, tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_UBENCH_SSD_LAT_NS", "5000")  # inherited: dropped, with a warning
    out = tmp_path / "run"
    s = runio.Session(args(out=str(out), lock_clocks=1410), script="t", label="t", binaries=[sys.executable])
    env_files = [f for f in os.listdir(out) if f.startswith("environment_")]
    assert env_files == [f"environment_{s.run_id}.json"]  # written at the start
    env = json.load(open(out / env_files[0]))
    assert env["gpu"]["bus_id"] == "00000000:41:00.0" and env["clock_lock"]["ok"] is False
    assert env["inherited_env"]["GPU_UBENCH_SSD_LAT_NS"] == "5000" and "dropped" in env["warnings"][0]
    assert re.fullmatch(r"([0-9a-f]{12,}(-dirty-[0-9a-f]{8})?|archive-[0-9a-f]{16})", env["git"]["source_rev"]) and "end" not in env
    part = str(out / "part.jsonl")
    r = s.run("q", [sys.executable, "-c", PROG, f"--out={part}"], env={"GPU_UBENCH_EMU_SMS": 2})
    assert r["rc"] == 0 and r["gpu_state"]["before"]["sm_mhz"] == 1410
    assert r["env"]["GPU_UBENCH_EMU_SMS"] == "2" and "GPU_UBENCH_SSD_LAT_NS" not in r["env"]
    recs = [s.augment(x, r, 0) for x in runio.load_jsonl(part)]
    s.done(r, ok=True, n_records=len(recs))
    rec = recs[0]
    assert rec["run_id"] == s.run_id and rec["rep"] == 0 and rec["cmd_id"] == "0001"
    assert rec["env"]["CUDA_VISIBLE_DEVICES"].startswith("GPU-bbbb")
    assert any(w.startswith("stale_binary: built from g") for w in rec["warnings"])
    assert not any(w.startswith("wrong_gpu") for w in rec["warnings"])
    bad = s.run("fail", [sys.executable, "-c", "import sys; sys.exit(1)"])
    s.done(bad, ok=False, note="exit 1")
    assert s.finish() == 1
    manifest = runio.load_jsonl(str(out / "manifest.jsonl"))
    assert [m["rc"] for m in manifest] == [0, 1] and manifest[0]["n_records"] == 1
    assert manifest[0]["env"]["GPU_UBENCH_SSD_LAT_NS"] is None  # removed from the child
    assert set(manifest[0]) >= {"run_id", "cmd_id", "cmd", "env", "rc", "timed_out", "wall_s", "stderr_tail",
                                "n_records", "gpu_state_before", "gpu_state_after"}
    env = json.load(open(out / env_files[0]))
    assert env["failures"] == 1 and env["commands"] == 2 and "end" in env
    assert (out / "commands.txt").read_text().count("\n") == 2


def test_session_stops_on_a_busy_gpu(fake_smi, tmp_path, monkeypatch):
    monkeypatch.setattr(runio, "BUSY_WAIT_S", 0)
    monkeypatch.setenv("FAKE_SMI_APPS", "4242, 00000000:41:00.0, other, 900")
    s = runio.Session(args(out=str(tmp_path / "run")), script="t", label="t")
    with pytest.raises(SystemExit, match="GPU busy"):
        s.run("x", ["true"])
    assert s.finish() == 1
    assert runio.load_jsonl(str(tmp_path / "run" / "manifest.jsonl"))[0]["aborted"].startswith("GPU busy")
    forced = runio.Session(args(out=str(tmp_path / "run2"), force=True), script="t", label="t")
    r = forced.run("x", ["true"])
    assert r["forced"] and forced.augment({}, r, 0)["forced"][0].startswith("GPU busy")


def test_a_crash_after_a_command_still_leaves_a_manifest_line(fake_smi, tmp_path):
    s = runio.Session(args(out=str(tmp_path / "run")), script="t", label="t")
    s.run("x", ["true"])  # the runner then fails before done()
    assert s.finish() == 1
    m = runio.load_jsonl(str(tmp_path / "run" / "manifest.jsonl"))
    assert len(m) == 1 and m[0]["ok"] is False and "processing" in m[0]["note"]
