"""summarize.py and compare.py on the committed result directories."""
import csv
import io
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import DATA, ROOT
from ubench import records as R

DIRS = ["queue", "queue_no_stats", "cache", "cache_no_stats", "atomic", "env", "bam", "bam_sum"]


def script(name, *args):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", name), *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def row(text, title, first):
    """The cells of the row starting with FIRST in the text table TITLE."""
    table = text.split(f"## {title}", 1)[1].split("\n## ", 1)[0]
    line = next(l for l in table.splitlines() if l.startswith(first + " "))
    return line.split()


@pytest.mark.parametrize("d", DIRS)
@pytest.mark.parametrize("form", ["text", "md", "csv"])
def test_summarize_every_committed_directory(d, form):
    rc, out, err = script("summarize.py", os.path.join(DATA, d), "--format", form)
    assert rc == 0, err
    assert out.strip()
    if form == "csv":
        list(csv.reader(io.StringIO(out)))


def test_summarize_bam_other_reads_and_verified_verdicts():
    rc, out, _ = script("summarize.py", os.path.join(DATA, "bam_sum"))
    cells = row(out, "BaM programs: emulator", "vectoradd_impl3")
    assert cells[2:6] == ["777", "384", "256", "137"]  # commands, writes, READ IOs, other = 777 - 384 - 256
    assert row(out, "BaM programs: emulator", "block_optane_ssd1_t16384")[4:6] == ["-", "-"]  # BaM counts no READ IOs
    assert row(out, "BaM programs on the emulated SSD", "VERIFIED")[0] == "VERIFIED"
    assert "artifact_bfs_1_intel" in out and "NOT_RUNNABLE" not in out
    assert "11719.943 ms" in out and "71164263 components" in out  # the artifact's bfs and cc references
    assert "C = A + B" in out and "read-back = written file" in out


def test_summarize_flags_and_missing_values():
    rc, out, _ = script("summarize.py", os.path.join(DATA, "queue"))
    cells = row(out, "queue_bench: MIOPS and mean ns per command", "ceiling")
    assert cells[3:5] == ["4096", "32"]  # io and threads as integers
    assert "lag: " in out and "clock: the measured SM clock varies" not in out
    rc, out, _ = script("summarize.py", os.path.join(DATA, "atomic"))
    assert "atomic_probe at the full GPU (6912 warps)" in out and "invalid:" not in out
    rc, out, _ = script("summarize.py", os.path.join(DATA, "env"))
    assert row(out, "env_probe", "NVIDIA")[7:9] == ["12.4", "12.3"]  # CUDA driver API and runtime versions


def test_summarize_errors_and_partial_lines(tmp_path):
    assert script("summarize.py", str(tmp_path / "missing"))[0] == 1
    assert script("summarize.py", str(tmp_path))[0] == 1  # no results there
    shutil.copy(os.path.join(DATA, "cache_no_stats", "cache.jsonl"), tmp_path / "cache.jsonl")
    with open(tmp_path / "cache.jsonl", "a") as f:
        f.write('{"bench": "cache_bench", "config": {"mo')  # a run that died while writing
    rc, out, err = script("summarize.py", str(tmp_path))
    assert rc == 0 and "partial or corrupt line" in err and "page64k" in out


def test_summarize_repeats_as_median_min_max(tmp_path):
    lines = open(os.path.join(DATA, "queue_no_stats", "queue.jsonl")).read().splitlines()
    with open(tmp_path / "queue.jsonl", "w") as f:
        f.write("\n".join(lines[:1] * 3) + "\n")
        changed = json.loads(lines[0])
        changed["result"]["miops"] = .3
        f.write(json.dumps(changed) + "\n")
    rc, out, _ = script("summarize.py", str(tmp_path))
    cells = row(out, "queue_bench: MIOPS and mean ns per command", "ceiling")
    assert cells[9] == "4" and cells[10:12] == ["0.191", "[0.191-0.300]"]


def test_compare_before_and_after():
    rc, out, err = script("compare.py", os.path.join(DATA, "queue"), os.path.join(DATA, "queue_no_stats"))
    assert rc == 0, err
    assert "## queue: 43 configurations (0 only in A, 0 only in B)" in out
    assert "git (records)" in out and "18198d5c08f1" in out and "e74727ec7af8" in out
    rc, out, _ = script("compare.py", os.path.join(DATA, "bam"), os.path.join(DATA, "bam_sum"),
                        "--kind", "bam", "--format", "csv")
    assert rc == 0 and "block_optane_ssd1_t16384" in out
    list(csv.reader(io.StringIO(out)))
    rc, out, _ = script("compare.py", os.path.join(DATA, "profile"), os.path.join(DATA, "profile"), "--markdown")
    assert rc == 0 and "| ncu-range range_cache_miss |" in out


def test_compare_marks_changed_and_mixed_service_envelopes(tmp_path):
    original = json.loads(open(os.path.join(DATA, "queue_no_stats", "queue.jsonl")).readline())
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps(original) + "\n")
    changed = json.loads(json.dumps(original))
    changed["emu"]["write_latency_ns"] = 5000000
    b.write_text(json.dumps(changed) + "\n")
    rc, out, err = script("compare.py", str(a), str(b), "--kind", "queue")
    assert rc == 0, err
    assert "SSD service settings differ" in out and "5000000" in out
    b.write_text(json.dumps(original) + "\n" + json.dumps(changed) + "\n")
    rc, out, err = script("compare.py", str(a), str(b), "--kind", "queue")
    assert rc == 0, err
    assert "mixed SSD service settings: split runs before comparing medians" in out


def test_legacy_records_inherit_read_service_for_writes():
    old = {"emu": {"lat_model": "sum", "lat0_ns": 70000, "lat_ns": 324000,
                   "ps_per_cmd": 1250000, "ps_per_byte": 305}}
    current = {"emu": dict(old["emu"], write_latency_ns=70000, write_ps_per_cmd=1250000, write_ps_per_byte=305)}
    assert R.service_envelope(old) == R.service_envelope(current)


def test_compare_without_common_results():
    rc, out, err = script("compare.py", os.path.join(DATA, "queue_no_stats"), os.path.join(DATA, "cache_no_stats"))
    assert rc == 1 and "no kind of result found in both" in err
    assert "(43 only in A, 0 only in B)" in out and "only B" in out


def test_compare_atomics_across_gpus_at_full_warps(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, sms, thr, full, rate in ((a, 82, 1536, 3936, 1.8), (b, 108, 2048, 6912, 2.7)):
        d.mkdir()
        recs = [{"bench": "env_probe", "device": {"name": "gpu", "sms": sms, "max_threads_per_sm": thr}}]
        (d / "env.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        atoms = [{"bench": "atomic_probe", "target": "same", "op": "red", "lanes_per_warp": 1, "warps": w,
                  "ops_per_ns": rate, "sm_cycles_per_ns": 1.4} for w in (8, full)]
        (d / "atomic.jsonl").write_text("".join(json.dumps(r) + "\n" for r in atoms))
    rc, out, _ = script("compare.py", str(a), str(b), "--kind", "atomic")
    assert rc == 0
    assert row(out, "atomic", "same/red/lanes1/warps full")[1:5] == ["full", "1.8", "2.7", "1.500"]
    assert R.full_warps({"sms": 108, "max_threads_per_sm": 2048}) == 6912


def test_a_jsonl_file_of_program_records(tmp_path):
    """Audit files keep program records under other names: summarize and compare read them too."""
    # A single file with a nonstandard name still carries a real A100 queue record.
    audit = tmp_path / "arbitrary.jsonl"
    record = json.loads(open(os.path.join(DATA, "queue_no_stats", "queue.jsonl")).readline())
    audit.write_text(json.dumps(record) + "\n")
    rc, out, _ = script("summarize.py", str(audit))
    assert rc == 0 and row(out, "queue_bench: MIOPS and mean ns per command", "ceiling")[1] == "raw"
    rc, out, _ = script("compare.py", str(audit), os.path.join(DATA, "queue_no_stats"), "--kind", "queue")
    assert rc == 0 and "only B" in out
    audit.write_text(json.dumps({"diagnostic": "not a program result"}) + "\n")
    assert script("summarize.py", str(audit))[0] == 1


def test_new_bam_records(tmp_path):
    """Rows as run_bam_suite.py now writes them (per-run metrics, checks, VERIFIED/RAN), from the committed logs."""
    from test_bam_output import BENCH, V2
    from ubench.bam import output
    old = {r["name"]: r for r in map(json.loads, open(os.path.join(DATA, "bam_sum", "rows.jsonl")))}
    new = []
    for name, text in V2.items():
        r = dict(old[name], metrics=output.parse_output(BENCH[name], text), run_id="r1", rep=0, errors=[])
        r["verdict"], r["checks"] = ("VERIFIED", [{"check": "x = y", "ok": True, "detail": ""}]) \
            if BENCH[name] in ("bfs", "cc", "vectoradd") else ("RAN", [])
        new.append(r)
    new.append(dict(new[0], rep=1, metrics=dict(new[0]["metrics"], miops=5.0)))
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    rc, out, err = script("summarize.py", str(tmp_path))
    assert rc == 0, err
    assert row(out, "BaM programs on the emulated SSD", "RAN")[:4] == ["RAN", "x2", "block_optane_ssd1_t16384", "2"]
    assert "miops 4.808 [4.616-5]" in out
    assert "2 components, 0.170 ms (2 runs)" in out and "P1-P10 median" in out and "4.268 ms, 50 iterations" in out
    rc, out, err = script("compare.py", os.path.join(DATA, "bam_sum"), str(tmp_path), "--kind", "bam")
    assert rc == 0 and "(0 only in A, 0 only in B)" in out


def test_gpu_pages_label_separates_split_runs():
    from ubench import records as R
    assert R.gpu_pages_label({}) == "2m"  # runs before --gpu-pages: cudaMalloc
    assert R.gpu_pages_label({"gpu_pages": "64k"}) == "64k"
    assert R.gpu_pages_label({"gpu_pages": "2m", "gpu_pages_dma": "2m", "gpu_pages_buffer": "2m"}) == "2m"
    assert R.gpu_pages_label({"gpu_pages": "2m", "gpu_pages_dma": "64k", "gpu_pages_buffer": "2m"}) == \
        "dma=64k,buffer=2m"
    base = {"label": "", "config": {"mode": "row", "api": "bam_ptr", "row": 512, "dist": "uniform"}}
    a = dict(base, config=dict(base["config"], gpu_pages="2m", gpu_pages_dma="64k", gpu_pages_buffer="2m"))
    b = dict(base, config=dict(base["config"], gpu_pages="2m", gpu_pages_dma="2m", gpu_pages_buffer="64k"))
    assert R.cache_key(a) != R.cache_key(b)
