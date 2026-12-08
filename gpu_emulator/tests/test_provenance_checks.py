"""The source revision, environment variables, hashes, and the per-record checks."""
import hashlib
import os
import re
import subprocess

from conftest import DATA, ROOT
from ubench import build, checks, gpu, provenance, records as R, runio


# The bytes the Makefile hashes for a dirty revision (GIT_REV), given PATHS.
DIRTY_PIPELINE = ("{{ git diff HEAD -- {p}; git status --porcelain -- {p}; "
                  "git ls-files -o --exclude-standard -z -- {p} | LC_ALL=C sort -z | xargs -0 -r sha256sum --; }}")


def makefile_rule_rev(root, paths):
    sh = lambda c: subprocess.run(["bash", "-c", c], cwd=root, capture_output=True).stdout
    rev = sh(f"git log -1 --format=%h --abbrev=12 -- {paths}").decode().strip() or "unknown"
    if sh(f"git status --porcelain -- {paths}"):
        rev += "-dirty-" + hashlib.sha256(sh(DIRTY_PIPELINE.format(p=paths))).hexdigest()[:8]
    return rev


def test_source_rev_matches_the_makefile_rule():
    """Recomputed with the shell pipeline the Makefile uses."""
    makefile = open(os.path.join(ROOT, "Makefile")).read()
    assert "from ubench.provenance import source_rev; print(source_rev())" in makefile
    before = provenance.source_rev()
    if provenance.git("rev-parse", "--show-toplevel"):
        rev = makefile_rule_rev(ROOT, " ".join(provenance.SOURCE_PATHS))
        assert rev in (before, provenance.source_rev())
        assert re.fullmatch(r"[0-9a-f]{12,}(-dirty-[0-9a-f]{8})?", rev)
    else:
        assert before == provenance.archive_source_rev()


def test_archive_revision_tracks_source_content(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "SOURCE_PATHS", ("src",))
    monkeypatch.setattr(provenance, "git", lambda *a, **kw: None)
    (tmp_path / "src").mkdir()
    source = tmp_path / "src/kernel.cu"
    source.write_text("first")
    first = provenance.source_rev(tmp_path)
    assert re.fullmatch(r"archive-[0-9a-f]{16}", first)
    assert provenance.source_rev(tmp_path) == first
    source.write_text("changed")
    assert provenance.source_rev(tmp_path) != first


def test_source_rev_tracks_untracked_contents(tmp_path, monkeypatch):
    """Editing an already-untracked source changes the dirty revision; the git
    state lists the content hashes behind it. Python and the Makefile rule agree."""
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.cu").write_text("a\n")
    git("add", ".")
    git("commit", "-qm", "a")
    monkeypatch.setattr(provenance, "SOURCE_PATHS", ("src",))
    clean = provenance.source_rev(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{12}", clean)
    (tmp_path / "src/new.cu").write_text("x\n")
    first = provenance.source_rev(tmp_path)
    (tmp_path / "src/new.cu").write_text("y\n")
    second = provenance.source_rev(tmp_path)
    assert first.startswith(clean + "-dirty-") and second.startswith(clean + "-dirty-") and first != second
    assert second == makefile_rule_rev(tmp_path, "src")
    state = provenance.git_state(tmp_path)
    assert state["untracked_sources"] == [{"path": "src/new.cu", "sha256": hashlib.sha256(b"y\n").hexdigest()}]
    (tmp_path / "src/a.cu").write_text("b\n")
    assert provenance.git_state(tmp_path)["modified_sources"] == [
        {"path": "src/a.cu", "sha256": hashlib.sha256(b"b\n").hexdigest()}]
    assert provenance.source_rev(tmp_path) == makefile_rule_rev(tmp_path, "src")


def test_ub_env_and_hashes(tmp_path):
    env = {"GPU_UBENCH_X": "1", "CUDA_VISIBLE_DEVICES": "GPU-1", "PATH": "/bin", "CUDAX": "no"}
    assert provenance.ub_env(env) == {"CUDA_VISIBLE_DEVICES": "GPU-1", "GPU_UBENCH_X": "1"}
    f = tmp_path / "f"
    f.write_bytes(b"abc")
    assert provenance.sha256_file(str(f)) == hashlib.sha256(b"abc").hexdigest()
    assert provenance.sha256_file(str(f), limit=2) is None
    assert provenance.file_info(str(tmp_path / "missing")) == {"missing": True}


def test_capture_records_settings_for_external_binary(fake_smi, tmp_path):
    binary = tmp_path / "override" / "cache"
    binary.parent.mkdir()
    binary.write_bytes(b"fake binary")
    build.write_config(str(binary) + ".build.json", {"ARCHS": "80", "NVCCFLAGS": "-O2"})
    info, _ = provenance.capture(gpu.resolve_gpu("1"), run_id="test", script="test", argv=[], options={},
                                 binaries=[str(binary)], build=str(tmp_path / "different_build"))
    key = os.path.relpath(binary, ROOT)
    assert info["binary_builds"][key]["settings"] == {"ARCHS": "80", "NVCCFLAGS": "-O2"}
    assert info["binaries"][key] == hashlib.sha256(b"fake binary").hexdigest()


def queue(**kw):
    rec = {"bench": "queue_bench", "git": "abc", "device": {"pci_bus_id": "0000:41:00.0"}, "config": {},
           "emu": {"lat_ns": 11000, "post_lag_mean_ns": 1000, "inflight": {"truncated": False}},
           "result": {"bad_data_words": 0, "sm_overlap_with_emulator": 0}}
    for k, v in kw.items():
        rec[k].update(v) if isinstance(v, dict) else rec.__setitem__(k, v)
    return rec


def codes(rec, ctx=None):
    return [w.split(":", 1)[0] for w in checks.warnings(rec, ctx)]


def test_record_checks():
    assert codes(queue()) == []
    assert codes(queue(result={"bad_data_words": 3})) == ["bad_data"]
    assert codes(queue(result={"warmup_bad_words": 1})) == ["bad_data"]
    assert codes(queue(result={"sm_overlap_with_emulator": 2})) == ["overlap"]
    assert codes(queue(result={"all_threads_resident": True})) == []
    occ = queue(result={"all_threads_resident": False, "workload_resident_threads": 98304, "workload_regs": 80},
                config={"threads": 131072})
    assert codes(occ) == ["occupancy"] and "98304 of 131072" in checks.warnings(occ)[0]
    assert codes(queue(emu={"inflight": {"truncated": True, "taken": 2000000, "cap": 1048576}})) == ["truncated"]
    assert codes(queue(emu={"inflight_at_stop": 3})) == ["inflight_at_stop"]
    assert codes(queue(emu={"post_lag_mean_ns": 7000})) == ["lag"]  # > 5 us and > 25 % of 11 us
    assert codes(queue(emu={"post_lag_mean_ns": 7000, "lat_ns": 324000})) == []
    # the sum model's unloaded latency is the one in effect
    assert codes(queue(emu={"post_lag_mean_ns": 30000, "lat_ns": 324000, "lat0_ns": 70000, "lat_model": "sum"})) == ["lag"]
    assert codes(queue(emu={"post_lag_mean_ns": 30000, "latency_ns": 324000, "lat0_ns": 70000,
                            "lat_model": "sum"})) == []
    assert codes(queue(), {"source_rev": "abc", "bus_id": "00000000:41:00.0"}) == []
    assert codes(queue(), {"source_rev": "def", "bus_id": "41:00.0"}) == ["stale_binary"]
    assert codes(queue(), {"source_rev": "abc", "bus_id": "00000000:61:00.0"}) == ["wrong_gpu"]


def test_env_probe_and_atomic_checks():
    env = {"bench": "env_probe", "eager_module_loading": False, "sm_exclusivity": {"ok": False},
           "stalls": {"max_gap_ns": 177000}}
    assert codes(env) == ["lazy_loading", "exclusivity", "stalls"]
    old = {"bench": "atomic_probe", "warps": 4}
    assert codes(old) == ["invalid"] and R.atomic_invalid(old)
    assert not R.atomic_invalid({"bench": "atomic_probe", "warps": 16})
    assert not R.atomic_invalid({"bench": "atomic_probe", "warps": 4, "sm_cycles_per_ns": 1.4})


def test_asymmetric_write_latency_checks():
    emu = {"latency_ns": 11000, "write_latency_ns": 100000, "fetched": 8, "write_commands": 8,
           "post_lag_mean_ns": 20000}
    assert checks.latency_ns(emu) == 100000
    assert checks.emu_warnings(emu) == []
    emu["write_commands"] = 4
    assert checks.latency_ns(emu) == 11000  # mixed I/O: keep the stricter reference
    assert checks.emu_warnings(emu)[0].startswith("lag:")
    emu["write_commands"] = 0
    assert checks.latency_ns(emu) == 11000


def test_legacy_shared_image_warning():
    emu = {"data": "copy", "n_devices": 2, "write_commands": 1}
    assert checks.emu_warnings(emu)[0].startswith("shared_image:")
    assert checks.emu_warnings(dict(emu, image_scope="per_device")) == []
    assert checks.emu_warnings(dict(emu, write_commands=0)) == []


def test_clock_spread_of_a_suite():
    recs = runio.load_jsonl(os.path.join(DATA, "queue_no_stats", "queue.jsonl"))
    assert checks.suite_warnings(recs) == []  # the recorded A100 clocks are stable
    import copy
    varied = copy.deepcopy(recs[:2])
    varied[0]["result"]["sm_cycles_per_ns"] = 1.0
    varied[1]["result"]["sm_cycles_per_ns"] = 1.5
    warnings = checks.suite_warnings(varied)
    assert len(warnings) == 1 and warnings[0].startswith("clock: the measured SM clock varies")
    assert checks.suite_warnings(varied[:1]) == []


def test_flags_collect_one_note_per_code():
    fl = checks.Flags()
    assert fl([queue(emu={"post_lag_mean_ns": 7000})]) == "lag"
    assert fl([queue(emu={"post_lag_mean_ns": 8000}), queue(result={"bad_data_words": 1})]) == "lag,bad_data"
    notes = fl.notes()
    assert len(notes) == 2 and notes[0].endswith("(and 1 more)")
