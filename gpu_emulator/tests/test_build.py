"""Exercise the real Make dependency graph with a fake CUDA compiler (no GPU)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT
from ubench import provenance


@pytest.fixture
def build_tree(tmp_path):
    repo = Path(ROOT).parent
    # Copy only the build inputs, so dependency tests cannot mutate the checkout.
    for relative in ("gpu_emulator/Makefile", "gpu_emulator/ubench", "gpu_emulator/bam_emu",
                     "gpu_emulator/src", "gpu_emulator/include", "third_party/bam/include",
                     "third_party/bam/benchmarks/cache", "third_party/bam/benchmarks/vectoradd", "third_party/bam/benchmarks/bfs",
                     "AccelSim2-GIDS/gids/bam_compat/patches", "AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h"):
        src, dst = repo / relative, tmp_path / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    compiler = tmp_path / "fake_nvcc"
    compiler.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("-o") + 1])
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("FAKE_NVCC_FAIL"):
    out.write_text("incomplete binary")
    sys.exit(1)
out.write_text(json.dumps(args))
with open("compiles.jsonl", "a") as f:
    f.write(json.dumps(str(out)) + "\\n")
''')
    compiler.chmod(0o755)
    root = tmp_path / "gpu_emulator"

    def make(*args, fail=False):
        env = dict(os.environ, FAKE_NVCC_FAIL="1" if fail else "")
        p = subprocess.run(["make", "-j4", f"NVCC={compiler}", f"PYTHON={sys.executable}", *args],
                           cwd=root, env=env, capture_output=True, text=True, timeout=30)
        assert (p.returncode != 0) if fail else (p.returncode == 0), p.stdout + p.stderr
        return p

    return root, make


def test_configuration_switch_rebuilds_without_clean(build_tree):
    root, make = build_tree
    target = "build/queue_bench"
    make(target, "ARCHS=86")
    binary = root / target
    before = binary.stat().st_mtime_ns
    make(target, "ARCHS=86")
    assert binary.stat().st_mtime_ns == before  # unchanged invocation is a no-op
    for args in (("ARCHS=80",), ("ARCHS=80", "NVCCFLAGS=-O2 -std=c++17"), ("ARCHS=86",)):
        make(target, *args)
        assert binary.stat().st_mtime_ns != before
        before = binary.stat().st_mtime_ns
    assert len((root / "compiles.jsonl").read_text().splitlines()) == 4


def test_removed_patch_is_really_removed_from_staged_headers(build_tree):
    root, make = build_tree
    target = "build/cache_bench"
    make(target)
    fixed = (root / "build/bam_include/page_cache.h").read_bytes()
    make(target, "BAM_PATCHES=")
    raw = (root.parent / "third_party/bam/include/page_cache.h").read_bytes()
    assert (root / "build/bam_include/page_cache.h").read_bytes() == raw != fixed
    make(target)
    assert (root / "build/bam_include/page_cache.h").read_bytes() == fixed


def test_bam_headers_and_patched_sources_are_dependencies(build_tree):
    root, make = build_tree
    targets = ("build/bam/vectoradd", "build/bam/cache", "build/exp/cache_nobound")
    make(*targets)
    before = {t: (root / t).stat().st_mtime_ns for t in targets}
    for bench in ("vectoradd", "cache"):
        header = root.parent / f"third_party/bam/benchmarks/{bench}/settings.h"
        with header.open("a") as f:
            f.write("\n// changed header\n")
    source = root.parent / "third_party/bam/benchmarks/vectoradd/main.cu"
    with source.open("a") as f:
        f.write("\n// changed original source\n")
    make(*targets)
    assert all((root / t).stat().st_mtime_ns != before[t] for t in targets)
    assert (root / "build/bam_src/vectoradd/main.cu").read_text().endswith("// changed original source\n")
    for directory in ("build/bam_src/vectoradd", "build/exp/cache_src"):
        assert (root / directory / "settings.h").read_text().endswith("// changed header\n")


def test_partial_and_failed_builds_preserve_per_binary_settings(build_tree):
    root, make = build_tree
    make("all", "ARCHS=86")
    make("build/queue_bench", "ARCHS=80")
    paths = [root / "build/queue_bench", root / "build/cache_bench"]
    configs = list(provenance.binary_builds(paths).values())
    assert [c["settings"]["ARCHS"] for c in configs] == ["80", "86"]
    make("build/queue_bench", "ARCHS=86", fail=True)
    assert list(provenance.binary_builds(paths).values()) == configs
    assert not paths[0].exists()  # make must retry even if the failed linker wrote its output
    make("build/queue_bench", "ARCHS=86")
    assert paths[0].exists()
    assert list(provenance.binary_builds(paths).values())[0]["settings"]["ARCHS"] == "86"
    # Old builds and external binary overrides have no sidecar.
    assert list(provenance.binary_builds([root / "old_binary"]).values()) == [None]


def test_configuration_preserves_shell_literals(build_tree):
    root, make = build_tree
    flags = "-DNAME='literal' -DCOST=$$5 `touch should_not_exist`"
    make("stage", f"NVCCFLAGS={flags}")
    settings = json.loads((root / "build/build_config.json").read_text())["settings"]
    assert settings["NVCCFLAGS"] == flags.replace("$$", "$")
    assert not (root / "should_not_exist").exists()

def test_native_and_simulator_stage_their_own_range_counters(build_tree):
    root, make = build_tree
    targets = ("build/bam/vectoradd", "build/simbam/vectoradd")
    make(*targets)
    def patched(header):
        return "#define GDIO_BAM_RANGE_STATS_DISABLED" in (root / header).read_text()
    assert not patched("build/bam_include/page_cache.h")
    assert patched("build/sim_bam/bam_include/page_cache.h")
    native, simulated = [root / t for t in targets]
    assert "no_stats.patch" in json.loads(Path(str(simulated) + ".build.json").read_text())["settings"]["BAM_PATCHES"]
    before = [p.stat().st_mtime_ns for p in (native, simulated)]
    make(*targets)
    assert before == [p.stat().st_mtime_ns for p in (native, simulated)]
    make(*targets, "SIM_BAM_PATCHES=")
    assert native.stat().st_mtime_ns == before[0]
    assert simulated.stat().st_mtime_ns != before[1]
    assert not patched("build/sim_bam/bam_include/page_cache.h")

def test_bfs_timing_metadata_matches_compiled_architecture_and_statistics(build_tree):
    root, make = build_tree
    target = "build/simbam/bfs"
    for args, arch, active in [((), 80, True), (("SIM_BFS_ARCH=90",), 90, False),
                               (("SIM_BAM_PATCHES=",), 80, False),
                               (("SIM_BFS_SPILLS=0",), 80, False)]:
        make(target, *args)
        flags = json.loads((root / target).read_text())
        settings = json.loads((root / (target + ".build.json")).read_text())["settings"]
        assert f"arch=compute_{arch},code=compute_{arch}" in flags
        assert ("-DGDIO_BAM_SM80_COALESCE_SPILLS=1" in flags) == active
        assert ("sm80_coalesced_read_spills.patch" in settings["BAM_PATCHES"]) == active
        assert settings.get("SIM_PTX_HOIST_MEM") == ("0" if active else None)


def test_cache_spill_build_records_effective_options(build_tree):
    root, make = build_tree
    target = "build/simbam/cache"
    for args, arch, active in [(("SIM_SM80_READ_APPS=cache",), 80, True),
                               (("SIM_SM80_READ_APPS=cache", "SIM_BAM_PATCHES="), 90, False)]:
        make(target, *args)
        flags = json.loads((root / target).read_text())
        settings = json.loads((root / (target + ".build.json")).read_text())["settings"]
        assert f"arch=compute_{arch},code=compute_{arch}" in flags
        assert settings["SIM_DEVICE_ARCH"] == str(arch)
        assert settings["SIM_SPILL_ACCESS"] == ("sequential_cache" if active else "")
        assert (settings.get("SIM_PTX_HOIST_MEM") == "0") == active
        # the bam_ptr loop's stack traffic comes with the same switch
        assert ("-DGDIO_BAM_SM80_BAMPTR_SPILLS=1" in flags) == active
        assert settings["SIM_BAMPTR_SPILLS"] == ("1" if active else "")
