import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("device_runner", ROOT / "scripts/run_simulator.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
KERNEL = "kernel_name = test\nkernel_launch_uid = 1\ngpu_sim_cycle = 123\n"
EXIT = "GPGPU-Sim: *** exit detected ***\n"
NVME = "gids_nvme_device[1] reads=2 writes=1 completed=3\n"


@pytest.mark.parametrize("args,expected", [
    (["--impl_type", "4"], 0), (["--impl_type=4"], 0), (["-v4"], 0),
    (["-v", "0x4"], 0), (["--impl_type", "04"], 0), ([], None),
    (["--impl_type", "8"], None), (["-v4", "-v9"], None),
])
def test_stats_off_bfs_schedule_only_applies_to_calibrated_implementation(tmp_path, args, expected):
    binary = tmp_path / "bfs"
    manifest = {"settings": {"BAM_PATCHES": "patches/no_stats.patch", "SIM_PTX_HOIST_MEM": "0"}}
    binary.with_suffix(".build.json").write_text(json.dumps(manifest))
    assert runner.bam_build_profile([binary, *args]) == ("off", expected)


@pytest.mark.parametrize("args,expected", [
    (["-r", "0"], 0), (["--random=0", "-T0"], 0),
    (["-r0", "--type=1"], None), (["-r0", "--random=1"], None), ([], None),
])
def test_sm80_cache_schedule_uses_the_sequential_operator_path(tmp_path, args, expected):
    binary = tmp_path / "renamed-cache"
    binary.with_suffix(".build.json").write_text(json.dumps({"settings": {
        "BAM_PATCHES": "patches/no_stats.patch", "SIM_PTX_HOIST_MEM": "0",
        "SIM_SPILL_ACCESS": "sequential_cache"}}))
    assert runner.bam_build_profile([binary, *args]) == ("off", expected)


def test_grouped_launch_window_is_counted_once_alongside_single_launch():
    stats = (
        "kernel_name = relax update \nkernel_launch_uid = 1 2 \n"
        "gpu_sim_cycle = 174853\ngpu_tot_sim_cycle = 174853\n"
        "kernel_name = relax \nkernel_launch_uid = 3 \n"
        "gpu_sim_cycle = 164222\ngpu_tot_sim_cycle = 339075\n"
    )
    windows, _, errors = runner.inspect_log(stats + NVME + EXIT, 0)
    assert not errors
    assert windows == [
        {"kernel": "relax update", "uid": "1 2", "cycles": 174853},
        {"kernel": "relax", "uid": "3", "cycles": 164222},
    ]
    assert sum(window["cycles"] for window in windows) == 339075


def test_no_silent_fallback_or_truncated_run():
    assert not runner.inspect_log(KERNEL + NVME + EXIT, 0)[2]
    assert "no_device_code_nvme_controller" in runner.inspect_log(KERNEL + EXIT, 0)[2]
    assert not runner.inspect_log(KERNEL + EXIT, 0, storage=False)[2]
    assert "nvme_not_drained:1" in runner.inspect_log(KERNEL + NVME.replace("completed=3", "completed=2") + EXIT, 0)[2]
    assert "missing_simulator_exit" in runner.inspect_log(KERNEL + NVME, 0)[2]
    assert "simulation_limit_reached" in runner.inspect_log(KERNEL + NVME + EXIT + "break due to reaching the maximum", 0)[2]
    assert "process_exit:timeout" in runner.inspect_log(KERNEL + NVME + EXIT, "timeout")[2]
    assert "no_kernel_cycles" in runner.inspect_log(NVME + EXIT, 0)[2]


def test_controller_ids_are_distinct_and_last_counters_win():
    text = KERNEL + NVME.replace("completed=3", "completed=0") + NVME + NVME.replace("[1]", "[2]") + EXIT
    _, controllers, errors = runner.inspect_log(text, 0)
    assert set(controllers) == {"1", "2"} and not errors


def test_software_config_selects_real_modes_and_rejects_incompatible_settings(tmp_path):
    cfg = runner.load_io_config(runner.DEFAULT_IO_CONFIG, "agile")
    assert cfg["software_mode"] == "agile"
    path = tmp_path / "experiment.json"
    for overrides in ({"cache_pages": True}, {"prefetch_pages": 2}, {"cache_pages": 0},
                      {"pages": -1}, {"unknown": 0}, {"cache_pages": 1 << 21}):
        path.write_text(json.dumps({**cfg, **overrides}))
        with pytest.raises(ValueError):
            runner.load_io_config(path)
    path.write_text(json.dumps({**cfg, "cache_pages": 3}))
    assert runner.load_io_config(path)["cache_pages"] == 3
    path.write_text(json.dumps({**cfg, "prefetch_pages": 1}))
    with pytest.raises(ValueError, match="requires AGILE"):
        runner.load_io_config(path, "bam")


def test_software_run_needs_matching_output_and_io_for_each_pass():
    cfg = runner.load_io_config(runner.DEFAULT_IO_CONFIG, "agile")
    marker = 'GDIO_SOFTWARE_RESULT ' + json.dumps(dict(
        mode="agile", pages=2, passes=2, cache_pages=4, prefetch_pages=0,
        checked_words=128, mismatches=0)) + "\n"
    snapshot = ("gids_nvme_device[1] name=agile reads=2 writes=0 bytes=8192 completed=2 "
                "sq_doorbells=2 cq_doorbells=0\n")
    window = KERNEL.replace("test", "_agile_page_read")
    log = window + snapshot + window + snapshot + snapshot + marker + EXIT
    report, passes, errors = runner.inspect_page_reads(log, cfg)
    assert not errors and report["checked_words"] == 128
    assert [p["reads"] for p in passes] == [2, 0]
    for broken in (log.replace('"agile"', '"bam"'), log + marker, log.replace(marker, ""),
                   log.replace('"mismatches": 0', '"mismatches": false'),
                   log.replace("bytes=8192", "bytes=0"), log.replace(snapshot, "", 1),
                   window + snapshot + window + snapshot.replace("=2", "=4") + marker + EXIT,
                   log.replace("_agile_page_read", "_bam_page_read")):
        assert runner.inspect_page_reads(broken, cfg)[2]


def test_legacy_and_emulator_environment_cannot_leak(monkeypatch):
    monkeypatch.setenv("GIDS_ENABLE", "1")
    monkeypatch.setenv("GIDS_ALLOW_LEGACY_BACKEND", "1")
    monkeypatch.setenv("GIDS_BAM_EXTRA_REGS_PER_THREAD", "64")
    monkeypatch.setenv("GPU_UBENCH_SSD_IMAGE", "stale-image")
    env = runner.clean_environment({"GPU_UBENCH_SSD_PROFILE": "ideal"})
    assert env["GIDS_ENABLE"] == "0" and env["GIDS_BACKEND"] == "native"
    assert "GIDS_ALLOW_LEGACY_BACKEND" not in env
    assert "GIDS_BAM_EXTRA_REGS_PER_THREAD" not in env and "GPU_UBENCH_SSD_IMAGE" not in env
    assert env["GPU_UBENCH_SSD_PROFILE"] == "ideal"
    with pytest.raises(ValueError, match="SSD setting"):
        runner.clean_environment({"GIDS_ENABLE": "1"})


def test_shared_cpp_primitives(tmp_path):
    source = ROOT / "AccelSim2-GIDS/gids/tests/io_primitives_unit.cc"
    includes = ROOT / "AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim"
    binary = tmp_path / "io_unit"
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(includes), str(source), "-o", str(binary)], check=True)
    result = subprocess.run([str(binary)], check=True, text=True, capture_output=True)
    assert "PASS:" in result.stdout
