"""profile.py and nsight.py helpers that need no profiler."""
import argparse

import nsight
import profile as prof  # profiling/profile.py (conftest puts profiling/ first on sys.path)

CSV = '''==PROF== Connected to process 1
"ID","Kernel Name","NVTX Push/Pop","device__attribute_display_name","gpu__time_duration.sum","dram__bytes_read.sum","launch__func_cache_config","smsp__inst_executed.sum"
"","","","","usecond","Mbyte","","inst"
"0","row_kernel","pid ""<default domain>:bam pass 0:none:none:none:none:none:none""","NVIDIA A100","12.5","1,024.5","CachePreferNone","n/a"
'''


def test_ncu_raw_numbers_units_and_text():
    rows = nsight.parse_ncu_raw(CSV)
    assert len(rows) == 1
    r = rows[0]
    assert r["nvtx"] == ["bam pass 0"]
    assert r["metrics"]["gpu__time_duration.sum"] == 12500.0 and r["units"]["gpu__time_duration.sum"] == "nsecond"
    assert r["metrics"]["dram__bytes_read.sum"] == 1024.5e6 and r["units"]["dram__bytes_read.sum"] == "byte"
    assert "smsp__inst_executed.sum" not in r["metrics"]  # n/a: no number
    assert r["attrs"] == {"device__attribute_display_name": "NVIDIA A100", "launch__func_cache_config": "CachePreferNone"}
    assert all(isinstance(v, float) for v in r["metrics"].values())


def test_nsys_gpu_metrics_flag():
    assert nsight.nsys_metrics_flag(None, (2024, 1, 1), "  --gpu-metrics-device=<id>") == "--gpu-metrics-device"
    assert nsight.nsys_metrics_flag(None, (2025, 1, 1), "  --gpu-metrics-devices=<ids>") == "--gpu-metrics-devices"
    assert nsight.nsys_metrics_flag(None, (2024, 5, 1), "") == "--gpu-metrics-devices"
    assert nsight.nsys_metrics_flag(None, (2023, 3, 3), "") == "--gpu-metrics-device"
    cmd = nsight.nsys_command("nsys", ["p"], "o", gpu_index=2, metrics_set="ga100", metrics_flag="--gpu-metrics-devices")
    assert "--gpu-metrics-devices=2" in cmd


def test_nsys_gpu_index_follows_the_pci_bus_not_nvidia_smi(tmp_path):
    # gpu1's listing: nsys numbers e1 before c1, nvidia-smi c1 (index 2) before e1 (index 3).
    nsys = tmp_path / "nsys"
    nsys.write_text("#!/bin/sh\necho 'Possible --gpu-metrics-device values are:'\n"
                    "printf '\\t0: NVIDIA A100 80GB PCIe PCI[0000:01:00.0]\\n\\t2: NVIDIA A100 80GB PCIe PCI[0000:e1:00.0]\\n'\n"
                    "printf '\\t3: NVIDIA A100 80GB PCIe PCI[0000:c1:00.0]\\n\\tall: Select all supported GPUs\\n'\n")
    nsys.chmod(0o755)
    assert nsight.nsys_gpu_index(str(nsys), "00000000:C1:00.0") == 3
    assert nsight.nsys_gpu_index(str(nsys), "00000000:E1:00.0") == 2
    assert nsight.nsys_gpu_index(str(nsys), "00000000:41:00.0") is None  # not listed: no GPU metrics
    assert nsight.nsys_gpu_index(str(tmp_path / "missing"), "00000000:C1:00.0") is None


def test_report_paths_relative_to_the_run_directory(tmp_path):
    (tmp_path / "x.ncu-rep").write_text("")
    assert prof.locate(str(tmp_path), "x.ncu-rep") == str(tmp_path / "x.ncu-rep")
    assert prof.locate(str(tmp_path), "/old/machine/results/run/x.ncu-rep") == str(tmp_path / "x.ncu-rep")
    assert prof.locate(str(tmp_path), "y.ncu-rep") is None and prof.locate(str(tmp_path), None) is None


def rng(name, ctas, queues, idle=False, dur=1e6, inst=1000.0, completed=100):
    program = {"config": {"idle_ms": 100 if idle else 0},
               "emu": {"emu_ctas": ctas, "emu_warps_per_cta": 8, "n_queues": queues, "completed": completed}}
    return {"tool": "ncu-range", "name": name, "program": program,
            "rows": [{"metrics": {"gpu__time_duration.sum": dur, "smsp__inst_executed.sum": inst}}]}


def test_range_baseline_needs_the_same_emulator():
    recs = [rng("idle", 2, 128, idle=True, inst=500.0), rng("run", 2, 128), rng("other", 4, 128)]
    t = prof.summarize_range(recs)
    rows = {r[0]: r for r in t.rows}
    assert rows["idle"][-1].startswith("emulator alone") and rows["run"][-1] == "minus idle"
    assert rows["run"][3] == "5.0"  # (1000 - 500 per ms x 1 ms) / 100 commands
    assert rows["other"][-1].startswith("raw: no baseline with 4 emulator CTAs")


def test_emu_sms_only_for_programs_that_take_it(tmp_path):
    for p in ("queue_bench", "atomic_probe"):
        f = tmp_path / p
        f.write_text("#!/bin/sh\n")
        f.chmod(0o755)
    s = argparse.Namespace(build=str(tmp_path), overrides={}, args=argparse.Namespace(emu_sms=4))
    assert prof.prepare(s, ["queue_bench", "--x=1"])[1][-1] == "--emu-sms=4"
    assert prof.prepare(s, ["queue_bench", "--emu-sms=2"])[1][-1] == "--emu-sms=2"
    assert prof.prepare(s, ["atomic_probe"])[1] == [str(tmp_path / "atomic_probe")]
    s.overrides = {"cache": str(tmp_path / "queue_bench")}
    assert prof.prepare(s, ["bam/cache", "-k", "1"]) == ("cache", [str(tmp_path / "queue_bench"), "-k", "1"])
