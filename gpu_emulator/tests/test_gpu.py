"""GPU selection and state against a fake nvidia-smi (conftest.fake_smi)."""
import pytest

from conftest import FAKE_GPUS
from ubench import gpu, runio


@pytest.mark.parametrize("spec", ["1", "00000000:41:00.0", "0000:41:00.0", "41:00.0", FAKE_GPUS[1][1], "GPU-bbbb"])
def test_resolve_by_index_bus_id_or_uuid(fake_smi, spec):
    g = gpu.resolve_gpu(spec)
    assert (g.index, g.uuid, g.bus_id) == (1, FAKE_GPUS[1][1], FAKE_GPUS[1][2])
    assert g.name == "NVIDIA A100-SXM4-80GB" and g.memory_total_mib == 81920 and g.driver_version == "535.104.05"


@pytest.mark.parametrize("spec", ["7", "c1:00.0", "GPU-cccc", "gpu0"])
def test_unknown_gpu(fake_smi, spec):
    with pytest.raises(gpu.GpuError):
        gpu.resolve_gpu(spec)


def test_default_is_0_or_a_single_cuda_visible_device(fake_smi):
    assert gpu.resolve_gpu(None).index == 0
    assert runio.default_gpu_spec({}) == "0"
    assert runio.default_gpu_spec({"CUDA_VISIBLE_DEVICES": FAKE_GPUS[1][1]}) == FAKE_GPUS[1][1]
    assert runio.default_gpu_spec({"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}) == "1"
    for bad in ({"CUDA_VISIBLE_DEVICES": "1"}, {"CUDA_VISIBLE_DEVICES": "0,1"}):
        with pytest.raises(gpu.GpuError):
            runio.default_gpu_spec(bad)


def test_bus_key():
    assert gpu.bus_key("00000000:C1:00.0") == gpu.bus_key("0000:c1:00.0") == gpu.bus_key("c1:00.0") == "0000:c1:00.0"
    assert gpu.bus_key("00000001:41:00.0") != gpu.bus_key("41:00.0")


def test_child_env_names_the_gpu_by_uuid():
    g = gpu.Gpu(1, "GPU-x", "00000000:41:00.0", "A100")
    base = {"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "3", "GPU_UBENCH_SSD_LAT_NS": "5", "CUDA_LAUNCH_BLOCKING": "1"}
    env = gpu.child_env(g, {"GPU_UBENCH_EMU_SMS": 4}, base=base)
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-x" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert "GPU_UBENCH_SSD_LAT_NS" not in env and env["GPU_UBENCH_EMU_SMS"] == "4" and env["CUDA_LAUNCH_BLOCKING"] == "1"
    assert gpu.child_env(g, base=base, inherit=True)["GPU_UBENCH_SSD_LAT_NS"] == "5"


def test_busy(fake_smi, monkeypatch):
    g = gpu.resolve_gpu("1")
    assert gpu.busy(g) == []
    monkeypatch.setenv("FAKE_SMI_APPS", "4242, 00000000:01:00.0, python, 900")  # another GPU's process
    assert gpu.busy(g) == []
    monkeypatch.setenv("FAKE_SMI_APPS", "4242, 00000000:41:00.0, python, 900")
    assert gpu.busy(g)[0].startswith("compute processes: 4242 python")
    monkeypatch.setenv("FAKE_SMI_APPS", "")
    monkeypatch.setenv("FAKE_SMI_USED", "2048")  # e.g. another container's process
    assert "2048 MiB" in gpu.busy(g)[0]
    assert gpu.busy(g, threshold_mib=4096) == []


def test_state_memory_mig_and_clock_locking(fake_smi):
    g = gpu.resolve_gpu("41:00.0")
    s = gpu.state(g)
    assert (s["sm_mhz"], s["mem_mhz"], s["power_w"], s["temp_c"], s["pstate"]) == (1410, 1593, 61.2, 33, "P0")
    assert s["throttle"] == "0x0000000000000000" and "error" not in s
    assert gpu.memory(g) == (81000 << 20, 81920 << 20)
    assert gpu.mig_mode(g) == "Disabled"
    lock = gpu.lock_clocks(g, 1410)
    assert lock["ok"] is False and "Insufficient Permissions" in lock["error"] and lock["requested_mhz"] == 1410
    assert gpu.reset_clocks(g)["ok"] is False


def test_state_without_nvidia_smi(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    s = gpu.state(gpu.Gpu(0, "GPU-x", "00000000:01:00.0", "?"))
    assert "error" in s
    with pytest.raises(gpu.GpuError):
        gpu.resolve_gpu("0")


def test_resolve_with_a_monkeypatched_query(monkeypatch):
    rows = "3, GPU-cccc, 00000000:C1:00.0, NVIDIA GeForce RTX 3090, 24576, 580.126.09\n"
    seen = []
    monkeypatch.setattr(gpu, "smi", lambda args, timeout=None: seen.append(args) or rows)
    g = gpu.resolve_gpu("c1:00.0")
    assert (g.index, g.uuid, g.name, g.memory_total_mib) == (3, "GPU-cccc", "NVIDIA GeForce RTX 3090", 24576)
    assert seen[0][-1] == "--format=csv,noheader,nounits"
    with pytest.raises(gpu.GpuError, match="no matching GPU"):
        gpu.resolve_gpu("0")
