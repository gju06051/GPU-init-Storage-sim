import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("io_plan", ROOT / "scripts/plan_io_model.py")
io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(io)


def config(name="synthetic_shared_port"):
    return json.loads((ROOT / f"AccelSim2-GIDS/gids/configs/io/{name}.json").read_text())


def test_controllers_do_not_multiply_shared_port_bandwidth():
    result = io.plan(config())
    assert result["status"] == "DESIGN_ONLY"
    assert result["runtime_integration"] == "not_implemented"
    shared = result["link_sharing"][0]
    assert len(shared["controllers"]) == 4
    assert shared["read_capacity_Bps"] == 8_000_000_000
    assert shared["read_offered_Bps"] == 16_000_000_000
    independent = io.plan(config("synthetic_independent_ports"))
    assert independent["counts"]["gpu_ports"] == 4
    assert all(len(r["controllers"]) == 1 for r in independent["link_sharing"])


def test_ssd_scaling_does_not_change_pcie_or_latency():
    c = config()
    original = copy.deepcopy(c)
    scaled = io.plan(c, ssd_scale=8)["effective_config"]
    assert c == original and scaled["links"] == c["links"]
    for direction in ("read", "write"):
        a, b = c["ssd_profiles"][0][direction], scaled["ssd_profiles"][0][direction]
        assert b["latency_ns"] == a["latency_ns"]
        assert b["iops"] == a["iops"] * 8 and b["bandwidth_Bps"] == a["bandwidth_Bps"] * 8
    pcie = io.plan(c, pcie_scale=2)["effective_config"]
    assert pcie["ssd_profiles"] == c["ssd_profiles"]
    assert pcie["links"][0]["d2g_Bps"] == c["links"][0]["d2g_Bps"] * 2


def test_request_size_changes_iops_ceiling():
    r = io.plan(config(), request_bytes=512)
    assert r["controllers"][0]["isolated_read_payload_ceiling_Bps"] == 512_000_000


@pytest.mark.parametrize("mutate", [
    lambda c: c["links"][0].update(d2g_Bps=0),
    lambda c: c["links"][0].update(d2g_Bps=True),
    lambda c: c["links"][0].update(unknown=1),
    lambda c: c["links"].append(copy.deepcopy(c["links"][0])),
    lambda c: c["controllers"][0].update(path=["leaf0", "uplink"]),
    lambda c: c["controllers"][0].update(path=["uplink", "leaf1"]),
    lambda c: c["controllers"][0].update(path=["unknown"]),
    lambda c: c["controllers"][0].update(sq_depth=3),
    lambda c: c["controllers"][0].update(cq_depth=131072),
    lambda c: c["controllers"][0].update(max_inflight=0),
    lambda c: c["controllers"][0].update(gpu_port="unknown"),
    lambda c: c["gpu_ports"].append({"id": "unused"}),
    lambda c: c["ssd_profiles"][0].update(latency_model="fitted"),
    lambda c: c["ssd_profiles"][0]["read"].update(latency_ns=-1),
    lambda c: c["dma"].update(chunk_bytes=17),
    lambda c: c["dma"].update(max_inflight_bytes=64),
    lambda c: c.update(evidence="measured_A100"),
])
def test_invalid_designs_fail_closed(mutate):
    c = config()
    mutate(c)
    with pytest.raises(ValueError):
        io.plan(c)
