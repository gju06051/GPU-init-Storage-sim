"""BaM inputs: generated atomically, checked against their reference, located without --path-format."""
import os
import struct

import pytest

from conftest import ROOT
from ubench.bam import inputs, plan, rows


@pytest.fixture
def scratch_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(inputs, "INPUTS", str(tmp_path / "inputs"))
    monkeypatch.setattr(inputs, "SIM_INPUTS", str(tmp_path / "no_sim_inputs"))
    return tmp_path / "inputs"


def test_generated_inputs(scratch_inputs):
    stem = inputs.payload(1000)
    data = open(stem + ".dst", "rb").read()
    assert struct.unpack("<QQ", data[:16]) == (1000, 8) and struct.unpack("<3Q", data[16:40]) == (0, 1, 2)
    assert len(data) == 16 + 8 * 1000
    if not os.path.exists(inputs.GENERATOR):
        pytest.skip("make_emogi_graph.py not in this checkout")
    stem = inputs.graph("ring_v64_d4_s1", 64, "u32")
    assert all(os.path.exists(stem + s) for s in inputs.GRAPH_SUFFIXES) and inputs.check_graph(stem) == []
    assert sorted(os.listdir(scratch_inputs)) == sorted(os.path.basename(stem + s) for s in inputs.GRAPH_SUFFIXES) + [
        "seq_u64_n1000.dst"]  # no temporary files or directories left
    with open(stem + ".bel.dst", "r+b") as f:
        f.seek(20)
        f.write(b"\xff")
    assert inputs.check_graph(stem) == [stem + ".bel.dst"]
    assert len(open(inputs.rw_pattern(), "rb").read()) == inputs.RW_PATTERN_BYTES


def test_listing_creates_no_inputs(scratch_inputs):
    rs = rows.suite_rows()
    assert not scratch_inputs.exists()
    p = plan.plan(next(r for r in rs if r["name"] == "vectoradd_impl3"))
    assert p["pending"] and not p["missing"]  # generated at run time, not missing


def test_main_checkout():
    main = inputs.main_checkout()
    assert os.path.isdir(os.path.join(main, "AccelSim2-GIDS"))
    assert os.path.commonpath([main, ROOT]) == main or os.path.isdir(os.path.join(main, "AccelSim2-GIDS"))


def test_image_memory_scales_with_controllers(scratch_inputs):
    row = next(r for r in rows.suite_rows() if r["name"] == "readwrite_write")
    one = plan.plan(row, "host")
    two = plan.plan(dict(row, args=row["args"] + ["--n_ctrls", "2"]), "host")
    assert one["image_bytes"] > 0
    assert two["image_bytes"] == two["host_bytes"] == 2 * one["image_bytes"]
