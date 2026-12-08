"""BaM output parsing on the committed program logs and the artifact references."""
import os
import re

import pytest

from conftest import DATA
from ubench.bam import output, rows

LOGS = [os.path.join(DATA, d, "program_output.txt") for d in ("bam", "bam_sum")]
BENCH = {r["name"]: r["bench"] for r in rows.suite_rows() + rows.artifact_rows()}


def segments(path):
    """{row: stdout} of a committed program_output.txt: logs under '===== <row> (<verdict>)'
    or, in the first set, '===== <row>: <command>'."""
    parts = re.split(r"^===== ([^\s:]+)(?: \((\w+)\))?[^\n]*\n", open(path).read(), flags=re.M)
    return {name: body.split("\n--- stderr ---\n")[0] for name, verdict, body in zip(parts[1::3], parts[2::3], parts[3::3])
            if verdict != "NOT_RUNNABLE"}


V2 = segments(LOGS[1])


@pytest.mark.parametrize("log", LOGS)
def test_every_committed_row_has_its_required_metrics(log):
    segs = segments(log)
    assert len(segs) == 40
    for name, text in segs.items():
        m = output.parse_output(BENCH[name], text)
        assert output.missing_metrics(BENCH[name], m) == [], name
        assert m["runs"], name
        assert output.error_lines(text) == [], name


def test_cc_keeps_every_run_and_uses_run_0():
    m = output.parse_output("cc", V2["cc_ring512_impl4"])
    assert [r["components"] for r in m["runs"]] == [2, 2]
    assert [r["iterations"] for r in m["runs"]] == [4, 4]
    assert m["total_ms"] == 0.1696 and m["components"] == 2  # run 0; the old parser kept the last (0.11328)
    assert m["bam_read_ios"] == [8, 0]


def test_pattern_keeps_all_passes():
    m = output.parse_output("pattern", V2["pattern_random_warp_pc_impl7"])
    assert [r["pass"] for r in m["runs"]] == list(range(11))
    assert m["p0_us"] == pytest.approx(2048 / 24390244.302171 * 1e6)
    assert m["p1_us"] == pytest.approx(2048 / 117647056.760279 * 1e6)
    assert len(m["bam_read_ios"]) == 11


@pytest.mark.parametrize("name,runs,total", [("reduction_impl3", 1, 0.356352), ("scan_impl3", 2, 0.2048),
                                             ("vectoradd_impl3", 1, 1.12128)])
def test_totaltime_of_reduction_scan_vectoradd(name, runs, total):
    m = output.parse_output(BENCH[name], V2[name])
    assert len(m["runs"]) == runs and m["total_ms"] == total


def test_readwrite_times():
    assert output.parse_output("readwrite", V2["readwrite_write"])["time_us"] == 82.944
    m = output.parse_output("readwrite", V2["readwrite_read"])
    assert m["time_us"] == 122.88 and m["runs"][0]["read"]


def test_graph_runs():
    m = output.parse_output("bfs", V2["bfs_ring512_impl4"])
    assert m["runs"] == [{"run": 0, "src": 0, "iterations": 5, "ms": 0.26672}] and m["ms"] == 0.26672
    m = output.parse_output("sssp", V2["sssp_ring512_impl4"])
    assert m["runs"][0]["src"] == 1 and m["bam_read_ios"] == [4, 2]
    m = output.parse_output("pagerank", V2["pagerank_ring512_impl4"])
    assert m["total_ms"] == 4.268032 and m["runs"][0]["iterations"] == 50


def test_block_cache_array():
    m = output.parse_output("block", V2["artifact_block_1_intel"])
    assert (m["miops"], m["elapsed_us"]) == (pytest.approx(4.92197), 53259.9)
    m = output.parse_output("cache", V2["artifact_cache"])
    assert (m["itr0_us"], m["itr1_us"]) == (22659.1, 737.28) and m["bam_read_ios"] == [32768, 0]
    assert "miops" not in output.parse_output("array", V2["artifact_array_1_intel"])


def test_numbers_with_signs_and_exponents():
    m = output.parse_output("block", "Elapsed Time: 1e-05\tNumber of Ops: 4\tData\nOps/sec: -3.5e+06\tBW")
    assert m["elapsed_us"] == 1e-05 and m["miops"] == -3.5
    m = output.parse_output("pattern", "P:0 Impl: 3 \t ios: 64 \t IOPs: inf \t data")
    assert m["runs"][0]["us"] == 0 and m["p0_us"] == 0
    assert output.parse_output("cache", "Itr:0 type: 0 Elapsed Time: e\tNumber of Read Ops: 1")["runs"][0]["us"] is None


def test_artifact_references_are_per_run():
    art = {r["name"]: r["artifact"] for r in rows.artifact_rows()}
    cc = art["artifact_cc_1_intel"]
    assert [r["components"] for r in cc["runs"]] == [71164263, 71164263]
    assert cc["total_ms"] == 10821.237305  # CC 0 of the log, not the last run (10806.666992)
    assert [(r["src"], r["iterations"]) for r in art["artifact_bfs_1_intel"]["runs"]] == [(13229860, 15)] * 2
    assert len(art["artifact_pattern"]["runs"]) == 11
    assert art["artifact_pattern"]["p0_us"] == pytest.approx(67108864 / 797566000.672973 * 1e6)
    assert (art["artifact_cache"]["itr0_us"], art["artifact_cache"]["itr1_us"]) == (21351.4, 738.304)
    assert art["artifact_block_1_sam"]["miops"] == pytest.approx(0.798519)
    assert art["artifact_array_2_sam"]["elapsed_us"] == 385223


def test_app_range_replay_output():
    one = V2["artifact_cache"]
    text = "==WARNING== range replay\n" + "".join(
        f"==PROF== Connected to process {p} (build/bam/cache)\n==PROF== Profiling \"range\" - 0: Application replay "
        f"pass {k}\n{one}==PROF== Disconnected from process {p}\n" for k, p in enumerate((11, 12, 13), 1))
    m = output.parse_last("cache", text)
    assert m["app_runs"] == 3 and m["bam_read_ios"] == [32768, 0] and len(m["runs"]) == 2
    assert "app_runs" not in output.parse_last("cache", one)


def test_error_lines():
    text = "ok\nGPUassert: out of memory main.cu 12\nAssert: 5 x.h 3\nUnexpected error: boom\n"
    assert len(output.error_lines(text)) == 3
