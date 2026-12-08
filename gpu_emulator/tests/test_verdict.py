"""BaM verdicts: VERIFIED, RAN, FAIL (run errors and result checks)."""
import json
import struct

from ubench.bam import output, plan, rows, verify

ROWS = {r["name"]: r for r in rows.suite_rows() + rows.artifact_rows()}
BLOCK = "Elapsed Time: 3470.24\tNumber of Ops: 16384\tData\nOps/sec: 4.72129e+06\tBW\n"


def run(rc=0, out=BLOCK, err="", timed_out=False):
    return {"rc": rc, "stdout": out, "stderr": err, "timed_out": timed_out, "wall_s": 12.0}


def reports(*completed):
    return [{"emu": {"completed": c, "write_commands": 0}} for c in completed]


def decide(bench, r, reps, checks=()):
    return verify.verdict(verify.run_errors(bench, r, output.parse_output(bench, r["stdout"]), reps), list(checks))


def test_clean_run_without_a_check_is_RAN():
    assert decide("block", run(), reports(16394)) == "RAN"


def test_run_errors_fail():
    assert decide("block", run(rc=2), reports(16394)) == "FAIL"
    assert decide("block", run(timed_out=True, rc=-9), reports(16394)) == "FAIL"
    # cuda_err_chk prints GPUassert and carries on with exit 0
    assert decide("block", run(err="GPUassert: out of memory main.cu 300\n"), reports(16394)) == "FAIL"
    assert decide("block", run(out="Elapsed Time: 1\tNumber of Ops: 1\n"), reports(1)) == "FAIL"  # no Ops/sec
    assert decide("block", run(), []) == "FAIL"  # no emulator report
    assert decide("block", run(), reports(0)) == "FAIL"
    errs = verify.run_errors("block", run(rc=3), output.parse_output("block", BLOCK), reports(1))
    assert errs[0].startswith("exit 3 (timeout or abort")


def test_emulator_must_complete_bams_read_ios():
    out = "#READ IOs: 128\n#READ IOs: 0\n\nVA 0 A:x Impl: 3 \t TotalTime 0.27 ms\n"
    assert decide("reduction", run(out=out), reports(100)) == "FAIL"
    assert decide("reduction", run(out=out), reports(100, 30)) == "RAN"  # summed over the emulator's lives


def test_graph_checks_against_the_cpu_reference(tmp_path):
    ref = tmp_path / "g.ref.json"
    ref.write_text(json.dumps({"bfs": {"levels": 4, "source": 0}, "cc": {"component_count": 2}}))
    bfs = dict(ROWS["bfs_ring512_impl4"], ref=str(ref))
    good = output.parse_output("bfs", "run   0: src          0, iteration   5, time     0.2 ms\n")
    bad = output.parse_output("bfs", "run   0: src          0, iteration   6, time     0.2 ms\n")
    p = {"vals": {}}
    assert verify.verdict([], verify.result_checks(bfs, p, good)) == "VERIFIED"
    assert verify.verdict([], verify.result_checks(bfs, p, bad)) == "FAIL"
    cc = dict(ROWS["cc_ring512_impl4"], ref=str(ref))
    two = "total cc iterations: 4\ntotal components: 2\ntotal time: 0.1 ms\n"
    three = "total cc iterations: 4\ntotal components: 3\ntotal time: 0.1 ms\n"
    assert verify.verdict([], verify.result_checks(cc, p, output.parse_output("cc", two + two))) == "VERIFIED"
    assert verify.verdict([], verify.result_checks(cc, p, output.parse_output("cc", two + three))) == "FAIL"


def test_artifact_graphs_are_checked_run_by_run():
    cc = ROWS["artifact_cc_1_intel"]
    same = output.parse_output("cc", rows.ARTIFACT_OUTPUT["nvm_cc_bench_1_intel.log"].replace("10821.237305", "9000.0"))
    assert verify.verdict([], verify.result_checks(cc, {"vals": {}}, same)) == "VERIFIED"
    other = output.parse_output("cc", "total cc iterations: 4\ntotal components: 71164262\ntotal time: 1 ms\n")
    checks = verify.result_checks(cc, {"vals": {}}, other)
    assert not checks[0]["ok"] and "71164262" in checks[0]["detail"]
    bfs = ROWS["artifact_bfs_1_intel"]
    ours = output.parse_output("bfs", "run   0: src   13229860, iteration  15, time 20000.0 ms\n"
                                      "run   1: src   13229860, iteration  15, time 20001.0 ms\n")
    assert verify.verdict([], verify.result_checks(bfs, {"vals": {}}, ours)) == "VERIFIED"


def test_readwrite_checks(tmp_path):
    data = bytes(range(256)) * 128
    inp = tmp_path / "rw.bin"
    inp.write_bytes(data)
    region = tmp_path / "img.r0"
    region.write_bytes(data + b"\0" * 1024)
    w = ROWS["readwrite_write"]
    pw = plan.plan(dict(w, args=plan.with_arg(w["args"], "-f", str(inp))))
    checks = verify.result_checks(w, pw, {}, rw_input=str(inp), saved_image=f"4096={region}:0")
    assert verify.verdict([], checks) == "VERIFIED"
    assert verify.verdict([], verify.result_checks(w, pw, {}, rw_input=str(inp), saved_image="")) == "FAIL"
    r = ROWS["readwrite_read"]
    pr = plan.plan(dict(r, args=plan.with_arg(r["args"], "-f", str(inp))))
    (tmp_path / "rw.bin.nvme").write_bytes(data)
    assert verify.verdict([], verify.result_checks(r, pr, {}, rw_input=str(inp))) == "VERIFIED"
    (tmp_path / "rw.bin.nvme").write_bytes(b"\0" * len(data))
    assert verify.verdict([], verify.result_checks(r, pr, {}, rw_input=str(inp))) == "FAIL"


def test_vectoradd_check(tmp_path):
    n = 1024
    a, b = tmp_path / "a", tmp_path / "b"
    for f, k in ((a, 1), (b, 3)):
        (tmp_path / (f.name + ".dst")).write_bytes(struct.pack("<QQ", n, 8) + struct.pack(f"<{n}Q", *[k * i for i in range(n)]))
    va = ROWS["vectoradd_impl3"]
    p = {"vals": {"n_elems": str(n), "input_a": str(a), "input_b": str(b)}}
    (tmp_path / "img.r2").write_bytes(struct.pack(f"<{n}Q", *[4 * i for i in range(n)]))
    assert verify.verdict([], verify.result_checks(va, p, {}, image_save=str(tmp_path / "img"))) == "VERIFIED"
    (tmp_path / "img.r2").write_bytes(struct.pack(f"<{n}Q", *[4 * i + (i == 7) for i in range(n)]))
    checks = verify.result_checks(va, p, {}, image_save=str(tmp_path / "img"))
    assert not checks[0]["ok"] and checks[0]["detail"].startswith("1 of 1024")
    (tmp_path / "img.r2").unlink()
    assert not verify.result_checks(va, p, {}, image_save=str(tmp_path / "img"))[0]["ok"]  # missing: fails


def test_host_backing_moves_the_image_out_of_the_gpu_estimate():
    on_gpu, on_host = (plan.plan(ROWS["vectoradd_impl3"], b) for b in ("gpu", "host"))
    assert on_gpu["image_bytes"] > 0 and on_gpu["host_bytes"] == 0
    assert on_host["need_bytes"] == on_gpu["need_bytes"] - on_gpu["image_bytes"]
    assert on_host["host_bytes"] == on_gpu["image_bytes"]
    p = {"missing": [], "need_bytes": 10 << 30, "image_bytes": 30 << 30, "host_bytes": 30 << 30, "backing": "host"}
    assert plan.infeasible(p, 20 << 30, 64 << 30) == ""
    assert "pinned host memory" in plan.infeasible(p, 20 << 30, 16 << 30)
    assert "--backing host" in plan.infeasible(dict(p, backing="gpu", need_bytes=40 << 30), 20 << 30, None)
    assert plan.infeasible(dict(p, missing=["x.dst"]), None, None).startswith("missing input")
