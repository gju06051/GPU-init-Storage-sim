"""run_bam_suite.py --extra-rows: BaM programs with arguments and SSD envelopes of our own."""
import json

import pytest

from ubench.bam import plan, rows


def rows_file(tmp_path, *records):
    path = tmp_path / "rows.jsonl"
    path.write_text("# a comment\n\n" + "\n".join(json.dumps(r) for r in records) + "\n")
    return str(path)


def test_custom_rows_run_with_their_own_envelope(tmp_path):
    path = rows_file(tmp_path, {"name": "blk_fast_n2", "bench": "block", "ssd": "optane",
                                "args": ["--threads=4096", "--pages=4096", "--page_size=512", "--n_ctrls=2"],
                                "env": {"GPU_UBENCH_SSD_MIOPS": "10", "GPU_UBENCH_SSD_DATA": "none"}})
    (row,) = rows.select("custom", None, make=False, extra=path)
    assert row["group"] == "custom" and row["ref"] is None and row["kind"] == "functional"
    env = rows.row_env(row, plan.plan(row))
    assert env["GPU_UBENCH_SSD_PROFILE"] == "optane" and env["GPU_UBENCH_SSD_MIOPS"] == "10"
    assert env["GPU_UBENCH_SSD_DATA"] == "none"  # the row's own value wins over the plan's
    assert [r["group"] for r in rows.select(None, None, make=False, extra=path)].count("custom") == 1
    assert not [r for r in rows.select("suite", None, make=False, extra=path) if r["group"] == "custom"]


def test_custom_rows_reject_incomplete_rows_and_foreign_variables(tmp_path):
    with pytest.raises(SystemExit, match="without"):
        rows.custom_rows(rows_file(tmp_path, {"name": "x", "bench": "block", "args": []}))
    with pytest.raises(SystemExit, match="GPU_UBENCH_"):
        rows.custom_rows(rows_file(tmp_path, {"name": "x", "bench": "block", "ssd": "optane", "args": [],
                                              "env": {"LD_PRELOAD": "x.so"}}))
    with pytest.raises(SystemExit, match="extra-rows"):
        rows.select("custom", None, make=False)
