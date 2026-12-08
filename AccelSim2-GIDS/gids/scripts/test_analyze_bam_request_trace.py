"""Attribution regressions that total kernel cycles cannot detect."""
import csv
from pathlib import Path
import shutil

import pytest

from analyze_bam_request_trace import analyze, records, window_length

TRACE = Path(__file__).resolve().parents[3] / "docs/data/bam_request_latency_20261123"


def replace_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_verified_trace_replays():
    rows = analyze(TRACE, 4096, require_all_commands=True)
    with (TRACE / "requests.csv").open(newline="") as stream:
        archived = list(csv.DictReader(stream))
    assert [
        {k: "" if v is None else str(v) for k, v in r.items()} for r in rows
    ] == archived


def test_overlapping_device_commands_and_late_join():
    # Two outstanding device commands followed by a separate command.
    assert window_length([(10, 30), (20, 40), (80, 90)], 23, 85) == 22
    assert window_length([(10, 30)], 35, 50) == 0


def test_slot_or_cid_reuse_requires_the_actual_sqe_store(tmp_path):
    shutil.copyfile(TRACE / "warp_events.tsv", tmp_path / "warp_events.tsv")
    cmd = list(records(TRACE / "nvme.tsv"))
    # Same payload and CID. Use the other command's SQE address to force a false match.
    assert cmd[0]["prp1"] == cmd[1]["prp1"] and cmd[0]["cid"] == cmd[1]["cid"]
    cmd[0]["sqe_addr"] = cmd[1]["sqe_addr"]
    replace_rows(tmp_path / "nvme.tsv", cmd)
    with pytest.raises(ValueError, match="Unattributed NVMe command"):
        analyze(tmp_path, 4096, require_all_commands=True)
