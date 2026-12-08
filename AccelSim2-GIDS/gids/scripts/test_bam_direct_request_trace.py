import csv
import gzip
import json
from types import SimpleNamespace

import pytest

from bam_direct_request_trace import analyze


def write_trace(directory, name, header, records):
    with gzip.open(directory / (name + ".tsv.gz"), "wt", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(header.split())
        writer.writerows(records)


def raw_trace(directory, second_issue, commands):
    write_trace(
        directory,
        "warp_events",
        "event cycle kernel_uid sm dynamic_warp lane_mask lane_addresses",
        [
            ("sq_store", 10, 1, 0, 12, "0x3", "0:0x100,1:0x140"),
            ("sq_store", second_issue, 1, 0, 15, "0x1", "0:0x100"),
        ],
    )
    write_trace(
        directory,
        "nvme",
        "controller qid sq_seq sqe_addr doorbell_cycle post_cycle",
        commands,
    )
    return SimpleNamespace(
        trace=directory,
        out=directory,
        program="readwrite",
        page_bytes=4096,
        ssds=1,
    )


# A batched doorbell releases two SQ slots, then the GPU reuses the first slot.
COMMANDS = [(0, 1, 1, 256, 20, 30), (0, 1, 2, 320, 20, 40), (0, 1, 3, 256, 60, 90)]


def test_batched_submission_and_reused_slot(tmp_path):
    analyze(raw_trace(tmp_path, 50, list(reversed(COMMANDS))))
    result = json.loads((tmp_path / "request_latency.json").read_text())
    group = result["paths"]["direct_nvme"]
    assert result["coverage"]["matched_commands"] == 3
    assert group["mean_dram_cache_cycles"] is None
    assert group["mean_gpu_io_stack_cycles"] == 10
    assert group["mean_storage_wait_cycles"] == 20
    assert group["mean_total_cycles"] == 30


@pytest.mark.parametrize(
    "second_issue,commands,reason",
    [(18, COMMANDS, "Ambiguous reuse"), (50, COMMANDS[:2], "Unmatched writes")],
)
def test_rejects_unjoinable_trace(tmp_path, second_issue, commands, reason):
    with pytest.raises(ValueError, match=reason):
        analyze(raw_trace(tmp_path, second_issue, commands))
