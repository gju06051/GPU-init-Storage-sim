"""Regression cases for full-window timing validation and asynchronous launch retries."""
import json

import pytest

import run_bam_request_matrix as matrix


def write_log(directory, windows):
    directory.mkdir(exist_ok=True, parents=True)
    text = "".join(
        f"kernel_name = {' '.join('k' + str(uid) for uid in uids)}\n"
        f"kernel_launch_uid = {' '.join(map(str, uids))}\n"
        f"gpu_sim_cycle = {cycles}\ngpu_tot_sim_cycle = {total}\n"
        for uids, cycles, total in windows
    )
    (directory / "stdout.log").write_text(
        text
        + "gids_nvme_device[0] reads=3 writes=0 completed=3\nGPGPU-Sim: *** exit detected ***\n"
    )


def test_signature_keeps_observed_launch_ids_and_every_checkpoint(tmp_path):
    write_log(tmp_path, [([1, 2], 12, 12), ([3], 4, 16)])
    windows, _ = matrix.signature(tmp_path)
    assert [w["uid"] for w in windows] == ["1 2", "3"]
    write_log(tmp_path, [([1, 3], 12, 12)])
    assert matrix.signature(tmp_path)[0][0]["uid"] == "1 3"
    write_log(tmp_path, [([1, 2], 12, 12), ([2], 4, 16)])
    with pytest.raises(ValueError, match="Duplicate launch IDs"):
        matrix.signature(tmp_path)
    write_log(tmp_path, [([1, 2], 12, 12), ([3], 4, 17)])
    with pytest.raises(ValueError, match="Cumulative time mismatch"):
        matrix.signature(tmp_path)


def test_retry_requires_exact_windows_and_keeps_first_trace(tmp_path, monkeypatch):
    initial = [([1, 2], 12, 12), ([3], 4, 16)]
    rerun = [([1], 5, 5), ([2], 7, 12), ([3], 4, 16)]
    baseline = [([1], 6, 6), ([2], 6, 12), ([3], 4, 16)]
    run = tmp_path / "cells" / "4096B-1ssd" / "sssp"
    archive = tmp_path / "archive"
    write_log(run, initial)
    write_log(archive, baseline)
    controls = tmp_path / "controls" / run.parent.name / run.name
    for index in range(1, 5):
        write_log(controls / str(index), rerun)
    job = {"program": "sssp", "origin": {}, "old": archive}

    def capture(job, path, points, manifest, runtime):
        write_log(path, rerun)
        return matrix.signature(path), 2

    monkeypatch.setattr(matrix, "capture_trace", capture)
    monkeypatch.setattr(matrix, "write_measurement", lambda *args: args[-1])
    selected = matrix.certify_trace(
        job, run, None, None, "map", None, "runtime", matrix.signature(run), 1
    )
    assert selected == controls / "1"
    relation = json.loads((run / "schedule_validation.json").read_text())
    assert relation["trace_candidates"] == 2
    assert relation["unmodified_configuration"]
    (saved,) = list((tmp_path / "schedule_replays").rglob("trace_*/stdout.log"))
    assert matrix.signature(saved.parent)[0][0]["uid"] == "1 2"
    assert matrix.signature(run) == matrix.signature(selected)
