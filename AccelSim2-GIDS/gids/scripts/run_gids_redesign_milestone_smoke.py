#!/usr/bin/env python3
"""Run bounded smoke rows for the GIDS semantic redesign milestones."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def read_rows(summary: Path) -> list[dict[str, str]]:
    with summary.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_single_row(summary: Path) -> dict[str, str]:
    rows = read_rows(summary)
    if len(rows) != 1:
        raise RuntimeError(f"expected one row in {summary}, found {len(rows)}")
    return rows[0]


def int_field(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(float(value)) if value else 0


def int_list_field(row: dict[str, str], key: str) -> list[int]:
    value = row.get(key, "")
    if not value:
        return []
    return [int(part) for part in value.split(",") if part]


def run(cmd: list[str], cwd: Path) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def require_pre_l2_replay(
    row: dict[str, str],
    label: str,
    expect_sq_head_matches_cid: bool = True,
    allow_bounded_status: bool = False,
) -> None:
    allowed_status = {"OK", "MAX_CYCLE_OK"} if allow_bounded_status else {"OK"}
    require(
        row.get("status") in allowed_status,
        f"{label}: status={row.get('status')}",
    )
    created = int_field(row, "gids_total_transactions_created")
    completed = int_field(row, "gids_total_transactions_completed")
    inflight = int_field(row, "gids_total_transactions_inflight")
    replay_req = int_field(row, "gids_total_cache_slot_replay_requests")
    replay_bytes = int_field(row, "gids_total_cache_slot_replay_bytes")
    replay_done = int_field(row, "gids_total_cache_slot_replay_completions")
    replay_return_annotations = int_field(
        row, "gids_total_cache_slot_replay_return_annotations"
    )
    replay_return_chunks = int_field(row, "gids_total_cache_slot_replay_return_chunks")
    replay_return_bytes = int_field(row, "gids_total_cache_slot_replay_return_bytes")
    replay_orphan_req = int_field(
        row, "gids_total_cache_slot_replay_orphan_requests"
    )
    replay_orphan_done = int_field(
        row, "gids_total_cache_slot_replay_orphan_completions"
    )
    replay_tokens_created = int_field(row, "gids_total_shader_replay_tokens_created")
    replay_tokens_issued = int_field(row, "gids_total_shader_replay_tokens_issued")
    replay_tokens_completed = int_field(row, "gids_total_shader_replay_tokens_completed")
    replay_ldst = int_field(row, "gids_total_shader_replay_ldst_instructions")
    original_completions = int_field(row, "gids_total_original_mem_fetch_completions")
    shader_completion_tokens = int_field(row, "gids_total_shader_completion_tokens")
    storage_ops = int_field(row, "gids_total_storage_read_requests") + int_field(
        row, "gids_total_storage_writeback_requests"
    )
    cq_poll_attempts = int_field(row, "gids_total_cq_poll_attempts")
    cq_poll_wait_rounds = int_field(row, "gids_total_cq_poll_wait_rounds")
    cq_poll_hits = int_field(row, "gids_total_cq_poll_hits")
    cq_poll_uops = int_field(row, "gids_total_uop_cq_poll")
    bam_queue_admission_waits = int_field(
        row, "gids_total_bam_queue_admission_wait_events"
    )
    sq_ticket_turn_waits = int_field(
        row, "gids_total_sq_ticket_turn_wait_events"
    )
    bam_busy_state_polls = int_field(row, "gids_total_bam_busy_state_polls")
    polling_warp_reentries = int_field(row, "gids_total_polling_warp_reentries")
    require(created > 0, f"{label}: no GIDS transactions")
    require(completed == created, f"{label}: transaction completion mismatch")
    require(inflight == 0, f"{label}: GIDS transactions did not fully drain")
    require(replay_req > 0, f"{label}: no cache-slot replay requests")
    require(replay_done == replay_req, f"{label}: replay request/completion mismatch")
    require(
        replay_return_annotations > 0,
        f"{label}: original mem_fetch return did not carry replay annotation",
    )
    require(
        replay_return_chunks == replay_req,
        f"{label}: replay return chunk count does not match replay requests",
    )
    require(
        replay_return_bytes == replay_bytes,
        f"{label}: replay return byte count does not match replay bytes",
    )
    require(replay_orphan_req == 0, f"{label}: orphan replay requests observed")
    require(
        replay_orphan_done == 0,
        f"{label}: orphan replay completions observed",
    )
    require(
        replay_tokens_created == replay_req,
        f"{label}: replay token creation does not match replay requests",
    )
    require(
        replay_tokens_issued == replay_req,
        f"{label}: replay token issue does not match replay requests",
    )
    require(
        replay_tokens_completed == replay_req,
        f"{label}: replay token completion does not match replay requests",
    )
    require(
        replay_ldst == replay_req,
        f"{label}: modeled shader LD/ST replay count does not match replay requests",
    )
    require(
        original_completions == created,
        f"{label}: legacy original mem_fetch completion count does not match transactions",
    )
    require(
        shader_completion_tokens == completed,
        f"{label}: shader completion token count does not match completed transactions",
    )
    require(
        cq_poll_hits == storage_ops,
        f"{label}: CQ poll hits do not match completed storage commands",
    )
    require(
        cq_poll_attempts >= cq_poll_hits,
        f"{label}: CQ poll attempts are fewer than poll hits",
    )
    require(
        cq_poll_uops == cq_poll_attempts,
        f"{label}: CQ poll micro-ops do not match poll attempts",
    )
    require(
        polling_warp_reentries
        == cq_poll_attempts
        + bam_queue_admission_waits
        + sq_ticket_turn_waits
        + bam_busy_state_polls,
        f"{label}: polling warp reentries do not match CQ poll, queue-ticket, queue-admission, and busy-page waits",
    )
    require(
        int_field(row, "gids_total_transactions_legacy_l2_bridge") == 0,
        f"{label}: legacy L2 bridge fired in pre-L2 mode",
    )
    require(
        int_field(row, "gids_total_normal_l2_mshr_held_cycles_by_gids") == 0,
        f"{label}: GIDS held normal L2/MSHR cycles",
    )
    require(
        int_field(row, "gids_total_live_page_refs") == 0,
        f"{label}: page refs did not drain",
    )
    if expect_sq_head_matches_cid:
        require(
            int_field(row, "gids_total_sq_head_advance_total")
            == int_field(row, "gids_total_cid_releases"),
            f"{label}: SQ head advance count does not match released CIDs",
        )


def require_no_write_allocate_cross_page_store(
    row: dict[str, str], label: str, expected_chunks: int
) -> None:
    require(row.get("status") == "OK", f"{label}: status={row.get('status')}")
    created = int_field(row, "gids_total_transactions_created")
    completed = int_field(row, "gids_total_transactions_completed")
    inflight = int_field(row, "gids_total_transactions_inflight")
    storage_writes = int_field(row, "gids_total_storage_writeback_requests")
    storage_write_completions = int_field(
        row, "gids_total_storage_writeback_completions"
    )
    replay_req = int_field(row, "gids_total_cache_slot_replay_requests")
    replay_done = int_field(row, "gids_total_cache_slot_replay_completions")
    replay_orphan_req = int_field(
        row, "gids_total_cache_slot_replay_orphan_requests"
    )
    replay_orphan_done = int_field(
        row, "gids_total_cache_slot_replay_orphan_completions"
    )
    require(created > 0, f"{label}: no GIDS transaction")
    require(completed == created, f"{label}: transaction completion mismatch")
    require(inflight == 0, f"{label}: GIDS transactions did not fully drain")
    require(
        int_field(row, "gids_storage_window_matched_accesses") == created,
        f"{label}: storage window did not match one access per transaction",
    )
    require(
        int_field(row, "gids_total_cross_page_requests") == created,
        f"{label}: coalesced store did not split as a cross-page request",
    )
    require(
        int_field(row, "gids_total_misses") == expected_chunks,
        f"{label}: page-miss chunks do not match expected split",
    )
    require(
        storage_writes == expected_chunks,
        f"{label}: storage write commands do not match expected split",
    )
    require(
        storage_write_completions == storage_writes,
        f"{label}: storage write completions did not drain",
    )
    require(
        int_field(row, "gids_total_storage_read_requests") == 0,
        f"{label}: no-write-allocate store issued storage reads",
    )
    require(
        int_field(row, "gids_total_dram_cache_native_read_requests") == 0
        and int_field(row, "gids_total_dram_cache_native_write_requests") == 0,
        f"{label}: no-write-allocate store touched the cache-slot HBM path",
    )
    require(
        replay_req == 0 and replay_done == 0,
        f"{label}: no-write-allocate store should complete via ACK, not replay",
    )
    require(
        int_field(row, "gids_total_cache_slot_ref_acquires") == 0
        and int_field(row, "gids_total_cache_slot_ref_releases") == 0,
        f"{label}: no-write-allocate store pinned cache slots",
    )
    require(replay_orphan_req == 0, f"{label}: orphan replay requests observed")
    require(
        replay_orphan_done == 0,
        f"{label}: orphan replay completions observed",
    )
    require(
        int_field(row, "gids_total_shader_replay_tokens_created") == 0
        and int_field(row, "gids_total_shader_replay_tokens_issued") == 0
        and int_field(row, "gids_total_shader_replay_tokens_completed") == 0,
        f"{label}: no-write-allocate store created shader replay tokens",
    )
    require(
        int_field(row, "gids_total_original_mem_fetch_completions") == created,
        f"{label}: original mem_fetch did not complete once per transaction",
    )
    require(
        int_field(row, "gids_total_shader_completion_tokens") == completed,
        f"{label}: shader completion tokens did not match completed transactions",
    )
    require(
        int_field(row, "gids_total_bam_refcount_acquires") == storage_writes
        and int_field(row, "gids_total_bam_refcount_releases") == storage_writes,
        f"{label}: BaM page-state probe refs do not match split writes",
    )
    require(
        int_field(row, "gids_total_cq_poll_hits") == storage_writes,
        f"{label}: CQ poll hits do not match storage write completions",
    )
    require(
        int_field(row, "gids_total_pcie_write_dma") == storage_writes,
        f"{label}: PCIe write DMA count does not match storage writes",
    )
    require(
        int_field(row, "gids_total_sq_head_advance_total") == storage_writes
        and int_field(row, "gids_total_cid_releases") == storage_writes,
        f"{label}: SQ/CID release counts do not match split writes",
    )
    require(
        int_field(row, "gids_total_transactions_legacy_l2_bridge") == 0,
        f"{label}: legacy L2 bridge fired in pre-L2 mode",
    )
    require(
        int_field(row, "gids_total_normal_l2_mshr_held_cycles_by_gids") == 0,
        f"{label}: GIDS held normal L2/MSHR cycles",
    )
    require(
        int_field(row, "gids_total_live_page_refs") == 0,
        f"{label}: page refs did not drain",
    )


def report_fields(label: str, row: dict[str, str]) -> dict[str, str]:
    keys = [
        "status",
        "gids_active_partitions",
        "gids_storage_window_count",
        "gids_storage_window_bytes",
        "gids_storage_window_matched_accesses",
        "gids_storage_window_unmatched_accesses",
        "gids_total_accesses",
        "gids_total_transactions_created",
        "gids_total_transactions_completed",
        "gids_total_transactions_inflight",
        "gids_total_hits",
        "gids_total_misses",
        "gids_total_busy_waits",
        "gids_max_waiters_per_page",
        "gids_total_cross_page_requests",
        "gids_total_cross_page_bytes",
        "gids_total_storage_read_requests",
        "gids_total_storage_read_completions",
        "gids_total_storage_writeback_requests",
        "gids_total_storage_writeback_completions",
        "gids_total_direct_io_read_requests",
        "gids_total_direct_io_write_requests",
        "gids_total_direct_io_completions",
        "gids_direct_io_queue_selections",
        "gids_total_dirty_evictions",
        "gids_total_bam_dirty_victim_writebacks",
        "gids_total_dram_cache_writeback_native_read_requests",
        "gids_total_dram_cache_native_read_requests",
        "gids_total_dram_cache_native_write_requests",
        "gids_total_pre_l2_pseudo_ops",
        "gids_total_cache_slot_replay_requests",
        "gids_total_cache_slot_replay_completions",
        "gids_total_cache_slot_replay_return_annotations",
        "gids_total_cache_slot_replay_return_chunks",
        "gids_total_cache_slot_replay_return_bytes",
        "gids_total_cache_slot_replay_orphan_requests",
        "gids_total_cache_slot_replay_orphan_completions",
        "gids_total_cache_slot_ref_acquires",
        "gids_total_cache_slot_ref_releases",
        "gids_total_shader_replay_tokens_created",
        "gids_total_shader_replay_tokens_issued",
        "gids_total_shader_replay_tokens_completed",
        "gids_total_shader_replay_ldst_instructions",
        "gids_total_shader_replay_ldst_wait_cycles",
        "gids_total_shader_completion_tokens",
        "gids_total_original_mem_fetch_completions",
        "gids_total_uop_match_page",
        "gids_total_uop_cache_probe",
        "gids_total_uop_build_nvme_cmd",
        "gids_total_uop_cache_slot_replay",
        "gids_total_hbm_hit_read_requests",
        "gids_total_hbm_hit_write_requests",
        "gids_total_hbm_fill_requests",
        "gids_total_refcounted_pages",
        "gids_total_live_page_refs",
        "gids_total_sq_tail_wraps",
        "gids_total_cq_tail_wraps",
        "gids_total_sq_completion_holes",
        "gids_total_sq_out_of_order_completions",
        "gids_total_sq_head_advance_total",
        "gids_total_cid_allocations",
        "gids_total_cid_releases",
        "gids_max_sq_occupancy",
        "gids_max_cq_occupancy",
        "gids_max_cid_occupancy",
        "gids_total_bam_second_reads",
        "gids_total_bam_pc_q_tail_fetch_adds",
        "gids_total_bam_pc_q_lock_acquires",
        "gids_total_bam_extra_reads_updates",
        "gids_total_cq_poll_attempts",
        "gids_total_cq_poll_hits",
        "gids_total_cq_poll_misses",
        "gids_total_cq_poll_cycles",
        "gids_total_cq_poll_wait_rounds",
        "gids_total_cq_poll_wait_cycles",
        "gids_max_cq_poll_wait_cycles",
        "gids_total_uop_cq_poll",
        "gids_total_sq_ticket_turn_wait_events",
        "gids_max_sq_ticket_turn_wait_cycles",
        "gids_total_sq_resident_ticket_events",
        "gids_total_sq_resident_ticket_wait_events",
        "gids_total_sq_resident_ticket_commits",
        "gids_total_polling_warp_reentries",
        "gids_total_polling_warp_cycles",
        "gids_total_pcie_sqe_fetches",
        "gids_total_pcie_prp_fetches",
        "gids_total_pcie_read_dma",
        "gids_total_pcie_write_dma",
        "gids_total_pcie_cqe_writes",
        "gids_total_pcie_fabric_events",
        "gids_total_pcie_fabric_bytes",
        "gids_total_pcie_fabric_service_cycles",
        "gids_total_pcie_fabric_queue_delay",
        "gids_total_pcie_fabric_g2d_events",
        "gids_total_pcie_fabric_d2g_events",
        "gids_total_pcie_fabric_mmio_events",
        "gids_total_swarmio_dispatch_fetches",
        "gids_total_swarmio_dispatch_sqe_fetched",
        "gids_max_swarmio_dispatch_batch",
        "analysis_gids_swarmio_sqe_fetched_per_dispatch",
        "gids_total_swarmio_commit_queue_full",
        "gids_total_swarmio_commit_queue_wait_events",
        "gids_total_swarmio_commit_queue_wait_cycles",
        "gids_max_swarmio_commit_queue_wait_cycles",
        "gids_total_swarmio_commit_enqueues",
        "gids_total_swarmio_commit_completions",
        "gids_total_swarmio_worker_dma_requests",
        "gids_total_transactions_legacy_l2_bridge",
        "gids_total_normal_l2_mshr_held_cycles_by_gids",
        "l2_accesses",
        "l2_misses",
    ]
    return {"row": label, **{key: row.get(key, "") for key in keys}}


def write_reports(out_dir: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    csv_path = out_dir / "milestone_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / "milestone_report.md"
    headers = [
        "row",
        "status",
        "gids_active_partitions",
        "gids_storage_window_count",
        "gids_storage_window_bytes",
        "gids_storage_window_matched_accesses",
        "gids_storage_window_unmatched_accesses",
        "gids_total_accesses",
        "gids_total_transactions_created",
        "gids_total_transactions_completed",
        "gids_total_transactions_inflight",
        "gids_total_hits",
        "gids_total_misses",
        "gids_total_busy_waits",
        "gids_max_waiters_per_page",
        "gids_total_cross_page_requests",
        "gids_total_cross_page_bytes",
        "gids_total_storage_read_requests",
        "gids_total_storage_read_completions",
        "gids_total_storage_writeback_requests",
        "gids_total_storage_writeback_completions",
        "gids_total_direct_io_read_requests",
        "gids_total_direct_io_write_requests",
        "gids_total_direct_io_completions",
        "gids_direct_io_queue_selections",
        "gids_total_dirty_evictions",
        "gids_total_bam_dirty_victim_writebacks",
        "gids_total_dram_cache_native_read_requests",
        "gids_total_dram_cache_native_write_requests",
        "gids_total_pre_l2_pseudo_ops",
        "gids_total_cache_slot_replay_requests",
        "gids_total_cache_slot_replay_return_annotations",
        "gids_total_cache_slot_replay_return_chunks",
        "gids_total_cache_slot_replay_return_bytes",
        "gids_total_cache_slot_replay_orphan_requests",
        "gids_total_cache_slot_replay_orphan_completions",
        "gids_total_cache_slot_ref_acquires",
        "gids_total_cache_slot_ref_releases",
        "gids_total_shader_replay_tokens_created",
        "gids_total_shader_replay_tokens_completed",
        "gids_total_shader_replay_ldst_instructions",
        "gids_total_shader_completion_tokens",
        "gids_total_original_mem_fetch_completions",
        "gids_total_uop_match_page",
        "gids_total_uop_cache_probe",
        "gids_total_uop_build_nvme_cmd",
        "gids_total_uop_cache_slot_replay",
        "gids_total_hbm_hit_read_requests",
        "gids_total_hbm_hit_write_requests",
        "gids_total_hbm_fill_requests",
        "gids_total_live_page_refs",
        "gids_total_sq_tail_wraps",
        "gids_total_cq_tail_wraps",
        "gids_total_sq_completion_holes",
        "gids_total_sq_out_of_order_completions",
        "gids_total_sq_head_advance_total",
        "gids_total_cid_allocations",
        "gids_total_cid_releases",
        "gids_max_sq_occupancy",
        "gids_max_cq_occupancy",
        "gids_max_cid_occupancy",
        "gids_total_bam_second_reads",
        "gids_total_bam_pc_q_tail_fetch_adds",
        "gids_total_bam_pc_q_lock_acquires",
        "gids_total_bam_extra_reads_updates",
        "gids_total_cq_poll_attempts",
        "gids_total_cq_poll_hits",
        "gids_total_cq_poll_misses",
        "gids_total_cq_poll_cycles",
        "gids_total_cq_poll_wait_rounds",
        "gids_total_cq_poll_wait_cycles",
        "gids_max_cq_poll_wait_cycles",
        "gids_total_uop_cq_poll",
        "gids_total_sq_ticket_turn_wait_events",
        "gids_max_sq_ticket_turn_wait_cycles",
        "gids_total_sq_resident_ticket_events",
        "gids_total_sq_resident_ticket_wait_events",
        "gids_total_sq_resident_ticket_commits",
        "gids_total_polling_warp_reentries",
        "gids_total_pcie_sqe_fetches",
        "gids_total_pcie_prp_fetches",
        "gids_total_pcie_read_dma",
        "gids_total_pcie_write_dma",
        "gids_total_pcie_cqe_writes",
        "gids_total_pcie_fabric_events",
        "gids_total_pcie_fabric_queue_delay",
        "gids_total_swarmio_dispatch_fetches",
        "gids_total_swarmio_dispatch_sqe_fetched",
        "gids_max_swarmio_dispatch_batch",
        "analysis_gids_swarmio_sqe_fetched_per_dispatch",
        "gids_total_swarmio_commit_queue_full",
        "gids_total_swarmio_commit_queue_wait_events",
        "gids_total_swarmio_commit_queue_wait_cycles",
        "gids_max_swarmio_commit_queue_wait_cycles",
        "gids_total_swarmio_commit_enqueues",
        "gids_total_swarmio_commit_completions",
        "l2_accesses",
        "l2_misses",
    ]
    lines = [
        "# GIDS redesign milestone smoke report",
        "",
        "`gids_total_pcie_sqe_fetches` is a P2P fetch transaction counter; "
        "SwarmIO may fetch multiple SQEs per transaction, so compare it with "
        "`gids_total_swarmio_dispatch_sqe_fetched` for entry coverage.",
        "",
        "`gids_total_pcie_fabric_*` reports shared GPU-SSD fabric arbitration "
        "after the SwarmIO-style dispatcher/worker/committer ordering is applied.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row.get(header, "") for header in headers) + " |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a compact validation suite for the GIDS pre-L2, cache-slot "
            "replay, BaM page-cache/SQ-CQ, PCIe P2P counter, and backend-split "
            "milestones."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/gids_redesign_milestone_smoke"),
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-cycle", type=int, default=100000)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    integration_root = script_dir.parent
    out_dir = args.out_dir
    if not out_dir.is_absolute():
        out_dir = (integration_root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable
    report_rows: list[dict[str, str]] = []
    accelsim_root = (
        integration_root.parent
        if (integration_root.parent / "gpu_benchmark").exists()
        else integration_root.parents[1]
    )
    graph_manifest = (
        accelsim_root
        / "gpu_benchmark"
        / "benchmarks"
        / "prepare"
        / "gids_graph_embedding_manifest.tsv"
    )

    swarmio_out = out_dir / "cache_slot_replay_swarmio"
    run(
        [
            python,
            str(script_dir / "run_gids_cache_slot_replay_smoke.py"),
            "--out-dir",
            str(swarmio_out),
            "--timeout",
            str(args.timeout),
            "--max-cycle",
            str(args.max_cycle),
        ],
        integration_root,
    )
    swarmio_row = read_single_row(swarmio_out / "summary.csv")
    require_pre_l2_replay(swarmio_row, "swarmio cache-slot replay")
    require(
        int_field(swarmio_row, "gids_total_swarmio_dispatch_fetches") > 0,
        "swarmio backend did not record dispatcher SQE fetches",
    )
    require(
        int_field(swarmio_row, "gids_total_swarmio_dispatch_sqe_fetched")
        >= int_field(swarmio_row, "gids_total_storage_read_requests"),
        "swarmio dispatcher did not cover all storage reads with fetched SQEs",
    )
    require(
        int_field(swarmio_row, "gids_max_swarmio_dispatch_batch") > 0,
        "swarmio dispatcher max SQE fetch batch was not reported",
    )
    require(
        int_field(swarmio_row, "gids_total_swarmio_worker_dma_requests") > 0,
        "swarmio backend did not record worker DMA requests",
    )
    report_rows.append(report_fields("swarmio_replay", swarmio_row))

    swarmio_commit_wait_out = out_dir / "swarmio_commit_queue_wait"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_scada",
            "--benchmarks",
            "gids_scada_random_read_env",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--summary-check-expected-partitions",
            "none",
            "--gids-storage-window-file",
            "auto",
            "--gids-page-size",
            "512",
            "--gids-cache-capacity",
            "16384",
            "--gids-num-queues",
            "1",
            "--gids-sq-depth",
            "8",
            "--gids-cq-depth",
            "8",
            "--gids-cid-count",
            "8",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "swarmio_artifact",
            "--gids-sched-instances",
            "1",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "1",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-swarmio-worker-queue-size",
            "8",
            "--gids-swarmio-commit-queue-size",
            "1",
            "--gids-swarmio-commit-cycles",
            "10000",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--extra-env",
            "GIDS_SCADA_MODE=read",
            "--extra-env",
            "GIDS_SCADA_THREADS=64",
            "--extra-env",
            "GIDS_SCADA_READS_PER_THREAD=1",
            "--extra-env",
            "GIDS_SCADA_PASSES=1",
            "--extra-env",
            "GIDS_SCADA_QUEUE_PAIRS=1",
            "--extra-env",
            "GIDS_SCADA_RECORD_BYTES=512",
            "--extra-env",
            "GIDS_SCADA_LOCALITY_PAGES=64",
            "--extra-env",
            "GIDS_SCADA_PARTITION_SPREAD=off",
            "--out-dir",
            str(swarmio_commit_wait_out),
        ],
        integration_root,
    )
    swarmio_commit_wait_row = read_single_row(
        swarmio_commit_wait_out / "summary.csv"
    )
    require_pre_l2_replay(
        swarmio_commit_wait_row,
        "SwarmIO commit queue wait",
        allow_bounded_status=True,
    )
    commit_enqueues = int_field(
        swarmio_commit_wait_row, "gids_total_swarmio_commit_enqueues"
    )
    require(
        commit_enqueues
        == int_field(swarmio_commit_wait_row, "gids_total_storage_read_requests"),
        "SwarmIO commit wait row did not enqueue one commit per storage read",
    )
    require(
        int_field(swarmio_commit_wait_row, "gids_total_swarmio_commit_completions")
        == commit_enqueues,
        "SwarmIO commit wait row did not complete all commit queue entries",
    )
    require(
        int_field(swarmio_commit_wait_row, "gids_total_swarmio_commit_queue_full")
        > 0,
        "SwarmIO commit wait row did not exert commit queue pressure",
    )
    require(
        int_field(
            swarmio_commit_wait_row, "gids_total_swarmio_commit_queue_wait_events"
        )
        > 0,
        "SwarmIO commit wait row did not report commit queue wait events",
    )
    require(
        int_field(
            swarmio_commit_wait_row, "gids_total_swarmio_commit_queue_wait_cycles"
        )
        > 0,
        "SwarmIO commit wait row did not report commit queue wait cycles",
    )
    require(
        int_field(swarmio_commit_wait_row, "gids_max_swarmio_commit_queue")
        == 1,
        "SwarmIO commit wait row did not reach the configured commit queue depth",
    )
    report_rows.append(
        report_fields("swarmio_commit_queue_wait", swarmio_commit_wait_row)
    )

    direct_raw_out = out_dir / "direct_raw_no_cache_match"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_scada",
            "--benchmarks",
            "gids_scada_random_read_env",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--summary-check-expected-partitions",
            "none",
            "--gids-storage-window-file",
            "auto",
            "--gids-page-size",
            "512",
            "--gids-cache-capacity",
            "16384",
            "--gids-num-queues",
            "4",
            "--gids-sq-depth",
            "8",
            "--gids-cq-depth",
            "8",
            "--gids-cid-count",
            "8",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "4",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--gids-direct-io-mode",
            "1",
            "--extra-env",
            "GIDS_SCADA_MODE=read",
            "--extra-env",
            "GIDS_SCADA_THREADS=1",
            "--extra-env",
            "GIDS_SCADA_READS_PER_THREAD=32",
            "--extra-env",
            "GIDS_SCADA_PASSES=1",
            "--extra-env",
            "GIDS_SCADA_QUEUE_PAIRS=4",
            "--extra-env",
            "GIDS_SCADA_RECORD_BYTES=512",
            "--extra-env",
            "GIDS_SCADA_LOCALITY_PAGES=1",
            "--extra-env",
            "GIDS_SCADA_BLOCK_SIZE=1",
            "--extra-env",
            "GIDS_SCADA_PRODUCER_MODE=persistent_burst",
            "--extra-env",
            "GIDS_SCADA_BURST_LOADS=32",
            "--extra-env",
            "GIDS_SCADA_PARTITION_SPREAD=on",
            "--extra-env",
            "GIDS_DIRECT_IO_QUEUE_POLICY=bam_round_robin",
            "--out-dir",
            str(direct_raw_out),
        ],
        integration_root,
    )
    direct_raw_row = read_single_row(direct_raw_out / "summary.csv")
    accesses = int_field(direct_raw_row, "gids_total_accesses")
    direct_reads = int_field(direct_raw_row, "gids_total_direct_io_read_requests")
    require(accesses > 0, "Direct raw guard did not generate any GIDS access")
    require(
        direct_reads == accesses,
        "Direct raw guard did not issue one raw read per GIDS access",
    )
    require(
        int_field(direct_raw_row, "gids_total_direct_io_completions")
        == direct_reads,
        "Direct raw guard did not complete all raw direct I/O commands",
    )
    require(
        int_field(direct_raw_row, "gids_total_storage_read_requests")
        == direct_reads,
        "Direct raw guard storage read count does not match direct reads",
    )
    require(
        int_field(direct_raw_row, "gids_total_storage_read_completions")
        == direct_reads,
        "Direct raw guard storage completion count does not match direct reads",
    )
    queue_selections = int_list_field(
        direct_raw_row, "gids_direct_io_queue_selections"
    )
    require(
        len(queue_selections) >= 4
        and queue_selections[:4] == [direct_reads // 4] * 4,
        "Direct raw guard did not follow BaM round-robin queue selection",
    )
    require(
        int_field(direct_raw_row, "gids_total_cache_probes") == 0,
        "Direct raw guard should bypass software DRAM-cache probes",
    )
    require(
        int_field(direct_raw_row, "gids_total_cache_slot_replay_requests") == 0
        and int_field(direct_raw_row, "gids_total_cache_slot_replay_completions")
        == 0,
        "Direct raw guard should not create cache-slot replay traffic",
    )
    require(
        int_field(direct_raw_row, "gids_total_uop_match_page") == 0
        and int_field(direct_raw_row, "gids_total_uop_cache_probe") == 0,
        "Direct raw guard should not issue page-match/cache-probe micro-ops",
    )
    require(
        int_field(direct_raw_row, "gids_total_uop_build_nvme_cmd")
        == direct_reads,
        "Direct raw guard should build one NVMe command per direct read",
    )
    require(
        int_field(direct_raw_row, "gids_total_transactions_created")
        == accesses
        and int_field(direct_raw_row, "gids_total_transactions_completed")
        == accesses,
        "Direct raw guard transaction accounting did not close",
    )
    require(
        int_field(direct_raw_row, "gids_total_transactions_inflight") == 0,
        "Direct raw guard left GIDS transactions inflight",
    )
    require(
        int_field(direct_raw_row, "gids_total_shader_completion_tokens")
        == accesses,
        "Direct raw guard shader completion tokens did not match transactions",
    )
    report_rows.append(report_fields("direct_raw_no_cache_match", direct_raw_row))

    target_out = out_dir / "cache_slot_replay_target_ssd"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_micro",
            "--benchmarks",
            "gids_window_read_tiny",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--gids-cache-capacity",
            "16384",
            "--gids-page-size",
            "4096",
            "--gids-num-queues",
            "4",
            "--gids-storage-window-file",
            "auto",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "8",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "4",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--summary-check-expected-partitions",
            "none",
            "--out-dir",
            str(target_out),
        ],
        integration_root,
    )
    target_row = read_single_row(target_out / "summary.csv")
    require_pre_l2_replay(target_row, "target SSD envelope replay")
    require(
        int_field(target_row, "gids_total_swarmio_dispatch_fetches") == 0,
        "target backend should not use SwarmIO SQ dispatch",
    )
    require(
        int_field(target_row, "gids_total_swarmio_worker_dma_requests") == 0,
        "target backend should not use SwarmIO worker DMA",
    )
    require(
        int_field(target_row, "gids_total_pcie_sqe_fetches") > 0,
        "target backend did not record SQE P2P fetches",
    )
    require(
        int_field(target_row, "gids_total_pcie_read_dma") > 0,
        "target backend did not record read DMA P2P events",
    )
    report_rows.append(report_fields("target_ssd_replay", target_row))

    mixed_native_out = out_dir / "mixed_native_storage_warp_guard"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_micro",
            "--benchmarks",
            "gids_mixed_native_storage_warp_tiny",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--gids-cache-capacity",
            "16384",
            "--gids-page-size",
            "4096",
            "--gids-num-queues",
            "4",
            "--gids-storage-window-file",
            "auto",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "4",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--summary-check-expected-partitions",
            "none",
            "--out-dir",
            str(mixed_native_out),
        ],
        integration_root,
    )
    mixed_native_row = read_single_row(mixed_native_out / "summary.csv")
    require_pre_l2_replay(mixed_native_row, "mixed native/GIDS warp guard")
    require(
        int_field(mixed_native_row, "gids_storage_window_matched_accesses")
        == int_field(mixed_native_row, "gids_total_accesses"),
        "mixed native/GIDS row lost a GIDS storage-window access",
    )
    require(
        int_field(mixed_native_row, "gids_storage_window_unmatched_accesses") == 0,
        "mixed native/GIDS row reported unmatched storage-window accesses",
    )
    require(
        int_field(mixed_native_row, "l2_accesses") > 0,
        "mixed native/GIDS row did not preserve native L2 traffic",
    )
    require(
        int_field(mixed_native_row, "gids_total_storage_read_requests")
        == int_field(mixed_native_row, "gids_total_misses"),
        "mixed native/GIDS row storage reads do not match GIDS cache misses",
    )
    report_rows.append(
        report_fields("mixed_native_storage_warp", mixed_native_row)
    )

    same_page_coalesce_out = out_dir / "same_page_global_coalesce_guard"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_scada",
            "--benchmarks",
            "gids_scada_random_read_env",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--summary-check-expected-partitions",
            "none",
            "--gids-storage-window-file",
            "auto",
            "--gids-page-size",
            "512",
            "--gids-cache-capacity",
            "512",
            "--gids-num-queues",
            "4",
            "--gids-sq-depth",
            "8",
            "--gids-cq-depth",
            "8",
            "--gids-cid-count",
            "8",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "4",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--extra-env",
            "GIDS_SCADA_MODE=read",
            "--extra-env",
            "GIDS_SCADA_THREADS=128",
            "--extra-env",
            "GIDS_SCADA_READS_PER_THREAD=1",
            "--extra-env",
            "GIDS_SCADA_PASSES=1",
            "--extra-env",
            "GIDS_SCADA_QUEUE_PAIRS=4",
            "--extra-env",
            "GIDS_SCADA_RECORD_BYTES=512",
            "--extra-env",
            "GIDS_SCADA_LOCALITY_PAGES=1",
            "--extra-env",
            "GIDS_SCADA_PARTITION_SPREAD=off",
            "--out-dir",
            str(same_page_coalesce_out),
        ],
        integration_root,
    )
    same_page_coalesce_row = read_single_row(
        same_page_coalesce_out / "summary.csv"
    )
    require_pre_l2_replay(
        same_page_coalesce_row, "same-page global coalescing guard"
    )
    same_page_accesses = int_field(same_page_coalesce_row, "gids_total_accesses")
    require(
        same_page_accesses > 1,
        "same-page coalescing row did not generate multiple GIDS accesses",
    )
    require(
        int_field(same_page_coalesce_row, "gids_total_misses") == 1,
        "same-page coalescing row did not collapse to one cache miss",
    )
    require(
        int_field(same_page_coalesce_row, "gids_total_storage_read_requests") == 1
        and int_field(
            same_page_coalesce_row, "gids_total_storage_read_completions"
        )
        == 1,
        "same-page coalescing row did not collapse to one storage read",
    )
    require(
        int_field(same_page_coalesce_row, "gids_total_hbm_fill_requests") == 1,
        "same-page coalescing row did not collapse to one HBM fill",
    )
    require(
        int_field(same_page_coalesce_row, "gids_total_busy_waits")
        >= same_page_accesses - 1,
        "same-page coalescing row did not put non-owner accesses behind BUSY waiters",
    )
    require(
        int_field(same_page_coalesce_row, "gids_max_waiters_per_page")
        >= same_page_accesses,
        "same-page coalescing row did not fan in all requests to one page entry",
    )
    require(
        int_field(same_page_coalesce_row, "gids_total_cache_slot_replay_requests")
        == same_page_accesses
        and int_field(
            same_page_coalesce_row, "gids_total_cache_slot_replay_completions"
        )
        == same_page_accesses,
        "same-page coalescing row did not replay one cache-slot load per access",
    )
    report_rows.append(
        report_fields("same_page_global_coalesce", same_page_coalesce_row)
    )

    global_prepopulate_out = out_dir / "global_prepopulate_cache_api_only"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--manifest",
            str(graph_manifest),
            "--benchmarks",
            "gids_graph_embedding_env",
            "--latencies",
            "20",
            "--queue-limits",
            "64",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--summary-check-fail-on",
            "never",
            "--completion-driven-gids-drain",
            "on",
            "--summary-check-expected-partitions",
            "none",
            "--core-granularity-profile",
            "off",
            "--gids-storage-window-file",
            "auto",
            "--gids-storage-window-fallback",
            "none",
            "--gids-page-size",
            "16",
            "--gids-cache-capacity",
            "4096",
            "--gids-num-queues",
            "4",
            "--gids-sq-depth",
            "64",
            "--gids-cq-depth",
            "64",
            "--gids-cid-count",
            "64",
            "--gids-cache-replacement",
            "clock",
            "--gids-direct-io-mode",
            "0",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "16",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "10",
            "--gids-target-unit-bytes",
            "16",
            "--gids-storage-backend-model",
            "swarmio_artifact",
            "--gids-sched-instances",
            "8",
            "--gids-swarmio-io-unit-bytes",
            "16",
            "--gids-swarmio-service-units",
            "4",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-swarmio-worker-queue-size",
            "4096",
            "--gids-swarmio-commit-queue-size",
            "0",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--extra-env",
            "GIDS_GRAPH_MODE=frontier_bfs_atomic_queue",
            "--extra-env",
            "GIDS_GRAPH_ALLOC_MODE=gids",
            "--extra-env",
            "GIDS_GRAPH_PATTERN=sequential",
            "--extra-env",
            "GIDS_GRAPH_REQUESTS=64",
            "--extra-env",
            "GIDS_GRAPH_ENTRIES=256",
            "--extra-env",
            "GIDS_GRAPH_DIM=4",
            "--extra-env",
            "GIDS_GRAPH_LOCALITY=64",
            "--extra-env",
            "GIDS_GRAPH_ITERS=2",
            "--extra-env",
            "GIDS_GRAPH_BLOCK_SIZE=32",
            "--extra-env",
            "GIDS_CACHE_PREPOPULATE_WINDOWS=1",
            "--out-dir",
            str(global_prepopulate_out),
        ],
        integration_root,
    )
    global_prepopulate_row = read_single_row(
        global_prepopulate_out / "summary.csv"
    )
    require_pre_l2_replay(
        global_prepopulate_row, "global prepopulate cache API-only guard"
    )
    global_prepopulate_accesses = int_field(
        global_prepopulate_row, "gids_total_accesses"
    )
    global_prepopulate_replays = int_field(
        global_prepopulate_row, "gids_total_cache_slot_replay_requests"
    )
    require(
        int_field(global_prepopulate_row, "gids_active_partitions") > 1,
        "global prepopulate guard did not exercise multiple native partitions",
    )
    require(
        global_prepopulate_accesses > 0,
        "global prepopulate guard did not generate GIDS accesses",
    )
    require(
        int_field(global_prepopulate_row, "gids_storage_window_matched_accesses")
        == global_prepopulate_accesses,
        "global prepopulate guard lost storage-window matches",
    )
    require(
        int_field(global_prepopulate_row, "gids_storage_window_unmatched_accesses")
        == 0,
        "global prepopulate guard leaked unmatched storage-window accesses",
    )
    require(
        int_field(global_prepopulate_row, "gids_total_misses") == 0,
        "global prepopulate guard observed cache misses",
    )
    require(
        int_field(global_prepopulate_row, "gids_total_storage_read_requests") == 0
        and int_field(
            global_prepopulate_row, "gids_total_storage_read_completions"
        )
        == 0,
        "global prepopulate guard issued storage reads",
    )
    require(
        int_field(global_prepopulate_row, "gids_total_hbm_fill_requests") == 0,
        "global prepopulate guard issued HBM fills",
    )
    require(
        int_field(global_prepopulate_row, "gids_total_hits")
        == global_prepopulate_replays,
        "global prepopulate guard hit count does not match cache-slot replays",
    )
    require(
        int_field(global_prepopulate_row, "gids_total_hbm_hit_read_requests")
        == global_prepopulate_replays,
        "global prepopulate guard did not serve each replay through HBM hit reads",
    )
    require(
        int_field(global_prepopulate_row, "gids_total_cache_slot_ref_acquires")
        == global_prepopulate_replays
        and int_field(
            global_prepopulate_row, "gids_total_cache_slot_ref_releases"
        )
        == global_prepopulate_replays,
        "global prepopulate guard cache-slot refs did not balance per replay",
    )
    report_rows.append(
        report_fields("global_prepopulate_cache_api_only", global_prepopulate_row)
    )

    target_partition_one_out = out_dir / "target_partitions1_window_guard"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_scada",
            "--benchmarks",
            "gids_scada_random_read_env",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--gids-completion-drain-max-extra-cycle",
            "500000",
            "--summary-check-expected-partitions",
            "none",
            "--gids-storage-window-file",
            "auto",
            "--gids-page-size",
            "512",
            "--gids-cache-capacity",
            "16384",
            "--gids-num-queues",
            "4",
            "--gids-sq-depth",
            "8",
            "--gids-cq-depth",
            "8",
            "--gids-cid-count",
            "8",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-partitions",
            "1",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "4",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "4",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--extra-env",
            "GIDS_SCADA_MODE=read",
            "--extra-env",
            "GIDS_SCADA_THREADS=32",
            "--extra-env",
            "GIDS_SCADA_READS_PER_THREAD=1",
            "--extra-env",
            "GIDS_SCADA_PASSES=1",
            "--extra-env",
            "GIDS_SCADA_QUEUE_PAIRS=4",
            "--extra-env",
            "GIDS_SCADA_RECORD_BYTES=512",
            "--extra-env",
            "GIDS_SCADA_LOCALITY_PAGES=32",
            "--extra-env",
            "GIDS_SCADA_PARTITION_SPREAD=on",
            "--out-dir",
            str(target_partition_one_out),
        ],
        integration_root,
    )
    target_partition_one_row = read_single_row(
        target_partition_one_out / "summary.csv"
    )
    require_pre_l2_replay(
        target_partition_one_row, "target-partitions=1 storage-window guard"
    )
    target_partition_one_accesses = int_field(
        target_partition_one_row, "gids_total_accesses"
    )
    require(
        int_field(target_partition_one_row, "gids_active_partitions") > 1,
        "target-partitions=1 row did not spread GIDS traffic across native partitions",
    )
    require(
        int_field(target_partition_one_row, "gids_storage_window_count") == 1,
        "target-partitions=1 row did not install one storage window",
    )
    require(
        int_field(target_partition_one_row, "gids_storage_window_matched_accesses")
        == target_partition_one_accesses,
        "target-partitions=1 row lost storage-window matches",
    )
    require(
        int_field(target_partition_one_row, "gids_storage_window_unmatched_accesses")
        == 0,
        "target-partitions=1 row leaked unmatched storage-window accesses",
    )
    require(
        int_field(target_partition_one_row, "gids_total_storage_read_requests")
        == target_partition_one_accesses,
        "target-partitions=1 row did not issue one storage read per access",
    )
    require(
        int_field(target_partition_one_row, "gids_total_pcie_sqe_fetches") > 0
        and int_field(target_partition_one_row, "gids_total_pcie_read_dma") > 0
        and int_field(target_partition_one_row, "gids_total_pcie_cqe_writes") > 0,
        "target-partitions=1 row did not exercise SQE/read-DMA/CQE P2P events",
    )
    require(
        int_field(target_partition_one_row, "gids_total_swarmio_dispatch_fetches")
        == 0,
        "target-partitions=1 target backend unexpectedly used SwarmIO dispatcher",
    )
    report_rows.append(
        report_fields("target_partitions1_window_guard", target_partition_one_row)
    )

    reorder_out = out_dir / "out_of_order_target_ssd"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_micro",
            "--benchmarks",
            "gids_window_read_tiny",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--gids-cache-capacity",
            "16384",
            "--gids-page-size",
            "4096",
            "--gids-num-queues",
            "1",
            "--gids-storage-window-file",
            "auto",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "8",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "4",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--summary-check-expected-partitions",
            "none",
            "--extra-env",
            "GIDS_DEBUG_REORDER_COMPLETIONS=1",
            "--out-dir",
            str(reorder_out),
        ],
        integration_root,
    )
    reorder_row = read_single_row(reorder_out / "summary.csv")
    require_pre_l2_replay(reorder_row, "out-of-order target SSD replay")
    require(
        int_field(reorder_row, "gids_total_sq_out_of_order_completions") > 0,
        "out-of-order SQ/CQ smoke did not observe reordered completions",
    )
    require(
        int_field(reorder_row, "gids_total_sq_completion_holes") > 0,
        "out-of-order SQ/CQ smoke did not observe SQ completion holes",
    )
    reorder_storage_ops = int_field(
        reorder_row, "gids_total_storage_read_requests"
    ) + int_field(reorder_row, "gids_total_storage_writeback_requests")
    require(
        reorder_storage_ops > 0,
        "out-of-order SQ/CQ smoke did not issue storage commands",
    )
    require(
        int_field(reorder_row, "gids_total_sq_head_advance_total")
        == reorder_storage_ops,
        "out-of-order SQ/CQ smoke did not eventually release all SQ entries",
    )
    require(
        int_field(reorder_row, "gids_total_cid_releases") == reorder_storage_ops,
        "out-of-order SQ/CQ smoke did not eventually release all CIDs",
    )
    report_rows.append(report_fields("target_ssd_out_of_order", reorder_row))

    queue_wrap_out = out_dir / "queue_wrap_target_ssd"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_micro",
            "--benchmarks",
            "gids_window_read_tiny",
            "--latencies",
            "20",
            "--queue-limits",
            "2",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--gids-cache-capacity",
            "16384",
            "--gids-page-size",
            "4096",
            "--gids-num-queues",
            "1",
            "--gids-sq-depth",
            "2",
            "--gids-cq-depth",
            "2",
            "--gids-cid-count",
            "2",
            "--gids-storage-window-file",
            "auto",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "1",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "1",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--summary-check-expected-partitions",
            "none",
            "--out-dir",
            str(queue_wrap_out),
        ],
        integration_root,
    )
    queue_wrap_row = read_single_row(queue_wrap_out / "summary.csv")
    require_pre_l2_replay(queue_wrap_row, "SQ/CQ wrap target SSD")
    require(
        int_field(queue_wrap_row, "gids_total_sq_tail_wraps")
        + int_field(queue_wrap_row, "gids_total_cq_tail_wraps")
        > 0,
        "small-depth SQ/CQ smoke did not wrap",
    )
    require(
        int_field(queue_wrap_row, "gids_total_cid_allocations")
        == int_field(queue_wrap_row, "gids_total_cid_releases"),
        "CID allocations/releases did not balance",
    )
    require(
        int_field(queue_wrap_row, "gids_max_sq_occupancy") == 2,
        "small-depth SQ did not reach configured depth",
    )
    require(
        int_field(queue_wrap_row, "gids_max_cq_occupancy") == 2,
        "small-depth CQ did not reach configured depth",
    )
    require(
        int_field(queue_wrap_row, "gids_max_cid_occupancy") == 2,
        "small-depth CID did not reach configured count",
    )
    report_rows.append(report_fields("queue_wrap_target_ssd", queue_wrap_row))

    dirty_out = out_dir / "dirty_writeback_target_ssd"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_micro",
            "--benchmarks",
            "gids_dirty_write_tiny",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--summary-check-expected-partitions",
            "none",
            "--gids-storage-window-file",
            "auto",
            "--gids-page-size",
            "4096",
            "--gids-cache-capacity",
            "4096",
            "--gids-num-queues",
            "4",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "4",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "4",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--out-dir",
            str(dirty_out),
        ],
        integration_root,
    )
    dirty_row = read_single_row(dirty_out / "summary.csv")
    require_pre_l2_replay(dirty_row, "dirty writeback target SSD")
    dirty_evictions = int_field(dirty_row, "gids_total_dirty_evictions")
    writeback_requests = int_field(dirty_row, "gids_total_storage_writeback_requests")
    writeback_completions = int_field(
        dirty_row, "gids_total_storage_writeback_completions"
    )
    read_requests = int_field(dirty_row, "gids_total_storage_read_requests")
    read_completions = int_field(dirty_row, "gids_total_storage_read_completions")
    require(dirty_evictions > 0, "dirty writeback row did not evict dirty pages")
    require(
        writeback_requests == dirty_evictions,
        "dirty writeback requests do not match dirty evictions",
    )
    require(
        writeback_completions == writeback_requests,
        "dirty writeback completions did not drain",
    )
    require(
        read_completions == read_requests,
        "dirty writeback row storage reads did not drain",
    )
    require(
        int_field(dirty_row, "gids_total_bam_dirty_victim_writebacks")
        == dirty_evictions,
        "BaM dirty-victim writeback counter does not match dirty evictions",
    )
    require(
        int_field(dirty_row, "gids_total_dram_cache_writeback_native_read_requests")
        >= writeback_requests,
        "dirty writeback row did not stage victim pages through native HBM reads",
    )
    require(
        int_field(dirty_row, "gids_total_pcie_write_dma") == writeback_requests,
        "dirty writeback row did not issue one write DMA per storage writeback",
    )
    require(
        int_field(dirty_row, "gids_total_sq_head_advance_total")
        == read_requests + writeback_requests,
        "dirty writeback SQ head advances do not match read+writeback commands",
    )
    report_rows.append(report_fields("dirty_writeback_target_ssd", dirty_row))

    second_read_out = out_dir / "bam_second_read_target_ssd"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--preset",
            "accelsim_gids_scada",
            "--benchmarks",
            "gids_scada_random_read_env",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--gids-completion-drain-max-extra-cycle",
            "500000",
            "--summary-check-expected-partitions",
            "none",
            "--gids-storage-window-file",
            "auto",
            "--gids-page-size",
            "512",
            "--gids-cache-capacity",
            "16384",
            "--gids-num-queues",
            "4",
            "--gids-sq-depth",
            "8",
            "--gids-cq-depth",
            "8",
            "--gids-cid-count",
            "8",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "128",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "512",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "4",
            "--gids-swarmio-io-unit-bytes",
            "512",
            "--gids-swarmio-service-units",
            "4",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--gids-bam-second-read",
            "1",
            "--extra-env",
            "GIDS_SCADA_MODE=read",
            "--extra-env",
            "GIDS_SCADA_THREADS=32",
            "--extra-env",
            "GIDS_SCADA_READS_PER_THREAD=1",
            "--extra-env",
            "GIDS_SCADA_PASSES=1",
            "--extra-env",
            "GIDS_SCADA_QUEUE_PAIRS=4",
            "--extra-env",
            "GIDS_SCADA_RECORD_BYTES=512",
            "--extra-env",
            "GIDS_SCADA_LOCALITY_PAGES=32",
            "--extra-env",
            "GIDS_SCADA_PARTITION_SPREAD=on",
            "--out-dir",
            str(second_read_out),
        ],
        integration_root,
    )
    second_read_row = read_single_row(second_read_out / "summary.csv")
    require_pre_l2_replay(
        second_read_row,
        "BaM second-read target SSD",
        expect_sq_head_matches_cid=False,
    )
    accesses = int_field(second_read_row, "gids_total_accesses")
    second_reads = int_field(second_read_row, "gids_total_bam_second_reads")
    storage_reads = int_field(second_read_row, "gids_total_storage_read_requests")
    storage_read_completions = int_field(
        second_read_row, "gids_total_storage_read_completions"
    )
    require(second_reads == accesses, "second-read count does not match accesses")
    require(
        storage_reads == accesses + second_reads,
        "second-read storage request count does not equal primary+second reads",
    )
    require(
        storage_read_completions == storage_reads,
        "second-read storage completions did not drain",
    )
    require(
        int_field(second_read_row, "gids_total_sq_head_advance_total")
        == storage_reads,
        "second-read SQ head advance does not match primary+second SQEs",
    )
    require(
        int_field(second_read_row, "gids_total_bam_pc_q_tail_fetch_adds")
        == second_reads,
        "second-read PC queue tail updates do not match second reads",
    )
    require(
        int_field(second_read_row, "gids_total_bam_pc_q_lock_acquires")
        == second_reads,
        "second-read PC queue lock updates do not match second reads",
    )
    require(
        int_field(second_read_row, "gids_total_bam_extra_reads_updates")
        == second_reads,
        "second-read extra_reads updates do not match second reads",
    )
    require(
        int_field(second_read_row, "gids_total_cid_allocations") == accesses,
        "second-read path allocated a new CID for a second read",
    )
    require(
        int_field(second_read_row, "gids_total_cid_releases") == accesses,
        "second-read path did not release primary CIDs",
    )
    report_rows.append(report_fields("bam_second_read_target_ssd", second_read_row))

    no_write_alloc_out = out_dir / "no_write_allocate_cross_page_store"
    run(
        [
            python,
            str(script_dir / "run_fixed_backend_matrix.py"),
            "--backend",
            "gids",
            "--gids-base-backend",
            "native",
            "--gids-architecture-mode",
            "native",
            "--preset",
            "accelsim_gids_scada",
            "--benchmarks",
            "gids_scada_random_read_env",
            "--latencies",
            "20",
            "--queue-limits",
            "8",
            "--config-variant",
            "a100_1stack",
            "--a100-l2-8mb",
            "--max-cycle",
            str(args.max_cycle),
            "--timeout",
            str(args.timeout),
            "--jobs",
            "1",
            "--summary-check-mode",
            "bounded",
            "--completion-driven-gids-drain",
            "on",
            "--summary-check-expected-partitions",
            "none",
            "--gids-storage-window-file",
            "auto",
            "--gids-page-size",
            "4",
            "--gids-cache-capacity",
            "64",
            "--gids-num-queues",
            "1",
            "--gids-sq-depth",
            "8",
            "--gids-cq-depth",
            "8",
            "--gids-cid-count",
            "8",
            "--gids-dram-cache-path",
            "native",
            "--gids-dram-cache-native-req-bytes",
            "4",
            "--gids-control-path",
            "native",
            "--gids-control-native-req-bytes",
            "32",
            "--gids-target-miops",
            "40",
            "--gids-target-unit-bytes",
            "4",
            "--gids-storage-backend-model",
            "target_ssd_envelope",
            "--gids-sched-instances",
            "1",
            "--gids-swarmio-io-unit-bytes",
            "4",
            "--gids-swarmio-service-units",
            "1",
            "--gids-swarmio-workers-per-service-unit",
            "1",
            "--gids-sq-doorbell-cycles",
            "2",
            "--gids-cq-poll-cycles",
            "3",
            "--gids-intercept-path",
            "pre_l2_pseudo_op",
            "--gids-completion-path",
            "cache_slot_replay",
            "--gids-write-allocate",
            "0",
            "--extra-env",
            "GIDS_SCADA_MODE=write",
            "--extra-env",
            "GIDS_SCADA_THREADS=1",
            "--extra-env",
            "GIDS_SCADA_READS_PER_THREAD=1",
            "--extra-env",
            "GIDS_SCADA_PASSES=1",
            "--extra-env",
            "GIDS_SCADA_ACTIVE_SSDS=1",
            "--extra-env",
            "GIDS_SCADA_QUEUE_PAIRS=1",
            "--extra-env",
            "GIDS_SCADA_RECORD_BYTES=32",
            "--extra-env",
            "GIDS_SCADA_LOCALITY_PAGES=1",
            "--extra-env",
            "GIDS_SCADA_BLOCK_SIZE=1",
            "--extra-env",
            "GIDS_SCADA_PARTITION_SPREAD=off",
            "--out-dir",
            str(no_write_alloc_out),
        ],
        integration_root,
    )
    no_write_alloc_row = read_single_row(no_write_alloc_out / "summary.csv")
    require_no_write_allocate_cross_page_store(
        no_write_alloc_row, "no-write-allocate cross-page store", 8
    )
    report_rows.append(
        report_fields(
            "no_write_allocate_cross_page_store", no_write_alloc_row
        )
    )

    l2_out = out_dir / "l2_reuse"
    run(
        [
            python,
            str(script_dir / "run_gids_l2_reuse_smoke.py"),
            "--out-dir",
            str(l2_out),
            "--timeout",
            str(args.timeout),
            "--max-cycle",
            str(args.max_cycle),
        ],
        integration_root,
    )
    l2_rows = read_rows(l2_out / "summary.csv")
    require(len(l2_rows) >= 2, "L2 reuse smoke did not produce both rows")
    for row in l2_rows:
        label = row.get("benchmark") or "l2_reuse"
        require_pre_l2_replay(row, label)
        report_rows.append(report_fields(label, row))

    write_reports(out_dir, report_rows)

    print("PASS: GIDS redesign milestone smoke suite", flush=True)
    print(f"swarmio_summary={swarmio_out / 'summary.csv'}", flush=True)
    print(
        f"swarmio_commit_wait_summary={swarmio_commit_wait_out / 'summary.csv'}",
        flush=True,
    )
    print(f"direct_raw_summary={direct_raw_out / 'summary.csv'}", flush=True)
    print(f"target_summary={target_out / 'summary.csv'}", flush=True)
    print(f"mixed_native_summary={mixed_native_out / 'summary.csv'}", flush=True)
    print(
        f"same_page_coalesce_summary={same_page_coalesce_out / 'summary.csv'}",
        flush=True,
    )
    print(
        "global_prepopulate_summary="
        f"{global_prepopulate_out / 'summary.csv'}",
        flush=True,
    )
    print(
        f"target_partitions1_summary={target_partition_one_out / 'summary.csv'}",
        flush=True,
    )
    print(f"out_of_order_summary={reorder_out / 'summary.csv'}", flush=True)
    print(f"queue_wrap_summary={queue_wrap_out / 'summary.csv'}", flush=True)
    print(f"dirty_summary={dirty_out / 'summary.csv'}", flush=True)
    print(f"second_read_summary={second_read_out / 'summary.csv'}", flush=True)
    print(
        f"no_write_allocate_cross_page_summary={no_write_alloc_out / 'summary.csv'}",
        flush=True,
    )
    print(f"l2_summary={l2_out / 'summary.csv'}", flush=True)
    print(f"milestone_report={out_dir / 'milestone_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
