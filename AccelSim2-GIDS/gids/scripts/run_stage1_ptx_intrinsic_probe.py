#!/usr/bin/env python3
"""Run the native-PTX bit-manipulation intrinsic probe under the simulator.

Checks the simulator's brev/bfind/clz/popc model against loop-based host
references: __ffs (nvcc: `brev.b32; bfind.shiftamt.u32`), __ffsll, __clz,
__clzll, __brev, __brevll, __popc, __popcll, every plain and .shiftamt bfind
form for u32/s32/u64/s64 through inline PTX, BaM's warp leader election
`__ffs(__activemask()) - 1` under a full warp and seven partial masks, and
BaM's frontier compaction on top of it (leader atomicAdd, 64-bit
`__shfl_sync(mask, base, leader)` broadcast lowered to two
`shfl.sync.idx.b32 d|p` under the divergent mask, base + popc rank slots). The
embedded PTX is inspected so the regression cannot silently stop covering the
`.shiftamt` modifier (a PTX front end without it rejects the whole module and
every BaM benchmark aborts at load) or the `shfl.sync.idx.b32` form (whose
`d|p` destination and executing-lane mapping the simulator got wrong, ending
bfs impl_type 7/8/9 after the second frontier without an error). Correctness
regression, not calibration.
"""
from __future__ import annotations

from run_stage1_ptx_atomic_probe import CORE, PREPARE_SRC, ProbeSpec, build_parser, run_probe

FRONT_END = tuple(CORE.parent / name for name in ("ptx.l", "ptx.y", "ptx_ir.h", "ptx_ir.cc"))
REQUIRED_CASES = (
    "ffs_u32", "clz_u32", "brev_b32", "popc_b32",
    "bfind_u32", "bfind_s32", "bfind_shiftamt_u32", "bfind_shiftamt_s32",
    "ffs_u64", "clz_u64", "brev_b64", "popc_b64",
    "bfind_u64", "bfind_s64", "bfind_shiftamt_u64", "bfind_shiftamt_s64",
    "leader_full_warp", "leader_odd_lanes", "leader_upper_lanes", "leader_top_lane_only",
    "leader_sparse_lanes", "leader_stride4_lanes", "leader_middle_lanes", "leader_both_ends",
    "leader_inactive_lanes_untouched",
    "shfl_broadcast_u32_from_leader", "shfl_broadcast_u64_base_uniform",
    "compaction_ranks_are_dense", "compaction_slots_are_a_permutation",
    "compaction_inactive_lanes_untouched",
    "scoped_st_relaxed_fence_ld_acquire_u64", "scoped_st_release_ld_relaxed_u32", "scoped_v2_u64_round_trip",
)
# Instruction forms the probe kernels must be lowered to. `bfind\.u32` is not
# satisfied by `bfind.shiftamt.u32` (anchored at the instruction start), so
# both the plain and the modifier forms are pinned separately.
REQUIRED_PTX = (
    r"activemask\.b32",
    r"brev\.b32", r"bfind\.shiftamt\.u32",
    r"shfl\.sync\.idx\.b32", r"atom\.global\.add\.u64",
    r"brev\.b64", r"clz\.b32", r"clz\.b64", r"popc\.b32", r"popc\.b64",
    r"neg\.s64", r"and\.b64",
    r"bfind\.u32", r"bfind\.s32", r"bfind\.u64", r"bfind\.s64",
    r"bfind\.shiftamt\.s32", r"bfind\.shiftamt\.u64", r"bfind\.shiftamt\.s64",
    # PTX memory-consistency forms (cub decoupled look-back / libcu++ atomics),
    # parsed as the plain access / membar.gl of the same width (M5, scan).
    r"ld\.relaxed\.gpu\.global\.v2\.u64", r"st\.relaxed\.gpu\.global\.v2\.u64",
    r"ld\.acquire\.gpu\.global\.u64", r"st\.release\.gpu\.global\.u32",
    r"ld\.relaxed\.gpu\.global\.u32", r"st\.relaxed\.gpu\.global\.u64", r"fence\.acq_rel\.gpu",
)
INTRINSIC_PROBE = ProbeSpec(
    name="gids_ptx_intrinsic_probe",
    source=PREPARE_SRC / "gids_ptx_intrinsic_probe.cu",
    marker="GIDS_PTX_INTRINSIC_PROBE",
    evidence_role="native_ptx_intrinsic_correctness",
    required_cases=REQUIRED_CASES,
    required_ptx=REQUIRED_PTX,
    tracked_sources=(CORE, *FRONT_END),
)


def main() -> int:
    parser = build_parser(__doc__)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    return run_probe(INTRINSIC_PROBE, args)


if __name__ == "__main__":
    raise SystemExit(main())
