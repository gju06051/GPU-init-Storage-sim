# Kernel stream ID: defined for runtime launches

Found and fixed on October 4, 2026, on `fix/gids-child-stream-id` (from
`integrate/main-20261004`), and merged into `main` in its own pull request.
It is a statistics fix: cycles and `summary.csv` do not move.

## Symptom

The integration check found
that the AT graph cc preflight printed 20 different lines between builds.
These were L1D/L2 `GLOBAL_ACC_R` counts that moved between two per-stream
stat blocks.

- Per-key totals, `gpu_tot_sim_cycle` (171,276) and all 843
  `summary.csv` columns were identical.
- Each build repeated itself exactly.
- One unused `mem_fetch` member (the heap branch's `m_gids_child_va`)
  was enough to switch a build from one output to the other.

## Cause

- **Unset field.** `cudaLaunch` builds the kernel with the
  texture-snapshot `kernel_info_t` constructor (`gpgpu_cuda_ptx_sim_init_grid`).
  That constructor never set `m_streamID`, so the field kept whatever the heap
  chunk held. The other constructor, which trace-driven Accel-Sim uses,
  does set it.
- **Where the value goes.** Warps copy the kernel's stream ID
  (`shd_warp_t::init`). Their instructions and `mem_fetch`es copy it from
  the warp. GIDS replay children copy it from their parent fetch; native
  control children use 0.
- **How it shows.** `cache_stats` keys the L1D and L2 counts by this value.
  The stats print walks the keys in order and prints one block per key,
  without the key itself.
  - When two kernels hold the same value, or a kernel holds 0, their blocks
    merge.
  - The values change whenever an allocation size changes, for example
    `sizeof(mem_fetch)`.
- **Probe.** A `printf` at launch, on the cc row, showed the values.
  - Kernels 1–5 held 295, 729, 0, 8 and 0 in both builds.
  - Kernel 6 held 0 on the integration tip and 8 before the heap merge. So
    its counts went to the stream-0 block on one build and to the stream-8
    block on the other: these are the 20 lines.
  - With the probe lines dropped, each probe build's stdout equals its old
    build's.
- **Memcheck.** On the unfixed build, valgrind `--track-origins` reported
  `cache_stats::inc_stats` and `inc_stats_pw` (L1D access) branching on an
  uninitialised value. Its origin was the `operator new` in
  `gpgpu_cuda_ptx_sim_init_grid`.
- **No timing effect.** Only statistics read the stream ID:
  `cache_stats`, `gpu_kernel_time`, and the stats print on the stop path.

## Fix

- The texture-snapshot constructor now takes a stream ID and delegates to
  the stream-ID constructor, so both constructors set the same fields.
- Callers:
  - `cudaLaunch` passes the launch stream's uid, or 0 for the default
    stream. This is the number it already prints (`on stream N`).
  - A CDP child kernel takes its parent kernel's stream.
  - OpenCL passes 0.

## Effect on results

| Output | Change |
| --- | --- |
| `summary.csv` | None |
| stdout, prints that had one block | None |
| stdout, prints that had several blocks | One block; each count equals the sum of the old blocks |

Among the 16 preflight rows, 3 had several blocks: graph cc with and without
translation (2–4 blocks per print), and AT `cache__line512` (2 in its last
print). To compare stdout with runs from before the fix, sum the per-stream
blocks (`scripts/compare_stream_blocks.py` in the evidence directory).

## Verification

| Check | Result |
| --- | --- |
| AT cc: fix on `5eadc85` (before the heap merge) vs the same plus `m_gids_child_va` | stdout identical (57,007 lines) |
| AT cc: fix on the integration tip | Identical to both |
| AT cc vs the 4 old builds (reference, integration, layout probe, `7159242`) | The 55,885 lines outside the blocks are identical; summed counts are equal |
| 8 preflights, translation off, vs the integration evidence | `summary.csv` identical; stdout identical except cc's block split |
| 8 preflights, AT + `sm_ldst`, vs the integration evidence | `summary.csv` identical; stdout identical except the block split of cc and `cache__line512` |
| Memcheck on the AT cc row, first 13,337 cycles | Before: 83 error contexts, 28 of them stream-ID lookups in `cache_stats`; after: the other 55 |
| `gids/scripts` unit tests (1,489) | The same 3 failures as on the integration tree |

## Not fixed here

Memcheck on the same row also reports start-up reads of uninitialised
memory. They are separate issues; the runs print the expected values for
these settings. All three were fixed later, without changing results
([uninitialised reads](uninit_reads_fix_20261004.md)).

- `-gpgpu_ptx_convert_to_ptxplus` and `-gpgpu_ptx_inst_debug_to_file` are
  registered as `OPT_BOOL`, which writes one byte, but are stored in `int`s.
  The upper three bytes are read (`cuda-sim.cc`, `abstract_hardware_model.cc`).
- `g_ptx_sim_mode` is read while unset when `PTX_SIM_MODE_FUNC` is not set
  (`cuda_sim::read_sim_environment_variables`). Only that start-up print
  reads it unset; launches read the value of `-gpgpu_ptx_sim_mode`.
- The ptxinfo lexer copies into context buffers that are not initialised
  (`ptxinfo.l`).

## Evidence

`AccelSim2-GIDS/gids/results/child_stream_id_20261004/` (git-ignored) holds:

- `scripts/`: runners and comparisons. The copies of `compare_stdout.py` and
  `compare_bitid.py` add this tree's and these runs' names to the path masks.
- `runs/`: the cc rows, the stream-ID probes and the memcheck runs.
- `preflight_red/`, `preflight_red_at/`: the 16 preflight rows.
- `valgrind/`: the memcheck logs and their summaries.
