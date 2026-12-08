# PTX memory-order qualifiers and 64-bit atomics

Fixed on October 3, 2026, with the same patch on two branches:
- `fix/gids-ptx-memory-order`, stacked on `fix/gids-sim-correctness`;
- `fix/at-gids-ptx-memory-order`, stacked on `fix/at-gids-sim-correctness`.

The benchmark suite's BaM hit probe (`benchmarks/bam/hit_cost_analysis.md`)
found the parse failure. Like the
[October 2 fixes](simulator_correctness_fixes_20261002.md), this is a
simulator mechanism fix, **not hardware calibration**.

## Problem

- **An order written after the operation did not parse.**
  - libcu++ (CUDA 12.3) writes the order after the operation:
    `cuda::atomic_ref<T, thread_scope_device>::fetch_add(v, memory_order_acquire)`
    becomes `atom.add.acquire.gpu.u64`. ptxas accepts the qualifiers in any
    position.
  - The lexer knew the order only right after the opcode (`atom.acquire`,
    `ld.acquire`, `st.release`, `red.release`, `fence.acq_rel`, …).
  - In `atom.add.relaxed.cta.u64` it read `.relaxed` as the vector selector
    `.r` followed by an operand `elaxed`:
    `Parse error: operand "elaxed" has no declaration`.
- **One such instruction fails the whole binary.** The simulator parses all
  of a binary's PTX when the binary registers its kernels, so kernels
  without the qualifiers fail too.
- **Missing atomics aborted.** Once the PTX parsed, the probe aborted in
  `ptx_atomic_rmw` (`Execution error: unsupported atomic operation/type`).
  - 64-bit `.and/.or/.xor` and `.add.f64` were not implemented.
  - These are libcu++'s 64-bit `fetch_and/or/xor` and its `fetch_add` on
    `double`. They are the same operations as `atomicOr(unsigned long long*)`
    and `atomicAdd(double*)`.

## Fix

| File | Change |
| --- | --- |
| `ptx.l`, `ptx.y` | `.relaxed`, `.acquire`, `.release` and `.acq_rel` are instruction options |
| `ptx_ir.cc` | The options change nothing: the access executes as the plain operation, as the order-first forms already did |
| `instructions.cc` | `.and/.or/.xor` on `.b64/.u64/.s64` and `.add.f64`, shared by `atom` and `red` |

Commits (baseline / AT): parser `0a0e912` / `16e18c0`, atomics `84d0bd9` /
`8ad6170`.

- **The ordering is not timed.** That was already so for the order-first
  forms. `fence.sc` and `fence.acq_rel` still execute as `membar`.
- **PTX that parsed before lexes the same.** The new tokens match only where
  the old lexer split a qualifier into a selector and an undeclared operand.
  flex's longest match keeps `atom.acquire`, `ld.acquire` and the other
  order-first opcodes.

## Checks

### Functional probe

The probe `ptx_order_probe.cu` runs libcu++ atomics with each of the five
orders at each of the three scopes (`cta`, `gpu`, `sys`), on 256 threads.
- **Operations.**
  - u64: `fetch_add/or/and/xor/min/max`, `exchange` and a CAS loop;
  - u32: `fetch_add/or/xor/max` and `exchange`;
  - `fetch_add` on float and double;
  - a seq_cst fence, an ordered load and a release store.
- **Values.** No printed value depends on the threads' interleaving.
- **PTX.** 225 `atom.<op>.<order>.<scope>.<type>` instructions, plus the
  order-first `ld`, `st` and `fence.sc` forms.

| Build | Output |
| --- | --- |
| Fix builds, baseline and AT (sm_90 PTX) | 30 deterministic lines |
| Parent builds `gids-simfix` and `at-gids-simfix`, and `bench-sim` (5eca991) | `Parse error: operand "elaxed" has no declaration` at `atom.add.relaxed.cta.u64` |

### Bit identity

- **Runs.** The eight preflight rows of the October 2 note ran on the
  parent build and the fix build, for both baseline and AT.
- **Result.** All 16 pairs are equal:
  - every `summary.csv` column (845) except the wall-clock ones;
  - the whole simulator stdout, 9.6K–68K lines per row. That covers every
    kernel's statistics and the AT translation counters (`gpu_vm_*`).
- **What the stdout comparison masks.**
  - Paths, the build string and host addresses.
  - Wall-clock lines.
  - DRAM counters that `dram_t`'s constructor never initializes: `n_ref`,
    `banks_time_rw` and `banks_access_rw_total`. These differ between two
    runs of the same build.

| Preflight | Baseline cycles | AT cycles |
| --- | ---: | ---: |
| analysis24 cache__anchor | 91,534 | 152,644 |
| analysis24 cache__line512 | 376,938 | 439,539 |
| analysis24 array__anchor | 22,470 | 27,982 |
| analysis24 raw_optane__anchor | 41,548 | 45,005 |
| matched nvm_cache_bench | 47,438 | 80,174 |
| matched nvm_block_bench_1_intel | 41,548 | 45,005 |
| graph nvm_cc_bench_1_intel | 130,109 | 178,071 |
| AE nvm_array_bench_1_sam | 512,222 | 481,198 |

- **Expected values.** These are the October 2 note's "after" values.
  - These binaries parsed before, so they contain no order-after-operation
    qualifier.
  - The check shows that the lexer change moved nothing else.
- **The parent builds** are the `build/release` trees behind that note's
  values.
  - The baseline parent's build string reads `0a7f62e` with five modified
    files: the stats-window fix before it was committed as `bb7db25`.
  - The fix build is `82ea9bc` plus this patch. It matches that parent bit for
    bit, including the cc row, which depends on the window fix.

## Not modelled

- **Ordering cost.** This fix leaves acquire/release untimed;
  [memory_order_timing_20261003.md](memory_order_timing_20261003.md), stacked
  on it, times fences, release and acquire accesses and the L1 bypass of
  `.gpu`/`.sys` loads.
- **`bench-sim` is unchanged.** The suite's simulator tree still runs
  5eca991, so `benchmarks/bam/build.sh` keeps rejecting PTX with these
  qualifiers.

## Where the runs are

Worktree `worktrees/gids-ptx-order`,
`AccelSim2-GIDS/gids/results/ptx_memory_order_20261003/` (gitignored):
- `probe_sources/`: the probe, its build script and binaries, and the run
  and comparison scripts;
- `ptx_order_gpu.txt`, `patched_sim.txt`, `patched_at_sim.txt`: the probe's
  output on the GPU and on the two fix builds;
- `parent_parse_errors.txt`, `unpatched_parse_error.txt`: the parent builds
  and `bench-sim`;
- `bitid/`, `bitid_at/`: the preflight runs, with `comparison.json`
  (`summary.csv`) and `stdout_comparison.json`.
