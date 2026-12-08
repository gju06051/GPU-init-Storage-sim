# Address-translation refactoring and regression validation

Date: 2026-09-27. Branch: `codex/address-translation-refactor`, based on
`feat/address-translation` at `49ad088dcdff774264541a7ef5ddb4adb154a3b1`.

## Review and changes

The review covers configuration parsing, page-table allocation and collision
handling, and the statistics gate used by the translation validation runner.
The TLB lookup, MSHR scheduling, page-walker timing, replacement policy and
VA-to-PA placement functions are unchanged.

- **Configuration parsing:** enum numeric aliases and comma-separated TPC
  counts now use one checked unsigned parser. Previously an empty mode was
  accepted as `off`, and negative or oversized TPC counts could be accepted
  or truncated. Topology clipping now adds only the remaining TPC count,
  avoiding unsigned addition overflow.
- **Mapping ranges:** ordinary and raw identity mappings share a checked
  page-aligned end calculation. Both addition overflow and alignment overflow
  are rejected before recording a range. Raw physical ranges are checked too.
- **Frame allocation:** linear collision resolution retains its existing order
  and counters, but stops after visiting every physical frame. Previously a
  full pool could loop forever. Conflicting raw identity mappings now fail
  explicitly instead of silently relocating a raw physical frame.
- **Validation:** each `gpu_vm_mode` starts a fresh statistics/drain block.
  Required counters and optional counter groups are validated before doing
  accounting arithmetic. Missing, malformed, negative or non-finite values
  produce errors; a stale clean drain cannot conceal a truncated final block.
  Drain occupancy is checked independently of its `clean` flag. Hexadecimal
  GIDS region addresses are parsed as integers. The runner requires a matching
  statistics mode whenever translation is configured, even if no statistics
  were emitted.

`gids/tests/vm_mapping_test.cc` links against the actual simulator runtime;
its Python harness exercises valid mappings, collision resolution up to the
last free frame, exhaustion under all three placement policies, malformed
options, overflowing ranges, conflicting raw mappings, and the existing C++
self-tests. Each subprocess has a timeout and abort core dumps are disabled.
No GPU is needed for these mapping tests.

Before the fixes, the new tests reproduce hangs, silently accepted invalid
inputs, stale-block acceptance and exceptions on incomplete counters. The
regression driver explicitly selects the runtime under test in
`LD_LIBRARY_PATH` so another checkout's runtime cannot satisfy the test.

## Reproduction

Run from the repository root with CUDA 12.3 and the repository's usual CMake
build dependencies available (including the existing pybind11 dependency):

```bash
./AccelSim2-GIDS/gids/scripts/build_runtime_artifacts.sh \
  --jobs 12 --cuda /usr/local/cuda-12.3 --skip-gids-tools
make -C AccelSim2-GIDS/gpu_benchmark/benchmarks/prepare \
  gids_vm_translation_probe gids_dirty_write_proxy gids_native_writeback_probe \
  NVCC=/usr/local/cuda-12.3/bin/nvcc
PYTHONPATH=AccelSim2-GIDS/gids/scripts python3 -m unittest \
  test_vm_mapping test_vm_translation_invariants test_native_l2_replay_contract \
  test_storage_call_model test_control_hierarchy test_run_bam_benchmark

python3 AccelSim2-GIDS/gids/scripts/run_vm_translation_validation.py \
  --out-dir OUT/sm90 --jobs 12 --timeout 240 --ref-build BASELINE_RUNTIME
# Also run the baseline runtime with --build BASELINE_RUNTIME --groups modes,stress
# and compare cycles, instructions, L2 accesses, checksums and all VM counters.

python3 AccelSim2-GIDS/gids/scripts/run_vm_translation_validation.py \
  --out-dir OUT/h100-profile --config sm90 --profile ampere_h100 \
  --groups profile --jobs 4 --timeout 240
python3 AccelSim2-GIDS/gids/scripts/run_vm_translation_validation.py \
  --out-dir OUT/a100-profile --config a100 --profile ampere_a100 \
  --groups profile --jobs 4 --timeout 240

python3 AccelSim2-GIDS/gids/scripts/run_stage1_v2_native_validation.py \
  --out-dir OUT/native --config-overrides '-vm_mode full' --jobs 2 --timeout 240
# Repeat with --extra-env GIDS_NATIVE_CHILD_PATH=sm_tlb and sm_ldst,
# also adding --extra-env GIDS_CONTROL_HIERARCHY=native_l2_icnt,
# using separate output directories.
python3 AccelSim2-GIDS/gids/scripts/run_native_writeback_validation.py \
  --out-dir OUT/writeback --config-overrides '-vm_mode full'
```

`BASELINE_RUNTIME` is a separately saved runtime built from the base commit,
not an older binary already present in another worktree. `VM_TEST_BUILD` can
select it when reproducing the pre-fix mapping failures. Output directories
must not exist before invoking the runners.

## Results

Results and build hashes are recorded in
[refactoring_validation.json](refactoring_validation.json). Raw logs and the
bounded-stress harness are under `validation/refactor/` in this worktree.

| Check | Result |
| --- | --- |
| C++ mapping/self-tests and related Python regression tests | 122 tests PASS |
| SM90 final-build probe matrix | 140/145 PASS; 5 wall timeouts (overall matrix FAIL) |
| Completed before/after pairs | 104/104 identical in cycles, instructions, L2 accesses, checksum, all VM counters and drain |
| `off` vs base runtime; `ideal+identity` vs `off` | 11/11 cases identical for each comparison |
| H100 and A100 regular profile matrices | 22/22 PASS each |
| Native replay: cluster, SM TLB, SM load/store paths | 4/4 PASS each; VM invariants also pass |
| Native writeback | 4/4 PASS |
| Bounded minimum-capacity comparison | 11/11 pairs PASS; all compared metrics identical |

The final full matrix times out after 240 seconds per run on `tiny/stream`,
`tiny/atomic`, `tiny/local`, `tiny/multi_kernel` and `tiny/mixed`. The base
runtime also times out on all five, plus three other tiny cases, at its
180-second limit. These runs are **not counted as passing**, and the
full-size minimum-capacity completion remains unverified in this session.
No completed pair differs and no deadlock is reported in those timeout logs.

The bounded comparison keeps `TINY` capacities unchanged and uses
the same inputs on both builds. It takes `CASES_SMALL` with one block and 32
threads, except `local` uses one thread; `stream` uses 16,384 bytes. All other
arguments remain unchanged. The exact arguments and cycle counts are in the
JSON. All 11 workload modes complete within the 240-second bound.

To reproduce those inputs with the existing runner, run this once per build
with a different output directory:

```bash
PYTHONPATH=AccelSim2-GIDS/gids/scripts python3 - BUILD_RUNTIME OUT <<'PY'
from pathlib import Path
import re, sys
import run_vm_translation_validation as run
for case, (args, extra) in run.CASES_SMALL.items():
    args = re.sub(r"--threads \d+", "--threads " + ("1" if case == "local" else "32"), args)
    args = re.sub(r"--blocks \d+", "--blocks 1", args)
    if case == "stream":
        args = re.sub(r"--bytes \d+", "--bytes 16384", args)
    result = run.run_case(Path(sys.argv[1]).resolve(), "sm90",
                          Path(sys.argv[2]).resolve() / case,
                          run.TINY + ";" + extra, args, 240)
    assert result["exit"] == 0 and result["probe_status"] == "PASS", result
    assert not result["invariant_errors"], result
    print(case, result["cycles"], result["checksum"])
PY
```

These checks establish simulator self-consistency and regression equivalence;
they do not establish hardware accuracy. The profile runs cover the regular
probe workloads with 64 KiB/2 MiB pages, GPC TLBs, range filling and NVIDIA page
tables; the larger `hwre` reverse-engineering sweep and BaM artifact campaigns
are not rerun here.
