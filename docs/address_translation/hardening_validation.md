# Address-translation implementation hardening

Date: 2026-09-27. Branch: `codex/address-translation-refactor`.
Base source: `f1aa46a` (the first refactoring pass).

## Confirmed defects and fixes

| Area | Reproduced problem | Resulting behavior |
| --- | --- | --- |
| L1 reply routing | With global L1 bypass enabled, `.nc` requests entered L1D but replies bypassed it. Repeated loads remained in an unfilled L1 MSHR, including with translation disabled. | Reply routing preserves the same explicit L1 override as dispatch; the new `gather_nc` probe verifies both returned loads. |
| TLB/PWC LRU | Fill A, fill B, touch A and fill C in the same cycle could evict A. Cycle timestamps cannot order multiple lookup ports. | Each array records operation order; the example evicts B. Probe does not refresh recency, and victim transfers preserve the order. |
| Ideal L2 | With `ideal_l2tlb` and a one-entry L2 input queue, a second request was admitted despite the capacity setting. | Ideal lookup results retain the configured queue bound and backpressure. |
| SM/TPC topology | Unsigned addition in ceiling division could create zero arrays for a very large SM-per-TPC setting. | Quotient/remainder ceiling division supports the same clipping semantics without overflow. |
| Reverse mapping | Untouched allocations above one physical-capacity period were missed by `frame_owner()`, including a heap above a small physical-memory size. | The inverse residue is lifted into allocated intervals; identity intervals are skipped without materialising translations. |
| Raw identity regions | Physically overlapping regions could be registered until first use; registering an identity region after a VA was translated retained the old placed frame. | Both conflicts are rejected at registration. Existing translations remain immutable. |
| Address namespaces | NVIDIA v3 + 4 KiB + identity could translate VA `1<<56` to PA zero; a large leaf PTE could also alias the PTE of VA zero. | Geometry, identity placement and PTE namespace bounds are checked before an address can be silently truncated or aliased. Full v3 64 KiB/2 MiB VA geometry is retained. |
| Configuration logging | PTX-extraction child output could split a buffered VM configuration line, preventing reliable parsing. | The startup configuration is flushed before later child processes write to stdout. |
| Validation | Missing configuration or complete optional counter groups could bypass checks; earlier failed snapshots could be hidden by a final good block. | Configuration-dependent schemas, GPC drains, PWC/radix accounting and earlier snapshots are checked. Valid in-flight snapshots remain permitted, final drain is mandatory. |
| Validation runner | Contradictory probe PASS output, missing metrics, unexpected VM modes or empty groups could yield incomplete or misleading success. | The runner requires verified data, all comparison metrics, matching modes and a nonempty valid matrix. `off` explicitly overrides a supplied profile. |

The CPU mapping tests link the actual runtime. The previously added C++
self-tests run too. Supplemental local probes cover victim-buffer/subentry
replacement, the final valid v3 64 KiB page and reverse lookup across an
identity interval.

## Behavioral compatibility

LRU correction intentionally changes timing for workloads with same-cycle
replacement ties. It does not change the page-placement policy or functional
data. The queue fix changes timing only when a finite L2 queue is configured
in ideal-L2 mode. Unsupported wide identity/PTE inputs now fail explicitly.
`off` and `ideal+identity` equivalence are checked independently for existing
workloads. The `.nc` reply repair also applies with VM disabled: that previously
broken combination now completes.

The fixed page-table physical namespace is still finite. Extremely high v3
4 KiB addresses are rejected instead of implementing sparse page tables.
Resident-memory scope, one page size per run, and the lack of OS faults,
migration, reclamation and hardware calibration remain as documented in
[design.md](design.md).

## Verification

Results, runtime hashes and coverage are in
[hardening_validation.json](hardening_validation.json). Raw artifacts are in
`validation/review/` in the worktree. The selected runs must complete with
host-verified data, conservation/capacity checks and clean drains.

| Coverage | Result |
| --- | --- |
| Runtime-linked mapping and Python unit tests | 136/136 pass on the final runtime |
| SM90 equivalence and translation modes | 123/123 pass, including 11 baseline-reference runs |
| A100 profile and TLB structure probes | 54/54 pass |
| H100 profile | 22/22 pass |
| GIDS native SM load/store and writeback | 4/4 on the final runtime + 4/4 on the core runtime pass |
| Ideal-L2 one-entry queue, paper/H100 | 2/2 pass; queue maximum one, no walks |
| Bounded minimum-capacity stress | 11 before/after pairs pass with identical compared metrics |
| `.nc` routing across four VM modes and two L1 settings | 8/8 pass on the final runtime |
| Existing `.cg`, scatter and atomic paths with two L1 settings | 6/6 pass on the final runtime |

The core matrices ran after the VM fixes and before the isolated `.nc` reply
routing and stdout-flush changes. The final binary was checked with the 136
unit tests, 14 routing/general-path simulations and four native SM load/store
cases; the JSON records both runtime hashes.
Before the routing fix, all four L1-bypass cases reached the 50,000-cycle cap
without a probe result. All four L1-enabled controls passed.

The final gates also recheck 245 selected saved logs. This audit originally
rejected one native log whose configuration line was split by PTX-extraction
output. That raw failure is preserved; the four final native runs replace
the original native evidence after the stdout-flush fix.

Comparison with the preceding implementation covers 112 completed workloads:
instructions and host checksums match in every case. Eight cycle counts change
after the LRU correction; their exact before/after values are recorded in the
JSON. The `hwre` suite checks modeled TLB structure and timing relationships;
it is not a new hardware measurement or calibration. `cp.async` and TMA paths
were reviewed in code but do not have runtime evidence in this pass.

Rebuild and run the focused tests from the repository root:

```bash
./AccelSim2-GIDS/gids/scripts/build_runtime_artifacts.sh \
  --jobs 12 --cuda /usr/local/cuda-12.3 --skip-gids-tools
PYTHONPATH=AccelSim2-GIDS/gids/scripts python3 -m unittest \
  test_vm_mapping test_vm_translation_invariants test_native_l2_replay_contract \
  test_storage_call_model test_control_hierarchy test_run_bam_benchmark
python3 AccelSim2-GIDS/gids/scripts/run_vm_translation_validation.py \
  --out-dir OUT/sm90 --ref-build BASELINE_RUNTIME \
  --groups equivalence,modes --jobs 12 --timeout 240
python3 AccelSim2-GIDS/gids/scripts/run_vm_translation_validation.py \
  --out-dir OUT/routing --groups routing --jobs 4 --timeout 120
python3 AccelSim2-GIDS/gids/scripts/run_vm_translation_validation.py \
  --out-dir OUT/a100 --config a100 --profile ampere_a100 \
  --groups profile,hwre --jobs 6 --timeout 240
python3 AccelSim2-GIDS/gids/scripts/run_vm_translation_validation.py \
  --out-dir OUT/h100 --config sm90 --profile ampere_h100 \
  --groups profile --jobs 4 --timeout 240
python3 AccelSim2-GIDS/gids/scripts/run_stage1_v2_native_validation.py \
  --out-dir OUT/native-sm-ldst --config-overrides '-vm_mode full' \
  --extra-env GIDS_NATIVE_CHILD_PATH=sm_ldst \
  --extra-env GIDS_CONTROL_HIERARCHY=native_l2_icnt --jobs 1 --timeout 240
python3 AccelSim2-GIDS/gids/scripts/run_native_writeback_validation.py \
  --out-dir OUT/writeback --config-overrides '-vm_mode full'
```

`BASELINE_RUNTIME` is the preserved pre-change runtime. The additional
one-entry-queue checks run `CASES_SMALL['mixed']` in `ideal_l2tlb` with
`-vm_l2_tlb_queue_entries 1`, once with the paper profile and once with the H100
profile. Both must report a queue maximum of one and no walks.
The bounded minimum-capacity inputs are the exact 11 cases documented in
[refactoring_validation.md](refactoring_validation.md), run against both builds.
The prior five full-size minimum-capacity wall timeouts are not reclassified
as passes; this pass uses the bounded inputs and adds the A100 `hwre` suite.

The opt-in `routing` group covers `off`, `ideal`, `ideal_l2tlb` and `full`, each
with global L1 bypass disabled/enabled. It caps simulation at 50,000 cycles so
a stranded request becomes an explicit incomplete-run failure. Existing
functional matrices remain unchanged.
