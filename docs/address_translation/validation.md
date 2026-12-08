# GPU address translation: baseline validation

Branch `feat/address-translation`. This page records how the single-GPU
translation baseline was validated, on which binaries, and what the results
were. Sections 1–5 were run on 2026-09-23; sections 6–9 give their own dates.
Section 10 repeats them on `main` (2026-10-08) and lists every number that
moved. The BaM artifact campaigns with translation on are in
[bam_campaign.md](bam_campaign.md).

**Evidence class: simulator self-consistency, not hardware accuracy.** The
checks below show that the model does what [design.md](design.md) says:
- it leaves the simulator unchanged when disabled;
- it translates every request exactly once;
- it answers every miss;
- it moves real PTE traffic through the memory system;
- it respects its capacities;
- it drains.

None of them compares against a real GPU, and no parameter here is a measured
H100 value.

## 1. What was tested

| Artifact | Identity |
| --- | --- |
| Source under test | baseline commits `47a3616` (design), `80568d8` (model), `78e4476` (probe, gate, runner), `3c7588d` (probe data patterns, corrected runner expectations); this page is added by the following documentation-only commit |
| `libcudart.so` under test | `gpu-simulator/build/release/gpgpu-sim`, sha256 `10c197f79b689c8f90b2a689a99cff0005a9c0663157b89fecc180af6571436f` (md5 `be05f19cabf4763334cf4ba3d3f4c6a5`) |
| Build identity check | The tested build was compiled from the working tree just before the baseline commits were made, so its version banner reads `gpgpu-sim_git-commit-708d815_modified_18.0`. A clean rebuild at `514377c` is byte-identical to it except for that banner and the 20-byte ELF build ID (32 bytes in all) |
| Unmodified reference | commit `708d815` built into `gpu-simulator/build/ref708d815/gpgpu-sim`, sha256 `d676a239f5683dae5f89e68038e2617d273f198d8474814390c4667152f42840` |
| Probe | `gpu_benchmark/benchmarks/prepare/bin/gids_vm_translation_probe` built from this commit (md5 `805fcd03654e424c3c98b989962216a5`); `--pattern` defaults to `random`, whose output is identical to the first probe build (all 11 full-size cases re-run: same cycles and checksums) |
| Configurations | `sm90` = Accel-Sim tested `SM90_H100` (132 SMs, 40 channels, LRC on, 2 L2 partitions); `h100_1stack` = GIDS canonical `h100_sxm_hbm3sid_1stack_16ch` (26 SMs, 16 channels, dram_t) |
| Toolchain | CUDA 12.3, `sm_90`, GCC 11 host compiler |

The probe (`gids_vm_translation_probe`) runs one of 11 kernels and checks
every output on the host:

| Mode | Exercises |
| --- | --- |
| `stream` | coalesced loads and stores, few pages |
| `gather` / `gather_cg` | random 4 B loads over 64 MiB (L1D path / `ld.global.cg` L1 bypass) |
| `stride` | one page per thread |
| `same_page` | 8192 threads on one 4 KiB region |
| `scatter` | random stores |
| `atomic` | `atom.global.add` with contention, returned values checked |
| `boundary` | accesses straddling page boundaries |
| `local` | local-memory spills |
| `multi_kernel` | three launches over new page sets |
| `mixed` | loads, stores and atomics in one kernel |

## 2. Commands

```bash
cd AccelSim2-GIDS
# builds (one directory per branch / reference)
GIDS_GPGPU_BUILD=$PWD/gpu-simulator/build/release \
  ./gids/scripts/build_runtime_artifacts.sh --jobs 16 --cuda /usr/local/cuda-12.3 --skip-gids-tools
make -C gpu_benchmark/benchmarks/prepare gids_vm_translation_probe

# probe matrix: equivalence, modes, stress (sm90) and equivalence + modes (h100_1stack)
python3 gids/scripts/run_vm_translation_validation.py --out-dir OUT/sm90 --config sm90 \
  --build gpu-simulator/build/release/gpgpu-sim \
  --ref-build gpu-simulator/build/ref708d815/gpgpu-sim --jobs 20
python3 gids/scripts/run_vm_translation_validation.py --out-dir OUT/h100 --config h100_1stack \
  --groups equivalence,modes --build gpu-simulator/build/release/gpgpu-sim \
  --ref-build gpu-simulator/build/ref708d815/gpgpu-sim --jobs 12

# GIDS fixtures: reference, translation off, translation on
python3 gids/scripts/run_stage1_v2_native_validation.py --out-dir OUT/ro_ref \
  --gpgpu-build gpu-simulator/build/ref708d815/gpgpu-sim
python3 gids/scripts/run_stage1_v2_native_validation.py --out-dir OUT/ro_full64k \
  --gpgpu-build gpu-simulator/build/release/gpgpu-sim --config-overrides "-vm_mode full"
python3 gids/scripts/run_native_writeback_validation.py --out-dir OUT/wb_full64k \
  --gpgpu-build gpu-simulator/build/release/gpgpu-sim --config-overrides "-vm_mode full"
#   (and the same with no overrides, with the reference build, and with
#    "-vm_mode full;-vm_page_size 4096" for the read-only fixtures)

# unit checks
python3 -m unittest gids/scripts/test_vm_translation_invariants.py
#   simulator self-test: any run with -vm_selftest 1 prints gpu_vm_selftest = PASS
```

Every run of the matrix is also gated by
`gids/scripts/vm_translation_invariants.py`, which checks the following on the
final statistics block:
- conservation: requests, L1 misses, walks and PTE reads;
- the per-walk read histogram;
- PTE L2 outcomes;
- capacity bounds;
- a clean drain.

## 3. Results

### 3.1 Probe matrix, `sm90`

Overall: **PASS**

| Check | Result | Detail |
| --- | --- | --- |
| all runs complete with host-verified data | PASS | 145/145 |
| off == unmodified reference (cycles, insn, L2 accesses, checksum) | PASS | differs=[] |
| ideal+identity == off | PASS | differs=[] |
| one_walk_per_distinct_page (stride: 1024 data pages + index/output page) | PASS | walks=1025 |
| same_page_single_walk_per_page (data, index, output) | PASS | walks=3 |
| default_l2_tlb_capacity_rewalk (stride: +1 walk from one 17-page set) | PASS | walks=1026 |
| same_page_unaffected_by_l2_capacity | PASS |  |
| same_page_mshr_merging | PASS |  |
| bypass_reinjected_via_icnt (gather_cg: 8192 __ldcg loads) | PASS | cg_icnt=8192 cg_l1=3072 gather_l1=11264 |
| l1d_path_reinjected_via_l1 | PASS |  |
| local_memory_translated | PASS |  |
| pte_traffic_is_32B_per_read | PASS |  |
| page_size_monotonic_on_gather (4K > 64K > 2M >= ideal) | PASS | cycles=[102927, 19658, 6938, 4488] |
| walk_depth_matches_page_size (4K <= 4 reads, 2M <= 3 reads) | PASS | hist4k=[0, 7398, 238, 0, 16] hist2m=[0, 32, 0, 1, 0] |
| ideal_l2tlb_never_walks | PASS |  |
| flush_every_kernel_launch (3 launches) | PASS | flushes=3 |
| one_walker_serialises | PASS |  |
| walk_queueing_observed | PASS |  |
| pwc_off_reads_every_level | PASS | hist=[0, 0, 0, 0, 226] |
| tiny_l1_mshr_full_retries | PASS |  |
| tiny_l2_head_blocking | PASS |  |

The matrix has three groups:
- **Equivalence:** the unmodified reference build, this build with
  `-vm_mode off`, and `ideal` with `identity` placement.
- **Modes:** `full` with 64 KiB, 4 KiB and 2 MiB pages, `chunk_shuffle` and
  `page_shuffle` placement, `ideal`, `ideal_l2tlb`, flush at every kernel
  launch, and a 4096-entry L2 TLB (`l2big`).
- **Stress:** `tiny` (one-entry TLBs and MSHRs, one walker, no PWC, 4 KiB
  pages) and `nopwc_1walker`, both on smaller inputs.

Cycles per case (`sm90`):

| Case | ref_off | off | ideal_identity | full64k | full4k | full2m | full64k_chunk | full64k_page | ideal | ideal_l2tlb | flush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stream | 14336 | 14336 | 14336 | 23347 | 40659 | 16486 | 23355 | 23359 | 14333 | 16026 | 23347 |
| gather | 4482 | 4482 | 4482 | 19658 | 102927 | 6938 | 19580 | 19839 | 4488 | 5517 | 19658 |
| gather_cg | 4422 | 4422 | 4422 | 19614 | 102878 | 6889 | 19537 | 19796 | 4425 | 5472 | 19614 |
| stride | 4410 | 4410 | 4410 | 28750 | 26283 | 6785 | 28751 | 29098 | 4408 | 4684 | 28750 |
| same_page | 4095 | 4095 | 4095 | 7372 | 7975 | 5938 | 7378 | 7377 | 4095 | 4366 | 7372 |
| scatter | 3790 | 3790 | 3790 | 9885 | 77457 | 6149 | 9886 | 9885 | 3789 | 3972 | 9885 |
| atomic | 7962 | 7962 | 7962 | 11422 | 26001 | 10122 | 11419 | 11418 | 7962 | 8348 | 13132 |
| boundary | 3984 | 3984 | 3984 | 8486 | 14018 | 6349 | 8486 | 8486 | 3987 | 4175 | 8486 |
| local | 10520 | 10520 | 10520 | 15328 | 17343 | 13792 | 15309 | 15290 | 10520 | 11724 | 15328 |
| multi_kernel | 13424 | 13424 | 13424 | 23587 | 79039 | 16198 | 23301 | 23461 | 13425 | 14490 | 34195 |
| mixed | 11840 | 11840 | 11840 | 18507 | 61034 | 14557 | 18507 | 18507 | 11840 | 12663 | 20479 |

### 3.2 Probe matrix, `h100_1stack`

Overall: **PASS**

| Check | Result | Detail |
| --- | --- | --- |
| all runs complete with host-verified data | PASS | 123/123 |
| off == unmodified reference (cycles, insn, L2 accesses, checksum) | PASS | differs=[] |
| ideal+identity == off | PASS | differs=[] |
| one_walk_per_distinct_page (stride: 1024 data pages + index/output page) | PASS | walks=1025 |
| same_page_single_walk_per_page (data, index, output) | PASS | walks=3 |
| default_l2_tlb_capacity_rewalk (stride: +1 walk from one 17-page set) | PASS | walks=1026 |
| same_page_unaffected_by_l2_capacity | PASS |  |
| same_page_mshr_merging | PASS |  |
| bypass_reinjected_via_icnt (gather_cg: 8192 __ldcg loads) | PASS | cg_icnt=8192 cg_l1=3072 gather_l1=11264 |
| l1d_path_reinjected_via_l1 | PASS |  |
| local_memory_translated | PASS |  |
| pte_traffic_is_32B_per_read | PASS |  |
| page_size_monotonic_on_gather (4K > 64K > 2M >= ideal) | PASS | cycles=[89628, 19612, 10801, 8675] |
| walk_depth_matches_page_size (4K <= 4 reads, 2M <= 3 reads) | PASS | hist4k=[0, 7253, 409, 0, 16] hist2m=[0, 32, 0, 1, 0] |
| ideal_l2tlb_never_walks | PASS |  |
| flush_every_kernel_launch (3 launches) | PASS | flushes=3 |

Cycles per case (`h100_1stack`):

| Case | ref_off | off | ideal_identity | full64k | full4k | full2m | full64k_chunk | full64k_page | ideal | ideal_l2tlb | flush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stream | 18620 | 18620 | 18620 | 23926 | 34483 | 20353 | 24096 | 24145 | 18620 | 20265 | 23926 |
| gather | 8675 | 8675 | 8675 | 19612 | 89628 | 10801 | 19489 | 19518 | 8675 | 8986 | 19612 |
| gather_cg | 8929 | 8929 | 8929 | 19514 | 89551 | 10854 | 19443 | 19447 | 8929 | 8898 | 19514 |
| stride | 6517 | 6517 | 6517 | 24044 | 24322 | 8543 | 24032 | 24030 | 6517 | 6709 | 24044 |
| same_page | 6244 | 6244 | 6244 | 8695 | 9112 | 7721 | 8695 | 8695 | 6244 | 6433 | 8695 |
| scatter | 5949 | 5949 | 5949 | 10974 | 64834 | 7903 | 10973 | 10973 | 5949 | 6115 | 10974 |
| atomic | 12581 | 12581 | 12581 | 15697 | 29807 | 14627 | 15683 | 15693 | 12581 | 12862 | 17128 |
| boundary | 5969 | 5969 | 5969 | 9401 | 13684 | 7887 | 9401 | 9401 | 5969 | 6149 | 9401 |
| local | 12432 | 12432 | 12432 | 15969 | 17687 | 15071 | 15962 | 15967 | 12432 | 13031 | 15969 |
| multi_kernel | 20625 | 20625 | 20625 | 27649 | 73103 | 22709 | 27698 | 27785 | 20625 | 21112 | 36486 |
| mixed | 19203 | 19203 | 19203 | 24856 | 65905 | 21851 | 24796 | 24936 | 19203 | 19629 | 26682 |

### 3.3 GIDS fixtures

The GIDS stage-1 native read-only fixtures and the native writeback fixtures
ran on the canonical GIDS configuration. Every fixture passes its own
acceptance checks in every column.

With translation off, this build reproduces the reference build cycle for
cycle. With translation on:
- Storage-only fixtures are unchanged: storage accesses are not translated
  (design §3.1).
- `mixed_native_storage` gains 8 cycles from its translated HBM accesses.
- The writeback fixtures gain 5–59 cycles.

The fixtures make few translated accesses:
- `cold_post_fill`, `one_slot_reuse` and `same_page_native_hit` make none;
- the others make 3–12 each, with one page walk (two with 4 KiB pages).

They therefore show that translation coexists with the GIDS storage paths
and keeps their results. They do not load the translation hardware; the
probe matrix above does that.

| Fixture | reference 708d815 | this build, off | full 64 KiB | full 4 KiB |
| --- | ---: | ---: | ---: | ---: |
| cold_post_fill | 50983 (PASS) | 50983 (PASS) | 50983 (PASS) | 50983 (PASS) |
| mixed_native_storage | 32639 (PASS) | 32639 (PASS) | 32647 (PASS) | 32647 (PASS) |
| one_slot_reuse | 117235 (PASS) | 117235 (PASS) | 117235 (PASS) | 117235 (PASS) |
| same_page_native_hit | 31032 (PASS) | 31032 (PASS) | 31032 (PASS) | 31032 (PASS) |
| writeback line_evict | 276015 (PASS) | 276015 (PASS) | 276020 (PASS) | - |
| writeback line_flush | 91501 (PASS) | 91501 (PASS) | 91511 (PASS) | - |
| writeback sector_evict | 256099 (PASS) | 256099 (PASS) | 256158 (PASS) | - |
| writeback sector_flush | 74440 (PASS) | 74440 (PASS) | 74450 (PASS) | - |

### 3.4 Forward progress under minimum capacities

The `tiny` configuration has one entry in every TLB and MSHR, one walker, no
page-walk queue and no PWC, with 4 KiB pages. It serialises every
translation. All small cases still finish with correct data, all invariants
hold and the drain is clean:

| Configuration | Case | Cycles | Walks | Probe | Invariants |
| --- | --- | ---: | ---: | --- | --- |
| tiny | stream | 2004038 | 1918 | PASS | ok |
| tiny | gather | 631308 | 520 | PASS | ok |
| tiny | gather_cg | 631308 | 520 | PASS | ok |
| tiny | stride | 338200 | 263 | PASS | ok |
| tiny | same_page | 16517 | 10 | PASS | ok |
| tiny | scatter | 608616 | 514 | PASS | ok |
| tiny | atomic | 1027108 | 1036 | PASS | ok |
| tiny | boundary | 100948 | 91 | PASS | ok |
| tiny | local | 13057554 | 13167 | PASS | ok |
| tiny | multi_kernel | 1671456 | 1552 | PASS | ok |
| tiny | mixed | 1126985 | 1088 | PASS | ok |
| nopwc_1walker | stream | 57831 | 12 | PASS | ok |
| nopwc_1walker | gather | 251877 | 226 | PASS | ok |
| nopwc_1walker | gather_cg | 251834 | 226 | PASS | ok |
| nopwc_1walker | stride | 282221 | 257 | PASS | ok |
| nopwc_1walker | same_page | 7930 | 2 | PASS | ok |
| nopwc_1walker | scatter | 75018 | 65 | PASS | ok |
| nopwc_1walker | atomic | 18200 | 9 | PASS | ok |
| nopwc_1walker | boundary | 12168 | 6 | PASS | ok |
| nopwc_1walker | local | 46025 | 34 | PASS | ok |
| nopwc_1walker | multi_kernel | 152744 | 129 | PASS | ok |
| nopwc_1walker | mixed | 79392 | 65 | PASS | ok |

The `local` case under `tiny` finishes at 13,057,554 cycles, against 46,025
with one walker and a normal L1 TLB. A separate trace of that run with
`-vm_progress_interval 100000` shows translations completing at a steady rate
of about 128 L1 accesses per 100,000 cycles until the end, with bounded
queues. The deadlock detector never fires, because translation progress
counts as forward progress (design §4). It still requires a window of 50,000
cycles with neither instruction nor translation progress.

### 3.5 Unit checks

- `test_vm_translation_invariants.py`: 6 tests OK.
  - A consistent statistics block passes.
  - Each of 14 single accounting faults is caught, for example:
    - a request translated twice;
    - a lost walk;
    - a lost PTE read;
    - an MSHR over capacity;
    - a placement collision.
  - An unclean drain fails.
  - Missing statistics fail.
  - `ideal` must not walk.
- `-vm_selftest 1` on the binary under test prints `gpu_vm_selftest = PASS (0
  failed checks)`. It checks:
  - the keyed permutation is a bijection;
  - for every policy and page size:
    - distinct frames and the page offset is kept;
    - the frame-owner inverse holds;
    - 2 MiB contiguity where promised;
  - the radix-table layout: aligned, in its region, consecutive leaf entries,
    no overlap;
  - LRU replacement.

## 4. Findings recorded during validation

- **Same-word atomics in the unmodified simulator.** The tested SM90
  configuration loses same-word atomic updates, without translation, through:
  - the L2 request coalescer (LRC), which merges atomics from different SMs;
  - the two-partition L2.

  The probe's atomic and mixed cases therefore run with
  `-gpgpu_lrc_enabled 0 -gpgpu_n_chiplet_partition 1` on every build. On the
  canonical GIDS configuration (LRC off, one partition) atomics are exact.
  This is a pre-existing issue of the base simulator, reported separately and
  not fixed on this branch.
- **Expectations corrected in the runner.**
  - The stride case touches 1,025 distinct pages, not 1,024: 1,024 data pages
    plus the page holding the index and output arrays.
  - The default 1,024-entry, 16-way L2 TLB then re-walks the one page evicted
    from the single set that receives 17 of them (1,026 walks).
  - With a 4,096-entry L2 TLB (`l2big`), each page is walked exactly once
    (1,025).
  - The same-page case walks its data page plus the index and output pages
    (3).
  - In `gather_cg`, the index loads and output stores use the L1D path (3,072
    injections) and exactly the 8,192 `__ldcg` loads use the interconnect.

  These are the checks in the tables above. A superseded run had expected
  1,024 / 1 / 0 and was stopped; its simulations were correct.

## 5. Not validated here

- **Trace-driven frontend.** `accel-sim.out` builds with the translation code.
  It was not run: no traces are available on this machine and NVBit is not
  installed. Trace-driven translation is therefore unverified; see design §7.
- **Hardware accuracy.** Structure sizes and latencies come from RTX
  3070-class research configurations (design §2.1). Nothing was calibrated
  against an H100.
- **Beyond the model.** UVM / demand paging, mixed page sizes in one run,
  multi-GPU and MCM are outside the model (design §7).

## 6. Published-hardware profile

This section validates the second parameter set of
[hw_profile.md](hw_profile.md). It was run on 2026-09-24. The evidence class
is the same as above: simulator self-consistency, not hardware accuracy.

The profiles later gained range-filling walks and a flush at every launch.
§7 validates them again; its results replace this section's for the current
profiles.

### 6.1 What was tested

| Artifact | Identity |
| --- | --- |
| Source under test | `cdf3ecf` (design), `0ff7e84` (model), `75ac4dd` (probe chase mode, runner, invariants). This section comes in the following documentation-only commit |
| `libcudart.so` under test | `gpu-simulator/build/dev/gpgpu-sim`, sha256 `2e41339f7a433a3fd0106f523f7a0e5e17a24f3acf275b67cafa1dbe433146af`. It was compiled from the working tree before the commits, so its banner reads `gpgpu-sim_git-commit-da1fb43_modified_2.0`. A clean rebuild at `75ac4dd` is byte-identical to it except for that banner and the ELF build ID (28 bytes) |
| Reference for the equivalence checks | the unmodified `708d815` build of §1 |
| Probe | `gids_vm_translation_probe` built from `75ac4dd`, sha256 `213f4c1b3389ef51bd901f915c219c09901f706b4ee3438219b6debed8fffe95` |
| Profiles | `gids/configs/vm/ampere_a100.vm.config` (sha256 `eccf9741…`), `ampere_h100.vm.config` (sha256 `4fa76660…`) |
| Configurations | `a100` = Accel-Sim `SM80_A100` (108 SMs) with `ampere_a100`; `sm90` = Accel-Sim `SM90_H100` (132 SMs) with `ampere_h100`; the GIDS fixtures on `h100_1stack` (26 SMs) with `ampere_h100` |

### 6.2 Commands

```bash
cd AccelSim2-GIDS/gids/scripts
python3 run_vm_translation_validation.py --out-dir OUT/hw_a100 --config a100 --profile ampere_a100 \
  --groups equivalence,profile,hwre --build <build>/gpgpu-sim --ref-build <reference>/gpgpu-sim --jobs 12
python3 run_vm_translation_validation.py --out-dir OUT/hw_h100 --config sm90 --profile ampere_h100 \
  --groups equivalence,profile,hwre --build <build>/gpgpu-sim --ref-build <reference>/gpgpu-sim --jobs 12
# GIDS fixtures, from AccelSim2-GIDS
PROFILE=$(grep -v '^#' gids/configs/vm/ampere_h100.vm.config | grep -v '^$' | paste -sd';')
python3 gids/scripts/run_stage1_v2_native_validation.py --out-dir OUT/ro_h100prof \
  --gpgpu-build <build>/gpgpu-sim --config-overrides "-vm_mode full;$PROFILE"
python3 gids/scripts/run_native_writeback_validation.py --out-dir OUT/wb_h100prof \
  --gpgpu-build <build>/gpgpu-sim --config-overrides "-vm_mode full;$PROFILE"
# paper profile unchanged: the commands of §2 again, with the new build
```

The `equivalence` group repeats §2's equivalence runs with the profile lines
added to the build under test. The `profile` group runs the eleven probe cases
under the profile, with its 2 MiB pages and again with 64 KiB pages. The
`hwre` group replays the published reverse-engineering experiments (§6.4).

### 6.3 Every run

- **A100 profile, `a100`:** 87/87 runs complete with host-verified data; no run violates the invariants; translation off with the profile lines equals the unmodified reference (PASS); ideal + identity equals off (PASS).
- **H100 profile, `sm90`:** 87/87 runs complete with host-verified data; no run violates the invariants; translation off with the profile lines equals the unmodified reference (PASS); ideal + identity equals off (PASS).

### 6.4 The published properties, re-measured on the model

Each property is measured the way the papers measured it: dependent pointer
chases over chosen pages from chosen SMs (probe mode `chase`). The result is
read from the translation counters.
- **Counts:** per round in the steady state, (6-round value − 2-round value)
  / 4. Cold misses and the kernel's own bookkeeping accesses cancel out.
- **Pages:** 64 KiB, so that one sub-entry range is 1 MiB, except in the
  2 MiB rows.
- **SMs:**
  - SMs 0 and 1 form one TPC.
  - SMs 0 and 2 are different TPCs of GPC 0.
  - SM 20 is in GPC 1 in both topologies.

| Published property | Source | A100 profile, `a100` config | H100 profile, `sm90` config |
| --- | --- | --- | --- |
| 16-entry L1-dTLB | TunneLs Table 1 | PASS: misses/round=0.0 | PASS: misses/round=0.0 |
| fully associative, LRU | TunneLs Table 1, §4.3 | PASS: misses/round=17.0 | PASS: misses/round=17.0 |
| shared by the 2 SMs of a TPC (Ampere) | TunneLs §4.1.1 | PASS: misses/round=24.0 | PASS: misses/round=24.0 |
| not shared across TPCs | TunneLs §4.1.1 | PASS: misses/round=0.0 | PASS: misses/round=0.0 |
| L2-uTLB 8-way | TunneLs §4.1.2 | PASS: hit/round=24.0 misses/round=0.0 | PASS: hit/round=24.0 misses/round=0.0 |
| 8-way LRU; non-inclusive L3 keeps the ranges | TunneLs §4.3, §4.5 | PASS: gpc misses/round=27.0 walks/round=0.0 | PASS: gpc misses/round=27.0 walks/round=0.0 |
| L2-uTLB shared per GPC (Ampere) | TunneLs §4.1.2 | PASS: misses/round=40.0 | PASS: misses/round=40.0 |
| not shared across GPCs | TunneLs §4.1.2 | PASS: misses/round=0.0 | PASS: misses/round=0.0 |
| 16 sub-entries per L2/L3 entry | TunneLs §4.4 | PASS: 16 pages of one range allocate as many GPC and shared-TLB entries as 1 page (8 and 2, including the kernel's own pages) and add 15 sub-entries | PASS: same (9 and 2 entries, 15 sub-entries) |
| L3 8-way + 8-entry victim buffer per slice | TunneLs §4.1.3, §4.3 | PASS: walks/round=0.0 victim hits/round=32.0 | PASS: walks/round=0.0 victim hits/round=32.0 |
| a 17th range in one slice's set is evicted (8 ways + 8 victim entries) | TunneLs §4.1.3 | PASS: walks/round=34.0 | PASS: walks/round=34.0 |
| 16 entries, 2 MiB pages | TunneLs Table 1 | PASS: misses/round=0.0, 17.0 | PASS: misses/round=0.0, 17.0 |
| XOR-8 from bit 25 for 2 MiB pages | TunneLs §4.2.2, Fig. 7 | PASS: misses/round=0.0, 27.0 | PASS: misses/round=0.0, 27.0 |

Every chain ran on its requested SM, and every chain's data was verified on
the host.

### 6.5 Latency per level

Steady-state latency of one dependent load, in core cycles. The probe reads
`%clock64`, which GPGPU-Sim returns as 4 × the core cycle count
(`cuda-sim/ptx_sim.cc`), and the runner divides by 4.

| Steady-state dependent load | A100 profile | added | H100 profile | added | configured |
| --- | ---: | ---: | ---: | ---: | --- |
| L1 TLB hit | 54.5 | - | 58.8 | - | l1_tlb_latency 0 |
| GPC TLB hit | 62.0 | 7.5 | 66.3 | 7.6 | gpc_tlb_latency 9 |
| shared TLB hit | 171.5 | 109.5 | 175.9 | 109.6 | l2_tlb_latency 110 |
| shared TLB miss (walk) | 799.5 | 628.0 | 918.0 | 742.0 | PTE reads through L2/HBM |

- **Each level adds its configured latency.** The GPC TLB adds 7.5 cycles
  for a configured 9 and the shared TLB 109.5 for 110; the runner checks both
  within 3 cycles. The chase data hit the L1D, so these are translation
  latencies plus an L1D hit.
- **Walks.** A walk adds 628 cycles on the `a100` configuration and 742 on
  `sm90`. In the steady state every walk makes three PTE reads, because the
  page-walk cache keeps the levels above PD1, and all 408 of those reads hit
  the L2 cache.
- **Comparison with TunneLs.** TunneLs' A100 timing (Fig. 10) puts TLB-hit
  accesses below 850 cycles and shared-TLB misses above 1250. Those accesses
  include each access's data fetch, so only the difference compares: a walk
  adds at least about 400 cycles there, and 628 here.

### 6.6 The probe cases under the profile

The eleven cases on `sm90`: translation off, the paper profile (64 KiB
pages), and the H100 profile with 2 MiB and 64 KiB pages. Cycles, with the
cost relative to translation off.

| Case | translation off | paper profile, 64 KiB | H100 profile, 2 MiB | H100 profile, 64 KiB |
| --- | ---: | ---: | ---: | ---: |
| atomic | 7,962 | 11,422 (1.43x) | 11,095 (1.39x) | 12,403 (1.56x) |
| boundary | 3,984 | 8,486 (2.13x) | 7,680 (1.93x) | 9,819 (2.46x) |
| gather | 4,482 | 19,658 (4.39x) | 8,191 (1.83x) | 20,956 (4.68x) |
| gather_cg | 4,422 | 19,614 (4.44x) | 8,135 (1.84x) | 20,914 (4.73x) |
| local | 10,520 | 15,328 (1.46x) | 15,667 (1.49x) | 21,140 (2.01x) |
| mixed | 11,840 | 18,507 (1.56x) | 15,550 (1.31x) | 19,632 (1.66x) |
| multi_kernel | 13,424 | 23,587 (1.76x) | 17,625 (1.31x) | 25,627 (1.91x) |
| same_page | 4,095 | 7,372 (1.80x) | 7,230 (1.77x) | 8,692 (2.12x) |
| scatter | 3,790 | 9,885 (2.61x) | 7,488 (1.98x) | 11,084 (2.92x) |
| stream | 14,336 | 23,347 (1.63x) | 17,567 (1.23x) | 24,985 (1.74x) |
| stride | 4,410 | 28,750 (6.52x) | 8,113 (1.84x) | 30,040 (6.81x) |

Page walks per case:

| Case | paper profile, 64 KiB | H100 profile, 2 MiB | H100 profile, 64 KiB |
| --- | ---: | ---: | ---: |
| atomic | 65 | 3 | 65 |
| boundary | 34 | 3 | 34 |
| gather | 1,026 | 33 | 1,026 |
| gather_cg | 1,026 | 33 | 1,026 |
| local | 67 | 4 | 67 |
| mixed | 259 | 9 | 259 |
| multi_kernel | 513 | 17 | 513 |
| same_page | 3 | 1 | 3 |
| scatter | 257 | 9 | 257 |
| stream | 48 | 2 | 48 |
| stride | 1,026 | 33 | 1,025 |

- **2 MiB pages.**
  - Every case walks at most 33 times; the paper profile walks up to 1,026
    times.
  - Translation costs 1.23–1.98× instead of 1.43–6.52×.
  - What remains is mostly the start of these short kernels (4K–15K cycles
    with translation off). Every SM misses the same few pages at once, and
    the GPC MSHRs merge the misses behind the first walks: in gather, 1,946
    of 2,122 GPC accesses are merges.
- **64 KiB pages.**
  - Walk counts equal the paper profile's, except that stride walks each of
    its 1,025 pages exactly once: the larger shared TLB no longer evicts one.
  - Every case runs 1.05–1.38× slower than under the paper profile. The
    reasons:
    - the L1 TLB is smaller (16 entries shared by two SMs, against 32 per
      SM);
    - every L1 miss passes the GPC TLB;
    - a shared-TLB hit costs 110 cycles instead of 80;
    - walks read NVIDIA's deeper table (six levels on H100, against four).

    Only the L1 TLB hit latency (0 instead of 10 cycles) works the other
    way.

### 6.7 The paper profile is unchanged

The new build with default options reruns §2's matrices:

Both reruns used the build and probe of §6.1:
- `sm90`, groups equivalence, modes and stress: 145 of 145 runs are
  identical to §3.1 in cycles, instructions, L2 accesses, checksums and every
  `gpu_vm_*` statistic.
- `h100_1stack`, groups equivalence and modes: 123 of 123 runs are identical
  to §3.2.

### 6.8 GIDS fixtures with the H100 profile

Every fixture passes its own acceptance checks. Each still makes at most one
page walk (§3.3), so its cycles stay within 9 of the paper profile's.

| Fixture | reference 708d815, off | paper profile, translation on (§3.3) | H100 profile |
| --- | ---: | ---: | ---: |
| cold_post_fill | 50983 | 50983 (PASS) | 50983 (PASS) |
| mixed_native_storage | 32639 | 32647 (PASS) | 32638 (PASS) |
| one_slot_reuse | 117235 | 117235 (PASS) | 117235 (PASS) |
| same_page_native_hit | 31032 | 31032 (PASS) | 31032 (PASS) |
| writeback line_evict | 276015 | 276020 (PASS) | 276011 (PASS) |
| writeback line_flush | 91501 | 91511 (PASS) | 91502 (PASS) |
| writeback sector_evict | 256099 | 256158 (PASS) | 256149 (PASS) |
| writeback sector_flush | 74440 | 74450 (PASS) | 74441 (PASS) |

### 6.9 Not validated

- **No hardware measurement.** Nothing was measured on an A100, H100 or the
  local GPUs. The profile's latencies come from older-generation
  microbenchmarks. Ports, MSHR sizes, walkers and the page-walk cache keep
  paper-profile values because nothing publishes them.
- **Open questions** (hw_profile.md §4) are not settled by these runs,
  because the model follows the profile's choice:
  - GPC TLB sharing: 7 GPCs per TunneLs versus 14 groups per the
    throughput study;
  - L1 TLB sharing versus the driver's per-SM uTLB map;
  - how many sub-entries a walk fills;
  - TLB flushes at kernel launch.
- **H100** uses the A100 structure; the Hopper TLB geometry is unpublished.

## 7. Range fill and launch flush

The profiles now set `-vm_walk_fill_range 1` and `-vm_flush_at_kernel_launch
1` ([hw_profile.md](hw_profile.md)). This section repeats §6 with them. It
was run on 2026-09-24, with the same evidence class as §6. The launch flush
was turned off afterwards (§8).

### 7.1 What was tested

| Artifact | Identity |
| --- | --- |
| Source under test | `027b18a` (range fill, checks) and `235d965` (profiles). This section comes in the following documentation-only commit |
| `libcudart.so` under test | `gpu-simulator/build/dev/gpgpu-sim`, sha256 `c51bec22882250e7a87987d4a325c9e6d2d52851175aa8b5420371bd1dbba13c`. It was compiled from the working tree before the commits, so its banner reads `gpgpu-sim_git-commit-81581b3_modified_7.0`. A clean rebuild at `235d965` is byte-identical to it except for that banner and the ELF build ID (27 bytes) |
| Reference, probe | as in §6.1 (probe unchanged) |
| Profiles | `ampere_a100.vm.config` (sha256 `8b6115f8…`) and `ampere_h100.vm.config` (sha256 `f5642148…`). The runs read them before a comment-only edit; the option lines are the committed ones |
| Configurations | as in §6.1 |

### 7.2 Commands

The commands of §6.2, with the new build and profiles. To separate the two
changes, the `profile` group also ran with a copy of each profile ending in
`-vm_flush_at_kernel_launch 0` ("fill only" below).

### 7.3 Every run

| Run | Runs complete, host-verified, invariants hold | Checks |
| --- | --- | --- |
| A100 profile, `a100` | 87/87 | 23/23 PASS |
| H100 profile, `sm90` | 87/87 | 23/23 PASS |
| Fill only, `a100` and `sm90` | 22/22 each | PASS |

The invariants now include the range-fill rules:
- every walk read its whole leaf block;
- no fill exceeded its range;
- no range fill happens without the option.

Translation off with the profile lines still equals the unmodified reference,
and ideal + identity still equals off.

### 7.4 The published properties

All thirteen properties of §6.4 pass again, with the same values, except for
the following:
- **16 sub-entries per entry.** Touching 1 page of the range and touching all
  16 now both add 15 sub-entries: the first walk installs the whole range.
  They allocate the same entries as before (8 and 2 on `a100`, 9 and 2 on
  `sm90`).
- **New: one walk fills all 16 sub-entries.** Touching 16 pages makes as many
  walks as touching 1 (2: the range and the kernel's own page), and the walk
  installed 15 pages.
- **GPC TLB shared per GPC.** The shared case still thrashes.
  - On `a100` it still misses 40 times per round. On `sm90` it now misses
    7.75 times, instead of 40.
  - Whole ranges are installed now, so only evictions miss. How often an
    entry survives depends on how the two SMs' chases interleave.
  - The private case still has 0.
- **New: flush at launch.** Each of the three launches of `multi_kernel`
  flushed, with 2 MiB and with 64 KiB pages.

### 7.5 Latency per level

| Steady-state dependent load | A100 profile | added | H100 profile | added |
| --- | ---: | ---: | ---: | ---: |
| L1 TLB hit | 54.5 | - | 58.8 | - |
| GPC TLB hit | 62.0 | 7.5 | 66.3 | 7.6 |
| shared TLB hit | 171.5 | 109.5 | 175.9 | 109.6 |
| shared TLB miss (walk) | 802.5 | 631.1 | 921.0 | 745.1 |

- **64 KiB walks.** They are 3 cycles longer than in §6.5. Their leaf level
  is now 4 sectors, and a cluster sends one PTE read per cycle.
- **2 MiB walks.** The same chase ran with 2 MiB pages on `a100`: 16 or 17
  ranges of 2 pages in one set and slice of the shared TLB. The per-access
  cycles were 54.45 (L1 hit), 171.73 (shared hit) and 394.53 (walk on every
  access, 34 walks per round). Each walk read one level, PD0: 8 sectors, all
  L2 hits.

### 7.6 The probe cases

The eleven cases on `sm90` with the H100 profile, in three versions:
- as in §6.6;
- range fill only;
- range fill and flush (the profile).

Cycles, with the cost relative to translation off:

| Case | translation off | §6.6, 2 MiB | fill only, 2 MiB | fill + flush, 2 MiB | §6.6, 64 KiB | fill only, 64 KiB | fill + flush, 64 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| atomic | 7,962 | 11,095 (1.39x) | 10,433 (1.31x) | 11,670 (1.47x) | 12,403 (1.56x) | 12,232 (1.54x) | 14,463 (1.82x) |
| boundary | 3,984 | 7,680 (1.93x) | 7,130 (1.79x) | 7,130 (1.79x) | 9,819 (2.46x) | 9,831 (2.47x) | 9,831 (2.47x) |
| gather | 4,482 | 8,191 (1.83x) | 8,208 (1.83x) | 8,208 (1.83x) | 20,956 (4.68x) | 14,488 (3.23x) | 14,488 (3.23x) |
| gather_cg | 4,422 | 8,135 (1.84x) | 8,152 (1.84x) | 8,152 (1.84x) | 20,914 (4.73x) | 14,443 (3.27x) | 14,443 (3.27x) |
| local | 10,520 | 15,667 (1.49x) | 15,300 (1.45x) | 15,300 (1.45x) | 21,140 (2.01x) | 21,061 (2.00x) | 21,061 (2.00x) |
| mixed | 11,840 | 15,550 (1.31x) | 14,437 (1.22x) | 16,911 (1.43x) | 19,632 (1.66x) | 19,744 (1.67x) | 22,219 (1.88x) |
| multi_kernel | 13,424 | 17,625 (1.31x) | 17,642 (1.31x) | 20,639 (1.54x) | 25,627 (1.91x) | 23,377 (1.74x) | 31,471 (2.34x) |
| same_page | 4,095 | 7,230 (1.77x) | 7,237 (1.77x) | 7,237 (1.77x) | 8,692 (2.12x) | 8,636 (2.11x) | 8,636 (2.11x) |
| scatter | 3,790 | 7,488 (1.98x) | 6,934 (1.83x) | 6,934 (1.83x) | 11,084 (2.92x) | 9,883 (2.61x) | 9,883 (2.61x) |
| stream | 14,336 | 17,567 (1.23x) | 17,522 (1.22x) | 17,522 (1.22x) | 24,985 (1.74x) | 18,325 (1.28x) | 18,325 (1.28x) |
| stride | 4,410 | 8,113 (1.84x) | 8,715 (1.98x) | 8,715 (1.98x) | 30,040 (6.81x) | 20,276 (4.60x) | 20,276 (4.60x) |

Page walks, and the number of launches (= flushes):

| Case | launches | §6.6, 2 MiB | fill only | fill + flush | §6.6, 64 KiB | fill only | fill + flush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| atomic | 2 | 3 | 1 | 2 | 65 | 65 | 130 |
| boundary | 1 | 3 | 1 | 1 | 34 | 34 | 34 |
| gather | 1 | 33 | 33 | 33 | 1,026 | 457 | 457 |
| gather_cg | 1 | 33 | 33 | 33 | 1,026 | 457 | 457 |
| local | 1 | 4 | 4 | 4 | 67 | 67 | 67 |
| mixed | 3 | 9 | 1 | 3 | 259 | 259 | 259 |
| multi_kernel | 3 | 17 | 17 | 51 | 513 | 350 | 899 |
| same_page | 1 | 1 | 1 | 1 | 3 | 3 | 3 |
| scatter | 1 | 9 | 1 | 1 | 257 | 155 | 155 |
| stream | 1 | 2 | 1 | 1 | 48 | 4 | 4 |
| stride | 1 | 33 | 33 | 33 | 1,025 | 903 | 903 |

- **Range fill.**
  - With 64 KiB pages, walks drop wherever several pages of a 1 MiB range
    are touched: gather 1,026 → 457, stream 48 → 4, stride 1,025 → 903,
    scatter 257 → 155. The costs follow: gather 4.68x → 3.23x, stream
    1.74x → 1.28x, stride 6.81x → 4.60x.
  - With 2 MiB pages walks were already few. Atomic, boundary, mixed, scatter
    and stream drop to one walk.
  - Stride with 2 MiB pages is 7 % slower (8,113 → 8,715 cycles, the same 33
    walks). Each walk now reads 8 sectors instead of 1, and all 33 start
    together.
- **Flush.**
  - Single-kernel cases are unchanged.
  - The multi-kernel cases pay on `sm90`: atomic has 2 launches, mixed and
    multi_kernel have 3. The cost is +12 % to +17 % with 2 MiB pages and
    +12 % to +35 % with 64 KiB pages. On `a100` it is +6 % to +10 % and
    +6 % to +24 %.
  - Each launch empties the TLBs and the page-walk cache. The next kernel
    re-walks pages the previous one translated, and its first walks read
    every level: in mixed, 3 six-level walks instead of 1.
  - Current launch-persistence evidence is in the [A100 probes](hw_ubench.md).

### 7.7 The paper profile is unchanged

The new build with default options reran §2's matrices:
- `sm90`, groups equivalence, modes and stress: 145 of 145 runs are
  identical to §3.1 in cycles, instructions, L2 accesses, checksums and every
  `gpu_vm_*` statistic, and all 21 known-answer checks pass.
- `h100_1stack`, groups equivalence and modes: 123 of 123 runs are identical
  to §3.2 in cycles, instructions, L2 accesses, checksums and every
  `gpu_vm_*` statistic.

### 7.8 GIDS fixtures with the H100 profile

All eight fixtures pass their acceptance checks and the invariants. Their
cycles are identical to §6.8:
- Each makes at most one walk, and its pages have no mapped neighbours to
  range-fill.
- The writeback fixtures flush at each of their three launches but still
  make a single walk.

### 7.9 Not validated

- **Hardware.** This section is a historical simulator snapshot; current
  A100 measurements are documented in [hw_ubench.md](hw_ubench.md).
- **Range fill with 64 KiB pages** is modelled but not measured on hardware.
- **Merging.** The shared TLB's MSHR merges per page, so a second page of a
  range whose walk is in flight starts its own walk. Whether hardware
  merges per range is not known.

## 8. Profiles without the launch flush, and smoke tests

The launch-persistence model keeps translations across ordinary kernels, so the profiles
now set `-vm_flush_at_kernel_launch 0` ([hw_profile.md §4](hw_profile.md)).
This section validates them again and smoke-tests the baseline end to end:
- the model's self-test;
- the GIDS fixtures;
- two BaM artifact programs with translation on.

It was run on 2026-09-24, with the same evidence class as §6.

### 8.1 What was tested

| Artifact | Identity |
| --- | --- |
| Source under test | `49639d5`: profiles, flush checks, `run_bam_benchmark.py --config-overrides`. This section comes in the following documentation-only commit |
| `libcudart.so` under test | the build of §7.1 (sha256 `c51bec22…`); no simulator source changed after `027b18a` |
| Profiles | `ampere_a100.vm.config` (sha256 `cb2e517d…`), `ampere_h100.vm.config` (sha256 `95126412…`) |
| BaM programs | `prepare/bin/bam_bfs` (sha256 `6979df1c…`) and `bam_vectoradd` (sha256 `71cadf56…`) |
| BaM inputs | `ring_v256_d4_s1` (`make bam_compat_inputs`) and `seq_u64_n65536` (`run_bam_artifact_suite.payload`), byte-identical to the main checkout's |

### 8.2 Profile validation

| Run | Runs complete, host-verified, invariants hold | Checks |
| --- | --- | --- |
| A100 profile, `a100` | 87/87 | 23/23 PASS |
| H100 profile, `sm90` | 87/87 | 23/23 PASS |

- **Flush check.** It now requires none: the three launches of
  `multi_kernel` flush nothing, with 2 MiB and 64 KiB pages.
- **Identical runs.** Every run is identical to an earlier one in cycles,
  instructions, L2 accesses, checksums and every `gpu_vm_*` statistic, apart
  from the flush counters:
  - the equivalence and `hwre` runs match §7's own runs. They launch one
    kernel, and a flush of empty TLBs changes nothing;
  - the `profile` runs match §7.6's "fill only" runs.
- **What still applies from §7.** §7.4, §7.5 and the "fill only" columns of
  §7.6 describe the current profiles.

### 8.3 Smoke tests

**Self-test.** `-vm_selftest 1` passes with 0 failed checks under each
profile:
- A100 profile on `a100`, probe `stream`;
- H100 profile on `sm90`, probe `multi_kernel`.

**GIDS fixtures, H100 profile.** All eight pass their acceptance checks and
the invariants, with no flush. Their cycles are identical to §7.8.

**BaM artifact programs.** They were launched through
`run_bam_benchmark.py --config-overrides "-vm_mode full;<profile lines>"`
([README](README.md)). bfs ran on `ring_v256_d4_s1` with its reference check;
vectoradd with the M5 smoke shape (65,536 elements, 4 MiB cache).

| Program | GPU config | Translation | Cycles | vs off | Verdict | Translated requests | L1 TLB hits | Walks |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| bfs, impl_type 4, `native_l2_v2` | `h100_1stack` | off | 253,021 | - | PASS; iteration 5 = reference | - | - | - |
|  |  | paper profile, 64 KiB | 255,353 | +0.9% | PASS; iteration 5 = reference; invariants hold | 3,492 | 3,191 | 2 |
|  |  | H100 profile | 254,338 | +0.5% | PASS; iteration 5 = reference; invariants hold | 3,491 | 3,235 | 1 |
|  | A100 1-stack (22 SMs) | off | 217,348 | - | PASS; iteration 5 = reference | - | - | - |
|  |  | A100 profile | 219,088 | +0.8% | PASS; iteration 5 = reference; invariants hold | 3,494 | 3,238 | 1 |
| vectoradd, impl_type 3, `bam_artifact_calibrated` | `h100_1stack` | off | 1,642,562 | - | PASS | - | - | - |
|  |  | paper profile, 64 KiB | 1,644,562 | +0.1% | PASS; invariants hold | 49,152 | 49,024 | 1 |
|  |  | H100 profile | 1,644,938 | +0.1% | PASS; invariants hold | 49,152 | 49,024 | 1 |

- **Correctness.** Every run passes the launcher's gates: exit marker, clean
  drain, conservation, and bfs's printed result against the reference. The
  translated runs also satisfy the translation invariants.
- **GIDS counters.** Translation leaves them unchanged:
  - bfs: 341 accesses, 2 misses, 2 storage reads;
  - vectoradd: 49,152 accesses, 384 misses and fills, 128 dirty pages
    written back.

  Only vectoradd's hit count moves with timing: 38,200 to 38,456 of its
  49,152 accesses.
- **Cost.** Translation costs +0.1 % to +0.9 %. BaM's storage-window accesses
  are claimed by the GIDS pre-L2 intercept before translation (design.md §3,
  §7), and the GIDS backend's software-cache traffic is not translated. What
  remains falls into one or two pages: 1 or 2 walks per run.
- **What this shows.** These runs show the integration working end to end.
  They do not measure the translation cost of BaM: that needs translated
  storage-window and software-cache traffic, which the model does not have.

### 8.4 Not validated

- **BaM translation cost**, for the reason above. Longer BaM rows (array,
  the artifact shapes) were not run with translation.
- **Everything listed in §7.9.**

## 9. GIDS backend traffic through the SMs

This section validates `GIDS_NATIVE_CHILD_PATH` ([gids_children.md](gids_children.md)).
With `sm_tlb` or `sm_ldst`, the accesses BaM's software cache makes for a
warp go through that warp's SM: its TLBs, and under `sm_ldst` its L1D.
Before, they entered at the cluster's interconnect port. It was run on
2026-09-24.

### 9.1 What was tested

| Artifact | Identity |
| --- | --- |
| Source under test | `3a542f9`. This section comes in the following documentation-only commit |
| `libcudart.so` under test | `gpu-simulator/build/dev/gpgpu-sim`, sha256 `30c3125b8e57c744b84fe0beb8c5e92a8925659f13a4ef759e388702cc591874`. It was built from the working tree before the commit; a clean rebuild at `3a542f9` is byte-identical except for the version banner and the ELF build ID (31 bytes) |
| Profiles | the H100 and A100 profiles of §8 (`ampere_h100.vm.config` sha256 `95126412…`) and the paper profile |
| GIDS profile | `bam_artifact_calibrated`, which sets both native_l2_icnt hierarchies the SM paths need |
| BaM programs, inputs | as §8.1 |

### 9.2 The default path is unchanged

With `GIDS_NATIVE_CHILD_PATH` unset (`cluster_icnt`), the new build
reproduces every earlier result bit for bit.
- **GIDS gates (the four read-only fixtures):**

  | Profile | Cycles |
  | --- | --- |
  | `native_l2_v2` | 31,032 / 32,639 / 50,983 / 117,235 |
  | `bam_gpu_side` | 31,065 / 34,462 / 52,767 / 121,424 |
  | `bam_artifact_calibrated` | 27,686 / 30,479 / 48,674 / 106,465 |

- **Write-back fixtures:** 256,099 / 276,015 / 74,440 / 91,501. All PASS,
  with the runner's input hashes unchanged.
- **Translation-model matrices:** every run is identical to the earlier
  report in cycles, instructions, L2 accesses, checksums and every
  `gpu_vm_*` statistic:
  - paper profile on `sm90`: 145/145, with all 21 known-answer checks (§3.1);
  - paper profile on `h100_1stack`: 123/123 (§3.2);
  - A100 profile on `a100`: 87/87 (§8.2);
  - H100 profile on `sm90`: 87/87 (§8.2).
- **Python tests:** 1,463 ran with one failure,
  `test_bam_artifact_calibration`'s vendored-log test. It fails the same way
  at `a79d2cb`, because the vendored logs are not in this worktree. The
  self-test passes under the H100 profile, including the identity-region
  checks.

### 9.3 The GIDS fixtures on the SM paths

The four read-only fixtures ran under `bam_artifact_calibrated`. Cycles:

| Path, translation | status | same_page_native_hit | mixed_native_storage | cold_post_fill | one_slot_reuse |
| --- | --- | ---: | ---: | ---: | ---: |
| cluster_icnt, translation off (gate) | PASS | 27,686 | 30,479 | 48,674 | 106,465 |
| cluster_icnt, H100 profile | PASS | 27,686 | 30,479 | 48,674 | 106,465 |
| sm_tlb, H100 profile | PASS | 30,244 | 33,000 | 51,202 | 109,330 |
| sm_ldst, H100 profile | PASS | 30,315 | 33,037 | 51,238 | 109,473 |
| sm_ldst, translation off | PASS | 27,777 | 30,532 | 48,728 | 106,682 |

- **Translation.** Every fixture passes its acceptance checks, the replay
  conservation (counting `l1d_served`) and the translation invariants.
  Every child handed to an SM was translated:
  - `same_page_native_hit`: 73;
  - `mixed_native_storage`: 149;
  - `cold_post_fill`: 669;
  - `one_slot_reuse`: 305.
- **Cost.** Translating those children costs the fixtures 2,500 to 2,900
  cycles. Almost all of it comes from the first walks of the backend's
  region: a fixture is too short to amortize them.
- **LDST path without translation.** It costs 50 to 220 cycles.
- **The acquire.** An earlier build without the acquire's L1D invalidation
  let a replay hit a stale L1D line of a slot the SSD had since refilled.
  Two fixtures failed their L2-hit and slot-reuse expectations because of
  it. That build is not the one under test.

### 9.4 BaM programs on the SM paths

bfs (`ring_v256_d4_s1`, impl_type 4, reference-checked) and vectoradd (the
M5 smoke shape) ran under `bam_artifact_calibrated`:

| Program | Path | Translation | Cycles | Verdict | Children through the SM | Translated | Walks | L1D-served replays |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| bfs | cluster_icnt | off | 74,998 | PASS; iteration 5 = reference | - | - | - | - |
|  | cluster_icnt | H100 profile | 77,032 | PASS; iteration 5 = reference | - | - | 1 | - |
|  | sm_tlb | H100 profile | 80,156 | PASS; iteration 5 = reference | 2,190 | 2,190 | 12 | - |
|  | sm_ldst | H100 profile | 80,392 | PASS; iteration 5 = reference | 2,190 | 2,190 | 12 | 27 |
|  | sm_ldst | off | 75,256 | PASS; iteration 5 = reference | 2,186 | - | - | 26 |
|  | sm_ldst | paper profile, 64 KiB | 90,826 | PASS; iteration 5 = reference | 2,250 | 2,250 | 32 | 27 |
| vectoradd | cluster_icnt | off | 1,642,562 | PASS; 128 write-backs | - | - | - | - |
|  | cluster_icnt | H100 profile | 1,644,938 | PASS; 128 write-backs | - | - | 1 | - |
|  | sm_tlb | H100 profile | 1,651,951 | PASS; 128 write-backs | 3,164,520 | 3,164,520 | 10 | - |
|  | sm_ldst | H100 profile | 1,666,060 | PASS; 128 write-backs | 3,098,562 | 3,098,562 | 10 | 5 |
|  | sm_ldst | off | 1,655,153 | PASS; 128 write-backs | 2,784,459 | - | - | 3 |
|  | sm_ldst | paper profile, 64 KiB | 1,663,254 | PASS; 128 write-backs | 3,125,823 | 3,125,823 | 74 | 4 |

- **Correctness.** Every run passes the launcher's gates, and every run
  with translation passes the translation invariants. GIDS counters do not
  change: 341 accesses for bfs; 49,152 accesses, 384 misses and 128
  write-backs for vectoradd.
- **Traffic volume.** vectoradd hands 2.8 to 3.2 million children to its
  SMs. They are mostly page-state, refcount and statistics RMWs of its
  pinned `bam_ptr` accesses.
- **Walks.** With 2 MiB pages, walks rise from 1 to 10 (vectoradd) or 12
  (bfs): the backend's region spans 298 MiB. With 64 KiB pages they rise to
  74 and 32. The L1 TLB absorbs almost all child translations.
- **Cost of translating BaM's traffic:**
  - bfs: +4.1 % (`sm_tlb` over `cluster_icnt`, both with the H100 profile);
  - vectoradd: +0.4 %;
  - vectoradd under `sm_ldst`: +1.3 %. Each replay's acquire invalidates
    its SM's L1D, which also costs the program its L1 lines.
- **Repeatability.** bfs is not bit-repeatable run to run (about ±0.5 %,
  bam_compat README); vectoradd is.

### 9.5 Not validated

- **Hardware.** BaM's translation cost is not compared with hardware.
- **Acquire placement.** The acquire's L1 invalidation sits at the replay,
  not at the acquire RMW. The issue cost of BaM's device code is not
  charged to the children.
- **Scale.** Only smoke-sized programs ran, with a 298 MiB backend region.
  Larger caches spread over more pages.


## 10. Re-run on `main` (2026-10-08)

Sections 6–9 ran on September builds. This section repeats them on `main`'s
simulator sources (tree `c6bd985`; `libcudart.so` sha256 `d0d4b01f…`, probe
`6c8b22f0…`) with the commands of those sections, which the launcher
regenerates token for token apart from paths. Evidence:
`gids/results/at_revalidate_main_20261008/` and
`gids/results/fixture_gates_main_20261008/` (git-ignored).

### 10.1 What holds

- **Runs and checks.** Both profile matrices give 76/76 runs and 22/22
  checks. No unmodified reference build is left for the equivalence group;
  translation off still equals the recorded reference runs (11/11: cycles,
  instructions, L2 accesses, checksum).
- **Translation costs.** Every "added" column of §6.5 and §7.5 is unchanged,
  so a walk still adds 340 cycles over an L1 hit.
  Walk counts, flush costs, the 408 PTE reads that hit L2 and every other
  probe-case cell are unchanged too.
- **GIDS fixtures.** The fixture rows of §3.3, §6.8 and §9.3 and the gates
  of §9.2 reproduce bit for bit.

### 10.2 What moved in the probe

- **Absolute latencies (§6.5, §7.5).** The chase's `volatile` load compiles
  to a strong GPU-scope load. Since `2b0e4ea` the model serves it from L2,
  so every row now includes an L2 hit: +173 cycles on
  `a100`, +204 on `sm90`.

  | Steady-state dependent load (§7.5) | A100 profile | H100 profile |
  | --- | ---: | ---: |
  | L1 TLB hit | 227.5 | 262.8 |
  | GPC TLB hit | 235.0 | 270.3 |
  | shared TLB hit | 344.5 | 379.9 |
  | shared TLB miss (walk) | 975.5 | 1,125.0 |

  The 2 MiB chase on `a100` gives 227.45 / 344.73 / 567.53.
- **GPC TLB shared per GPC (§7.4).** On `sm90` the shared case misses 40
  times per round again, not 7.75: without L1D hits the two SMs' chases
  interleave differently.
- **`local` (§6.6, §7.6).** With 64 KiB pages it takes 21,084 cycles
  (2.00x) instead of 21,061; under §6's profiles 20,923 (H100) and 15,336
  (paper). This comes from the TLB LRU same-cycle tie fix (`464bacf`).
- **Paper profile (§3).** `sm90` has 126 of 134 runs identical and
  `h100_1stack` 94 of 112; the rest differ by at most 2.7 %, and every check
  passes.

### 10.3 BaM programs on the SM paths (§8.3, §9.4)

| Program | Path | Translation | Cycles, §9.4 | Cycles, `main` |
| --- | --- | --- | ---: | ---: |
| bfs | cluster_icnt | off | 74,998 | 75,128 |
|  | cluster_icnt | H100 profile | 77,032 | 77,077 |
|  | sm_tlb | H100 profile | 80,156 | 80,084 |
|  | sm_ldst | H100 profile | 80,392 | 80,460 |
|  | sm_ldst | off | 75,256 | 75,525 |
|  | sm_ldst | paper profile, 64 KiB | 90,826 | 90,677 |
| vectoradd | cluster_icnt | off | 1,642,562 | 1,642,535 |
|  | cluster_icnt | H100 profile | 1,644,938 | 1,644,898 |
|  | sm_tlb | H100 profile | 1,651,951 | 1,647,293 |
|  | sm_ldst | H100 profile | 1,666,060 | 1,647,346 |
|  | sm_ldst | off | 1,655,153 | 1,642,179 |
|  | sm_ldst | paper profile, 64 KiB | 1,663,254 | 1,650,362 |

- **Verdicts.** All PASS: bfs iteration 5 equals the reference, vectoradd
  writes back 128 pages, the invariants hold. Walk counts are unchanged.
- **Cost of translating BaM's traffic:** bfs +3.9 % (was +4.1 %), vectoradd
  +0.15 % (was +0.4 %), vectoradd under `sm_ldst` +0.15 % (was +1.3 %), the
  same as `sm_tlb` although about 67 % of its 98,304 L1D accesses still miss.
- **Why vectoradd moved.** Non-blocking reductions and the memory-order model
  leave it bit-identical. The native starvation guard engages 0.9 to 1.2
  million times per row; with `GIDS_NATIVE_STARVATION_CYCLES=0` the
  `cluster_icnt` H100 row returns to 1,644,938 cycles, and `sm_tlb` /
  `sm_ldst` cost +0.14 % / +0.32 %. The rest of the change is not isolated.
- **Children.** vectoradd hands 2.7 to 3.1 million children to its SMs. The
  backend region is 298 MiB for bfs and 178 MiB for vectoradd (§9.4 named
  298 MiB for both).
- **§8.3 smoke rows.** All pass with the same walks. bfs takes 252,780 /
  254,857 / 254,464 cycles on `h100_1stack` (off / paper / H100 profile) and
  217,481 / 219,403 on A100 1-stack, so translation costs +0.7 to +0.9 %.
  vectoradd's GIDS hits
  fall from 38,200–38,456 to 30,720–30,784 as the starvation guard engages.
- **Repeatability.** bfs is now bit-repeatable; two reruns were identical.
  The ±0.5 % of earlier builds came from merged statistics windows
  ([simulator_correctness_fixes_20261002.md](../simulator_correctness_fixes_20261002.md)).
