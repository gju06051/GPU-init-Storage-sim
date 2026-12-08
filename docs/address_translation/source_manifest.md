# Address translation: source manifest

Provenance of every external design, code base and parameter used by the
address-translation work. Search date for all "public code" statements:
**2026-09-23** (07:04–07:34 UTC GitHub/Zenodo/Crossref/arXiv sweep plus direct
repository inspection). A statement that no public code was found is a
statement about the paths listed here, not a claim that none exists.

## 1. Classification

| Component | Branch | Classification | Basis |
| --- | --- | --- | --- |
| Baseline TLB / MSHR / page-walk / PWC / radix-table model | `feat/address-translation` | **Extension of a public baseline** (re-implemented, not copied) | Zoon17/gpgpu-sim-mcm-vm @ `cad2185b` |

The paper-based Avatar and SoftWalker re-implementations (September 2026) were
removed on 2026-10-26. §3 and §4 keep the two papers as the sources of the
paper profile's default parameters.

## 2. Zoon17/gpgpu-sim-mcm-vm (baseline)

- URL: https://github.com/Zoon17/gpgpu-sim-mcm-vm
- Commit used: `cad2185b5fb14549b5a4ead89e37d684fd05ca74` ("fix: print stats",
  2026-03-17). History: `2e42827` (original GPGPU-Sim 4.2.0 import),
  `805b302` (MCM + VM), `cad2185`. `main` is the only ref; no tags. Rechecked
  with `git ls-remote` on 2026-09-23.
- Its README cites CLAP (Park et al., MICRO 2025, doi:10.1145/3725843.3756090)
  and describes the code as the "core functional baseline" of that work.
  Neither Avatar nor SoftWalker code is present (no MOD/CAST, compression,
  early TLB fill, UVM/TBN, software walk or In-TLB MSHR identifiers in
  `src/`).
- License: BSD 3-Clause, "Copyright (c) 2023-2026 Junhyeok Park. All rights
  reserved.", plus the GPGPU-Sim (UBC) BSD notice and attribution notes for
  DWS (IISc, MIT-style) and Mosaic/MASK (CMU SAFARI, no formal license file).
  The notice is reproduced in `gpu_vm.h`.
- Files studied: `src/gpgpu-sim/tlb.{h,cc}`, `pagewalk.{h,cc}`,
  `memory_owner.{h,cc}`, `mshr.{h,cc}`, `mem_fetch.cc` (diff against
  `2e42827`), `gpu-cache.cc` (L1 TLB probe, TLB miss queue), `shader.cc`
  (`process_tlb_mshr_accesses`, PTE response handling), `addrdec.cc`,
  `cuda-sim/cuda-sim.cc` (`Hub`/`VMM`/`PMM`), `configs/manual.md`,
  `configs/mcm-tested-cfgs/ampere-based/gpgpusim.config`.
- What was taken: the component structure and interfaces listed in
  [design.md §1](design.md#1-what-is-reused-from-zoon17gpgpu-sim-mcm-vm), the
  64 KiB leaf-table layout, the 2 MiB level skip, the head-of-line blocking L2
  TLB queue, walk-queue enqueue rule and backpressure flag, the PTE request
  route through the requesting SM's port, mode names, and default ports and
  PWC latency.
- What was not taken: all MCM code, the `Hub`/`VMM`/`PMM` allocator and
  `DRAM_layout`, the VA->PA translation inside `addrdec`, UVM/fault hooks, DWS
  walker partitioning, the 4 KiB-key L2 TLB hash, fill-on-lookup PWC, Zoon17
  "ideal page walk" mode, statistics formats.

## 3. Avatar

- Paper: J. Park, O. Kwon, Y. Lee, S. Kim, G. Byeon, J. Yoon, P. J. Nair,
  S. Hong, "A Case for Speculative Address Translation with Rapid Validation
  for GPUs", MICRO 2024, pp. 278–292, **doi:10.1109/MICRO61859.2024.00029**
  (the task prompt's `.00030` is a different paper). PDF:
  https://zoon17.github.io/pdfs/avatar_micro24.pdf
- Paper configuration (Table II): GPGPU-Sim v4.0, RTX 3070-like, 46 SMs;
  L1 TLB 32 entries (4 KiB) / 16 (2 MiB), 25 cycles, fully assoc., 4 ports,
  32 MSHR; L2 TLB 1024 / 128 entries, 90 cycles, 8-way, 8 ports, 128 MSHR;
  16 walkers, 128 PWB entries, 64-entry PWC with 8 ports; 4-level table;
  32-entry MOD, threshold 2; BPC compression, 7-cycle L2 decompression; UVM
  with TBN prefetcher.
- Used here for: the paper profile's L1 and shared-TLB lookup ports (with
  the Zoon17 configuration) and the 128-entry page-walk queue
  ([design.md](design.md) §2.1).

## 4. SoftWalker

- Paper: S. Jang, J. Park, Y. Lee, O. Kwon, D. Kim, J. Seok, S. Hong,
  "SoftWalker: Supporting Software Page Table Walk for Irregular GPU
  Applications", MICRO 2025, pp. 401–417, **doi:10.1145/3725843.3756056**
  (CC BY 4.0). PDF: https://zoon17.github.io/pdfs/SoftWalker_micro25.pdf.
  First author Sungbin Jang. The lab page moved to
  https://skku-compasslab.github.io/compasslab/publications/papers/250715-micro-softwalker/
  (the URL in the task prompt returns 404).
- Paper configuration (Table 3): Accel-Sim v1.2.0, RTX 3070-like, 46 SMs at
  1500 MHz, 48 warps/SM; L1 TLB 32 entries, 64 KiB pages, 10 cycles, fully
  assoc., 32 MSHR x 192 merges; L2 TLB 1024 entries, 80 cycles, 16-way,
  128 MSHR x 46 merges; 32-entry fully associative PWC; 32 hardware walkers;
  32 PW threads and 32 SoftPWB entries per SM; In-TLB MSHR up to 1024 entries;
  ISA extensions LDPT / FL2T / FPWC / FFB; SM<->L2 TLB communication latency
  equal to the L2 TLB latency; round-robin request distribution.
- Used here for: the paper profile's 64 KiB base page, L1 TLB, shared TLB,
  both TLBs' MSHRs, 32 walkers and the PWC's entry count
  ([design.md](design.md) §2.1).

## 5. Other references used for design decisions

- Accel-Sim / GPGPU-Sim (the GIDS base, BSD): pinned in
  `AccelSim2-GIDS/UPSTREAM_BASES.md`.
- Accel-Sim backend PR #118 (`dev-tlb`, head `d6f67bfd…`): fixed-latency page
  walk; reviewed in `docs/address_translation_research_20260923.md` of the
  user's working notes; not used.
- NVIDIA H100 SXM 80 GB capacity: used only as the default size of the
  physical frame pool.
