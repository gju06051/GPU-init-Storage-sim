# Published-hardware translation profile (Ampere; used for A100 and H100)

This page defines a second parameter set for the translation model. It is
built from published reverse engineering, NVIDIA documentation and measured
A100 probes. It sits next to the research defaults of
[design.md §2.1](design.md#21-structures-and-default-parameters), which stay
unchanged as the **paper profile**.

| Profile | What it models | Where its values come from |
| --- | --- | --- |
| paper (default) | The RTX 3070-class configurations of the Avatar (MICRO'24) and SoftWalker (MICRO'25) papers | Paper tables, Zoon17 config |
| `ampere_a100`, `ampere_h100` | The TLB hierarchy reverse-engineered on A100 | Security reverse engineering, NVIDIA driver sources, CUDA documentation; `ampere_a100` since 2026-10-10 also A100 measurements |

The A100 profile uses the [A100 microbenchmarks](hw_ubench.md) for topology,
latencies, range fill and launch persistence. The H100 profile retains
published structural assumptions; it is not measured on H100. Unmeasured
values remain explicitly marked as assumptions.

## 1. Why a second profile

A survey of published reverse engineering (2026-09-24) showed that the paper
profile differs from the hardware in its structure, not only in its numbers:

| | Paper profile | A100, reverse-engineered |
| --- | --- | --- |
| Levels | L1 (per SM), shared L2 | L1 (per TPC), L2 (per GPC), L3 (GPU-wide) |
| Entry | one page | L2/L3: 16 sub-entries (16 pages of one aligned range) |
| Set index | VPN modulo sets | XOR of virtual-address bits |
| Default page | 64 KiB | `cudaMalloc`: 2 MiB |
| Reach of the largest level | 64 MiB | 128 GiB (2 MiB pages) |

## 2. Parameters and sources

Source classes:
- **RE:** published reverse engineering of the named GPU.
- **official:** NVIDIA document or open driver source.
- **older-gen:** published microbenchmark of an older NVIDIA generation.
- **measured (A100):** this project's [A100 probes](hw_ubench.md).
- **assumption:** nothing published, value carried over from the paper
  profile.
- **decision:** chosen by the project.

In the table, "shared TLB" means the model's GPU-wide `-vm_l2_tlb_*`
structure, which corresponds to the reverse-engineered L3-uTLB.

| Structure | Value | Class | Source |
| --- | --- | --- | --- |
| Page size | 2 MiB | official | CUDA Programming Guide, Unified Memory ("`cudaMalloc` … GPU page size: 2MB"); TunneLs §3 |
| Page table, A100 | NVIDIA "V2": 49-bit VA, 5 levels PD3[48:47] PD2[46:38] PD1[37:29] PD0[28:21] (16 B entries) PT[20:16] (64 KiB) or [20:12] (4 KiB); 2 MiB pages end at PD0 | official | open-gpu-doc `pascal/gp100-mmu-format.pdf`; open-gpu-kernel-modules `kern_gmmu_fmt_ga10x.c` |
| Page table, H100 | NVIDIA "V3": 57-bit VA, 6 levels (PD4[56] added above) | official | open-gpu-kernel-modules `kern_gmmu_fmt_gh10x.c`, `uvm_hopper_mmu.c` |
| L1 TLB (L1-dTLB) | 16 entries, fully associative, LRU, shared by the 2 SMs of a TPC (H100); one per SM (A100) | RE; measured (A100: per SM) | TunneLs (CCS'23) Table 1, §4.1.1; A100 results |
| L1 TLB hit latency | 0 added cycles | older-gen | The L1 data cache is virtually indexed, so an L1 TLB hit is off the L1D-hit path: Jia et al. 2018 (V100), Mei & Chu TPDS'17 (Maxwell). Approximation, see §3 |
| L1 TLB ports, MSHR | 4 per SM per cycle; 32 entries × 192 per SM | assumption | paper profile |
| GPC TLB (L2-uTLB) | 256 sets × 8 ways (2048 entries), 16 sub-entries, LRU, one per GPC (H100); one per 8 SMs, half a GPC (A100) | RE; domain measured (A100: 8 SMs, 2,048 ranges) | TunneLs Table 1, §4.1.2, §4.4; A100 results |
| GPC TLB set index | XOR-8 of VA bits [s, 46], s = page shift + 4 (20 for 64 KiB, 25 for 2 MiB pages) | RE | TunneLs §4.2.1–4.2.2, Fig. 6–7; concrete functions in the public NDSS'26 artifact |
| GPC TLB hit latency | 9 cycles after an L1 TLB miss (H100); 12 (A100: +10.2 over an L1 hit, simulated +10.5) | older-gen; measured (A100: 10.2) | Karnagel et al. DaMoN'17 (K80, P100: L1-TLB miss ≈ 9 cycles); Mei & Chu (Kepler ≈ 6); A100 results |
| GPC TLB ports, MSHR | 4 per cycle; 128 entries × (SMs of the GPC) | assumption | none published |
| Shared TLB (L3-uTLB) | 2 slices × 256 sets × 8 ways (4096 entries), 16 sub-entries, LRU, GPU-wide (also across MIG instances); A100: 2048 entries | RE; A100: no reach past the GPC TLB's 2,048 ranges with 2 MiB pages | TunneLs §4.1.3, Fig. 5; A100 results |
| Shared TLB slice select | XOR of VA bits [25, 46], same for every page size | RE | TunneLs §4.2.3, Fig. 8 |
| Shared TLB victim buffer | 8 entries per slice, LRU; holds evictions of one set at a time (an eviction from another set flushes it first) | RE | TunneLs §4.1.3, §4.3 |
| Shared TLB hit latency | 110 cycles after a GPC TLB miss (H100); A100: 113, and 49 more for the SMs on the L2's side B (`-vm_l2_tlb_far_latency`, with `-gpgpu_l2_far_sms`) | older-gen; measured (A100: +121 from the L2's side A, +174 from side B, whichever SM walked) | Karnagel (P100: L2-TLB miss ≈ 110 cycles); Lutz et al. SIGMOD'22 (V100: +75 ns ≈ 115 cycles); A100 results |
| Shared TLB ports, MSHR | 8 per cycle; 128 entries × (number of GPCs) | assumption | paper profile |
| Inclusion, reinsertion | neither inclusive nor exclusive; a GPC hit fills L1, a shared hit fills the GPC TLB and L1, a finished walk fills all three | RE | TunneLs §4.5 |
| Walk fill | a walk installs every mapped page of its aligned 16-page range in the shared TLB and, by copying the shared entry, in the GPC TLB; the L1 TLB gets the walked page only | measured (A100); decision | A100 cfg_tlb: one walk makes 16 pages GPC-level hits |
| Kernel-launch flush | none: the TLBs and the page-walk cache persist across kernels | measured (A100) | A100 cfg_tlb: ordinary tested launch gaps retain translations. Lutz et al. (SIGMOD'22) report a flush per launch on V100 with POWER9 |
| Walkers, walk queue | 32, 128 | assumption | paper profile |
| Page-walk cache | 32 entries, fully associative, 10 cycles, 4 ports | assumption | paper profile. NVIDIA documents a PDE cache (`PDE_CACHE_MODE`, per-level invalidation) but not its size |
| TPCs per GPC, A100 | 7 GPCs: 8, 8, 8, 8, 8, 7, 7 TPCs of 2 SMs (108 SMs); TPC t is in GPC t mod 7 (t < 49), GPCs 0, 3, 4, 5 on the L2's side A | official counts; membership measured (A100) | A100 whitepaper: 7 GPCs, "7 or 8 TPCs/GPC", 54 TPCs; A100 results (GPC TLB domains of SMs 0, 2, 14; L2 sides) |
| TPCs per GPC, H100 SXM5 | 8 GPCs: 9, 9, 8, 8, 8, 8, 8, 8 TPCs of 2 SMs (132 SMs) | official counts, split assumed | H100 whitepaper: 8 GPCs, 66 TPCs |

Smaller configurations, such as the GIDS 1-stack slices, take TPCs in this
order until their SMs run out. For example, 22 SMs are GPC0 with 8 TPCs plus
GPC1 with 3 TPCs under `ampere_h100`'s topology, and GPC TLBs of 8, 8 and 6
SMs under `ampere_a100`'s. The shared TLB keeps its full size in such slices.

**H100.** No publication gives the Hopper TLB geometry. Following the project
decision, H100 uses the A100 structure. Only the topology and the page-table
format differ, and both are documented. NVIDIA states that the shared-TLB
side channel is mitigated on Hopper (cited in *Behind Bars*, USENIX Sec'26),
so Hopper's shared TLB may be partitioned or sized differently. The H100
profile is an extrapolation.

## 3. Model changes needed

All of the following are new options. Their defaults reproduce the paper
profile bit for bit.

- **Sub-entries** (`-vm_gpc_tlb_sub_entries`, `-vm_l2_tlb_sub_entries`):
  - one entry holds up to N translations of one N-page-aligned range;
  - a fill for a range already present sets one more sub-entry;
  - evicting the entry drops all of its sub-entries.

  By default a walk fills only its own sub-entry.
- **Range fill** (`-vm_walk_fill_range 1`):
  - the leaf step reads the entries of the walk's whole shared-TLB range:
    16 × 8 B = 128 B (4 sectors) for 64 KiB pages and 16 × 16 B = 256 B
    (8 sectors) at PD0 for 2 MiB pages;
  - the sectors are issued together, as the L2 splits a line request into
    sectors, and the step ends when the last one returns;
  - the walk installs every mapped page of the range in the shared TLB.
    Pages outside any allocation stay out;
  - a GPC fill copies what the shared TLB holds for the GPC entry's range;
  - the L1 TLB receives only the requested page;
  - the shared TLB's MSHR still merges per page. A second page of a range
    whose walk is in flight starts its own walk.
- **XOR index** (`-vm_*_tlb_index xor`). Set-index bit i is the XOR of
  VA bits s+i, s+i+n, s+i+2n, … up to bit 46, where n = log2(sets) and s is
  the first bit above the entry's range.
- **Slices and victim buffers** (`-vm_l2_tlb_slices`,
  `-vm_l2_tlb_victim_entries`):
  - a lookup that misses its set checks its slice's victim buffer;
  - a victim-buffer hit moves the entry back into its set.
- **GPC level** (`-vm_gpc_tlb_*`, `-vm_gpc_tpcs`):
  - an L1 TLB miss goes to its GPC's TLB queue (latency, ports, MSHR);
  - a GPC miss goes to the shared TLB;
  - the shared TLB's MSHR then merges requests per GPC instead of per SM.
- **TPC-shared L1** (`-vm_sms_per_tpc 2`):
  - the SMs of a TPC share the L1 TLB entries;
  - each SM keeps its own lookup ports, MSHR and ready queue. How the
    hardware shares those is not published.
- **Page-table format** (`-vm_pt_format x86_4level | nvidia_v2 |
  nvidia_v3`). NVIDIA's level boundaries and entry sizes: 16 B at PD0, and a
  256 B table for 64 KiB pages.
- **Translation point.** The model keeps translating before the L1D. The
  profile sets the L1 TLB hit latency to 0 to approximate a virtually indexed
  L1D. An L1D hit whose page misses the 16-entry L1 TLB still waits for
  translation in the model, which is pessimistic but rare:
  - with 64 KiB pages, 16 entries cover 1 MiB, more than the L1D;
  - with 2 MiB pages, they cover 32 MiB.

## 4. Open questions

A100 probes resolve the tested L1 sharing, GPC domain, range-fill and ordinary
kernel-launch persistence questions. See [the measurements](hw_ubench.md).
Unmeasured issues include exact TLB port/MSHR capacities, replacement under
mixed page sizes, driver-dependent invalidation, and Hopper topology. The
profile retains explicit assumptions for these; A100 measurements do not
validate H100 performance.

## 5. How the profile is validated

The published reverse-engineering experiments are re-run against the
simulator. Pointer chases and eviction sets on the translation probe must
show:
- the L1 reach (16 pages) and its sharing by the SMs of one TPC only;
- 8-way GPC sets with 16-page sub-entry ranges, shared by the SMs of one GPC
  only;
- the 8-way shared sets plus the 8-entry victim buffer;
- the XOR set and slice functions;
- the reinsertion rules;
- one walk filling all 16 sub-entries of its range (`-vm_walk_fill_range`);
- no flush at kernel launch.

Latencies are reported against the A100 anchors of TunneLs Fig. 10: TLB-hit
accesses below 850 cycles, shared-TLB misses above 1250 cycles. They are not
tuned to them.

Results: [validation.md §6](validation.md#6-published-hardware-profile).
