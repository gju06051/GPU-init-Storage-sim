# `sequential_access_warp` (sm_80): stack accesses on the hit path of one page

Build: BaM's `cache` benchmark, statistics off (`no_stats.patch`), nvcc 12.3.107, `-arch=sm_80`;
the kernel has `__launch_bounds__(64,32)`, so 32 registers and a 176-byte frame (`IADD3 R1, R1, -0xb0`).
Listing: [`cache_seq_warp_sm80.txt.gz`](cache_seq_warp_sm80.txt.gz) (address, instruction).
The path below is the one a warp takes when every page it reads is already in BaM's cache
(`-T 1`: `bam_ptr`, 16 element reads a lane per 4 KiB page), followed by hand through the branches.

| Part | Addresses | 32-bit stack loads | 32-bit stack stores |
| --- | --- | ---: | ---: |
| Entry | 0x0a0-0x310 | 0 | 24 |
| First access of the page, every lane (`update_page`, `acquire_page`'s coalescing, the dirty mark) | 0x5c0-0x5d0, 0xa80-0xd40, 0xdb0-0x1270, 0x1290-0x12e0, 0xc360-0xc630 | 27 (one of them 8 bytes) | 24 (one of them 8 bytes) |
| First access, the master lane alone (`fetch_add`, the page's slot) | 0x1320-0x1590 | 7 | 2 |
| Each element read (16 a lane) | 0x320-0x5b0, 0xc670-0xc710, 0x17fe0-0x18130 | 19 | 7 |
| Exit (`*sum = v`, `release_page`) | 0x18150-0x18350 | 10 | 2 |
| **A warp, one page** | | **341** by 32 lanes + 7 by one | **162** by 32 lanes + 2 by one |

A word access of 32 lanes is 128 contiguous bytes (CUDA's local memory is laid out by thread: the probe's
counters show 4 sectors per `LDL`), so a warp's page costs about 1,371 load sectors and 650 store sectors of
stack traffic, beside 153 sectors of global loads (128 of them the page's data).
The statistics-on build has the same loop (19 loads and 7 stores per element read, frame 184 B).
