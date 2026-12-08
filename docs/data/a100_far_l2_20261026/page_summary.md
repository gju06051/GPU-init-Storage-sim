L2 sides: a = 62 SMs (SM 0's), b = 46 SMs.

### Home half of the targets (one warp per SM, dependent adds; cycles an iteration)

| Target | Offset KiB | Side a | Side b | Near |
| --- | ---: | ---: | ---: | --- |
| bam64 | 0 | 260 | 413 | a |
| bam64 | 8 | 415 | 262 | b |
| bam64 | 16 | 260 | 413 | a |
| bam64 | 24 | 416 | 262 | b |
| lines32 | 0 | 258 | 413 | a |
| lines32 | 8 | 414 | 258 | b |
| lines32 | 16 | 258 | 412 | a |
| lines32 | 24 | 414 | 258 | b |
| pages64 | 0 | 258 | 411 | a |
| pages64 | 8 | 414 | 260 | b |
| pages64 | 16 | 257 | 411 | a |
| pages64 | 24 | 414 | 259 | b |

### Page reads (cycles an iteration per warp; far / near; the far side's per far warp)

| Target | Op | Warps | Block | Off | Run | Near mean | Far mean | Far warps | Far / far warp | Far/near |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| bam64 | pair_acqrel_weak | 352 | 128 | 0 | ctl_r1 | 5920 | 41755 | 148 | 282 | 7.05 |
| bam64 | pair_acqrel_weak | 352 | 128 | 0 | ctl_r2 | 5935 | 41089 | 148 | 278 | 6.92 |
| bam64 | pair_acqrel_weak | 352 | 128 | 0 | ctl_r3 | 5930 | 41137 | 148 | 278 | 6.94 |
| bam64 | pair_page_weak | 352 | 128 | 0 | page_r1 | 6110 | 41836 | 148 | 283 | 6.85 |
| bam64 | pair_page_weak | 352 | 128 | 0 | page_r2 | 6099 | 41992 | 148 | 284 | 6.88 |
| bam64 | pair_page_weak | 352 | 128 | 0 | page_r3 | 6095 | 42188 | 148 | 285 | 6.92 |
| bam64 | pair_acqrel_weak | 352 | 128 | 8 | ctl_r1 | 4236 | 51558 | 204 | 253 | 12.17 |
| bam64 | pair_acqrel_weak | 352 | 128 | 8 | ctl_r2 | 4229 | 50835 | 204 | 249 | 12.02 |
| bam64 | pair_acqrel_weak | 352 | 128 | 8 | ctl_r3 | 4226 | 51715 | 204 | 254 | 12.24 |
| bam64 | pair_page_weak | 352 | 128 | 8 | page_r1 | 4368 | 53029 | 204 | 260 | 12.14 |
| bam64 | pair_page_weak | 352 | 128 | 8 | page_r2 | 4374 | 53680 | 204 | 263 | 12.27 |
| bam64 | pair_page_weak | 352 | 128 | 8 | page_r3 | 4315 | 54231 | 204 | 266 | 12.57 |

### BaM's hit path (cache_bench --mode=probe; cycles a step per warp)

| Run | Warps | Spread | Chase | Side a | Side b | Slow side | Slow/fast | Kernel step |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| nostats/indep_p32_w352_r1 | 352 | 1 | 0 | 25765 | 5027 | a | 5.13 | 17052 |
| nostats/indep_p32_w352_r2 | 352 | 1 | 0 | 5882 | 19871 | b | 3.38 | 11770 |
| nostats/indep_p32_w352_r3 | 352 | 1 | 0 | 5867 | 20103 | b | 3.43 | 11859 |
| nopage/indep_p32_w352_r1 | 352 | 1 | 0 | 5676 | 19675 | b | 3.47 | 11568 |
| nopage/indep_p32_w352_r2 | 352 | 1 | 0 | 5645 | 19361 | b | 3.43 | 11418 |
| nopage/indep_p32_w352_r3 | 352 | 1 | 0 | 5719 | 19702 | b | 3.45 | 11604 |
