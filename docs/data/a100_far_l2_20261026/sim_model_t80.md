L2 sides: a = 62 SMs (SM 0's), b = 46 SMs.


### Matrix (cycles an iteration per warp; far / near; lane ops per SM cycle)

| Target | Op | Lanes | Warps | Block | Off | Near mean | Far mean | Far max | Far/near | Ops/cycle | Far after/before |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bam64 | add_dep | 32 | 352 | 128 | 0 | 3464 | 3463 | 3574 | 1.00 | 3.152 | – |
| bam64 | add_dep | 32 | 352 | 128 | 8 | 3466 | 3466 | 3576 | 1.00 | 3.149 | – |
| bam64 | ld | 32 | 352 | 128 | 0 | 1328 | 1328 | 1363 | 1.00 | 8.255 | – |
| bam64 | ld | 32 | 352 | 128 | 8 | 2043 | 2045 | 2108 | 1.00 | 5.343 | 0.01 |
| bam64 | pair_acqrel | 32 | 352 | 128 | 0 | 6994 | 6993 | 7132 | 1.00 | 1.579 | – |
| bam64 | pair_acqrel | 32 | 352 | 128 | 8 | 7384 | 7388 | 7518 | 1.00 | 1.498 | 0.01 |
| bam64 | pair_acqrel_weak | 32 | 352 | 128 | 0 | 5016 | 19943 | 20593 | 3.98 | 0.547 | 0.69 |
| bam64 | pair_acqrel_weak | 32 | 352 | 128 | 8 | 4198 | 25285 | 26194 | 6.02 | 0.430 | 0.48 |
| bam64 | red | 32 | 352 | 128 | 0 | 1231 | 1231 | 1256 | 1.00 | 8.940 | 0.01 |
| bam64 | red | 32 | 352 | 128 | 8 | 1445 | 1447 | 1487 | 1.00 | 7.572 | – |
| lines32 | pair_acqrel_weak | 32 | 352 | 128 | 0 | 2275 | 21071 | 21770 | 9.26 | 0.517 | 0.63 |
| lines32 | pair_acqrel_weak | 32 | 352 | 128 | 8 | 1752 | 26035 | 26864 | 14.86 | 0.419 | 0.51 |
| pages64 | pair_acqrel_weak | 32 | 352 | 128 | 0 | 4921 | 13722 | 14198 | 2.79 | 0.793 | 1.29 |
| pages64 | pair_acqrel_weak | 32 | 352 | 128 | 8 | 3836 | 16973 | 17395 | 4.42 | 0.648 | 1.02 |

### BaM's hit path (cache_bench --mode=probe; cycles a step per warp)

| Run | Warps | Spread | Chase | Side a | Side b | Slow side | Slow/fast | Kernel step |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| hit_indep_p1_w352 | 352 | 0 | 0 | 3380 | 3699 | b | 1.09 | 3527 |
| hit_indep_p32_w352 | 352 | 1 | 0 | 4721 | 18864 | b | 4.00 | 10680 |
