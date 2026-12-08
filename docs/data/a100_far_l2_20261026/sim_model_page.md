L2 sides: a = 62 SMs (SM 0's), b = 46 SMs.


### Page reads (cycles an iteration per warp; far / near; the far side's per far warp)

| Target | Op | Warps | Block | Off | Run | Near mean | Far mean | Far warps | Far / far warp | Far/near |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| bam64 | pair_acqrel_weak | 352 | 128 | 0 | page_m3iv_t160/bam64_pair_acqrel_weak_w352_b128 | 4944 | 38632 | 148 | 261 | 7.81 |
| bam64 | pair_acqrel_weak | 352 | 128 | 0 | page_m3iv_t80/bam64_pair_acqrel_weak_w352_b128 | 5071 | 19817 | 148 | 134 | 3.91 |
| bam64 | pair_acqrel_weak | 352 | 128 | 0 | page_off/bam64_pair_acqrel_weak_w352_b128 | 7015 | 7019 | 148 | 47 | 1.00 |
| bam64 | pair_page_weak | 352 | 128 | 0 | page_m3iv_t160/bam64_pair_page_weak_w352_b128 | 4706 | 40600 | 148 | 274 | 8.63 |
| bam64 | pair_page_weak | 352 | 128 | 0 | page_m3iv_t80/bam64_pair_page_weak_w352_b128 | 4908 | 21671 | 148 | 146 | 4.42 |
| bam64 | pair_page_weak | 352 | 128 | 0 | page_off/bam64_pair_page_weak_w352_b128 | 6976 | 6975 | 148 | 47 | 1.00 |
| bam64 | pair_acqrel_weak | 352 | 128 | 8 | page_m3iv_t160/bam64_pair_acqrel_weak_w352_b128 | 4056 | 43908 | 204 | 215 | 10.82 |
| bam64 | pair_acqrel_weak | 352 | 128 | 8 | page_m3iv_t80/bam64_pair_acqrel_weak_w352_b128 | 3925 | 27240 | 204 | 134 | 6.94 |
| bam64 | pair_acqrel_weak | 352 | 128 | 8 | page_off/bam64_pair_acqrel_weak_w352_b128 | 7011 | 7013 | 204 | 34 | 1.00 |
| bam64 | pair_page_weak | 352 | 128 | 8 | page_m3iv_t160/bam64_pair_page_weak_w352_b128 | 3743 | 54785 | 204 | 269 | 14.64 |
| bam64 | pair_page_weak | 352 | 128 | 8 | page_m3iv_t80/bam64_pair_page_weak_w352_b128 | 3847 | 28611 | 204 | 140 | 7.44 |
| bam64 | pair_page_weak | 352 | 128 | 8 | page_off/bam64_pair_page_weak_w352_b128 | 6971 | 6968 | 204 | 34 | 1.00 |

### BaM's hit path (cache_bench --mode=probe; cycles a step per warp)

| Run | Warps | Spread | Chase | Side a | Side b | Slow side | Slow/fast | Kernel step |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| page_off/hit_indep_p32_w352 | 352 | 1 | 0 | 7097 | 7099 | b | 1.00 | 7110 |
| page_m3iv_t80/hit_indep_p32_w352 | 352 | 1 | 0 | 4721 | 18864 | b | 4.00 | 10680 |
| nopage_off/hit_indep_p32_w352 | 352 | 1 | 0 | 7087 | 7088 | b | 1.00 | 7100 |
| nopage_m3iv_t80/hit_indep_p32_w352 | 352 | 1 | 0 | 4825 | 17056 | b | 3.54 | 9980 |
| nopage_m3iv_t160/hit_indep_p32_w352 | 352 | 1 | 0 | 4488 | 38144 | b | 8.50 | 18652 |
