A100: 8 runs, near L2 336 cycles (with the probe's clock overhead); cycles over each source's near L2:
| case | step | role | access | A100 | probe107_a100_20261009 | probe107_far_average | final_a0_b2 | final_a2_b0 | mode2_a0_b2 | mode2_a2_b0 | followups_a0_b2 | followups_a2_b0 | calib_a0_b2 | calib_a2_b0 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| home_first | 0 | home | ld | 246 | 0 ≠ | 215 | 236 | 236 | 236 | 236 | 240 | 240 | 240 | 240 |
| home_first | 1 | remote | ld | 162 | 0 ≠ | 0 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| home_first | 2 | remote | ld | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| home_first | 3 | remote | ld | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| home_first | 4 | home | ld | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| remote_first | 0 | remote | ld | 416 | 0 ≠ | 125 ≠ | 379 | 379 | 379 | 379 | 382 | 382 | 382 | 382 |
| remote_first | 1 | home | ld | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| remote_first | 2 | remote | ld | 9 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| remote_first | 3 | home | ld | -0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cg_after_home_first | 0 | home | ld | 250 | 0 ≠ | 215 | 215 | 215 | 215 | 215 | 219 | 219 | 219 | 219 |
| cg_after_home_first | 1 | remote | ld_cg | 152 | 0 ≠ | -140 ≠ | 134 | 134 | 134 | 134 | 168 | 168 | 168 | 168 |
| cg_after_home_first | 2 | remote | ld_cg | 153 | 0 ≠ | -140 ≠ | 134 | 134 | 134 | 134 | 168 | 168 | 168 | 168 |
| cg_after_home_first | 3 | remote | ld | 162 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| cg_after_home_first | 4 | remote | ld_cg | 110 | 0 ≠ | -140 ≠ | 134 | 134 | 134 | 134 | 168 | 168 | 168 | 168 |
| cg_after_remote_first | 0 | remote | ld | 416 | 0 ≠ | 125 ≠ | 398 | 398 | 379 | 379 | 382 | 382 | 382 | 382 |
| cg_after_remote_first | 1 | remote | ld_cg | 154 | 0 ≠ | -140 ≠ | 134 | 134 | 134 | 134 | 168 | 168 | 168 | 168 |
| cg_after_remote_first | 2 | home | ld_cg | -0 | 0 | -29 | -29 | -29 | -29 | -29 | 5 | 5 | 5 | 5 |
| cg_after_remote_first | 3 | remote | ld | 166 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| cg_first | 0 | remote | ld_cg | 413 | 0 ≠ | 76 ≠ | 349 | 349 | 350 | 350 | 384 | 384 | 384 | 384 |
| cg_first | 1 | remote | ld | 12 | 0 | -111 | 163 ≠ | 163 ≠ | 163 ≠ | 163 ≠ | 163 ≠ | 163 ≠ | 163 ≠ | 163 ≠ |
| cg_first | 2 | home | ld | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cg_first | 3 | remote | ld_cg | 153 | 0 ≠ | -140 ≠ | 134 | 134 | 134 | 134 | 168 | 168 | 168 | 168 |
| strong_loads | 0 | home | ld | 250 | 0 ≠ | 215 | 216 | 216 | 215 | 215 | 219 | 219 | 219 | 219 |
| strong_loads | 1 | remote | ld | 161 | 0 ≠ | 0 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| strong_loads | 2 | remote | ld | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| strong_loads | 3 | remote | ld_relaxed_gpu | 159 | 0 ≠ | -28 ≠ | 135 | 135 | 135 | 135 | 169 | 169 | 169 | 169 |
| strong_loads | 4 | remote | ld_acquire_gpu | 172 | 0 ≠ | -20 ≠ | 143 | 143 | 143 | 143 | 177 | 177 | 177 | 177 |
| strong_loads | 5 | remote | ld_volatile | 159 | 0 ≠ | -28 ≠ | 135 | 135 | 135 | 135 | 169 | 169 | 169 | 169 |
| strong_loads | 6 | remote | ld | 156 | 0 ≠ | 0 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| nc_loads | 0 | home | ld | 243 | 0 ≠ | 215 | 215 | 215 | 215 | 215 | 219 | 219 | 219 | 219 |
| nc_loads | 1 | remote | ld_nc | 168 | 0 ≠ | -110 ≠ | 164 | 164 | 164 | 164 | 164 | 164 | 164 | 164 |
| nc_loads | 2 | remote | ld_nc | 12 | 0 | -110 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| nc_loads | 3 | remote | ld | 3 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| atomic_remote | 0 | home | ld | 246 | 0 ≠ | 215 | 215 | 215 | 215 | 215 | 219 | 219 | 219 | 219 |
| atomic_remote | 1 | remote | ld | 161 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| atomic_remote | 2 | remote | ld | 6 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| atomic_remote | 3 | remote | atom_add | 206 | 0 ≠ | -146 ≠ | 128 | 128 | 128 | 128 | 162 | 162 | 162 | 162 |
| atomic_remote | 4 | remote | atom_add | 208 | 0 ≠ | -146 ≠ | 128 | 128 | 128 | 128 | 162 | 162 | 162 | 162 |
| atomic_remote | 5 | remote | ld | 160 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| atomic_remote | 6 | home | ld | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| atomic_home | 0 | remote | ld | 414 | 0 ≠ | 125 ≠ | 398 | 398 | 379 | 379 | 382 | 382 | 382 | 382 |
| atomic_home | 1 | home | atom_add | 204 | 0 ≠ | -35 ≠ | 128 | 128 | 128 | 128 | 162 | 162 | 162 | 162 |
| atomic_home | 2 | remote | ld | 162 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| atomic_home | 3 | home | ld | -3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| write_home | 0 | remote | ld | 418 | 0 ≠ | 104 ≠ | 378 | 378 | 379 | 379 | 382 | 382 | 382 | 382 |
| write_home | 1 | home | st_fence | 198 | 0 ≠ | 69 ≠ | 180 | 180 | 180 | 180 | 214 ≠ | 214 ≠ | 214 ≠ | 214 ≠ |
| write_home | 2 | remote | ld | 165 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| write_home | 3 | home | ld | -6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| write_remote | 0 | home | ld | 248 | 0 ≠ | 215 | 215 | 215 | 215 | 215 | 219 | 219 | 219 | 219 |
| write_remote | 1 | remote | st_fence | 200 | 0 ≠ | 69 ≠ | 180 | 180 | 180 | 180 | 214 ≠ | 214 ≠ | 214 ≠ | 214 ≠ |
| write_remote | 2 | home | ld | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| write_remote | 3 | remote | ld | 164 | 0 ≠ | 0 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| write_remote_first | 0 | remote | ld | 416 | 0 ≠ | 105 ≠ | 378 | 378 | 379 | 379 | 382 | 382 | 382 | 382 |
| write_remote_first | 1 | remote | st_fence | 200 | 0 ≠ | 69 ≠ | 180 | 180 | 180 | 180 | 214 ≠ | 214 ≠ | 214 ≠ | 214 ≠ |
| write_remote_first | 2 | home | ld | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| write_remote_first | 3 | remote | ld | 9 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| remote_cg_after_copy | 0 | home | ld | 248 | 0 ≠ | 215 | 215 | 215 | 215 | 215 | 219 | 219 | 219 | 219 |
| remote_cg_after_copy | 1 | remote | ld | 166 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| remote_cg_after_copy | 2 | remote | ld | 5 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| remote_cg_after_copy | 3 | remote | ld_cg | 152 | 0 ≠ | -140 ≠ | 134 | 134 | 134 | 134 | 168 | 168 | 168 | 168 |
| remote_cg_after_copy | 4 | remote | ld | 164 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| home_cg_after_copy | 0 | home | ld | 247 | 0 ≠ | 215 | 235 | 235 | 215 | 215 | 219 | 219 | 219 | 219 |
| home_cg_after_copy | 1 | remote | ld | 166 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| home_cg_after_copy | 2 | remote | ld | 2 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| home_cg_after_copy | 3 | home | ld_cg | -4 | 0 | -29 | -29 | -29 | -29 | -29 | 5 | 5 | 5 | 5 |
| home_cg_after_copy | 4 | remote | ld | 2 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| remote_first_cg_then_ld | 0 | remote | ld | 414 | 0 ≠ | 105 ≠ | 379 | 379 | 379 | 379 | 382 | 382 | 382 | 382 |
| remote_first_cg_then_ld | 1 | remote | ld_cg | 152 | 0 ≠ | -140 ≠ | 134 | 134 | 134 | 134 | 168 | 168 | 168 | 168 |
| remote_first_cg_then_ld | 2 | remote | ld | 164 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| remote_first_cg_then_ld | 3 | remote | ld | 10 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| copy_lifetime | 0 | home | ld | 248 | 0 ≠ | 215 | 215 | 215 | 216 | 216 | 219 | 219 | 219 | 219 |
| copy_lifetime | 1 | remote | ld | 162 | 0 ≠ | 0 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| copy_lifetime | 2 | remote | ld | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| copy_lifetime | 3 | remote | ld | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| copy_lifetime | 4 | remote | ld | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| copy_lifetime | 5 | remote | ld | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| nc_first | 0 | remote | ld_nc | 424 | 0 ≠ | 126 ≠ | 380 | 380 | 380 | 380 | 383 | 383 | 383 | 383 |
| nc_first | 1 | home | ld | -6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| nc_first | 2 | remote | ld | 3 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| home_only_write | 0 | home | ld | 242 | 0 ≠ | 215 | 215 | 215 | 215 | 215 | 219 | 219 | 219 | 219 |
| home_only_write | 1 | home | st_fence | 138 | 0 ≠ | 69 ≠ | 180 | 180 | 180 | 180 | 214 ≠ | 214 ≠ | 214 ≠ | 214 ≠ |
| home_only_write | 2 | home | ld | -2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| home_only_write | 3 | remote | ld | 160 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| home_only_atomic | 0 | home | ld | 252 | 0 ≠ | 215 | 236 | 236 | 236 | 236 | 239 | 239 | 239 | 239 |
| home_only_atomic | 1 | home | atom_add | 60 | 0 | -35 | -35 | -35 | -35 | -35 | -1 | -1 | -1 | -1 |
| home_only_atomic | 2 | home | atom_add | 60 | 0 | -35 | -35 | -35 | -35 | -35 | -1 | -1 | -1 | -1 |
| home_only_atomic | 3 | remote | ld | 163 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| copy_fill_granularity | 0 | home | ld | 254 | 0 ≠ | 215 | 215 | 215 | 215 | 215 | 219 | 219 | 219 | 219 |
| copy_fill_granularity | 1 | remote | ld | 162 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| copy_fill_granularity | 2 | remote | ld@s1 | 6 | 0 | 105 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 0 | 0 | 0 | 0 |
| copy_fill_granularity | 3 | remote | ld@s2 | 416 | 0 ≠ | 105 ≠ | 378 | 378 | 378 | 378 | 382 | 382 | 382 | 382 |
| copy_fill_granularity | 4 | remote | ld@s3 | 6 | 0 | 105 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 0 | 0 | 0 | 0 |
| copy_fill_granularity | 5 | remote | ld@s1 | 6 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| remote_fill_granularity | 0 | remote | ld | 420 | 0 ≠ | 215 | 399 | 399 | 379 | 379 | 382 | 382 | 383 | 383 |
| remote_fill_granularity | 1 | remote | ld@s1 | 7 | 0 | 215 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 0 | 0 | 0 | 0 |
| remote_fill_granularity | 2 | remote | ld@s3 | 419 | 0 ≠ | 215 | 378 | 378 | 378 | 378 | 382 | 382 | 382 | 382 |
| remote_fill_granularity | 3 | home | ld@s2 | 4 | 0 | 215 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 0 | 0 | 0 | 0 |
| invalidate_granularity | 0 | home | ld | 251 | 0 ≠ | 215 | 216 | 216 | 216 | 216 | 219 | 219 | 220 | 220 |
| invalidate_granularity | 1 | remote | ld | 165 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| invalidate_granularity | 2 | remote | ld@s1 | 6 | 0 | 105 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 215 ≠ | 0 | 0 | 0 | 0 |
| invalidate_granularity | 3 | remote | ld@s1 | 6 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| invalidate_granularity | 4 | remote | ld@s2 | 414 | 0 ≠ | 105 ≠ | 378 | 378 | 378 | 378 | 382 | 382 | 382 | 382 |
| invalidate_granularity | 5 | remote | ld@s2 | 6 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| invalidate_granularity | 6 | home | st_fence | 198 | 0 ≠ | 69 ≠ | 180 | 180 | 180 | 180 | 214 ≠ | 214 ≠ | 214 ≠ | 214 ≠ |
| invalidate_granularity | 7 | remote | ld@s1 | 166 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| invalidate_granularity | 8 | remote | ld@s2 | 165 | 0 ≠ | -111 ≠ | 163 | 163 | 163 | 163 | 163 | 163 | 163 | 163 |
| invalidate_granularity | 9 | remote | ld | 6 | 0 | -111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

probe107_a100_20261009: near L2 0 cycles; near / across / DRAM as on the A100 in 42 of 107 steps

probe107_far_average: near L2 376 cycles; near / across / DRAM as on the A100 in 52 of 107 steps

final_a0_b2: near L2 265 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

final_a2_b0: near L2 265 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

mode2_a0_b2: near L2 265 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

mode2_a2_b0: near L2 265 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

followups_a0_b2: near L2 231 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

followups_a2_b0: near L2 231 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

calib_a0_b2: near L2 231 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

calib_a2_b0: near L2 231 cycles; near / across / DRAM as on the A100 in 101 of 107 steps

One SM's chase latency by working set (cycles; simulator: the 2026-10-09 config, the average far latency, -gpgpu_l2_numa_copies 1 and 2, the A100 configs of 2026-10-11)
| MB | A100 weak | 2026-10-09 | average | copies 1 | copies 2 | 2026-10-11 | A100 .cg | copies 2, .cg |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 214 | 261 | – | 253 | 253 | 219 | 284 | – |
| 8 | 214 | – | – | – | – | – | – | – |
| 16 | 214 | – | – | 253 | 253 | 219 | – | – |
| 18 | 217 | – | – | – | – | – | – | – |
| 20 | 227 | – | – | 253 | 255 | – | – | – |
| 22 | 238 | – | – | – | – | – | – | – |
| 24 | 257 | – | – | 253 | 298 | 265 | 284 | 299 |
| 28 | 286 | – | – | 253 | 326 | – | – | – |
| 32 | 305 | 261 | 308 | 253 | 345 | 312 | 287 | 298 |
| 36 | 324 | – | – | – | – | – | – | – |
| 40 | 345 | – | – | 269 | 384 | 352 | 320 | 316 |
| 48 | 386 | – | – | 307 | 420 | – | 369 | – |
| 64 | 430 | – | – | – | – | – | – | – |
