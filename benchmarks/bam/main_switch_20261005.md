# Suite를 `main` simulator로 전환 (2026-10-05)

31개 case, 47개 variant × `bam`/`direct` = 94행의 GIDS 단계를 bench-sim(`5eca991`)에서 `main`(`c6bd985`)으로 옮겼습니다.

## 설정

- simulator: `worktrees/bench-main`(`main` `c6bd985`, detached). `prepare_checkout.sh --build`로 준비했습니다.
- config: 그 tree의 canonical `a100_hbm2e_1stack_8ch.gpgpusim.config`입니다. bench-sim용 `configs/*.shfl24.*` 사본과는 memory-order 비용·non-blocking red 줄만 다릅니다. 이 둘은 code 기본값과 같아서, 같은 build에서 두 config의 cycle이 같습니다(17 louvain `bam` 129,069).
- binary: `build_main/gids/bam_workloads`. 현재 소스로 빌드했고 `BW_SIM_WORKAROUNDS=1` 시절 build입니다. BaM shim header는 두 tree에서 같습니다.
- 실행: `run_gids.py --tree bench-main --binary build_main/... --gpgpusim-config <canonical> --jobs 24 --timeout 28800`, label `main_c6bd985`.
- 이후 `main`의 PR #8–#10(`7dd038d`)은 문서와 `gpu_ubench/` → `gpu_emulator/` 이름 변경만 했습니다. simulator 소스·header·config가 `c6bd985`와 같아서 이 결과는 그대로 유효합니다. `build.sh`는 두 이름을 모두 찾습니다.

## 결과

| 항목 | 결과 |
| --- | --- |
| 상태 | 94/94 PASS(bench-sim 93/94: 11 IVF-PQ `bam`이 livelock으로 timeout) |
| 출력 | 94/94 비트 단위로 기준값과 같음 |
| 종료 시 잔여 요청 | 0(launcher의 drain·보존 gate 통과) |
| I/O | 93/94 같음: cache access, miss, storage read·write-back(요청·완료), transaction. 11 `bam`은 bench-sim 행에 통계가 없음 |
| hit | 27개 `bam` 행에서 hit과 busy wait의 나뉨만 달라짐(access = hit + miss + busy wait, 05 join: hit 105,570 → 83,160, busy wait 54,072 → 76,482) |
| cycles (`main`/bench-sim, 11 제외 92행) | 중앙값 1.000; 같음 49, ±0.5 % 이내 70, ±2 % 이내 80. 2 %를 넘는 12행은 아래 |
| 11 IVF-PQ `bam` | PASS, 578,078 cycles(bench-sim은 197,831에서 멈춤) |
| 실행 시간 | 94행 합 19.2 h, wall 약 2.7 h(`--jobs 24`) |

## Cycle 차이의 원인

같은 binary를 bench-sim(shfl24 config)에서 다시 돌리면 12행 모두 저장된 cycle이 그대로 나왔습니다. 그래서 2 %를 넘는 차이는 전부 simulator 변경에서 옵니다. 커밋별 build(`git archive` + build, scratchpad)와 `main`의 옵션 off config로 나눴습니다.

| 행 | bench-sim | `main`, RED blocking | `main` | guard | RED |
| --- | ---: | ---: | ---: | ---: | ---: |
| 09 groupby `bam` | 489,649 | 472,821 | 451,540 | 0.966 | 0.955 |
| 17 leiden `bam` | 141,686 | 133,164 | 131,766 | 0.940 | 0.990 |
| 17 leiden `direct` | 33,940 | 33,940 | 31,692 | 1.000 | 0.934 |
| 17 louvain `bam` | 146,074 | 130,446 | 129,069 | 0.893 | 0.989 |
| 17 louvain `direct` | 31,020 | 31,020 | 28,832 | 1.000 | 0.929 |
| 22 partitioned `bam` | 1,525,763 | 1,420,759 | 1,425,972 | 0.931 | 1.004 |
| 22 single `bam` | 1,161,001 | 1,112,387 | 1,106,030 | 0.958 | 0.994 |
| 24 resize_normalize `bam` | 245,902 | 251,595 | 251,595 | 1.023 | 1.000 |
| 27 rolling `bam` | 455,191 | 438,942 | 438,942 | 0.964 | 1.000 |
| 27 transform `bam` | 725,695 | 770,497 | 770,497 | 1.062 | 1.000 |
| 28 triangles `direct` | 4,723,835 | 4,723,835 | 3,819,735 | 1.000 | 0.809 |
| 30 nearest_linestring `bam` | 789,937 | 757,217 | 757,217 | 0.959 | 1.000 |

- **starvation guard**(`4fa8e70`, `GIDS_NATIVE_STARVATION_CYCLES`): native table에서 오래 거절된 child에게 다음 entry를 줍니다. `bam` 행의 변화를 만듭니다.
  - `4fa8e70` build는 `bam` 9행에서 "`main`, RED blocking" 열과 같은 cycle을 냅니다. 그러니 그 열과 bench-sim의 차이는 이 커밋 하나에서 옵니다.
  - 직전 커밋 `aa76124`는 측정한 행(17 louvain, 24, 27 transform, 28 triangles `direct`)에서 bench-sim 값을 냅니다. 예를 들어 17 louvain `bam`은 146,074에서 130,446이 됩니다.
- **non-blocking red**(`feat/gids-red-nonblocking`, `-gpgpu_red_nonblocking 1`): 결과를 쓰지 않는 atomic이 warp를 붙잡지 않습니다. `direct` 행의 변화를 만듭니다. `main`에서 0으로 되돌리면 28 triangles·17 louvain/leiden `direct`가 bench-sim 값과 정확히 같습니다.
- memory-order 비용 모델은 영향이 없습니다(`-gpgpu_memory_order_model 0`에서 4행 모두 같음). `.nc` reply 수정은 해당하지 않습니다(`gmem_skip_L1D 0`, `ld.global.nc` 없음).

## 우회 코드와 SHFL

- SHFL: `main`의 canonical config에 24/4가 있고 빠진 값은 기본값을 씁니다. `configs/` 사본은 bench-sim 재현용으로만 남깁니다.
- `u64_to_f64`/`s64_to_f64`, 24의 `fma_exact`: `BW_SIM_WORKAROUNDS=0`(native 명령)으로 16·17·24·27·30의 40행이 `main` simulator의 20행에서 PASS했습니다. 기본값을 0으로 바꿨고 이 5개 case의 현재 결과는 이 run입니다(`*noworkaround`). 새 기본 build의 PTX·SASS는 이 run의 binary와 같습니다.
  - 우회를 빼면 그 명령을 흉내 내던 double 연산이 없어져 cycle이 줄었습니다. 24는 `direct` 0.581배, `bam` 0.906배, 17 louvain_level0은 0.956배입니다. 나머지 16행은 0.97–1.02배이고 I/O는 20/20 같습니다(`results/_comparisons/noworkaround_vs_main_c6bd985.md`).
- `build.sh` PTX 검사는 기본 꺼짐(`BW_PTX_LINT=1`로 bench-sim용 복원).
- 그대로 둔 것: 상수 64-bit 나눗셈 회피, 23의 byte mask 검사, 03 후보 list의 global scratch. 결과가 같고, 03은 바꾸면 port 동작이 달라집니다.
- probe: `sim_check`(감소 shared 주소), `sim_check2`(64-bit 변환, varint), `fma_probe`가 `main`에서 기대값을 냅니다(`results/sim_check/main_c6bd985_20261005`).

## 자료

- 행별 비교: `results/_comparisons/main_c6bd985_vs_bench_sim_5eca991.{md,json}`(같은 binary), `current_vs_bench_sim_5eca991_20261005.{md,json}`(현재 결과: 5개 case는 우회 없는 run)
- 원인 분해: `results/_comparisons/attribution_main_c6bd985_20261005.json`
- bench-sim 시절 현재 결과 사본: `results/_snapshots/gids_current_bench_sim_5eca991/`, binary는 `build_bench_sim_20261002/`
