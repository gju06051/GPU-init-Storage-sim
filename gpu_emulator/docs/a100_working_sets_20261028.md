# A100 working set: benchmark × 입력 tier × page 크기 (2026-10-28–29)

## 측정한 것

- **대상:** framework BaM port 47개 variant(small)와 43개 variant(middle·large·xlarge, storage 2·8·32 GiB). [큰 입력 tier 측정](a100_scaled_tiers_20261026.md)과 같은 입력이다.
- **정의:** [working set 기준](../../benchmarks/bam/working_set_20261026.md). BaM cache가 받는 요청 하나가 reference이고, LRU stack distance로 잰다.
  - WSS90: 무한 LRU cache가 얻는 hit의 90 %를 얻는 가장 작은 cache다. 동시에 떠 있는 요청(resident warp 1,696개)이 걸친 크기 W보다 작으면 W로 둔다.
  - page 크기 셋: BaM cache page(4 KiB)와, storage 주소를 64 KiB·2 MiB 단위로 묶은 값. 큰 단위 값은 storage를 그 크기 page로 매핑할 때 번역이 다룰 working set이다.
- **실행:** A100 GPU 1 한 장에서 한 번에 한 process. BaM, SSD ×1, BaM cache 4 GiB, 3 pass(pass 0 cold, pass 1·2 warm) 한 번씩. 2026-10-28 00:25 – 10-29 01:09 UTC, 176 run 모두 출력이 기준과 bit 단위로 같았다.
- **기록:** GPU의 BaM `coalesce_page`가 요청을 기록한다(374dbea). 4 KiB·64 KiB·2 MiB 단위 표본 셋을 한 run에서 같이 뽑는다. 요청이 record buffer에 들어가면 모두 기록한다(full trace, 정확한 값): small 47/47, middle 42/43, large 26/43, xlarge 22/43.
- **데이터:** [표](data/working_set_20261028/TABLES.md), [CSV](data/working_set_20261028/working_sets.csv). run별 JSON(gzip)과 campaign snapshot은 [같은 폴더](data/working_set_20261028/)에 있다.

## 결과 요약

| tier | storage | variant | WSS90 중앙 | < 64 MiB | ≥ 4 GiB | 64 KiB ÷ 4 KiB | 2 MiB ÷ 4 KiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | ≤ 3.5 MiB | 47 | 0.32 MiB | 47 | 0 | 1.2 | 8.1 |
| middle | 2 GiB | 43 | 39 MiB | 24 | 0 | 3.0 | 6.7 |
| large | 8 GiB | 43 | 3.2 MiB | 31 | 1 | 5.9 | 19 |
| xlarge | 32 GiB (13개는 7.5–30 GiB) | 43 | 3.0 MiB | 33 | 5 | 7.5 | 34 |

- 4 KiB WSS90, warm pass(pass 1·2 평균)이다. `< 64 MiB`·`≥ 4 GiB`는 그런 variant 수다. 4 GiB는 BaM cache 크기다.
- 나눗셈 열은 같은 variant의 WSS90을 큰 단위로 잰 값 ÷ 4 KiB로 잰 값의 중앙값이다.

![page를 키울 때 WSS90](data/working_set_20261028/working_sets.png)

점 하나가 variant × tier다. 대각선 아래는 큰 page에서 working set이 작아지는 경우다. 4배 넘게 작아지는 점에는 case 번호를 달았다.

- **대부분은 working set이 작고, 입력을 키워도 그대로다.**
  - xlarge 43개 중 33개는 WSS90이 64 MiB 미만이다. 25개는 WSS90이 W의 2배 안이다. 재사용 대부분이 동시에 떠 있는 요청 사이에서 일어난다. 같은 page를 여러 warp가 거의 같은 때 읽는다는 뜻이다.
  - middle의 중앙값이 더 큰 이유는 아래 "메모리 속도" 항목에 있다.
- **입력에 비례해 커지는 variant는 6개다.** middle → xlarge에서 storage는 16배, WSS90은 10–40배다.
  - 15 BFS 453 MiB → 17.5 GiB, 25 IVF build 1.3 → 19.2 GiB, 01 refine 557 MiB → 8.7 GiB.
  - 03 CAGRA 400 MiB → 6.3 GiB, 12 sort 431 MiB → 4.1 GiB, 22 partitioned 99 MiB → 1.8 GiB.
  - xlarge에서 앞의 다섯은 BaM cache(4 GiB)보다 크다.
- **WSS90이 작아도 일부 재사용이 멀면 SSD를 다시 읽는다.** [아래 표](#다시-읽기를-만드는-꼬리)
- **working set은 메모리 시스템 속도에 따라 바뀐다.** [아래](#working-set은-메모리-속도를-따라-바뀐다)
- **page를 키우면 working set은 대개 커지지만 줄기도 한다.** [아래](#page-크기)

### WSS90 (4 KiB, warm, MiB)

64 KiB·2 MiB 열은 xlarge 값이다. 모든 tier의 64 KiB·2 MiB 값과 F·W·WSS99·cold pass는 [TABLES.md](data/working_set_20261028/TABLES.md)에 있다.

| case variant | small | middle | large | xlarge | xlarge 64 KiB | xlarge 2 MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 01 refine | 0.988 | 557 | 2,224 | 8,911 | 25,260 | 26,198 |
| 02 ivf_flat | 0.597 | 6.56 | 2.82 | 2.53 | 33.4 | 671 |
| 03 graph_search | 1.08 | 400 | 1,617 | 6,472 | 18,038 | 19,046 |
| 04 filter_gather | 2 | 10 | 3.57 | 3.66 | 11.6 | 125 |
| 05 join_gather | 0.938 | 8.22 | 1.72 | 1.76 | 7.26 | 55.8 |
| 06 online | 0.0156 | 137 | 183 | 226 | 2,581 | 4,344 |
| 06 replay | 0.0117 | 4.25 | 4.32 | 6.66 | 14.5 | 103 |
| 07 fixture | 0.0117 | - | - | - | - | - |
| 07 text | 0.352 | 13.6 | 10.6 | 11 | 109 | 657 |
| 08 knn | 0.478 | 0.72 | 0.525 | 0.525 | 6.85 | 32.3 |
| 09 groupby | 0.564 | 1,374 | 0.372 | 0.365 | 5.44 | 72.2 |
| 10 kmeans_assign | 0.479 | 0.733 | 0.525 | 0.526 | 6.82 | 33 |
| 11 ivf_pq | 0.0625 | 1.57 | 5.2 | 0.622 | 1.9 | 10.9 |
| 12 sort_gather | 1.05 | 431 | 1,481 | 4,205 | 650 | 198 |
| 13 strings_match | 0.156 | 74.5 | 6.5 | 6 | 48.1 | 994 |
| 14 csv_decode | 0.0859 | 225 | 2 | 2 | 12.1 | 170 |
| 15 bfs | 0.246 | 453 | 3,758 | 17,925 | 18,056 | 17,426 |
| 16 components | 0.246 | 31.6 | 0.7 | 1 | 1.65 | 24 |
| 16 pagerank | 0.246 | 32.3 | 0.702 | 1 | 1.66 | 24 |
| 17 leiden | 0.246 | 38.8 | 0.699 | 0.7 | 1.19 | 3.54 |
| 17 louvain | 0.246 | 38.7 | 0.699 | 0.699 | 1.19 | 3.54 |
| 17 louvain_level0 | 0.246 | 130 | 0.768 | 1 | 2.27 | 27.3 |
| 18 dbscan | 0.0045 | - | - | - | - | - |
| 19 pca | 0.427 | 3.27 | 3.11 | 3 | 26.1 | 291 |
| 19 scaler | 0.439 | 3.31 | 3.24 | 4 | 30.1 | 242 |
| 20 knn_graph | 0.125 | - | - | - | - | - |
| 21 grid_build | 0.0847 | 0.699 | 0.594 | 0.6 | 6.87 | 27.9 |
| 21 grid_join | 0.109 | 156 | 183 | 59 | 921 | 3,378 |
| 21 pip_join | 0.00781 | - | - | - | - | - |
| 22 partitioned | 0.445 | 99.5 | 343 | 1,800 | 2,504 | 3,042 |
| 22 single | 0.769 | 905 | 830 | 20.5 | 308 | ~546 |
| 23 lz4_encode | 0.471 | 1.35 | 1.38 | 1.34 | 15.8 | 441 |
| 23 snappy_decode | 0.316 | 13.2 | 10.8 | 9.42 | 91.8 | 704 |
| 24 resize_normalize | 0.234 | 1.51 | 0.286 | 0.233 | 1.41 | 23.6 |
| 25 ivf_build | 0.818 | 1,293 | 5,221 | 19,680 | 76.1 | 315 |
| 26 binary | 0.477 | 0.998 | 0.528 | 0.529 | 5.72 | 22.4 |
| 26 scalar | 0.478 | 0.798 | 0.261 | 0.26 | 3.28 | 14.9 |
| 27 rolling | 0.384 | 1.52 | 0.514 | 0.513 | 4.83 | 86.9 |
| 27 transform | 0.589 | 1,323 | 0.495 | 0.507 | 0.923 | 10.6 |
| 28 jaccard | 0.242 | 44.1 | 8.63 | 6 | 80.1 | 1,474 |
| 28 triangles | 0.235 | 67.6 | 11 | 8 | 64.1 | ~740 |
| 29 onehot | 0.598 | 0.762 | 0.609 | 0.606 | 5.74 | 16.5 |
| 29 tfidf | 0.156 | 538 | 9.5 | 10 | 99.1 | 1,754 |
| 30 nearest_linestring | 0.125 | 10 | 0.471 | 0.471 | 7.26 | 182 |
| 30 trajectory | 0.254 | 148 | 148 | 149 | 7.21 | 62 |
| 31 crc32 | 1 | 106 | 107 | 78 | 7.46 | 111 |
| 31 crc32c | 1 | 106 | 101 | 73.5 | 7.47 | 114 |

- `-`: 그 tier에 없는 variant(07 fixture, 18, 20, 21 pip_join은 small만 있다).
- `~`: 반쪽 표본 둘이 15 % 넘게 갈린 값이다.
- xlarge 표본 run의 1–8 MiB는 해상도 한계다([정밀도](#정밀도)).

## 다시 읽기를 만드는 꼬리

large(storage 8 GiB, SSD ×1)에서 pass마다 storage를 다시 읽는 variant다. xlarge는 [TABLES.md](data/working_set_20261028/TABLES.md#다시-읽기와-working-set-largexlarge-ssd-1)에 있다.

| variant | 읽기/pass ÷ storage | WSS90 (MiB) | WSS99 (MiB) | 요청/page/pass | 4 GiB 너머 + cold | LRU 예측 | FIFO 예측 ÷ 실측 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28 triangles | 95.1 | 11 | 3,493 | 10,300 | 0.8 % | 87.9 | 1.02 |
| 15 BFS | 47.5 | 3,758 | 7,495 | 477 | 9.2 % | 43.9 | 1.01 |
| 14 CSV | 19.7 | 2 | 8,051 | 815 | 2.4 % | 19.7 | 1.00 |
| 13 strings | 17.3 | 6.5 | 7,686 | 1,011 | 1.7 % | 17.4 | 1.00 |
| 29 tfidf | 17.3 | 9.5 | 7,496 | 592 | 2.9 % | 17.3 | 1.00 |
| 22 single | 14.3 | 830 | 6,035 | 341 | 4.0 % | 13.5 | 1.01 |
| 25 IVF build | 9.4 | 5,221 | 7,921 | 64 | 15.1 % | 9.7 | 1.00 |

- **page마다 pass당 요청이 수십–수만 건이다.** 그래서 1–3 %만 4 GiB 너머에서 돌아와도 page를 pass마다 10–100번 다시 읽는다.
  - LRU 예측(두 열의 곱을 storage로 나눈 값)이 실측과 맞는다.
  - BaM cache의 FIFO로 돌린 예측은 middle·large·xlarge 모두 실측의 0.99–1.02다. xlarge 12 sort만 1.23이다. 거기서는 WSS99(4.4 GiB)가 cache(4 GiB) 바로 위라, cache 크기나 교체 방식의 작은 차이가 크게 나타난다.
- **[큰 입력 tier 측정](a100_scaled_tiers_20261026.md)에서 본 다시 읽기를 이 꼬리가 설명한다.** 대부분의 warp는 같이 움직인다(WSS90 수 MiB). 일부 요청만 멀리서 돌아온다.
- **먼 재사용의 거리는 variant마다 다르다.**
  - 13 strings·14 CSV는 xlarge에서도 4 GiB 너머 재사용의 99 %가 footprint의 절반보다 멀다. page가 storage를 거의 한 바퀴 돈 뒤 다시 읽힌다. 그래서 LRU cache는 footprint의 절반을 넘기 전에는 이 재사용을 거의 못 잡는다. 반복마다 전체를 읽는 16 pagerank·components도 같다(100 %). 29 tfidf는 xlarge 입력도 7.5 GiB라 이 구분을 할 수 없다.
  - 28 triangles·jaccard, 22 single, 15 BFS, 25 IVF build는 4 GiB에서 footprint 사이에 퍼져 있다. xlarge에서 절반보다 먼 비율은 31–67 %다.

## working set은 메모리 속도를 따라 바뀐다

- middle은 storage(2 GiB)가 cache(4 GiB)에 들어간다. 그래서 warm pass는 모두 hit이고, cold pass는 SSD를 한 번 읽는다.
- **같은 run의 cold와 warm을 비교했다.**

  | variant (middle) | cold WSS90 | warm WSS90 | cold W | warm W | 요청/pass cold → warm |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 09 groupby | 0.4 MiB | 1,374 MiB | 0.38 MiB | 6.6 MiB | 1,860만 → 2억 6,240만 |
  | 27 transform | 0.5 MiB | 1,323 MiB | 0.51 MiB | 6.6 MiB | 1,370만 → 1억 9,310만 |
  | 17 louvain | 0.7 MiB | 39 MiB | 0.70 MiB | 5.5 MiB | 1,280만 → 1,280만 |
  | 30 nearest_linestring | 0.5 MiB | 10 MiB | 0.47 MiB | 3.7 MiB | 840만 → 840만 |

- **cold pass는 page마다 SSD 읽기를 기다리고, 그때 working set은 W 수준이다.** trace 없는 campaign에서 17 louvain은 cold 454 ms, warm 37 ms다. cold pass 시간의 대부분이 miss 처리다.
- **모두 hit인 warm pass에서는 W가 6.6 MiB까지 오른다.** 6.6 MiB는 요청 1,696개가 모두 다른 page일 때의 값이다. warp들이 흩어져 같은 page를 함께 읽지 않는다는 뜻이다.
- **09 groupby·27 transform은 warm pass에서 lane 병합도 깨진다.** 요청이 14배다.
- **trace 때문은 아니다.** trace 코드는 cold pass에도 똑같이 들어 있다.
- **large·xlarge는 warm pass도 SSD를 다시 읽는다.** 그래서 warm과 cold의 working set이 같다. warm/cold 중앙값은 1.0이고, 범위는 xlarge 0.7–1.5다. 09 groupby의 요청도 pass마다 7,480만 건(large)으로 cold와 같다.
- **middle에서 warm WSS90이 cold의 2배를 넘는 variant는 12개다.**
- **14 CSV·29 tfidf·13 strings는 middle의 cold pass도 hit이 지배한다**(요청/page 600–1,000, cold pass 1.8–7.0 s). 그래서 두 pass 모두 크다(225, 538–556, 62–75 MiB). large에서는 SSD를 다시 읽으며 2–10 MiB로 줄었다.
- 이 효과는 GIDS 모델에도 해당한다. BaM cache가 받는 요청 수와 재사용 거리는 hit·miss 시간에 따라 달라진다.

## page 크기

- **64 KiB는 4 KiB의 중앙 3–7.5배, 2 MiB는 7–34배다(middle–xlarge).**
- **큰 page의 working set은 대부분 동시에 떠 있는 요청이 걸친 단위 수다.**
  - xlarge 43개 중 31개는 2 MiB WSS90이 W(2 MiB)와 같다. 그 수만큼의 번역이 동시에 필요하다.
  - 재사용이 거의 동시인 variant 25개(4 KiB WSS90 ≤ 2W)는 4 KiB WSS90이 0.2–7 MiB(중앙 0.7 MiB)다. 2 MiB WSS90은 4–1,474 MiB(중앙 32 MiB)다.
- **번역 항목 수로 보면** 2 MiB WSS90 ÷ 2 MiB는 tier별 중앙 71·55·63개(middle·large·xlarge), 최대 13,099개(xlarge 01 refine)다. 64 KiB는 중앙 978·164·186개다. 둘 다 LRU로 90 % hit을 얻는 데 필요한 항목 수다.
- **큰 page에서 오히려 작아지는 variant가 있다.**
  - 31 crc32: 106 → 6.7 MiB(64 KiB).
  - 30 trajectory: 148 → 5.7–7.6 MiB(64 KiB).
  - 25 IVF build: xlarge 19.2 GiB → 76 MiB(64 KiB), 315 MiB(2 MiB).
  - 12 sort: xlarge 4.1 GiB → 198 MiB(2 MiB).
  - page 하나는 멀리서 다시 읽히지만, 이웃 page들이 짧은 간격으로 번갈아 읽힌다. 그래서 큰 단위로 보면 가까운 재사용이 된다.

## 정밀도

- **full trace(176 run 중 137개)는 정확한 값이다.** 표본 run은 large 17개, xlarge 21개, middle 1개(28 triangles)다.
- **추정 방식은 표본 안 비율이다.** middle full trace를 낮은 R로 다시 뽑아 정확한 값과 비교했다(42 variant × 3 pass × salt 둘 = 252개).

  | page 크기 | 표본 단위 | WSS90 오차 중앙 | 90 % | hit 64 MiB 차 90 % |
  | --- | ---: | ---: | ---: | ---: |
  | 4 KiB | 33k page | 0.5 % | 4.0 % | 0.003 |
  | 4 KiB | 8k page | 1.1 % | 11.6 % | 0.004 |
  | 64 KiB | 8k 단위 | 0.8 % | 2.4 % | 0.003 |
  | 64 KiB | 2k 단위 | 1.3 % | 6.0 % | 0.005 |
  | 2 MiB | 250 단위 | 5.0 % | 8.3 % | 0.012 |
  | 2 MiB | 55 단위 | 13.5 % | 21.7 % | 0.029 |

  - SHARDS_adj는 2 MiB 55 단위에서 hit 차 90 %가 0.153이다. 표본에 든 단위의 요청 수가 흔들리는 만큼 보정도 흔들린다. 둘 다 CSV에 있다.
- **large·xlarge 표본 run의 표본 단위 수는 대개 4 KiB 33k page, 64 KiB 8k, 2 MiB ~1k개다.** 위 표의 가장 정밀한 행들에 해당한다.
  - 예외는 28 triangles다. 요청이 pass당 54–870억 건이라 2 MiB가 25–30 단위다. 그래서 `~`가 붙었다. xlarge 14 CSV의 2 MiB는 163 단위다.
  - 표에서 `~`가 붙은 값은 넷이다(21 grid_join large, 22 single xlarge, 28 triangles middle·xlarge의 2 MiB).
- **표본 run의 4 KiB WSS90은 1/R page 간격으로만 나온다.** R = 1/256이면 1 MiB다. W(~0.5 MiB) 근처 값은 W나 1 MiB로 나온다. xlarge의 1–8 MiB가 그런 값이다.
- **WSS90은 분위수다.** 먼 재사용이 10 % 근처인 variant는 작은 차이에도 값이 크게 움직인다.
  - 25 IVF build 64 KiB: 46 → 570 → 76 MiB인데, WSS95는 1.1 → 5.3 → 29 GiB다.
  - 22 single xlarge 4 KiB: WSS90은 14–27 MiB, WSS95는 8.7–9.9 GiB다.
  - 그런 variant는 WSS95·WSS99와 hit 곡선을 같이 봐야 한다(CSV, JSON).

## trace 비용

- **같은 입력의 trace 없는 campaign(2026-10-26, BaM ×1 반복 1)과 pass 시간을 비교했다.**

  | tier | trace | cold 중앙 (범위) | warm 중앙 (범위) |
  | --- | --- | ---: | ---: |
  | small | full | +2 % (−11 – +20) | +7 % (−12 – +30) |
  | middle | full 42, 표본 1 | +1 % (−9 – +17) | +13 % (0 – +24) |
  | large | full 26, 표본 17 | 0 % (−7 – +11) | 0 % (−5 – +22) |
  | xlarge | full 22, 표본 21 | 0 % (−8 – +10) | 0 % (−8 – +10) |

- **full trace는 hit만 하는 pass를 느리게 한다.** 요청마다 기록 위치를 전역 counter 하나에서 atomic으로 받는다.
  - 그 정도로 middle warm pass의 warp 간격도 바뀔 수 있다.
  - 위 cold·warm 차이(요청 14배, WSS90 2,600–3,600배)에 비하면 작다.
- **small은 pass가 1 ms 안팎이라 흔들림이 크다.** FIFO 예측 ÷ 실측은 0.89–1.00이다. emulator가 trace 밖에서 1–55 KiB를 더 읽는다.

## 재현

```bash
# 서버(A100 GPU 1): ~/gids-a100/tmp/wss4_full_20261028.sh가 돌린 명령
python3 gpu_emulator/a100/run_scaled_tiers.py --gpu <GPU 1 UUID> --run wss4_20261028 --tiers small,middle,large,xlarge \
  --cases all --modes bam --factors 1 --repeats 1 --binary benchmarks/build_trace4_20261028/ubench/bam_workloads \
  --trace auto --analyze none
# lab: trace를 가져와 분석하고 서버의 trace를 지운다
python3 gpu_emulator/a100/pull_traces.py --run wss4_20261028 --jobs 4
# 표·CSV·그림
python3 gpu_emulator/a100/working_set_tables.py gpu_emulator/docs/data/working_set_20261028 --plot
# README 그림(working_set_overview.png·svg): GPU에서 시작하는 storage가 필요한 11개 case의 13 variant
python3 gpu_emulator/a100/working_set_tables.py gpu_emulator/docs/data/working_set_20261028 --overview
```

- trace build는 `-DBW_PAGE_TRACE`와 BaM patch `experiments/page_trace.patch`로 만든다(`wss4_build_20261028.sh`).
- 분석기 test: `benchmarks/scripts/test_working_set.py`(14개), `gpu_emulator/a100/test_trace_plan.py`(4개).
- small·middle trace(109 GB)는 lab의 `gpu_emulator/results/wss4_20261028/traces/`에만 있다. large·xlarge trace는 분석 뒤 지웠다.
