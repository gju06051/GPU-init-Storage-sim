# 큰 입력 tier

A100 emulator에서 SSD 성능(IOPS·BW)을 ×1·2·4·8로 올릴 때 BaM이 어디서 막히는지 보려고 framework port의 입력을 키웠다.

- 2026-10-14: 설계와 table 8개 case를 만들고 멈췄다.
- 2026-10-26: 나머지 23개 case의 generator를 마쳤다. 측정은 A100 GPU 1에서 한 번에 하나씩 진행 중이다(`gpu_emulator/a100/run_scaled_tiers.py`, run `scaled_tiers_20261026`).
- 2026-11-21: 시뮬레이터용 tier 3개를 더했다([아래](#시뮬레이터-tier-2026-11-21)).

## 설계

- 기존 fixture(small)는 그대로 둔다.
- BaM cache는 **4 GiB**(`--cache=4294967296`)다. storage는 **middle 2 GiB · large 8 GiB · xlarge 32 GiB**(cache의 0.5·2·8배)다. `tiny`(8 MiB)는 generator 검사용이다.
- SSD 데이터는 **GPU 메모리에만** 둔다(emulator 기본). PCIe 제한이 없으므로 결과에 그렇게 적는다.
- A100 80 GB 한 장에서 image + cache + workload buffer가 70 GiB 안에 들어가야 한다(`scaled.fit()`). 넘으면 그 tier를 줄이고 이유를 note로 남긴다.
- 생성기는 결정적이다(chunk별 seed). 큰 배열은 chunk 단위로 memmap에 쓴다.
- 기준 출력은 커널과 같은 산술 순서로 CPU(numba)에서 계산한다. 이 크기에서는 native framework가 돌지 않으므로 framework와의 교차 검사는 없다.
- 같은 storage를 쓰는 variant(graph case)는 image를 hard link로 공유한다.

## 크기 (storage GiB, middle · large · xlarge)

43개 variant는 2 · 8 · 32 GiB가 기본이다. 아래 variant만 GPU 메모리나 커널 비용 때문에 줄였다.

| variant | 크기 | 이유 |
| --- | --- | --- |
| 07 text | 2 · 8 · 13.6 | decode 출력이 storage의 2.86배 |
| 12 sort | 2 · 8 · 21.8 | 정렬 buffer 81 B/행 |
| 14 CSV | 1.9 · 7.9 · 26.2 | 파싱 buffer 40 B/행(행 길이를 추정해 잡아 목표보다 조금 작다) |
| 19 pca | 2 · 8 · 22.0 | chunk별 covariance partial |
| 21 grid_join·grid_build | 2 · 8 · 15.1 | grid_build의 정렬 buffer(두 variant가 점을 공유) |
| 23 snappy·lz4_encode | 2 · 8 · 12.7 / 20.3 | decode 출력, LZ4 hash table·출력 slot |
| 24 DALI | 2 · 8 · 24.4 | 이미지당 출력이 storage의 1.7배 |
| 25 IVF build | 2 · 8 · 30.1 | 행당 305 B |
| 27 rolling | 2 · 8 · 13.2 | 출력 4개, 32 B/행 |
| 29 tfidf | 2 · 7.5 · 7.5 | text byte당 7.8 B |
| 30 trajectory | 2 · 8 · 8 | 정렬의 단일 thread scan(radix pass 7번) |

18 DBSCAN, 20 UMAP kNN graph, 21 pip_join, 07 fixture는 scaled tier가 없다. 각 builder의 `not_scaled`에 이유를 적었다.

## 검증

- small tier 47개 bundle은 2026-10-14 기록과 byte 단위로 같다.
- tiny tier에서 모든 generator의 기준 출력이 small tier 기준 코드와 bit 단위로 같다.
  - table 25개, vector 33개, graph 42개, media·spatial·ML 37개 검사.
- A100 GPU 1의 tiny 실행에서 43개 variant의 direct·BaM 출력이 모두 일치했다(`scaled_tiny_20261026`, `scaled_tiny2_20261026`).
- 측정 run은 모든 실행의 저장된 pass를 기준 출력과 bit 단위로 비교한다.

## 시뮬레이터 tier (2026-11-21)

cycle-level 시뮬레이터 캠페인용이다. A100 tier의 storage/cache 비율을 **64 MiB cache**(`--cache=67108864`)에 맞췄다.

| tier | storage (cache 대비, 짝 A100 tier) |
| --- | --- |
| sim32m | 32 MiB (0.5배, middle) |
| sim128m | 128 MiB (2배, large) |
| sim512m | 512 MiB (8배, xlarge) |

- GPU-initiated storage가 필요한 13개 variant만 만든다: 01, 02, 03, 11, 25, 06 online·replay, 15, 28 triangles·jaccard, 04, 05, 12.
- tier별 cache는 `scaled.TIER_CACHE_BYTES`와 manifest의 `cache_bytes`에 있다. 실행은 이 값을 `--cache`로 넘긴다.
- A100 GPU budget은 적용하지 않는다. 그래서 12 sort·25 IVF build도 8배까지 간다(A100 xlarge는 5.45·7.53배).
- 02·11의 list 수는 A100 tier 규칙(√행 수)을 따라 256·512·1024, probe는 32다. 그래프는 `graph_spec()`이 cap과 community 크기를 줄인다(sim32m: cap 1024, community 1024–8192 정점).
- 03 CAGRA: sim32m·sim128m의 cluster는 1.4K·5.5K 행이라 query 하나가 읽는 행이 1.9K·2.3K로 준다(A100 약 2.85K). query 수를 3·9·32로 잡아 pass당 page read(storage page 대비 0.72·0.64·0.71배)와 distinct page(0.45·0.44·0.45)를 A100(0.72, 0.45)에 맞췄다.
- 검증: 세 tier에서 `check_scaled.py --tests`(기준 코드 검사)와 bundle 39개의 구조 검사를 통과했다. 시뮬레이터 실행은 아직 없다.
- 이 서버의 `benchmarks/.venv`(numba 0.64, glibc 2.39)에서 컨테이너 없이 생성된다. 기록이 있는 tiny 14개 case와 middle 11개 case의 출력이 A100 컨테이너 기록과 byte 단위로 같다.

## 알려진 커널 비용 (BaM과 무관)

| case | 지배적인 비용 |
| --- | --- |
| 12 sort, 30 trajectory, 21 grid_build | radix sort의 `sort_scan`: 한 thread가 tile 수 × 256개 histogram을 1 KiB 간격으로 훑는다 |
| 17 louvain_level0 | `modularity_finish`(한 thread가 community 수만큼 순회)와 O(degree²) 이동 탐색. middle에서도 direct 13.6초/pass |
| 08 kNN | `knn_select`: query마다 warp 하나가 전체 거리를 10번 훑는다 |
| 16 pagerank | 1 GiB host 초기값 복사가 측정 구간 안에 있다 |

## 파일

- `scripts/scaled/{tables,vectors,graphs,media,spatial,ml}.py`: 생성기, 크기 계획(`plan`), tiny 검사.
- `scripts/scaled_inputs.py`(`--plan`, `--bundles`), `scripts/check_scaled.py`.
- `gpu_emulator/a100/run_scaled_tiers.py`, `analyze_scaled_tiers.py`.
