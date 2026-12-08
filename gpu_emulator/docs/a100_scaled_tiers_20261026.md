# A100 emulator: 큰 입력 tier에서 SSD bandwidth·IOPS 2·4·8배 측정 (2026-10-26–28)

## 측정한 것

- **입력 크기:** framework BaM port의 입력을 storage 2·8·32 GiB로 키웠다(middle·large·xlarge, [만든 방법](../../benchmarks/bam/scaled_tiers_20261014.md)). 기존 fixture(small, 최대 3.5 MiB)도 같은 조건으로 다시 쟀다.
- **SSD 조건:** BaM cache는 4 GiB다. emulated SSD는 Optane envelope의 bandwidth와 IOPS를 함께 ×1·2·4·8로 올렸다.
- **실행 방식:** A100 GPU 1 한 장에서 한 번에 한 process씩 돌렸다. 설정마다 독립 실행 3회다.
- **검증:** 모든 실행의 출력을 기준 출력과 bit 단위로 비교했다.
- **범위:** SSD 데이터는 GPU 메모리에 있다. PCIe 제한은 없고, emulator와 PCIe 구현도 바꾸지 않았다.

## 결과 요약

| tier | storage | variant | ×8 cold speedup | ×8 warm speedup | BaM/direct cold ×1 → ×8 | BaM/direct warm ×1 → ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | ≤ 3.5 MiB | 47 | 1.02× | 1.00× | 3.3 → 2.8 | 1.9 → 1.9 |
| middle | 2 GiB | 43 | 1.25× | 1.00× | 12.0 → 7.8 | 2.7 → 2.7 |
| large | 8 GiB | 43 | 1.36× | 1.35× | 27.0 → 17.0 | 23.0 → 9.3 |
| xlarge | 32 GiB (13개는 7.5–30 GiB) | 43 | 1.46× | 1.45× | 27.2 → 15.9 | 27.5 → 15.9 |

값은 variant마다 같은 가중치를 둔 중앙값이다. Cold는 pass 0, warm은 pass 1·2의 median이다.

![tier별 cold speedup과 SSD 처리량](data/scaled_tiers_20261026/scaled_tiers.png)

- **SSD를 8배 빠르게 해도 중앙값은 1.25–1.46배다.**
  - 실제 SSD 처리량은 ×8 설정(50 GB/s)에서 중앙값 6.3–6.6 GB/s에 그친다. 가장 높은 variant도 26–27 GB/s다(01 refine, 15 BFS).
  - 그때 emulator warp의 busy 비율은 중앙값 6–25 %, 최대 61 %다. 막히는 쪽은 SSD emulator가 아니라 GPU에서 BaM 요청을 만들고 처리하는 부분이다.
- **storage가 cache에 들어가면(middle) warm pass는 SSD와 무관하다.**
  - 남는 차이는 BaM hit 경로 비용이다. warm BaM/direct 중앙값은 2.7배다.
  - 27 transform은 89배, 28 triangles는 76배, 13 strings는 34배다.
- **storage가 cache보다 크면(large·xlarge) 매 pass를 SSD에서 다시 읽는다.** BaM cache는 FIFO라서, scan 사이에 남는 page가 없다.
  - pagerank 5회 반복은 storage의 5배, components 4번 sweep은 4배로, 논리적인 반복 횟수만큼 읽는다.
  - 일부 kernel은 한 pass 안에서도 같은 page를 여러 번 다시 읽는다(아래 표).
- **SSD와 거의 무관한 variant가 있다.** port의 단일 thread 단계나 연산이 지배하는 경우로, ×8 speedup이 1.1배 이하다.
  - 정렬의 histogram scan(`sort_scan`): 30 trajectory, 21 grid_build, large까지의 12 sort.
  - 17 louvain_level0의 modularity 합산과 O(deg²) 이동 탐색.
  - 08 kNN의 top-k 선택.
  - 23 lz4_encode의 압축 연산.

### pass마다 storage보다 많이 읽는 variant (SSD ×1, 읽은 bytes ÷ storage ÷ pass)

| variant | middle | large | xlarge | ×8 cold speedup (xlarge) |
| --- | ---: | ---: | ---: | ---: |
| 28 triangles | 0.33 | 90 | 124 | 1.17× |
| 15 BFS | 0.33 | 48 | 211 | 4.22× |
| 12 sort | 0.33 | 1.0 | 37.5 | 2.39× |
| 22 single (Q1) | 0.33 | 14 | 21 | 1.39× |
| 14 CSV decode | 0.34 | 20 | 20 | 2.01× |
| 13 strings | 0.33 | 17 | 17.5 | 1.52× |
| 29 tfidf | 0.33 | 17 | 17 (7.5 GiB) | 1.22× |
| 25 IVF build | 0.33 | 9.4 | 15 | 2.36× |
| 28 Jaccard | 0.33 | 5.7 | 12 | 1.46× |

- middle의 0.33은 첫 pass에서 storage를 한 번 읽고, pass 3개로 나눈 값이다.
- 공통 구조: thread 또는 warp 하나가 항목 하나를 맡아 grid 전체를 stride로 돈다.
  - 항목마다 작업량이 다르면 warp들의 진행 위치가 시간이 갈수록 벌어진다. 그러면 동시에 접근하는 storage 범위가 4 GiB cache를 넘는다.
  - 25 IVF build는 list 순서와 행 순서가 달라서, list를 채울 때 page를 무작위로 다시 읽는다.
- SSD를 빠르게 하면 오히려 더 읽는 경우가 있다(large의 13 strings 17 → 26배, 28 triangles 90 → 200배).
- 이 현상을 직접 재려고 [working set 측정 기준](../../benchmarks/bam/working_set_20261026.md)을 따로 세웠다.

### SSD 배율이 가장 잘 듣는 variant (xlarge, cold)

| variant | ×1 → ×8 (s) | speedup | ×8 SSD 처리량 |
| --- | ---: | ---: | ---: |
| 01 refine | 4.95 → 1.17 | 4.23× | 26.0 GB/s |
| 15 BFS | 1182.6 → 280.1 | 4.22× | 25.9 GB/s |
| 06 sample replay | 1.32 → 0.34 | 3.85× | 23.5 GB/s |
| 06 sample online | 1.89 → 0.52 | 3.63× | 21.5 GB/s |
| 03 CAGRA | 3.50 → 0.98 | 3.58× | 21.4 GB/s |
| 02 IVF-Flat | 9.57 → 2.76 | 3.47× | 21.1 GB/s |
| 04 filter/gather | 5.82 → 1.71 | 3.40× | 20.9 GB/s |

이 variant들도 ×4에서 ×8로 갈 때는 거의 빨라지지 않는다. 처리량이 20–27 GB/s에서 멈춘다.

## 조건

- **GPU:** A100 80GB PCIe의 GPU 1. 1410 MHz이고 clock 등 설정은 바꾸지 않았다.
  - 실행마다 다른 compute process가 없는지 확인했고, 실행 중에는 2초마다 다시 확인했다.
  - 측정 기간 동안 다른 process가 올라온 적은 없다.
- **binary:** `bam_workloads` sm_80, BaM 통계 counter를 끈 build(`no_stats`)다.
  - xlarge 15 BFS만 반복 상한을 고친 build로 다시 쟀다. GPU 기계어(SASS)는 같다(아래).
- **SSD envelope:** 2026-10-14 측정과 같다.
  - Optane 지연시간 11 µs, ×1·2·4·8 = 6.1·12.2·24.4·50 GB/s, 5.1·10.2·20.4·40.8 MIOPS.
  - ps/B를 정수로 반올림하므로 실제 bandwidth 배율은 1.00·1.99·3.98·8.15다.
- **실행 설정:**
  - cache 4 GiB, page 4 KiB, 16 queue × depth 1024, block 128, grid 424(106 SM × 4).
  - emulator는 SM 2개, pass는 3개다.
  - 반복마다 배율 순서를 `1,2,4,8` / `8,4,2,1` / `2,8,1,4`로 바꿨다.
- **검증:** 모든 실행에서 저장한 pass(small·middle은 처음·마지막, large·xlarge는 마지막)의 출력이 기준 출력과 bit 단위로 같았다.
- **반복 수:**
  - xlarge의 17 louvain_level0과 28 triangles는 첫 반복(direct와 BaM 4개)이 각각 61분, 133분 걸려 1회만 쟀다(`--max-variant-s 1800`).
  - 나머지 variant는 3회다. 반복 간 차이((최대−최소)/중앙값, pass 1 ms 이상)는 1,437개 설정의 중앙값이 0.36 %, 90 %가 2.2 % 이하, 최대 26 %다.
- **입력:** generator가 만든 합성 데이터다(분포와 크기: [scaled tier](../../benchmarks/bam/scaled_tiers_20261014.md)).
  - 기준 출력은 kernel과 같은 산술 순서로 CPU에서 계산했다. 이 크기에서는 원래 framework를 돌리지 않았다.
  - xlarge 13개 variant는 GPU 메모리 때문에 32 GiB보다 작다. 30 trajectory는 정렬 kernel 비용 때문이다.

## xlarge 15 BFS

- **첫 실행:** SSD ×1에서 BFS level 하나가 300초를 넘었다. `bam_workloads`의 반복 상한(고정 300초)에 걸려 실패했다.
- **수정:** 상한을 pass 상한(`--timeout`, 3600초)과 같게 했다(0bc8cd5). 바뀐 것은 host 코드뿐이고, 두 build의 GPU 기계어는 같다.
- **재측정:** 수정한 build로 같은 입력을 다시 쟀다(`scaled_bfs_20261028`). 표는 이 값을 쓴다.

- **pass당 시간:** direct 0.58초, BaM ×1 1183초, ×2 599초, ×4 345초, ×8 280초.
- **SSD 읽기:** pass마다 storage의 211배(약 6.7 TB). 처리량은 ×1 6.1 GB/s, ×8 25.9 GB/s다. 이 variant는 거의 전부 SSD 읽기에 묶여 있다.
- **반복 수:** 첫 반복이 7313초 걸려 1회만 쟀다.

## 결과 파일

[data/scaled_tiers_20261026/](data/scaled_tiers_20261026/):

- `TABLES.ko.md`: tier별 크기, cold·warm 시간, SSD 처리량 전체 표.
- `scaled_tiers.csv`: variant별 원값. 포함 항목:
  - 반복의 median·min·max;
  - speedup과 BaM/direct;
  - emulator의 읽은 bytes, 명령 수, in-flight, warp busy;
  - GPU 최대 메모리.
- `runs.csv`: 실행 하나에 한 줄. pass 시간, GPU 최대 메모리, emulator 통계, 검사한 pass.
- `summary.json`, `scaled_tiers.png`, `scaled_tiers.svg`.
- `snapshots/<run>/`: run별 기록.
  - manifest: GPU 상태, binary, 옵션, 실패·반복 축소 기록.
  - `plan.json`.
  - `inputs/<tier>/<case>.json`: 생성 매개변수, 파일별 hash, bundle image hash.
- 실행별 전체 record(명령, 환경, emulator 전체 통계, 검증 결과)와 log는 A100과 lab checkout의 `gpu_emulator/results/<run>/`에 있다(git 제외).

## 재현

A100 host의 repository root에서:

```bash
A100_GPU=1 gpu_emulator/a100/host.sh python3 gpu_emulator/a100/run_scaled_tiers.py \
  --gpu 1 --run scaled_tiers_YYYYMMDD --cases all \
  --max-variant-s 1800
A100_GPU=1 gpu_emulator/a100/host.sh python3 gpu_emulator/a100/run_scaled_tiers.py \
  --gpu 1 --run scaled_small_YYYYMMDD --tiers small
python3 gpu_emulator/a100/analyze_scaled_tiers.py gpu_emulator/results/scaled_tiers_YYYYMMDD/snapshot \
  gpu_emulator/results/scaled_small_YYYYMMDD/snapshot --plot
```

- 입력은 실행 중에 container(`a100/dock.sh`)에서 만들고, case가 끝나면 지운다.
- `PAUSE` 파일은 다음 case 앞에서 멈춘다. 내용이 `now`면 다음 실행 앞에서 멈춘다. `--resume`으로 이어 간다.
- 이번 run: `scaled_tiers_20261026`(middle·large·xlarge), `scaled_small_20261026`, `scaled_bfs_20261028`(xlarge 15 BFS). 분석에 셋을 이 순서로 주면 뒤 run이 같은 case를 대신한다.
