# Working set(hot page) 측정 기준 (2026-10-26 초안, 2026-10-28 pilot 반영, 2026-10-29 전체 측정)

각 benchmark × input tier(small·middle·large·xlarge)의 working set을 같은 기준으로 잰다. [큰 입력 tier](scaled_tiers_20261014.md)의 BaM run에서 BaM cache가 받는 요청을 GPU에서 기록하고, LRU stack distance로 계산한다.

- 2026-10-28 A100 GPU 1 pilot으로 정의와 측정 방법을 정했다.
  - 대상: 6개 case, 7개 variant(01·04·12·13·15·28).
  - tier: middle(2 GiB)과 tiny.
- 표: [TABLES.md](../../gpu_emulator/docs/data/working_set_pilot_20261028/TABLES.md). 각 run의 JSON도 같은 폴더에 있다.
- **전체 측정 결과(2026-10-28–29, 176 run):** [보고서](../../gpu_emulator/docs/a100_working_sets_20261028.md), [표](../../gpu_emulator/docs/data/working_set_20261028/TABLES.md).

## 기준

| 항목 | 정의 |
| --- | --- |
| page | BaM cache page 4 KiB. cache의 key와 같다: range id(storage 배열마다 하나)와 range 안의 page 번호. address translation용으로 64 KiB·2 MiB 단위(range 시작에 맞춘 16·512 page 묶음)에서도 같은 정의로 잰다 |
| reference | BaM cache 요청 하나: `coalesce_page`가 warp 안 같은 page의 lane을 묶은 뒤 master lane이 `acquire_page`를 부르는 한 번 |
| distance d | LRU stack distance: 같은 page의 직전 reference 이후 참조된 서로 다른 page 수. 첫 참조는 cold |
| F | pass 하나가 참조한 서로 다른 page 수 |
| W | 연속한 요청 K개 안의 서로 다른 page 수. K는 상주 warp 수 1,696(106 SM × 4 block × 4 warp)이다. BaM warp는 자기 요청이 끝날 때까지 기다리므로, W는 동시에 진행 중인 요청이 차지하는 page다. lane이 갈라진 warp는 요청이 더 많을 수 있어 32K 창도 JSON에 남긴다 |
| WSS_x | 무한 cache가 얻는 hit의 x %를 얻는 가장 작은 LRU cache. 모든 재사용 d의 x 분위이고, W보다 작으면 W다 |
| hot page size | **WSS90**. WSS50·WSS99와 LRU hit 곡선(2^k page마다)을 같이 낸다 |
| distance 구간 | 동시(d < W) / W–64 MiB / 64 MiB–4 GiB / 4 GiB 초과 / cold: reference 비율 |

- pass별로 잰다. pass 0은 cold이고, pass 1·2(warm)는 평균을 낸다.
- 교체 정책은 LRU를 기준으로 한다. BaM cache는 ticket 순서의 FIFO다. FIFO로 따로 예측한 SSD 읽기량을 emulator 실측과 비교해 trace를 검사한다.

### distance 눈금 (middle, pilot 값)

| 거리 | 크기 | pilot에서 |
| --- | --- | --- |
| W | 3.6–6.9 MiB | 각 warp가 다른 page를 요청하면 6.6 MiB다. 04의 cold pass(warp 둘이 page 하나)는 3.6 MiB |
| 64 MiB | 2^14 page | small fixture의 BaM cache |
| 4 GiB | 2^20 page | 큰 입력 tier의 BaM cache. 이보다 먼 재사용은 다시 읽기가 된다 |
| F | storage까지 | middle은 1.3–2.0 GiB |

warm pass의 distance 구간별 reference 비율:

| case | 동시 | W–64 MiB | 64 MiB–4 GiB | 4 GiB 초과 | cold |
| --- | --- | --- | --- | --- | --- |
| 01 refine | 0.30 | 0.22 | 0.17 | 0 | 0.32 |
| 04 filter | 0.21 | 0.40 | 0.00 | 0 | 0.39 |
| 12 sort | 0.03 | 0.13 | 0.84 | 0 | 0.00 |
| 13 strings | 0.04 | 0.75 | 0.21 | 0 | 0.00 |
| 15 BFS | 0.03 | 0.35 | 0.61 | 0 | 0.00 |
| 28 jaccard | 0.07 | 0.90 | 0.03 | 0 | 0.00 |
| 28 triangles | 0.07 | 0.80 | 0.13 | 0 | 0.00 |

middle은 F가 cache보다 작아 "4 GiB 초과"가 없다. large·xlarge에서 이 구간이 다시 읽기량을 설명한다.

### pilot 값 (middle, R = 1/16, triangles 1/256; cold / warm, MiB)

| case | F | W | WSS50 | WSS90 | WSS99 | hit 64 MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 01 refine | 1296 | 5.7 / 6.4 | 12.5 / 6.6 | 569 / 569 | 1093 / 1097 | 0.51 / 0.51 |
| 04 filter | 2052 | 3.6 / 5.5 | 3.6 / 8.8 | 3.6 / 27 | 5.4 / 56 | 0.61 / 0.61 |
| 12 sort | 2038 | 6.5 | 201 / 216 | 367 / 395 | 404 / 737 | 0.17 / 0.16 |
| 13 strings | 2052 | 6.4 / 6.5 | 42 / 48 | 64 / 77 | 1711 / 1655 | 0.90 / 0.79 |
| 15 BFS | 2043 | 6.5 | 166 / 94 | 887 / 465 | 1492 / 1222 | 0.37 / 0.38 |
| 28 jaccard | 2043 | 6.3 / 6.4 | 18 / 25 | 40 / 45 | 186 / 201 | 0.98 / 0.97 |
| 28 triangles | 2032 | 6.8 | 28 / 29 | 71 / 70 | 1436 / 1385 | 0.87 / 0.87 |

- 13 strings와 28 triangles는 재사용의 80–87 %가 64 MiB 안에 있다(WSS90 70–77 MiB). 나머지는 footprint 전체에 퍼져 있다(WSS99 1.4–1.7 GiB).
- 12 sort와 15 BFS는 재사용이 수백 MiB에 걸쳐 있다. 64 MiB cache의 hit는 0.16–0.38이다.
- tiny(8 MiB)는 W(2–4 MiB)가 F(5–8 MiB)에 가까워 working set을 구분하지 못한다. 생성기 검사용으로만 쓴다.

## pilot에서 바꾼 것

- **W를 시간 창에서 요청 수 창으로:** 시간 창 W(10 µs)는 pass 속도를 따라간다.
  - 01 refine: cold 0.16 MiB, warm 10.6 MiB.
  - 15 BFS의 cold pass: SSD ×1에서 11 MiB, ×8에서 15 MiB.
  - 요청 수 창은 01이 5.7 / 6.4 MiB이고, 15는 ×8에서도 같다. 시간 창도 JSON(`window_pages`)에 남긴다.
- **WSS를 모든 재사용의 분위로:** 처음 안은 W 이상인 재사용만 셌다. 그러면 W 근처의 표본 noise에 흔들렸다(첫 pilot 04 warm WSS95: R = 1에서 57.6 MiB, 1/16에서 31.7 MiB).
- **hot page를 distance로 정의하던 안을 버림:** "W ≤ d < 4 GiB인 재사용이 있는 page"는 footprint와 거의 같았다(04 cold pass: 2.0 GiB 중 1.9 GiB). reference의 90 %를 받는 page 수도 F의 66–89 %라 구분력이 약하다(JSON `hot_by_refs`).
- **대표값을 WSS95에서 WSS90으로:** 28 triangles는 90 %에서 99 %까지의 CDF가 평평하다(70 MiB → 1.4 GiB). 그 사이의 WSS95는 R에 따라 −21 %…+7 % 흔들렸다.

## 측정 방법

아래는 pilot(표본 하나)의 방법이다. 전체 측정에서 바꾼 점은 [전체 측정](#전체-측정-2026-10-28-시작)에 있다.

- **계측 binary:** `-DBW_PAGE_TRACE`에 BaM patch `experiments/page_trace.patch`를 더한 별도 build다.
  - hook은 `coalesce_page`의 master lane, `acquire_page` 직전에 있다.
  - 처음에는 `Bam<T>::operator[]`에서 BaM의 병합을 흉내 내 기록했다. 요청 수는 지금과 같았다(tiny 01·04·13·15).
  - hook은 BaM을 쓰는 모든 kernel에 inline된다. 첫 버전(64-bit hash, pass 시작 시각 뺄셈)은 register를 최대 32개 늘렸다. 그 때문에 세 kernel의 SM당 상주 block이 줄었다(28 triangle_count 3→2, 30 trajectory_stats 3→2, 24 resize_bilinear 4→3).
  - 지금 hook(32-bit hash, raw clock, 고정 주소 counter)은 153개 kernel 모두 register 수가 기본 build와 같다.
  - 계측을 끈 build의 SASS는 캠페인 binary와 같다.
- **기록:** hash(range, page)가 표본 조건에 맞는 page의 reference를 모두 기록한다(spatial sampling, SHARDS).
  - record는 `range << 26 | page`(4 B)와 `globaltimer >> 10`(1.024 µs 단위, 4 B)이다.
  - distance와 page 수는 표본에서 구한 뒤 1/R을 곱한다.
  - 전체 reference 수는 SM별 counter로 정확히 세고, hit ratio를 SHARDS_adj로 보정한다.
- **표본 비율 R:** pass당 표본 page(F × R)가 약 3만 개가 되게 잡는다.
  - tier별 기본값: middle 1/16, large 1/64, xlarge 1/256.
  - 요청이 아주 많은 variant(28 triangles: middle에서 pass당 54억 건)는 2^27 record buffer를 넘는다. 그러면 driver가 R을 낮춰 다시 돈다.
- **실행:** BaM mode, SSD ×1, 1회 3 pass, GPU 1에서 하나씩.
- **분석:** `scripts/working_set.py`가 정확한 stack distance(Fenwick tree)로 계산한다.
  - 결과: F, W, WSS, LRU hit 곡선, distance 구간, 1/8 octave distance histogram, FIFO 예측.
  - pass당 표본 1억 건(3 pass)이면 container 1 core로 5–15분이다.
- **도구:**
  - pilot 당시: `gpu_emulator/a100/run_scaled_tiers.py --modes bam --factors 1 --repeats 1 --binary <trace build> --trace-bits middle=4,large=6,xlarge=8`(d3065be–99e094c).
  - 지금은 `--trace auto`가 표본을 정한다(아래).

## pilot 검증 (middle; [TABLES.md](../../gpu_emulator/docs/data/working_set_pilot_20261028/TABLES.md))

- **trace 검사:** FIFO로 예측한 SSD 읽기량 / emulator 실측은 R ≥ 1/256에서 0.994–1.006, R = 1/1024(표본 page 500개)에서 0.959다.
- **기록 비용:** 캠페인 pass 시간 대비다.
  - R = 1/16에서 요청이 많은 case(13·15·28)는 +4–10 %, 나머지는 2 % 이하다.
  - 01 refine의 warm pass(2.5 ms)는 +10 %다.
- **안정성:** R = 1/4·1/64, 같은 조건 반복, SSD ×8로 main run과 비교했다.
  - F·W·WSS50/90/99는 대부분 ±4 % 안이다(28 triangles의 W는 −7 %). 64 MiB hit는 ±0.02 안이다.
  - 반복 run은 hash가 같아 같은 page를 표본으로 쓴다. 그래서 표본 오차가 아니라 실행 순서의 차이만 본다: 0–4 %.
  - 예외 1, 04 warm: WSS90이 R = 1에서 9.2 MiB, 1/64에서 17.9 MiB, 1/16에서 26.4–27.5 MiB였다.
    - 재사용 90 %가 짧은 distance 무리의 끝(CDF의 무릎)에 걸려, 표본 noise가 분위를 평평한 구간으로 밀어낸다.
    - 어느 값이든 F(2 GiB)의 1.3 % 이하이고, 64 MiB hit는 R과 무관하게 0.61이다.
  - 예외 2, 28 triangles의 R = 1/1024: F −4 %, WSS95 −21 %.
- **분석기 검사:** `scripts/test_working_set.py`, 11개 통과.
  - stack distance와 FIFO가 단순 구현과 일치한다.
  - 순환 scan은 WSS가 순환 길이로 나온다.
  - 동시 재사용은 W만 남는다.
  - 표본 추정 오차(Zipf, 균일 분포), range 구분, clock unwrap을 확인한다.

## 전체 측정 (2026-10-28–29)

- **정한 것(2026-10-28):** 대표값은 WSS90이다. page 단위는 4 KiB, 64 KiB, 2 MiB 셋 다 내고, cold와 warm pass도 둘 다 낸다.
- **대상:** small 47 variant, middle·large·xlarge 43 variant. BaM ×1을 3 pass로 한 번씩, GPU 1에서 하나씩 돈다.
- **표본 셋을 한 run에서:**
  - 64 KiB·2 MiB 단위의 distance에는 그 단위의 reference가 모두 있어야 한다. 그래서 단위로 표본을 뽑는다. 4 KiB page 표본으로는 단위의 reference 일부만 보인다.
  - pilot hook의 `--trace-unit` 하나로 2 MiB 단위만 뽑으면 4 KiB 추정의 정밀도도 2 MiB 묶음 수(tier당 ~64개)에 묶인다.
  - 그래서 hook이 표본 셋(4 KiB page, 64 KiB 단위, 2 MiB 단위)을 같이 본다. 셋은 salt가 다른 hash를 쓰고, 어느 하나에 든 요청은 한 번만 기록한다.
  - 153개 kernel 모두 register·stack·local memory가 기본 build와 같다.
  - range별 정확한 요청 수도 센다.
  - salt는 hash 입력이 0이 되는 단위를 없앤다. pilot hook에서는 range 0의 page 0이 R과 관계없이 늘 표본이었다.
- **표본 비율(`gpu_emulator/a100/trace_plan.py`):**
  - pass당 요청이 record buffer의 60 % 안이면 요청을 모두 기록한다. 이 full trace에서는 모든 단위가 정확하다. middle은 대부분 여기에 든다.
  - 넘으면 단위별 목표 표본 수(4 KiB 8k page, 64 KiB 2k개, 2 MiB 256개)에서 시작해 예산에 맞춘다.
  - 요청 수는 앞 tier의 정확한 값에 캠페인의 direct mode pass 시간 비를 곱하고 1.5배 여유를 둬 예측한다. 넘치면 정확한 값으로 다시 돈다.
  - record buffer는 그 run의 GPU memory가 남기는 만큼 잡는다(최대 2^30 record, 8 GiB).
- **full trace로 확인한 것(pilot의 middle 01·04, R = 1):**
  - 2 MiB 단위 오차는 표본 단위 수가 정한다: 250개 ±5 %, 120개 ±8 %, 60개 ±11–16 %, 15개 ±22–29 %. 64 KiB는 2k개에서 ±1–2 %다.
  - W 편향: 표본 요청 K·R개로 창을 잡으면, 창이 표본 단위의 연이은 요청을 끊어 큰 단위일수록 부푼다(04, 2 MiB, R = 1/16: +78 %).
  - 창을 전체 요청열의 위치(기록 순번 ÷ 기록 확률)에 두면 편향이 사라진다(−6 ± 16 %, 남은 폭은 표본 단위 수에서 온다).
  - hit ratio는 SHARDS_adj와 표본 안 비율이 갈린다.
    - 01의 2 MiB(R = 1/16): SHARDS_adj +0.065 ± 0.068, 비율 +0.002 ± 0.005.
    - hot 영역이 몰린 합성 입력(Zipf 1.3)은 반대다: 비율이 흔들리고 SHARDS_adj가 맞는다.
    - 둘 다 내고, middle full trace로 어느 쪽을 쓸지 정한다.
- **추정 방식(2026-10-29): 표본 안 비율.** middle full trace 42개를 낮은 R로 다시 뽑아(3 pass × salt 둘) 정확한 값과 비교했다.
  - 2 MiB 55 단위에서 hit 64 MiB 차 90 %가 비율 0.029, SHARDS_adj 0.153이다.
  - WSS90 오차 중앙값은 2 MiB 250 단위 5 %, 4 KiB 8k page 1.1 %다.
  - 표와 그림은 비율 값을 쓴다. 둘 다 CSV에 있다.
- **분석:**
  - full trace는 정확한 값과 함께, 낮은 R로 다시 뽑은 추정을 낸다(JSON `validation`; 4 KiB 1/16–1/256, 64 KiB·2 MiB 1/4–1/64). large·xlarge 표본의 오차를 workload별로 가늠하는 데 쓴다.
  - 표본은 hash의 다음 bit로 나눈 반쪽 표본 둘의 값도 낸다(`halves`). 두 값의 차이가 표본 오차다.
  - trace는 lab 머신이 가져와 분석한다(`pull_traces.py`). 서버 trace는 복사를 확인한 뒤 지운다. 서버에 남은 trace가 120 GiB를 넘으면 driver가 다음 run을 미룬다.
- **도구:**
  - 서버: `run_scaled_tiers.py --modes bam --factors 1 --repeats 1 --binary <trace build> --trace auto --analyze none`
  - lab: `pull_traces.py --run <run>`
