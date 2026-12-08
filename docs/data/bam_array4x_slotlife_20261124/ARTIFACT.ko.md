# 4배 array 보정에 사용할 BaM 실기기 기준점

BaM ASPLOS AEC의 Zenodo v0.2 배포본과 고정 커밋의 GitHub `asplosaoe` 측정 로그 15개를 대조했다. 11개는 바이트 단위로 같고, Samsung 로그 4개는 명령의 GPU 번호만 다르다. 측정값과 PCI ID는 15개 모두 동일하다. 아티팩트 저자들은 제공 서버의 최대 SSD 수를 2개로 명시했고 성능 수치를 예상 출력으로 제공했다. 한 번 기록된 값에서 실기기 반복 분산을 추정할 수는 없다. [공식 AEC 배포본](https://zenodo.org/records/7217356) · [고정된 GitHub 로그](https://github.com/ZaidQureshi/bam/tree/72e11cb71908ff093a8636385104a9c97c0fb949/asplosaoe) · [파일별 SHA-256](artifact_provenance.csv)

## 순차 array 전체시간

단위는 ms다. 에뮬레이터 열은 같은 아티팩트 명령을 이전에 A100 80 GB PCIe GPU 2에서 3세션 × 3회 실행한 중앙값이다. 아티팩트의 페이지 캐시 통계 atomic을 활성화했다. 당시 에뮬레이터의 서비스식은 `sum`이고 무부하 지연은 Optane 11 µs, Samsung 70 µs였다. 현재 4배 random의 Optane 프로파일은 같은 11 µs에 `max` 식을 쓴다. 실기기와 에뮬레이터는 벤치마크의 CUDA 이벤트 경과 시간을 사용한다. 과거 모델 열은 응용 커널 사이클을 1.410 GHz로 나눈 값이다.

| 장치 구성 | 페이지 | 논리 8 B 읽기 | 주 페이지 읽기 | 실기기 시간 | 에뮬레이터·아티팩트 BaM | 에뮬레이터·저장소 BaM | 과거 GPU-init-Storage-sim 호환 경로 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Optane 1개 | 512 B | 1,048,576 | 16,384 | 3.573 | 4.263 (+19.32%) | 4.268 (+19.46%) | 3.237 (−9.41%) |
| Samsung 980 Pro 1개 | 4 KiB | 134,217,728 | 262,144 | 525.437 | 523.831 (−0.31%) | 539.136 (+2.61%) | — |
| Samsung 980 Pro 2개 | 4 KiB | 134,217,728 | 262,144 | 385.223 | 375.936 (−2.41%) | 395.037 (+2.55%) | — |
| 서로 다른 SSD 2개 | 512 B | 1,048,576 | 16,384 | 13.854 | — | — | — |

괄호는 실물 대비 부호 있는 오차다. Samsung 1→2개에서 실물 속도향상은 1.364배, 아티팩트 BaM 에뮬레이터는 1.393배였다. 이 두 절대시간은 기존 Samsung 서비스 모델의 70 µs 무부하 지연을 정할 때 사용했다. 독립 검증에는 Optane과 raw queue, warm cache 결과를 함께 본다. 과거 GPU-init-Storage-sim의 Optane 수치는 108 SM 호환 경로의 4,563,541사이클과 주 읽기 16,384건에서 확인했다. 같은 순차 형상에서 저장소 BaM 에뮬레이터 대비 −24.17%였다. 이 호환 경로에는 이번 4배 실험의 PTX 큐·슬롯 처리 전체가 들어있지 않다. [실기기·에뮬레이터·모델 비교 원본](artifact_comparison.csv) · [과거 모델 실행 설정](../../../AccelSim2-GIDS/gids/results/validation_suite108_artifact_m13ns_20261012/array_optane_full_sm108_calibrated/mapping.json) · [과거 모델 검증](../../../AccelSim2-GIDS/gids/results/validation_suite108_artifact_m13ns_20261012/array_optane_full_sm108_calibrated/verdict.json)

## 실기기 기준을 보정에 사용하는 방법

- **SSD 서비스와 큐 처리량.** 캐시를 우회하는 raw block의 262,144개 GPU I/O에서 실물 Optane 1개·512 B는 4.904 MIOPS, Samsung 1개·4 KiB는 0.799 MIOPS, Samsung 2개·4 KiB는 1.524 MIOPS였다. 같은 조건의 아티팩트 BaM 에뮬레이터 시간은 실물 대비 각각 −0.39%, +0.40%, −4.01%였다. SSD 전체 서비스 시간을 인위적으로 늘려 4배 random 커널만 길게 맞추면 이 관측과 충돌할 수 있다. 공개된 block 수치는 포화 처리량이므로 그 역수에서 단일 명령 지연을 추정하지 않는다.
- **순차 페이지 획득.** 공개 array는 모두 `--random=false`이고 캐시 슬롯은 1,048,576개, SSD당 큐 128쌍, 깊이 1,024다. Optane은 512 MiB 캐시에 8 MiB를 순차 접근하고, Samsung은 4 GiB 캐시에 1 GiB를 순차 접근한다. 주 I/O 수는 각 접근 범위의 페이지 수와 같다. 아티팩트의 hit/miss 카운터는 협동 접근에 참여한 lane 수의 영향을 받는다. Samsung의 8,388,608 misses와 262,144 주 읽기는 분모가 다르다. 작은 순차 대조군은 GPU 2 및 현재 GPU-init-Storage-sim에서 별도 검증하며 축소 실행시간을 실물 전체시간과 비율로 비교하지 않는다.
- **GPU 코드 자체의 시간.** 공개 cache의 전체 hit 반복은 실물 738.30 µs, 아티팩트 BaM 에뮬레이터 816.13 µs이고, pattern의 전체 hit 패스는 각각 1,347.58와 1,693.70 µs다. warm pass에서 신규 SSD 읽기는 0건이다. SSD 서비스만 바꾸는 후보에는 warm pass의 SSD 트래픽이 그대로 0이어야 한다는 제약이 생긴다. 공통 GPU 코드나 큐 가시성을 바꾸는 보정이라면 해당 코드 경로가 활성화된 실행으로 별도 검증해야 한다.
- **슬롯 교체 및 SSD 4개.** 현재 4배 random은 인덱스 16,384개로 4 MiB의 1,024페이지를 조회한다. 캐시는 4 KiB × 64슬롯이고, 슬롯을 960번 재사용하며 SSD당 16쌍의 큐를 쓴다. 통계 atomic은 끈다. 공개 로그에는 페이지별 SQ 공개, CQ 게시, VALID, 마지막 참조 해제 시각과 4 SSD random array가 없다. 따라서 이 구간들은 동일한 4배 입력을 사용한 GPU 2 계측과 현재 상세 GPU-init-Storage-sim으로 비교한다. 실기기 4 SSD의 정확도는 공개 아티팩트에서 산출할 수 없다.

물리 로그의 상세 수치, Samsung의 명령행과 README 예제가 다른 경우, 통계 정의는 실행 로그·실제 소스에 맞췄다. [Optane array 로그](https://raw.githubusercontent.com/ZaidQureshi/bam/72e11cb71908ff093a8636385104a9c97c0fb949/asplosaoe/nvm_array_bench_1_intel.log) · [Samsung array 1 SSD 로그](https://raw.githubusercontent.com/ZaidQureshi/bam/72e11cb71908ff093a8636385104a9c97c0fb949/asplosaoe/nvm_array_bench_1_sam.log) · [Samsung array 2 SSD 로그](https://raw.githubusercontent.com/ZaidQureshi/bam/72e11cb71908ff093a8636385104a9c97c0fb949/asplosaoe/nvm_array_bench_2_sam.log) · [아티팩트 명령을 실행한 GPU 2 원본](../../../gpu_emulator/docs/data/a100_20261009/artifact_upstream_sum_emu20261011/rows.jsonl)

## 4배 random에서 확인한 SSD 서비스 구간

GPU 2에서 실제로 관측한 SQ 게시 시각·컨트롤러·큐·명령 크기를 고정해 4 KiB 주 읽기 1,024건과 같은 실행의 모든 보조 읽기를 재생했다. 기존 모델에서 주 읽기별 CQ 게시 시각의 평균 절대오차(실행별 값의 중앙값)는 1 SSD **0.72 µs**, 4 SSD **2.19 µs**였다. 독립 측정에서 정한 GPU 에뮬레이터 서비스 워프 모델을 넣으면 각각 **0.97 µs**, **1.68 µs**였다. 원본 모델 자체의 이벤트 타임라인을 입력했을 때 2,154개 명령의 fetch와 CQ 게시 시각이 두 SSD 조건 모두 정확히 재현됐다. worker 모델의 4 SSD 자체 이벤트 재생은 fetch·CQ 게시 시각에 각각 0.26·0.27 µs의 평균 절대 차이가 있어 해당 후보의 재생 결과에는 이 근사 오차가 포함된다. 4 SSD에서 관측한 개선은 1 SSD에서는 반대로 나타났다. 이 조건부 재생만으로 GPU 큐 코드까지 실행한 전체 커널에서의 개선을 판정할 수는 없다. [실측 제출 고정 비교](fixed_doorbell.csv) · [모델 자체 이벤트 대조](fixed_doorbell_selfcheck.csv) · [현재 상세 모델 비교](STATUS.ko.md)

## 현재 상세 모델용 순차 대조군

공개 Optane 순차 경로의 512 B, 큐 128쌍·깊이 1,024, 통계 atomic 활성, 무부하 지연 11 µs와 `sum` 방식을 유지하고, 조회 수를 16,384회·캐시를 1,024슬롯으로 줄여 새로 실행했다. GPU 2의 별도 cold 실행을 제외한 세 번의 CUPTI 응용 커널 시간은 116.864, 116.288, 140.032 µs였다. 중앙값은 **116.864 µs**였으며 동일 실행의 CUDA 이벤트 중앙값은 135.360 µs였다. 모든 실행이 주 읽기 256개, 통계상 hit·miss 8,192건씩을 기록했다. 이 대조에서는 페이지 256개가 캐시에 모두 들어간다. 현행 상세 GPU-init-Storage-sim의 보정 전후는 CUPTI 커널 구간에 대응하는 시뮬레이션 사이클로 평가한다. [GPU 2 실행별 측정](native/artifact/runs.csv) · [조건 및 검증 범위](native/artifact/protocol.json) · [상세 모델 비교 현황](STATUS.ko.md)

같은 축소 순차 입력에서 **현재 상세 GPU-init-Storage-sim 기준 모델은 188,801사이클(133.901 µs), GPU 2 대비 +14.58%**였다. 양쪽 모두 논리 hit 8,192건, miss 8,192건, 주 읽기 256건이었다. 순서 보장용 보조 읽기는 GPU 2 중앙값 2건, 모델 3건이었다. 반대로 같은 GPU에서 64슬롯을 교체하는 stats-off 4배 random에서는 기존 모델이 −56.59%(1 SSD), −45.40%(4 SSD)로 빨랐다. 그러므로 순차·무교체 경로까지 일괄 지연시키는 후보는 이 대조에서 추가 오차를 만들 수 있다. 한 번에 여러 조건이 달라져 부호 반전 전체를 교체 하나의 효과로 해석하지 않는다. [현재 모델의 같은 입력 검증](../../../AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/sim/artifact_base/1/verified.json) · [순차 대조에서의 후보별 오차](sequential_control.csv)

서비스 워프가 실제 pattern 데이터를 처리한 바이트에 비례해 점유 시간을 부여하는 후보(`worker130`)를 적용하면 현행 상세 모델의 같은 순차 실행이 110.858 µs(−5.14%)였다. hit·miss 수와 256개 주 읽기가 유지됐다. 계측을 끈 4배 random 1 SSD에서는 1,599.90 → 1,644.15 µs, GPU 2 대비 오차 −56.59% → −55.39%였다. 같은 random 4 SSD는 1,412.89 → 1,402.58 µs, GPU 2 대비 오차 −45.40% → −45.80%였다. 순차 대조에서 좋아진 결과만으로 이 후보를 공통 설정으로 채택하지 않았다. [순차 대조](sequential_control.csv) · [4배 원본 커널 대조](stock_validation.csv)

32비트 returning OR에서 같은 워프의 여러 레인이 같은 워드의 락을 다툴 때, GPU 2에서 관측한 승자 순서를 재현하는 후보도 같은 순차 대조를 통과했다. 이 조건에서는 대상 경합이 0건이어서 기준·후보 모두 **188,801사이클, 주 읽기 256건·보조 읽기 3건**이었다. 실제 경합이 있는 4배 random의 개선 여부는 해당 원본 커널과 직접 대조한다. [GPU 2 독립 락 측정 및 모델 대조](model/README.ko.md) · [순차 회귀 검증](sequential_control.csv)
