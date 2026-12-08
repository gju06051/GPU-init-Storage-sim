# GPU 2에서 확인한 BaM 요청 발행과 GPU-init-Storage-sim 보정

1 SSD `array`에서 가장 크게 남은 차이는 캐시 슬롯을 재사용해야 하는 조건에서 실제 GPU의 다음 페이지 읽기가 모델보다 늦게 발행되는 점이다. 실측의 슬롯 검사 횟수와 미완료 명령이 0개인 시간이 시뮬레이터보다 컸다. 큐 중재와 워프 내 atomic 반환 순서는 교정했다. 전체 시간 오차는 `array` 4 SSD와 `scan`에서 줄고 `array` 1 SSD와 `reduction` 4 SSD에서 커졌다.

## 재빌드한 프로파일의 전체 시간

GPU 2 A100의 기존 검증 반복 중앙값을 고정해 이전 보고와 같은 분모로 비교했다. 표의 시간 단위는 µs이며 부호 있는 오차는 (시뮬레이터 시간 / 실측 시간 − 1) × 100이다. SSD는 GPU 상주 에뮬레이터의 컨트롤러다. A100과 주소변환 설정, 4 KiB 페이지, SSD당 16개 큐와 큐 깊이 1,024를 사용했다. BaM range 통계는 껐다.

| 프로그램 | SSD | 실측 (채택 반복 수) | 기존 | 보정 후 | 기존 오차 | 보정 후 오차 |
|---|---:|---:|---:|---:|---:|---:|
| array | 1 | 1,470.53 (4) | 834.62 | 679.49 | -43.24% | -53.79% |
| array | 4 | 675.36 (3) | 522.64 | 551.35 | -22.61% | -18.36% |
| reduction | 1 | 165.82 (3) | 138.40 | 139.06 | -16.54% | -16.14% |
| reduction | 4 | 116.94 (4) | 88.33 | 85.33 | -24.47% | -27.04% |
| scan | 1 | 179.86 (4) | 187.80 | 184.73 | +4.41% | +2.71% |
| scan | 4 | 157.60 (3) | 121.06 | 139.35 | -23.18% | -11.58% |

`reduction`과 `scan`은 출력 합 2,147,450,880을 확인했다. `array`는 최종 payload load가 제거된 원본 벤치마크다. 두 SSD 조건에서 원래 lane이 요청한 256개 primary LBA를 전부 대조했고, 추적 실행과 일반 실행의 커널 사이클과 완료 명령 수가 일치했다. 별도 교차 검증에서 BFS의 원점 반복 수와 readwrite의 32,768바이트 read-back도 일치했다. [전체 실행 및 검증](normal_summary.csv) · [추적 일치 검사](simulator/normal_trace_equality.json)

## 캐시 용량을 바꿔 분리한 비용

같은 4,096개 조회가 같은 256페이지를 읽도록 두고 캐시 슬롯만 64개(256 KiB)에서 256개(1 MiB)로 늘렸다. 커널 종료 뒤에만 카운터를 읽은 새 GPU 반복 3회를 조건별로 따로 집계했다. 표는 각 조건에서 Tukey 기준을 통과한 반복의 중앙값이다. GPU-init-Storage-sim 수치는 최종 빌드의 비계측 실행이다.

| SSD | 슬롯 | GPU 2 µs (채택/측정) | GPU-init-Storage-sim µs | GPU 2 슬롯 검사 | GPU-init-Storage-sim 슬롯 검사 |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 1,547.56 (3/3) | 679.49 | 53,808 | 13,402 |
| 1 | 256 | 476.74 (3/3) | 428.34 | 256 | 256 |
| 4 | 64 | 654.08 (3/3) | 551.35 | 21,980 | 15,018 |
| 4 | 256 | 204.48 (3/3) | 228.00 | 256 | 256 |

1 SSD에서 이 독립 실측 중앙값과 모델의 시간 차이는 64슬롯 868.06 µs에서 256슬롯 48.40 µs로 줄었다. 이 차이는 캐시 크기에 민감한 GPU 작업과 그 작업이 후속 NVMe 발행을 늦추는 효과를 함께 포함한다.

슬롯 256개에서는 256건의 fill에 후보 검사도 256번이면 충분했다. 슬롯 64개에서는 이미 점유된 슬롯의 lock과 기존 페이지 참조 수를 검사하고 재사용할 수 없으면 다음 후보로 진행한다. 원본 페이지 읽기는 모든 실행에서 256건이며, 전체 NVMe 완료 수의 변동은 추가 512 B 읽기에서 나온다. 검색 횟수에는 성공한 검사도 포함된다. 이 대조로 캐시 용량과 요청 간 경합이 만드는 시간 차이를 볼 수 있다. 각 재시도의 지연, 참조가 풀리는 순서, 완료 처리 간 영향까지 개별 비용으로 식별할 수 있는 자료는 아직 없다. [카운터와 분모](slot_attempts.csv) · [동일 반복의 개입 효과](paired_interventions.csv) · [추가 512 B 읽기 제거 대조](array_comparisons.csv)

원본 PTX의 분기별 실행 횟수를 더하면 1 SSD에서 보정 전후로 줄어든 검사 12,460회의 원인은 이미 잠긴 슬롯 6,681회, 교체 대상 페이지가 BUSY이거나 참조가 남은 경우 5,448회, 잠금 획득 경쟁에서 패한 경우 331회였다. 양쪽 모두 빈 슬롯 확보 64회와 교체 성공 192회였다. 이 분해는 모델 내 변화량이다. 실측은 전체 검사 횟수까지 관찰했고, 원본의 페이지 상태 검사는 BUSY와 참조 수를 합쳐 판정한다. [상호 배타적 분기 집계](simulator/slot_retry_reasons.csv) · [PTX 검증](simulator/slot_retry_reasons.py)

## 발행 간격과 장치가 비었던 시간

다음은 64슬롯에서 커널 종료 뒤에만 읽은 GPU 2 원본과 최종 시뮬레이터의 명령 링이다. 첫 fetch부터 마지막 CQ post 사이에서 최소 한 명령이 미완료였는지 전체 컨트롤러에 걸쳐 판정했다. 각 열은 실행별 값의 중앙값이므로 중앙값끼리 더하면 전체와 다를 수 있다.

| SSD | 실행 | 활성 (컨트롤러, 큐) | 완료 명령 | 전체 창 µs | 미완료 ≥1개 (µs) | 미완료 0개 (µs) | 명령당 평균 fetch→post µs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | GPU 2 | 11 | 271 | 1,457.63 | 692.86 | 808.61 | 14.24 |
| 1 | GPU-init-Storage-sim | 14 | 273 | 653.13 | 580.37 | 72.76 | 14.37 |
| 4 | GPU 2 | 39 | 272 | 620.93 | 549.86 | 80.42 | 15.46 |
| 4 | GPU-init-Storage-sim | 31 | 275 | 521.72 | 469.13 | 52.60 | 12.70 |

미완료 명령이 0개였던 구간에는 다음 요청을 준비하는 GPU 시간과 SQ가 공개된 후 서비스 워프가 아직 fetch하지 않은 시간이 모두 들어갈 수 있다. 원본에서 얻은 실제 fetch 시각을 고정한 뒤 GPU-init-Storage-sim의 SSD 서비스 식으로 CQ 시각을 다시 예측했다. 1 SSD에서 마지막 CQ 시각의 중앙 오차는 -0.292 µs, 명령별 평균 절대오차의 중앙값은 0.82 µs였다. 4 SSD에서 마지막 CQ 시각의 중앙 오차는 -0.004 µs, 명령별 평균 절대오차의 중앙값은 2.78 µs였다. 실제 발행 결과를 입력한 조건부 검사이므로 GPU와 완료 사이의 피드백은 평가 대상에서 빠진다. [실제 fetch 재생](observed_fetch_replay.csv) · [명령 겹침 집계](command_intervals.csv)

SQ 상세 진단에서 GPU 2는 sq_enqueue의 ticket atomic 직전에 전역 타이머를 읽었고, 모델은 대응하는 ticket atomic의 발행 사이클을 기록했다. 표의 SQ 진입 시각은 이 두 지점을 가리킨다. 같은 워프의 연속 SQ 진입 간격과 SQ 진입→doorbell 공개 시간을 비교했다. GPU 상세 추적의 레지스터 사용량은 원본 62개에서 68개로 변했다. 아래 값은 진단 실행에서 관찰한 순서와 간격이며 원본 커널 시간의 배분율로 사용하지 않는다. GPU는 각 반복의 중앙값을 다시 중앙값으로 집계했다.

| SSD | 실행 | 반복 | 워프 내 간격 중앙 µs | SQ 진입→공개 중앙 µs |
|---:|---|---:|---:|---:|
| 1 | GPU 2 진단 | 5 | 67.30 | 48.03 |
| 1 | GPU-init-Storage-sim | 1 | 35.48 | 14.14 |
| 4 | GPU 2 진단 | 4 | 42.46 | 22.36 |
| 4 | GPU-init-Storage-sim | 1 | 34.16 | 12.80 |

최소 계측에서는 CTA 64개의 SM 배치가 실제 GPU와 모델에서 같았다. 4 SSD에서 실측 워프 시작 시각까지 128개 전부 재생하면 교정된 iSLIP 모델의 활성 큐가 47개가 됐지만 시간은 508.46 µs였다. 여러 워프가 같은 페이지의 BUSY 비트를 경쟁하고, 이긴 레인의 SM이 SQ를 결정한다. array에서 채택한 상세 추적의 주·보조 요청 2,469건(1 SSD 1,388건, 4 SSD 1,081건) 모두 큐 번호는 1 + SM 번호 % 16이었다. 4 SSD에서 종료 후 읽기 실측은 39개 큐(직전 실측 41개), 모델은 30개에서 31개로 바뀌었다. 주 요청 256건 중 홀수 SM에 대응하는 큐에서 나온 건수는 새 실측 중앙값 17건, 모델 0건이다. 큐 수만 맞춰서는 요청 간 공백을 재현할 수 없다. [발행 간격과 표본 수](simulator/warp_issue_by_run.csv) · [시작 시각 재생](simulator/timing_entry_checked.csv) · [큐 선택 대조](simulator/array_sim_ablations.csv)

같은 워프의 주 요청(4 KiB)만 집계하면, SSD 1개에서 실측/모델의 연속 발행 간격은 76.43/40.05 µs, SQ 진입→공개는 51.20/15.64 µs였다. SSD 4개에서는 각각 43.50/34.08 µs와 23.06/13.51 µs였다. 1 SSD의 GPU 2 분모는 5회, 주 요청 1,280건·주 요청 간격 624건이며 모델은 1회, 256건·111건이다. 4 SSD는 GPU 2 4회, 1,024건·444건, 모델 1회, 256건·103건이다. 같은 시각에 한 워프의 여러 레인이 발행한 주 요청은 간격 계산에서 한 번으로 센다. [주 요청만 집계한 비교](simulator/primary_warp_issue.csv)

## 적용한 보정과 검증 범위

- iSLIP 중재기가 저장해 둔 “다음 입력”부터 승인 후보를 찾도록 수정했다. 한 출력에 계속 요청하는 네 입력에 64번 승인한 결과가 31·1·31·1에서 16·16·16·16으로 바뀌었다. [회귀 테스트](../../../AccelSim2-GIDS/gids/tests/islip_fairness_unit.cc)
- A100 GPU 2 프로파일에서 같은 워프·같은 단어의 relaxed GPU-scope unsigned 32·64비트 atomic add가 낮은 lane부터 결과를 받도록 했다. 다른 워프의 요청은 사이에 끼어들 수 있다. 물리 GPU 독립 실험의 단일·두 주소 조건에서 비교한 동일 주소 lane 쌍 25,622,784개 모두 오름차순이었다. 최종 모델도 독립 검사에서 비트폭별 22,916쌍 전부 통과했다. 이 순서는 CUDA가 구현에 맡기는 동작이다. [GPU 2 원시 검증](native/atomic/verification.json) · [모델 off/on 검증](simulator/atomic_probe.csv) · [CUDA 12.3.2 SIMT Architecture](https://docs.nvidia.com/cuda/archive/12.3.2/cuda-c-programming-guide/index.html#simt-architecture-notes)
- 4 SSD 순차 읽기 워크로드에서는 보존한 각 상세 실행의 주 요청 128건을 128개 워프가 하나씩 발행했다. 동일 워프의 재발행 간격 표본은 없다. SQ 진입→공개 중앙값은 실측/모델 reduction 6.50/5.55 µs, scan 6.61/5.68 µs다. SQ 공개→fetch는 각각 9.61/0.90 µs, 10.69/0.90 µs다. 이 두 경우는 컨트롤러 서비스 워프가 큐를 재방문하는 간격이 중요한 다음 계측 지점이다. 새 원본 반복 4회씩의 실측은 124.13/155.82 µs로, 재측정에서도 reduction의 오차는 커지고 scan의 오차는 작아졌다. [4 SSD 주 요청 구간](sequential/primary_issue.csv) · [원본 신규 반복](sequential/fresh_validation.csv)
- 독립 70회에서 얻은 310 ps/B의 GPU 서비스 워프 payload 복사 비용도 비교했다. 4 SSD에서 copy 큐의 공개→fetch와 완료 게시 지연은 실측에 가까워지는 조건이 있었다. 최종 GPU 모델에 이를 추가한 실행 시간은 `reduction` 88.01 µs, `scan` 139.43 µs였다. 전체 시간 개선과 다른 copy 워크로드로의 전이가 일관되지 않아 실험용 옵션으로 두었다. [구간별 비교](sequential/README.ko.md) · [신규 4 SSD 반복 대조](sequential/fresh_validation.csv) · [서비스 옵션](copy_service.json) · [다른 워크로드와 pattern 음성 대조](cross_controls.csv)

GPU 2에서 18개 조건에 걸쳐 110회 실행을 검증했다. 초기화·예열 32회를 제외한 78회 중 71회를 유지했고, 종료 후 GPU 2의 실행 프로세스와 사용 메모리는 모두 0이었다. 주 반복은 조건별 cold 1회와 scratch 예열 1회를 제외한 fresh process 5회이며, 종료 후 카운터를 읽는 독립 대조는 scratch 준비 실행 1회 뒤 측정 3회다. 모든 원시 실행을 보존하고 같은 조건의 응용 시간에 Tukey 1.5×IQR을 적용했다. 샘플이 적으므로 결과는 이 입력과 GPU 2 측정 범위로 해석한다. 14종 전체의 새 보정 오차를 추정하지 않았다. [GPU 2 반복별 기록](native/native_trace_runs.csv) · [GPU 2 해제 확인](native/released_final.csv) · [측정 정의](MEASUREMENT.ko.md) · [최종 런타임과 설정](simulator/production.json) · [회귀 검사 24건](simulator/regression_tests.txt)

![array 슬롯 용량별 실행 시간과 NVMe 미완료 명령 구간, 4 SSD 순차 workload의 모델 비교](calibration.png)

A와 B의 GPU 2 값은 커널 종료 후 카운터를 읽은 독립 반복 3회의 결과다. A는 중앙값과 개별 측정점, B는 미완료 명령 유무로 나눈 시간의 반복 평균이다. C는 직전 보고의 4 SSD 실측 중앙값을 고정한 비교다.

## 재현

일반 GPU 2 캠페인과 동일한 프로파일을 사용한다. `--model published`는 직전 14종 비교에 사용한 빌드와 옵션, `--model current`는 이번에 검증한 빌드와 옵션, `--model current-copy-visit`는 copy 모드의 추가 서비스 실험을 선택한다. 아래 명령은 저장소 루트에서 실행한다. 출력 경로는 새 디렉터리여야 한다. [캠페인 설정](../../../AccelSim2-GIDS/gids/configs/campaigns/bam_a100/campaign.json) · [일반 캠페인 CLI 검증](simulator/campaign_cli.txt) · [시뮬레이터 명령 추적·재현 자료](simulator/trace_evidence.tar.gz)

```bash
python3 docs/data/bam14_warmcal_20261123/replay.py array --ssds 1 --model current --out /tmp/gdio-array-1ssd
python3 docs/data/bam14_warmcal_20261123/replay.py scan --ssds 4 --model current-copy-visit --out /tmp/gdio-scan-copy-4ssd
```
