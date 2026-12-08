# A100 GPU2의 BaM copy 에뮬레이터 큐 서비스

4 SSD에서 앱이 SQ tail doorbell을 게시한 뒤 에뮬레이터가 4 KiB read를 가져가기까지 GPU2에서 reduction 9.61 µs, scan 10.69 µs가 걸렸다. 기존 독립 큐 모델에서는 둘 다 0.90 µs였다. 서비스 워프가 여러 큐를 맡아 fetch, payload copy, CQ 게시를 처리하는 시간을 모델링하면 **8.06 / 9.67 µs**가 된다. 전체 실행시간은 reduction이 개선됐고 scan은 0.57 µs 더 짧아져 절대 오차가 소폭 커졌다.

## 전체 실행시간과 전이

원본 BaM, 페이지 4 KiB, SSD당 큐 16개, 통계 atomic off, 2 CTA GPU-resident 에뮬레이터다. 시뮬레이션은 앱 커널 사이클의 합을 1.41 GHz로 환산했다. GPU2 기준은 보존한 반복별 앱 CUPTI 커널 시간 합집합의 중앙값이다. 4 SSD reduction/scan은 직전 GPU2 ring 계측으로 비교했고 나머지는 기존 GPU2 holdout을 썼다.

| 워크로드 | SSD | 실측 µs | 기존 µs | 기존 공유 방문 µs | 분리한 방문 µs | 기존 → 분리한 방문 오차 |
|---|---:|---:|---:|---:|---:|---:|
| reduction | 1 | 165.824 | 139.06 | 153.32 | 136.43 | −16.14% → −17.73% |
| reduction | 4 | 124.128 | 85.33 | 88.01 | 103.56 | −31.26% → −16.57% |
| scan | 1 | 179.857 | 184.73 | 165.99 | 185.64 | +2.71% → +3.22% |
| scan | 4 | 155.825 | 139.35 | 139.43 | 138.78 | −10.57% → −10.94% |
| readwrite | 1 | 101.792 | 95.77 | 95.77 | 97.23 | −5.92% → −4.48% |
| readwrite | 4 | 100.177 | 97.94 | 96.39 | 97.85 | −2.24% → −2.33% |
| vectoradd | 4 | 1,567.813 | 1,669.78 | 1,644.90 | 1,697.05 | +6.50% → +8.24% |

reduction/scan은 64비트 정수 65,536개에서 출력 합 2,147,450,880을 검증했다. readwrite는 readback 32,768바이트가 기대값과 일치했다. 4 SSD vectoradd는 분리한 방문에서 1,930건, 기존 모델에서 1,928건을 완료했고 write는 둘 다 1,536건이었다. 원본 프로그램이 최종 벡터를 내보내지 않아 read/write 발생, 큐별 명령 기록, 전체 컨트롤러 완료와 정상 종료를 검증했다. [모델별 사이클·바이트·검증 결과](summary.csv)

## 서비스 비용을 어떻게 구했나

GPU 에뮬레이터에서는 16개 워프가 큐들을 나눠 맡는다. 각 워프는 lane별 SQ tail과 due 여부를 모아, 선택된 큐에 due인 completion을 게시하고 SQ를 fetch한다. CQE와 새 명령의 fetch 시각은 한 방문 내 서로 다른 위치에서 기록된다. [원본 GPU 커널](../../../../gpu_emulator/include/emu_ssd.cuh)

- **방문 지속시간**은 4 SSD array 패턴 모드 rep 2–5에서 추정했다. 같은 서비스 워프가 서로 다른 큐에서 연속해 처리한 쌍 중, 다음 작업이 이전 시각 전에 이미 게시됐거나 due 상한을 통과한 쌍만 썼다. SQ fetch(F)와 CQ 게시(P)의 순서별로 F→F 141쌍, F→P 42쌍, P→F 36쌍, P→P 70쌍이다. 기존 패턴 byte cost 130 ps/B를 뺀 간격으로부터 유효 fetch 방문 2.7 µs, post 방문 3.5 µs, CQE 시각 오프셋 1.2 µs를 추정했다. 제외 반복을 바꾸면 2.6–2.7 / 3.4–3.5 / 1.1–1.4 µs였다. 동일 큐 P→F 7쌍의 중앙값 0.896 µs는 0.9 µs로 반올림했다. 이 중 3쌍은 2.5–2.6 µs라 단일 계수가 분산을 설명하지 못한다. [계수와 표본](frozen.json)
- **COPY 데이터**에는 기존 독립 훈련값인 payload 310 ps/B, idle doorbell→fetch 0.9 µs, idle due→CQE 1.3 µs를 썼다. 새 계수 산출에서 reduction/scan의 kernel time과 publication trace는 제외했다. SSD의 11 µs read latency와 IOPS·BW는 유지했다. [기존 훈련 결과](../../bam_array_issue_20261123/sequential/copy_frozen.json)
- **제품 옵션**은 -gpgpu_nvme_emu_a100_copy_service 1이며 기본값은 0이다. 새 비용은 컨트롤러 ABI GIDS_NVME_SIM_DATA_COPY에 적용한다. SQ snapshot 이후 게시된 명령은 다음 방문으로 넘기고, CQE는 방문 중 예약 시각에 기록한다. 한 poll에 든 전체 큐의 ballot 순서, 복사 도중 새로 due가 된 completion의 즉시 처리, 워프별 SM 스케줄 변동은 근사에 남는다. 방문 지속시간에도 다음 poll과 SM 스케줄 대기가 섞일 수 있다.
- **회귀검사**로 같은 장치에 COPY·PATTERN·NONE 컨트롤러를 등록해 off/on 각각의 fetch·CQE 시각을 확인했다. 동일 큐의 동시 CQ+SQ, 추가 doorbell, CQE 조기 노출도 검사했다. 격리 런타임에서 기능을 껐을 때 4 SSD scan은 기존과 동일한 196,485사이클이었다. [테스트](../../../../AccelSim2-GIDS/gids/tests/nvme_emu_workers_unit.cc)

## 요청 단계와 남은 오차

| 4 SSD | primary SQ 게시→fetch p50 µs, 실측 / 기존 / 기존 공유 방문 / 분리한 방문 | 모든 명령의 평균 due→CQE µs, 실측 / 기존 / 기존 공유 방문 / 분리한 방문 |
|---|---|---|
| reduction | 9.608 / 0.900 / 7.075 / 8.061 | 8.263 / 1.700 / 4.988 / 7.409 |
| scan | 10.688 / 0.900 / 8.273 / 9.673 | 8.094 / 1.700 / 6.375 / 9.682 |

게시→fetch는 실행당 4 KiB read 128개 각각의 p50이고 GPU2는 traced reduction 4회, scan 5회의 실행별 p50 중앙값이다. kernel time에는 별도 GPU2 ring을 썼다. due→CQE 실측은 기존 holdout에서 모든 명령의 실행별 평균을 구한 뒤 취한 중앙값이다. 시뮬레이터 평균은 완료 건수로 컨트롤러별 평균을 가중했다. 계측군이 달라 이 수치들을 더해 전체시간의 비중을 구할 수 없다. 1 SSD는 실제 워프의 게시 시각 trace가 없다.

GPU2의 큐와 게시 시각을 그대로 입력한 재생에서 새 모델의 게시→fetch p50은 reduction 8.404, scan 8.328 µs였다. 128개 primary 명령을 큐·ticket으로 대응시킨 CQE 시각 평균 절대오차의 반복 중앙값은 reduction 13.932→7.257→5.279 µs, scan 13.893→7.615→4.721 µs(기존→기존 공유 방문→분리한 방문)였다. 실제 큐·시각을 고정해도 잔차가 남는다. 같은 재생기로 시뮬레이터 자체의 게시 시각을 입력하면 통합 실행의 fetch·CQE 시각이 ps 단위로 일치했다. [고정 입력 재생](fixed_doorbell_summary.csv) · [재생 검증](replay_selfcheck.csv)

GPU2 게시 시각을 고정한 채 SLBA별 primary 큐만 시뮬레이터 배치로 바꾸면 예측 p50이 reduction 8.40→6.73 µs, scan 8.33→9.10 µs로 서로 다르게 움직인다. secondary 명령의 큐·시각을 유지했다. simulator가 사용한 활성 큐는 각각 50·48쌍이고 GPU2 traced 중앙값은 각각 59쌍이지만 이 차이로 두 프로그램의 잔차를 일괄 설명하기 어렵다. [큐 배치 교차 재생](hybrid_layout.csv)

재현 파일은 [증빙 묶음](evidence.tar.gz)에 있다. 원본 GPU2 trace는 manifest.json에 기록한 SHA-256으로 확인할 수 있다. 저장소의 AccelSim2-GIDS/gids/results/bam_slotcal_20261124/sequential에서 service_gaps.py, fit.py를 차례로 실행하면 같은 계수가 산출된다. replay.py는 관측된 게시 시각에 따른 요청 예측, hybrid.py는 큐 배치 교차검증을 계산한다. collect.py는 과거 holdout과 실행별 record.json 및 nvme.tsv를 읽어 이 디렉터리의 CSV 두 개를 재생성한다. 격리 시험은 이전 simulator 런타임의 NVMe 객체만 교체했고, 묶음 안에 당시 소스와 옵션을 보관했다. 정식 빌드 시에는 위 제품 옵션을 사용한다.
