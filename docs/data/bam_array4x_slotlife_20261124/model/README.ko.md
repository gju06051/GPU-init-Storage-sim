# GPU 상주 에뮬레이터에서 제어 워드와 atomic 승자 순서의 독립 대조

[워프 사이 제어 워드 전달](handoff.csv)과 [같은 워드의 OR/CAS 승자](lock_order.csv)는 BaM 커널의 단계 시간을 합산한 표와 별도의 실험이다. `independent.py`는 저장된 원시 로그에서 두 표를 다시 계산한다.

## 제어 워드 전달

두 CTA가 각각 한 레인으로 128바이트 간격의 payload, ready, flag, ACK에 접근한다. 보내는 CTA는 payload를 쓴 뒤 `st.release.gpu.global.u32`로 flag를 게시하고 받는 CTA는 acquire 또는 relaxed load로 기대 순번을 관측한다. forward_upper는 송신 store 직전부터 수신 성공 load 직후까지, forward_lower는 store 직후부터 같은 관측까지다. RTT는 송신 store 직전부터 ACK를 확인할 때까지다. 세 값에는 폴링과 스케줄링이 들어간다. 단위는 %globaltimer의 ns다.

GPU 2에서는 첫 커널을 버리고 4개 커널에서 pair당 처음 16회 이후 64회씩 유지한다. 모델은 각 조건의 1개 커널에서 처음 16회를 버리고 64회를 유지한다. GPU 2의 bare 실행은 timer 격자가 1,024ns이다. 동일한 두 커널의 SASS 바이트를 유지하고 CUPTI host wrapper를 연결한 `handoff_fine`에서는 32ns가 확인됐다. 이 정밀 실행을 시간 비교에 쓴다. 모델용 바이너리에 포함된 SM80 기계어 해시도 실제 바이너리와 일치했고, GPU-init-Storage-sim은 이 바이너리에서 compute_80 PTX를 실행했다. [기계어 해시](handoff_code.json)

모델에서 기본값은 store 명령을 발행할 때 기능 메모리의 값을 고친다. 격리 후보 `release`는 GPU 범위 32/64비트 정렬된 scalar release store를 L2에서 해당 레인의 쓰기 트랜잭션을 접수할 때 반영한다. 자기 레인이 먼저 읽은 바이트는 전달하고, 겹치는 후속 쓰기·atomic·같은 레인의 다음 release에는 선행 값을 먼저 반영한다. 각 fallback 수와 미처리 건수를 따로 검사했다. 192레인 소형 array에서 SSD 1개는 235건 중 234건이 L2에서 반영되고 atomic 충돌 1건, 자체 load forwarding 22건이었다. SSD 4개는 187/187건이 L2에서 반영되고 자체 forwarding 23건이었다. 두 경우 모두 미처리 0건이다. 이 모델은 이번 write-through 설정에서 시험했다.

## 같은 워드에서 OR로 잠금을 얻는 레인

GPU 범위 32비트 returning OR와 CAS로 공통 lock의 0→1 전이를 노린다. 각 CTA 안에서 1개 또는 4개 워프가 경쟁한다. 한 라운드에서 단 한 레인이 0을 반환하고 다음 라운드부터 빠진다. 각 라운드는 CTA barrier로 분리한다. private 조건은 각 레인에 독립 워드를 준다. 공유 워드에서는 승자 순위가 1~N을 빠짐없이 포함하고 각 레인의 시도수가 실제 승자 순위와 일치하는지 검증한다. private에서는 모든 활성 레인이 첫 시도에 성공하는지 검사한다. `lower_lane_won_first`의 분모는 같은 CTA·같은 워프·같은 실행에서 두 레인의 성공 순위를 비교한 쌍 수다. 4워프 조건의 다른 워프 간 전체 순서와 구별한다. 이 마이크로벤치에서는 라운드당 정확히 한 레인이 빠져 전체 시도수는 N(N+1)/2로 고정된다. 특정 레인의 재시도 순서와 실제 BaM 임계 경로에서의 효과는 별도로 평가한다.

모델 후보는 원래 A100 returning ADD의 반환 시점 레인 선택을 재사용한다. 전체 동적 활성 레인이 같은 정렬 32비트 워드를 대상으로 한 returning `atom.or.{acquire,relaxed}.gpu.b32`에서만 낮은 레인을 먼저 선택한다. 서로 다른 워프 사이 서비스 기회, CAS, private 워드 및 단일 활성 레인은 기존 경로를 쓴다. CUDA 프로그램은 이 승자 순서에 의존할 수 없고, 후보는 GPU 2의 관측과 대조하는 용도다.

## 결과

정밀 handoff의 12조건 전체에서 검증한 GPU 2 표본은 25,600개다. 각 조건에서 양측 평균을 먼저 구한 다음 12개 조건에 같은 가중치를 주면, forward_upper의 절대오차 평균은 기본 107.42ns에서 L2 release 후보 159.74ns로, forward_lower는 83.79→158.13ns, RTT는 141.78→308.73ns로 변했다. 실제 선행 store를 더 늦게 보이도록 한 후보는 세 시간 지표에서 12개 중 2개 조건을 개선했다. forward poll 횟수 오차는 0.35→2.03회였다. 이 결과에 따라 보편적인 L2 release 지연을 캠페인에 적용하지 않았다.

같은 32비트 워드의 단일 워프 32개 레인에서 GPU 2는 `atom.or.acquire`의 128개 CTA·반복 모두 lane 0이 먼저 성공했다. 워프 내 63,488쌍 모두 낮은 레인이 먼저 성공했다. 기본 GPU-init-Storage-sim은 동일한 모양을 시험한 8개 CTA에서 3,968쌍 모두 높은 레인이 먼저 성공했다. 후보는 3,968쌍 모두 실제 방향을 재현했다. 4워프·동일 워드에서는 전체 4워프의 순서를 고정하지 않고 해당 워프 안에서만 우선순위를 보정한다. 4× 원본 커널에서의 실행시간 효과는 이 독립 검증과 별도로 측정한다.

## 게시된 뒤 아직 CQ를 확인하지 못한 시간

[판정별 post→poll 시간](cq_phase.csv)은 자기 CQE가 게시될 때 같은 큐에서 이미 게시된 선행 SQ 티켓의 4KiB primary 중, 아직 소유자가 poll 또는 dequeue 호출에서 반환하지 않은 항목이 있는지 나눈다. 각 반복에서 평균을 구한 다음, 채택된 실측 반복의 중앙값으로 보고한다. 512B 보조 명령의 소비 마커는 없다. 소프트웨어 반환 시각은 CQ head가 움직인 때와 다를 수 있다.

4×·SSD 1개에서는 선행 poll 미반환이 있는 요청이 GPU 2에서 반복당 59.67%, 모델은 45.12%였다. 그 그룹의 post→poll은 평균 40.58µs와 12.69µs였고, 미반환 선행 primary가 없어도 19.37µs와 4.05µs였다. GPU 2의 분모는 9회 각 1,024개, 모델은 1회 1,024개 primary다. 실제 소유자가 SQ 제출을 마치고 CQ polling에 진입한 시각은 이 4× 기록에 없다. 큐의 다른 primary와 겹쳤는지로 나눈 뒤에도 두 경로를 합친 차이가 남는다.

추가 SQ 진단은 별도 바이너리에 티켓·SQE 준비·소유자의 polling 진입 마커를 넣어 이 경계를 측정했다. 위 선행 primary 비교에는 원래 진단의 마커와 반복만 사용했다. [추가 SQ 진단 절차와 데이터](../native/sqstage/README.md)

## 실행 옵션과 검증

정식 소스에서는 `-gpgpu_a100_atomic_or_lane_order 1`로 이 OR 순서를 고를 수 있다. 기본값 0이며 기존 ADD 옵션과 독립적이다. 오퍼랜드와 반환값 검사는 활성 레인마다 서로 다른 비트를 OR하고 이전 값 전부로 실제 총순서를 재구성한다. 단일 워프, sparse mask, 네 워프 경합, 두 워드에 나뉜 경합, private 워드를 같은 프로그램 안에서 각각 검사한다. [공식 검증 커널](../../../../AccelSim2-GIDS/gids/ubench/memory_order/atomic_or_lane_probe.cu) · [격리 실험 재현 소스](isolated_sources.tar.gz) · [작은 기능검사](small_gates.json)

[PC 표본](pc_phases.csv)은 소스에 맞춰 다시 빌드한 SM90 PTX lineinfo twin과 원본 3개 함수·5,043개 PTX 명령의 일치 검사를 거쳤다. `primary read_data`의 호출 지점에 연결된 모델의 워프 PC만 집계했다. 예를 들어 4×·1 SSD의 `sq_enqueue` 분류 136,203표본 중 78,003개가 long_scoreboard, 22,878개가 membar, 15,788개가 mem_order다. 이 분모에는 SQ 도어벨을 울린 뒤 `sq_enqueue`에서 반환하기까지의 명령도 포함된다. 소스 줄은 샘플 시점의 PC를 나타낸다. 의존성이 풀리길 기다리는 PC가 원인이 된 메모리 명령 다음 줄에 놓일 수 있다. [단계별 표본 수](pc_phase_totals.csv)

`cq_poll` 반환 마커와 `cq_dequeue` 반환 사이에는 `cq.tail.fetch_add`, `pc->q_head.load`, 전역 페이지 캐시의 `pc->q_tail.fetch_add`도 실행된다. 따라서 같은 CQ에서 먼저 게시된 primary가 모두 반환했어도 다른 큐와 공유하는 메타데이터의 접근이 남을 수 있다. 이 메타데이터 하나가 전체 µs 차이를 일으켰는지는 현재 요청 마커로 식별할 수 없다.

### CQ 게시 타임스탬프와 phase 확인

GPU 상주 에뮬레이터는 `t_post`를 먼저 읽고 CQE 앞 3개 dword를 쓴 다음, GPU fence와 warp sync를 거쳐 소비자가 확인할 마지막 CID/phase dword를 쓴다. 모델은 한 simulated timestamp에 CQE 16바이트를 쓰고 post를 기록한다. 따라서 GPU 2의 post→poll에는 생산자 작업과 소비자 관측이 함께 들어간다.

[큐별 누적 작업에서 구한 생산자 상한](post_bound.csv)은 실제 타이머 기록을 사용한다. 하나의 worker가 각 큐의 완료 batch를 순서대로 처리하므로, 큐별 전체 완료 처리 시간 `t_cqe_ns`에 그 큐에서 같은 post timestamp를 받은 primary의 최대 개수를 곱하면 모든 primary의 timestamp→phase store 발행 합계의 상한이다. 큐별 합을 primary 1,024개로 나눴다. 서로 다른 batch가 타이머의 같은 tick에 들어간 경우와 512B 보조 명령의 작업도 포함하므로 상한이 커질 수 있다. 마지막 phase store를 발행한 뒤 그 값이 소비자에게 보이기까지는 이 상한 바깥이다.

4 SSD 추가 SQ 진단 3회의 post 및 polling 진입 이후 관측 평균은 각각 21.76/21.12/20.57µs였고, 생산자 phase store 발행까지의 상한은 7.48/6.85/6.56µs였다. 따라서 타이머 좌표에서 외부 가시성·소비자 관측 등 나머지 구간의 평균은 적어도 14.28/14.27/14.01µs다. 같은 조건에서 모델의 전체 post 및 polling 진입 이후 평균은 4.58µs였다.

### 실제 array에서의 OR 순서

4× 원본은 1 SSD에서 GPU 2의 3,685.66µs에 대해 모델이 1,599.90→1,697.48µs로 변했고, 부호 있는 오차는 −56.59→−53.94%였다. 보정한 기회는 동적 warp OR 6,326개 중 235개로, SQ tail lock 78개와 CQ head lock 157개였다. 4 SSD는 GPU 2의 2,587.56µs에 대해 1,412.89→1,358.13µs, −45.40→−47.51%였다. 이때 5,253개 중 1개 SQ tail lock에서 두 레인이 보정 대상이었다. 한 승자 변화는 후속 페이지 교체·워프 경쟁의 순서에도 영향을 준다. 커널 차이 전체를 atomic 자체의 실행 사이클로 환산할 수 없다. [워크로드별 비교](or_workload.csv) · [동적 PC와 소스 줄](lock_sites.csv)

공식 새 빌드와 직전 빌드를 대조한 독립 테스트에서 각 실행 모드는 576개의 레인 결과를 검증했다. 옵션을 생략하거나 0으로 지정하면 이전 빌드와 모든 레인의 반환값 및 다섯 커널의 사이클이 같았다. 옵션을 켜면 단일 워프·sparse lane·네 워프의 공통 워드에서 각자의 서로 다른 OR operand와 반환값이 낮은 레인부터 적용됐다. 한 워프가 서로 다른 두 워드에 나뉜 경우와 private 주소는 기존과 같은 행을 기록했다. [normal build 해시와 소스](production_build.json) · [모드별 검증](operand_validation.json)

[성공한 CQ scan의 거리 상한](cq_position.csv)은 소유자가 poll에 진입하기 전에 이미 큐 head가 목표 ticket에 도달했음을 알 수 있는 요청을 선별한다. 바로 앞 ticket의 primary dequeue가 반환했다면 그 entry를 지나 head가 움직인 상태다. 첫 ticket도 같은 조건에 들어간다. FIFO 게시와 wrap 0을 각 ring에서 확인했다. 4 SSD에서는 성공한 scan이 첫 위치 한 개만 읽으면 되는 GPU 2 요청이 세 반복당 531/559/526개였다. 이때 post 및 poll 진입 이후 반환 평균은 18.68/18.13/17.94µs, 같은 조건에서 모델은 720개·3.81µs였다. 앞에 여러 CQE가 놓여 길게 훑는 현상 하나로 이 집단의 차이를 설명할 수 없다. 같은 첫 위치를 몇 번 재확인했는지는 이 상한에서 알 수 없다.

작은 BaM array에서도 정식 런타임의 SSD 1개·옵션 0/1은 각각 343,865/339,532사이클과 13개 명령, SSD 4개·옵션 1은 291,996사이클과 12개 명령을 기록했다. 각 조건의 서로 다른 4KiB primary는 8개였다. 세 실행 각각의 전체 명령 주소·SQ 순번·doorbell/fetch/post 시각이 격리 모델의 해당 TSV와 바이트 단위로 일치했다. [실제 BaM 경로 검증](normal_array_validation.json)
