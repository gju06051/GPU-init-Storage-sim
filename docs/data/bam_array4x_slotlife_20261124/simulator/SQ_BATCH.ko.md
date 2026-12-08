# SQ 엔트리 준비부터 도어벨 게시까지

`move_tail()`을 실행하는 warp는 현재 SQ tail부터 준비 표시를 연속으로 소비하고, 도어벨 MMIO 한 번으로 티켓 범위 `[tail_begin, tail_end)`를 게시한다. GPU 2와 GPU-init-Storage-sim에서 그 도어벨을 실제로 발행한 lane의 직전 타이머를 같은 끝점으로 사용했다. owner의 SQE 준비 시각은 해당 lane이 `tail_mark[pos].store(LOCKED, release)`를 실행한 직후의 타이머다. [실측 계측 소스](../native/sqstage/sqstage.patch)

한 owner의 시작 시각을 기준으로 다음 세 시각에 차례로 경계를 둔다. 이미 지나간 경계는 추가 시간을 0으로 기록한다.

1. 같은 SQ에서 바로 앞 실제 배치의 게시자 도어벨 직전. 이 경계는 앞선 게시자가 tail lock을 해제한 시점보다 이를 수 있다.
2. 자신을 포함해 같은 실제 배치의 앞쪽 티켓들이 모두 준비 표시 지점에 도달한 시각.
3. 같은 실제 배치의 마지막 티켓까지 모두 준비 표시 지점에 도달한 시각.

세 번째 경계부터 실제 게시자 도어벨 직전까지가 `all_ready_to_doorbell`이다. 이 구간에는 게시 warp의 스케줄링, tail lock 획득·재시도, 준비 표시를 훑는 `move_tail()`, 도어벨 앞 명령들이 함께 들어갈 수 있다. 뒤쪽 티켓이 준비된 뒤 여러 명령을 한꺼번에 게시한 경로의 시간은 실제 관측된 배치를 기준으로 산출했다. BaM은 앞쪽 티켓만 먼저 게시할 수도 있다.

모든 배치 티켓에 owner 준비 마커가 있는 경우에만 네 구간을 산출하고, 각 owner에서 이들의 합이 실제 ready→도어벨 구간인지 확인한다. 512 B 보조 명령이 같은 배치에 있으면 해당 보조 명령에는 SQE 준비 마커가 없어 별도 행에 전체 시간과 표본 수를 실었다. 단건 배치는 앞·뒤 티켓 준비 대기가 모두 0이다. `self_published`는 주 명령을 준비한 thread와 실제 MMIO 발행 thread가 같았던 주 명령 수다. [셀·반복·분모별 CSV](sq_batch_readiness.csv) · [재현 코드](sq_batch_readiness.py)
