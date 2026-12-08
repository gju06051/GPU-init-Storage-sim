# 4배 array의 SQ 티켓과 CQ polling 진입

stats-off 원본의 4 KiB primary read owner에 네 시각을 추가했다. 기존 실제 SQ doorbell MMIO 전·후, NVMe fetch·완료 게시, polling 반환 마커는 그대로 유지했다. SSD 1·4개에서 각각 1 cold, 1 scratch 예열, 매번 새 프로세스와 50 ms scratch를 사용한 warmed 3회를 실행한다. 입력은 16,384회 lookup, 캐시는 64개 슬롯이며 각 실행에서 1,024개 primary 명령의 큐 주소와 절대 ticket을 SQ/CQ와 대조한다.

| 시각 | 의미 |
|---|---|
| `ticket_pre` | `sq->in_ticket.fetch_add(1, relaxed)` 호출 직전 |
| `ticket_post` | 같은 원자연산에서 돌아온 ticket을 확인한 뒤. GPU SASS에서도 반환 레지스터를 읽는 명령어가 globaltimer 읽기보다 앞선다. 두 시각 차에는 계측과 스케줄링이 포함된다. |
| `sqe_ready` | SQE의 64바이트를 복사하고 `tail_mark[pos].store(LOCKED, release)`한 뒤 |
| `enqueue_return_poll_enter` | owner의 `sq_enqueue`가 끝나고 `cq_poll`을 호출하기 직전. 두 호출 사이에는 실행할 원본 문장이 없다. |

`owners.csv.gz`의 시각·지연 단위는 ns이다. 슬롯 확보→doorbell pre는 각 owner의 `slot_to_ticket_pre + ticket_operation + ticket_to_ready + ready_to_db_pre`와 정확히 일치한다. `ticket_to_ready`에는 티켓에 맞는 슬롯 확인, SQE 복사, 준비 상태 게시가 들어간다. 준비 상태를 읽은 다른 lane이 doorbell을 쓸 수 있어 doorbell 시각과 owner의 enqueue 반환 순서는 양방향으로 관측될 수 있다.

완료 게시→poll 반환에서 `post_to_poll_start`는 완료가 먼저 게시돼 owner가 polling을 시작할 때까지 걸린 시간이다. `post_and_enter_to_poll_return`은 게시와 polling 진입이 모두 일어난 뒤 실제 반환까지의 시간이다. 두 값은 owner별로 완료 게시→poll 반환 전체와 일치한다. `post_minus_poll_enter`와 `fetch_minus_enqueue_return`은 부호를 보존한다. `overlap.csv`에는 실제 순서별 명령 수를 기록한다.

기계어의 80 registers/thread는 기존 수명 계측과 같으며, 추가 진단은 48 B/thread 스택을 쓴다. 완료 후 최종 기록을 내보내지만, 컴파일러는 일부 중간값을 스레드 지역 메모리에 보관한다. `overhead.csv`에 같은 입력의 원본·이전 수명 계측·이번 계측 간 시간 및 커맨드 수를 비교한다. `segments_by_run.csv`의 산술평균은 동일한 1,024개 owner가 분모여서 위 구간들의 합을 검사할 수 있다. 개별 구간 p50을 더하면 전체 p50과 다를 수 있다.
