# GPU 2의 4배 array 페이지 수명 계측

입력은 524,288개 uint64 원소에서 16,384개 무작위 인덱스를 읽는다. 4 KiB 페이지 1,024개를 참조하며 실제 캐시 슬롯은 64개다. stats-off 원본 4배·SSD 1개 및 4개와 동일한 입력·컨트롤러 구성·예열로 진단 커널을 실행했다. 물리 타이밍 목표는 기존 원본 커널의 9회 측정이며 진단 커널은 별도 표본이다. `perturbation.csv`에서 계측에 따른 실행 시간과 슬롯 시도 횟수 변화를 확인할 수 있다.

`owners.csv.gz`는 한 행에 페이지 한 번의 fill을 저장한다. 원본 array의 페이지는 각 실행에서 정확히 한 번씩 채워진다. 각 warp에서 같은 페이지를 접근한 lane들은 대표 lane이 참조 개수를 갱신하므로 실제 입력을 사용해 `(warp, page)`별 대표 lane 전부와 page owner를 검증한다. 원본 array는 호스트 수치 출력을 내보내지 않는다.

| 열 | 실제 관측 지점 |
|---|---|
| `owner_ref_add`, `slot_enter`, `slot_exit` | owner lane의 참조 추가 후, find_slot 진입, 슬롯 확보 후 |
| `pub_pre`, `pub_post` | 실제 SQ tail doorbell MMIO 쓰기 명령 바로 전·후. 동일 큐에서 `[pub_tail_begin,pub_tail_end)`의 모든 명령이 같은 publication에 속한다. 기록 lane이 페이지 owner와 다를 수 있다. |
| `primary_fetch`, `primary_post` | 에뮬레이터가 4 KiB 명령을 fetch한 시각과 해당 CQE 게시 시각 |
| `primary_poll_return`, `primary_dequeue_return`, `enqueue_second_return` | 원본 API의 4 KiB 명령 poll·dequeue 및 보조 읽기 절차가 각각 반환된 뒤 |
| `aux_fetch`, `aux_post` | 같은 컨트롤러·큐·CID·LBA의 512 B 보조 읽기가 실제로 발행된 경우에만 관측 |
| `valid`, `owner_ref_sub`, `last_ref_sub` | owner의 VALID 게시 후, owner의 참조 차감 후, 해당 페이지 모든 대표 lane에서 관측한 최종 참조 차감 후 |
| `generation`, `next_slot_exit` | 같은 물리 슬롯에서 확보 시각 순으로 붙인 세대(0부터 시작)와 다음 세대의 확보 시각. 슬롯별 마지막 세대는 다음 확보가 관측되지 않아 빈 값이다. |

시각은 같은 GPU `%globaltimer`의 정수 ns이다. NVMe 완료 엔트리의 하위 32비트는 같은 실행의 owner 타임스탬프를 사용해 복원했다. Doorbell은 두 시각 사이에 발행되며, 해당 쓰기가 언제 외부에 가시화됐는지는 직접 관측하지 않는다. `segments_by_run.csv`에는 경계 구간 상·하한을 모두 넣었고 음수 하한도 그대로 보존했다. `last_ref_sub`는 원자적 차감 뒤 관측하는 시각이어서, 다음 세대 확보와의 간격을 해석할 때 이 차이를 고려해야 한다.

각 SSD 수에서 cold 1회와 별도 scratch 예열 1회를 제외하고, fresh 프로세스에 매번 50 ms scratch를 적용해 9회 측정했다. `runs.csv`는 전체 표본을 보존한다. `kept`는 조건별 커널 시간의 1.5×IQR 필터를 의미한다. `coverage.csv`에는 재사용 관측 범위와 실제 SQ 배치 수를, `raw_manifest.csv`에는 실행별 파일의 크기와 SHA-256을 기록했다. 원시 CSV는 `AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/hw/runs/4/{1,4}/{00..10}/`에 있다.
