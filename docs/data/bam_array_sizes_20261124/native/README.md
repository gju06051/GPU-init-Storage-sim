# A100 원본 BaM array 중간 입력 크기 실측

물리 GPU 2번(NVIDIA A100 80GB PCIe) 한 대에서 stats-off 원본 `random_access_kernel`과 GPU 상주 SSD 에뮬레이터를 함께 실행했다. SSD 1개 및 4개 조건에서 BaM 페이지 4 KiB, 캐시 64슬롯(256 KiB), SSD당 16개 큐, 큐 깊이 1,024, CTA당 64스레드를 고정했다. SSD의 논리 용량은 장치당 1 TiB이고, 장치 내 GPU-backed pattern 모드로 데이터를 생성한다.

| 입력 | 논리 데이터 영역 | 워크로드 | 실제 인덱스 배열 |
|---|---:|---:|---:|
| 4× | 524,288개 uint64, 4 MiB | 256 CTA, 16,384 lookup | 131,072 B |
| 8× | 1,048,576개 uint64, 8 MiB | 512 CTA, 32,768 lookup | 262,144 B |
| 12× | 1,572,864개 uint64, 12 MiB | 768 CTA, 49,152 lookup | 393,216 B |

인덱스는 원본 호스트 코드 `rand() % n_elems`로 생성한다. 실제 H2D 복사 직전 호스트 버퍼를 파일로 저장했고 SHA-256을 모든 반복에서 검증했다. 4×는 1,024페이지, 8×는 2,048페이지, 12×는 3,072페이지를 모두 참조한다. 원본 array는 수치 출력 버퍼를 내보내지 않으며, 컴파일러가 최종 payload load를 제거한다. 페이지 캐시 획득 및 NVMe 페이지 fill은 그대로 실행된다. 실행 검증에는 CUPTI의 실제 커널명과 grid, 실제 인덱스 덤프, stdout의 요청 수, SQ/CQ 일치, 명령·바이트 총계 및 종료 시 미완료 0건을 사용했다. stdout의 요청 수와 데이터 크기는 커널 launch 인자로 계산된다.

- `runs.csv`는 GPU 프로세스마다 한 행이다. `kernel_us`는 CUPTI의 응용 random-access 커널 시작에서 종료까지이며, `first_fetch_last_post_us`는 모든 활성 큐의 첫 fetch부터 마지막 완료 게시까지이다.
- 매 실행에서 새 프로세스와 새 BaM 캐시를 만들었다. 조건별 첫 cold와 다음 scratch 예열 실행을 제외했다. 이후에도 매 실행 직전 별도의 50 ms scratch 커널로 GPU를 예열했다. 세 입력 크기와 두 SSD 수의 실행 순서를 교차 배치해 조건별로 9회를 측정한다. 1.5×IQR Tukey 경계는 각 조건의 `kernel_us`에 적용했고, `summary.csv`의 모든 지표를 같은 retained 집합으로 계산했다.
- `primary`는 4 KiB 페이지 읽기, `auxiliary`는 512 B 보조 읽기이다. 에뮬레이터가 기록한 완료 건수와 총 바이트에서 각각의 전체 개수를 구하고 종료 시 SQ/CQ 엔트리와 교차 검증했다. `attempts`는 종료 시 D2H로 읽은 BaM의 원래 32비트 `page_ticket`이다. 이는 페이지 슬롯을 확보하려고 시도한 횟수로, 실패 횟수는 `attempts - primary`다.
- `ring_retained`와 `ring_omitted`는 각각 종료 시 큐 메모리에 남은 개별 명령과 앞서 덮어쓴 명령 수이다. wrap 시 큐별 마지막 1,024개까지만 개별 엔트리를 확인할 수 있다. 에뮬레이터의 큐별 누적 완료·바이트 카운터는 이 범위 밖 명령도 포함한다. `largest_queue`는 활성 큐 중 완료 명령 수의 최댓값이다.
- `sass.json`은 기준 stats-off 실행파일과 이번 실행파일에서 추출한 6개 GPU 함수의 두 64비트 명령어 word 전체를 대조한 SHA-256이다. 이 실행들은 기존 1×·24× 측정과 바이트 단위로 같은 바이너리를 사용한다. 실행파일 SHA-256은 `6b7de2c57d1f212496f1d9182518764dd9ba801c11650f4e8f0b1422488a6799`이다. 호스트 측 읽기와 검증은 응용 커널 시간 밖에서 이뤄진다.
- `raw_dir`는 실험의 `AccelSim2-GIDS/gids/results/bam_array_sizes_20261124/hw/` 하위 경로이다. raw 자료에는 CUPTI 활동, 컨트롤러별 JSON, 큐별 통계와 링, 슬롯 티켓, 입력, 실행 인자 및 stdout이 있다. `raw_manifest.csv`에 크기와 SHA-256을 기록했다.
- 전체 링이 보존된 실행에서 `active_command_union_us`는 fetch→post 시간 구간들의 합집합이다. `no_live_command_us`는 첫 fetch와 마지막 post 사이에 어느 큐에도 fetch 후 미완료 상태인 명령이 없던 시간이다. 이 구간에는 다음 명령의 GPU 측 준비와 에뮬레이터가 제출 큐를 방문하기 전 대기가 함께 들어갈 수 있다. `primary_fetch_gap_p50_ns` 및 `p95_ns`는 모든 큐에서 시간순으로 이웃한 4 KiB 명령 fetch 사이 간격이다. `primary_effective_queues`는 큐별 primary 수를 `qᵢ`라 할 때 `(Σqᵢ)² / Σqᵢ²`이다. 실제 워프가 티켓을 받은 시점은 이 원본 실행에서 관측하지 않았다.
