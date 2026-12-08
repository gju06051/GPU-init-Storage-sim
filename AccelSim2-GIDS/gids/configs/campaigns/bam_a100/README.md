# GPU-init-Storage-sim의 A100 BaM 캠페인

[campaign.json](campaign.json)에서 GPU·주소 변환 프로필, SSD, BaM 캐시, 프레임워크 워크로드와 입력 티어를 선택한다. BaM 원본 프로그램 14종의 34개 실행 조건은 같은 디렉터리의 [bam_rows.json](bam_rows.json)에 있다.

| 실험 변수 | 설정 | 기본값 |
| --- | --- | --- |
| GPU와 주소 변환 | `simulator.gpu_config`, `vm_profile`, `vm_mode` | A100 108 SM, 40 HBM 채널, 40 MiB L2, `ampere_a100`의 `full` 주소 변환 |
| BaM 페이지 크기 | `page_bytes`, 실행 시 `--configs` | 4 KiB, 2 KiB, 1 KiB, 512 B |
| GPU 1대당 SSD 수 | `ssd.default_count`, 실행 시 `--ssds` | 기본 4개. 1·2·4·10개를 페이지 크기마다 독립적으로 선택 |
| SSD 큐 | `ssd.queues_per_ssd`, `queue_depth`, `max_queue_pairs` | SSD당 16쌍, 깊이 1,024, 컨트롤러가 허용하는 최대 1,024쌍 |
| SSD당 성능 | `ssd.profile`, `ssd.service_overrides` | `optane`. 지연 11 µs, 최대 5.1 MIOPS, 바이트당 163 ps(약 6.13 GB/s) |
| 프레임워크 캐시와 실행 | `framework.cache_bytes`, `passes`, `block_threads`, `grid_sms` | GPU 메모리에 64 MiB, 2패스, 블록당 128스레드, 106 SM 기준 그리드 |
| 벤치마크와 입력 크기 | `framework.workloads`, `framework.tiers`, `bam_rows` | 프레임워크 13개 변형 × 4개 티어. BaM 원본 34개 조건은 `fixture`에 포함 |

프레임워크의 106 SM은 그리드 크기 계산에만 쓰인다. 모든 조합에서 같은 108 SM GPU와 같은 가상 메모리 페이지를 사용한다. BaM 원본 프로그램은 각 행의 캐시·입력 크기를 사용한다. 예를 들어 `readwrite`의 버퍼는 32 KiB다. [GPU 설정](../../accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config) · [주소 변환 프로필](../../vm/ampere_a100.vm.config)

SSD 성능 오버라이드에서 `null`은 선택한 프로필의 값을 사용한다. `miops`는 초당 백만 명령, `latency_ns`는 ns, `ps_per_byte`는 바이트당 ps 단위다. 예를 들어 4 GB/s(십진 단위)는 250 ps/B다. 각 SSD에 동일한 서비스 한도가 적용된다. 공유 PCIe 링크의 전송 시간과 대역폭 경합은 현재 모델의 측정 범위 밖이다. 특히 4 KiB에서 SSD 10개를 사용하면 명목 합산 대역폭이 약 61.3 GB/s에 이른다. `record.json`의 `controllers`에서 각 장치가 실제로 처리한 명령 수를 확인할 수 있다. [SSD 프로필 구현](../../../../../gpu_emulator/bam_emu/emu_config.h) · [I/O 모델](../../../../../docs/architecture/io_model.md)

## 실행

저장소 루트에서 다음 명령으로 4 KiB, 동일 워크로드의 SSD 수만 바꾼 실행 계획을 확인한다.

```bash
python3 AccelSim2-GIDS/gids/scripts/run_uarch_campaign.py \
  --configs 4k --ssds 1,2,4,10 --tiers fixture --only bam_block_1t --list
```

`--list`를 빼면 표시한 조합을 실행한다. `--ssds 2`는 SSD 2개만 선택하며, 옵션을 생략하면 모든 페이지 크기에 기본 4개를 사용한다. 전체 계획은 기본값에서 344건, SSD 수 네 가지를 모두 선택하면 1,376건이다. 실행 순서에 쓰는 시간 추정치는 과거 페이지 크기별 측정에 기반하며 SSD 수에 따른 성능을 예측하지 않는다.

결과 경로는 `gids/results/<label>/<page>-<N>ssd/<tier>/<name>/`이다. 기본 라벨은 `bam_a100_nostats`다. 같은 라벨로 다른 SSD 수를 추가하면 기존 결과를 보존하고, 같은 조합을 다시 요청하면 완료 기록을 사용한다. 캐시 용량·큐·SSD 성능 등을 바꾸는 실험에는 `--label`로 별도 이름을 준다. 실행한 GPU/VM 설정과 캠페인 설정은 라벨 아래 `config/`에 기록된다.

```bash
python3 AccelSim2-GIDS/gids/scripts/run_uarch_campaign.py --status
python3 AccelSim2-GIDS/gids/scripts/analyze_uarch_campaign.py --label bam_a100_nostats
```

기본 설정은 `bam_a100_nostats` 빌드와 `uarch_20261121` 입력을 사용한다. 이 빌드는 BaM의 `access_cnt`, `hit_cnt`, `miss_cnt`, `read_io_cnt` 갱신을 생략하며, 페이지 상태·참조 수·큐 동기화 atomic을 실행한다. hit와 miss는 요청 추적의 상태 전이에서 집계한다. BaM 원본 BFS 바이너리는 GPU 2 실측과 동일한 `compute_80` PTX로 빌드한다. 현재 소스로 새 바이너리를 쓰려면 `bash AccelSim2-GIDS/gids/scripts/build_uarch_campaign.sh <빌드명>`으로 빌드한 뒤 실행기에 `--build-label <빌드명>`을 준다. 입력 경로는 `--inputs`로 지정할 수 있다. 기존 캠페인의 분석·상태 조회에는 `--label uarch_20261121`을 사용한다. 당시의 페이지별 SSD 조합(4·4·5·10개)은 [과거 실험 정의](../uarch_20261121_bam_rows.json)에 보존되어 있다.

통계 off BFS의 `--impl_type 4`는 A100에서 관측한 페이지 조회·슬롯 전달의 스레드 로컬 메모리 접근을 실행한다. 이 바이너리와 실행 모드를 함께 선택하면 캠페인이 PTX 메모리 명령 순서를 유지한다. `simulator.options`에 `-gpgpu_ptx_hoist_mem`을 명시하면 그 값을 사용한다. 128스레드에서 즉시 hit 준비 시간의 보정 후 오차는 +0.93%, 계측을 뺀 BFS 커널 시간 합의 오차는 −14.3%였다. [GPU 2 실측 및 시뮬레이션 보정 결과](../../../../../docs/data/bfs_nostats_cal_20261123/REPORT.ko.md)

### GPU 상주 SSD 에뮬레이터의 큐 처리 시간

물리 A100에서 SSD 에뮬레이터를 함께 실행한 조건을 재현하려면 `--gpu2-emulator`를 사용한다. `campaign.json`의 `gpu2_emulator` 항목이 이 비교의 시뮬레이터 옵션과 워크로드 빌드를 선택한다. `-gpgpu_nvme_emu_resident_ctas 2`는 컨트롤러가 등록된 동안 서비스 CTA 두 개가 각각 SM 하나씩을 점유하는 배치를 반영한다. A100의 물리 SM 수는 108개이며 이때 응용 CTA를 받을 수 있는 SM은 106개다. 아래 예시는 호스트에서 CPU 시뮬레이션을 실행한다.

```bash
bash AccelSim2-GIDS/gids/scripts/build_uarch_campaign.sh bam_a100_gpu2_islip_20261123 4
python3 AccelSim2-GIDS/gids/scripts/run_uarch_campaign.py --gpu2-emulator \
  --configs 4k --ssds 1,4 --tiers fixture --only bfs_ring512_impl4 --jobs 2
```

이 프로파일은 `-gpgpu_a100_atomic_add_lane_order 1`로 A100에서 관측한 동일 주소의 GPU-scope relaxed 32·64비트 unsigned atomic add 반환 순서를 재현한다. 인터커넥트 iSLIP은 직전 승인 입력의 다음 포트부터 검색한다. 64개 캐시 슬롯과 256개 슬롯에서 같은 256페이지를 읽은 시간, 워프별 SQ 발행 간격, 사용 큐, 남은 오차를 실측과 함께 기록했다. [array·reduction·scan 실측과 보정](../../../../../docs/data/bam_array_issue_20261123/REPORT.ko.md)

GPU 2에서 **실제 페이로드를 복사하는 에뮬레이터**와 비교할 때는 `--gpu2-copy-service`를 선택할 수 있다. 이 옵션은 GPU 2 프로파일을 함께 선택한다. COPY 컨트롤러에서 서비스 워프 16개가 SQ fetch, CQ 게시, 데이터 복사를 처리하는 시간을 반영한다. 슬롯 경합이 큰 `array`의 원본 입력은 PATTERN 모드다. 이 옵션의 검증 범위와 조건별 오차는 [캐시 슬롯·서비스 워프 보정 결과](../../../../../docs/data/bam_slotcal_20261124/REPORT.ko.md)에 있다.

```bash
bash AccelSim2-GIDS/gids/scripts/build_uarch_campaign.sh bam_a100_gpu2_copy_service_20261124 4
python3 AccelSim2-GIDS/gids/scripts/run_uarch_campaign.py --gpu2-copy-service \
  --configs 4k --ssds 1,4 --tiers fixture --only readwrite_read --jobs 2
```

순차 `cache`와 구현 4의 `sssp`, `sssp_float`는 이 빌드에서 A100 SM80의 스레드 로컬 메모리 접근과 명령 순서를 재현한다. `cache`의 `bam_ptr` 읽기(`-T 1`)는 레지스터 32개로 컴파일된 루프의 스택 접근(요소 하나에 load 19회, store 7회)도 함께 싣는다([A100 측정](../../../../../docs/data/gpu2_stack_probe_20261127/README.ko.md)). 원본 14종의 보정에 사용한 작은 입력과 각 실행 인자는 결과 데이터에 함께 있다. [14종 GPU 2 보정 결과와 재현 방법](../../../../../docs/data/bam14_warmcal_20261123/REPORT.ko.md)

GPU 에뮬레이터와 비교할 때는 `simulator.options`의 `-gpgpu_nvme_emu_warps`로 모든 컨트롤러의 큐를 담당하는 워프 수를 지정할 수 있다. GPU 2 실험에서는 2개 CTA에 워프가 8개씩 있어 총 16개다. SSD당 큐가 16쌍이면 SSD 1개에서는 워프당 1개 큐를, SSD 4개에서는 4개 큐를 담당한다. 시뮬레이터는 같은 워프에 배정된 큐의 fetch와 CQ 게시 작업을 직렬화한다. `-gpgpu_nvme_emu_fetch_work_ns`와 `-gpgpu_nvme_emu_post_work_ns`는 각각 명령 하나가 해당 워프를 점유하는 시간(ns)이다. SSD 프로필의 명령 처리율과 대역폭은 계속 컨트롤러별로 적용된다. `-gpgpu_nvme_emu_visit_ns`를 지정하면 같은 큐에서 fetch와 완료 게시가 함께 준비된 경우 워프 방문 비용을 한 번 부과한다. `-gpgpu_nvme_emu_payload_ps_per_byte`는 페이로드 이동의 워프 점유 시간을 전송 바이트에 비례해 더한다. 실행 로그의 `gids_nvme_emu` 행은 워프 점유 시간과 대기한 큐 이벤트 시간의 합을 ps 단위로 기록한다.

## BaM 요청 지연과 GPU 실행시간

요청 지연을 분석하는 기본 단위는 **워프가 한 BaM 페이지에 요청을 낸 시점부터 해당 lane들이 요청한 값을 사용할 수 있을 때까지**다. 즉시 hit, 직접 페이지를 채운 miss, 이미 진행 중인 fill을 기다린 요청을 나눠서 본다. SSD에 명령이 공개된 뒤 CQ에 완료가 게시되기까지를 장치 대기로 기록하고, 게시 후 GPU가 완료를 발견하고 캐시에 데이터를 공개하는 시간과 최종 데이터 load를 구분한다. 요청별 시간과 워크로드 총 실행시간은 각각 다른 분모로 보고한다. [BaM 원논문과 GPU-init-Storage-sim의 요청 측정 기준](../../../../../docs/architecture/bam_request_latency.md)

### GPU 워프 활동 보조 그래프

BaM 분석에서 **DRAM Cache**는 GPU DRAM에 둔 BaM 소프트웨어 페이지 캐시와 그 API를 뜻한다. NVMe 큐 헬퍼를 여러 경로가 공유하므로, 같은 함수 안에 있더라도 어떤 작업을 위해 실행했는지를 기준으로 분류한다.

| 항목 | 귀속 기준 |
| --- | --- |
| Compute | 응용 커널의 산술·논리 연산으로 식별된 워프 표본 |
| DRAM Cache | 페이지 조회·획득·반납, 슬롯·메타데이터 관리, 캐시가 수행하는 채움·dirty 축출·flush. 캐시 경로로 확인된 CID·SQ 슬롯 획득, 명령 준비·제출, 완료 후 회수도 포함 |
| Storage | 캐시를 우회하는 직접 NVMe I/O, 캐시 경로로 귀속할 근거가 부족한 NVMe 큐 처리, CQ 완료 폴링, 시뮬레이터가 명시적으로 기록한 SSD 반환 대기. CPU나 컨트롤러에서 측정한 장치 서비스 시간은 별도 지표 |
| Others | 일반 GPU 데이터 접근, 특정 작업에 귀속하기 어려운 워프 제어·스케줄링 대기 및 미분류 표본. 일반 GPU 데이터 접근은 하위 항목으로 따로 표시 |

시간 비율의 분모는 해당 조건의 GPU 커널 실행 사이클 합이다. 커널마다 활성 워프 표본의 비율로 사이클을 배분하므로, 한 표본은 한 항목에만 포함한다. CQ 완료를 확인하는 폴링과 완료를 확인한 뒤의 큐 정리는 구별한다. 주소 변환·L2·HBM·scoreboard 상태는 해당 작업 **내부의** 하드웨어 비용을 설명하는 데 쓴다. DRAM 상주 대조군에서 일반 배열을 읽고 쓰는 비용은 `Others`의 일반 GPU 데이터 접근으로 집계한다.
