# BaM 요청의 시작과 끝

GPU-init-Storage-sim의 읽기 지연은 워프가 BaM 배열의 값을 요청한 시점부터 그 값을 레지스터에서 사용할 수 있는 시점까지다. **DRAM Cache**는 GPU DRAM에 둔 BaM 페이지 캐시를 뜻한다. 이 캐시에 hit한 요청의 데이터 load는 GPU의 L1·L2에서도 완료될 수 있다.

## 선행 연구의 측정 기준

BaM 논문의 그림 2는 워프 내 같은 페이지 접근을 병합하고 대표 lane이 캐시 메타데이터를 조회하는 과정부터, miss 시 SQ 제출·장치 처리·DMA·CQ 게시를 거쳐 GPU가 데이터를 읽는 과정까지 보여준다. 그림 7은 BFS·CC에서 전체 프로그램을 세 조건으로 실행해 차이를 구한다. 아래 식의 단위는 모두 한 워크로드의 실행시간이다. [BaM, ASPLOS 2023, 그림 2](https://arxiv.org/pdf/2203.04910#page=4) · [그림 7과 측정 방법](https://arxiv.org/pdf/2203.04910#page=10)

| 논문의 실행 조건 | 전체 실행시간에서 구한 값 |
| --- | --- |
| 입력이 GPU HBM에 있고 응용이 직접 접근 | 이 실행시간이 논문의 Compute 기준선. 일반 GPU load/store도 포함 |
| 같은 입력과 작업을 BaM API로 접근하며 모든 데이터가 캐시에 있고 I/O는 0건 | 이 실행시간에서 직접 HBM 기준선을 빼면 DRAM Cache API의 추가 비용 |
| BaM 캐시 용량을 제한해 실제 SSD I/O가 발생 | 이 실행시간에서 전부 hit한 BaM 실행시간을 빼면 저장장치 접근으로 워크로드에 추가된 시간 |

요청 지연의 직접적인 비교 대상은 BaM 공동저자 Mailthody의 학위논문 그림 5.10이다. 저자는 한 워프가 `bam::array`를 통해 읽게 하고, SM 클록으로 커널 내부를 계측해 100회 평균을 구했다. Intel Optane SSD 한 대에서 첫 원소를 가져오는 데 22–25 µs가 걸렸다. 같은 페이지의 후속 원소는 캐시에서 읽었다. 이 값은 해당 실기의 조건부 결과다. [학위논문 §5.5.1, 그림 5.10](https://www.ideals.illinois.edu/items/125335/bitstreams/411482/data.pdf)

## GPU-init-Storage-sim의 요청 단위와 귀속

동일 동적 배열 접근에서 같은 워프·같은 BaM 페이지를 참조하는 활성 lane 그룹을 한 요청으로 센다. 시작은 캐시 조회나 워프 내 병합에 앞선 논리 접근이다. 끝은 그 그룹에 필요한 최종 데이터 load가 완료되어 요청한 값을 사용할 수 있는 사이클이다. 같은 워프가 두 페이지를 요청하면 두 요청을 기록한다. 워프 전체가 결과를 사용할 수 있는 시점은 필요한 그룹 중 가장 늦게 끝난 시점이다.

| 요청의 경로 | DRAM Cache | Storage 대기 |
| --- | --- | --- |
| 즉시 hit | 주소·페이지 조회, 슬롯 주소 획득, 최종 데이터 load. 이미 확보한 같은 페이지의 포인터 재사용은 별도 표시 | 0 |
| miss를 처음 발견한 요청 | 조회, 슬롯 확보·교체, 완료 후 메타데이터 공개, 최종 데이터 load | 자신이 기다리는 읽기 명령이 장치에 공개된 때부터 CQ 게시까지. 읽기 진행을 막는 dirty 축출 쓰기도 원인을 구분해 포함 |
| 같은 페이지를 채우는 중 도착한 요청 | BUSY 확인, 장치 작업 앞뒤에 남은 캐시 처리, 데이터 load | 도착 이후 자기 대기 구간과 해당 fill에 필요한 장치 명령 구간이 겹친 부분. 이미 완료된 fill의 CQ 통지·페이지 공개만 기다렸으면 장치 대기는 0 |

장치 대기의 시작은 해당 SQ 항목을 처음 포함하는 doorbell이다. **doorbell → 컨트롤러 fetch → CQ post**를 저장장치 구간으로 둔다. **CID·SQ 슬롯 획득과 제출 전 대기, CQ 게시 → GPU가 내 CID를 발견, 필요한 큐 정리**는 GPU의 NVMe I/O 스택 시간으로 따로 표시한다. 그중 어떤 작업이 cache miss 때문에 발생했는지도 유지한다. **페이지 슬롯**과 **NVMe SQ 슬롯**은 서로 다른 자원이다. 폴링이 장치 동작과 겹치면 동일 요청의 지연에는 그 구간을 한 번만 넣는다. CQ를 발견한 워프가 batched head doorbell을 울린 시점과 값을 쓸 수 있는 시점은 서로 다를 수 있다.

같은 fill을 기다린 두 요청에는 각자가 실제로 기다린 시간을 기록하고, SSD 명령 수에는 그 fill을 한 번만 센다. 여러 명령이 병렬로 한 요청을 막으면 의존 구간의 합집합을 쓴다. 요청과의 연결을 확인할 수 없는 시간은 미관측으로 둔다. GPU 주소 변환·L2·HBM·atomic 등의 세부 상태는 각 구간에서 겹쳐 관측한 원인을 분석하는 데 쓴다.

현 GPU-init-Storage-sim 컨트롤러는 데이터 모드가 켜져 있을 때 SQ fetch에서 payload를 기능적으로 복사하고, 모델의 서비스 시각을 따라 CQ를 나중에 게시한다. 현재 측정에서 fetch → CQ post에는 모델의 장치 큐 대기와 처리·게시가 포함된다. 실제 DMA가 PCIe와 GPU HBM을 점유한 시간을 이 값에서 떼어 측정할 수는 없다. [컨트롤러 구현](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_nvme_device.cc) · [I/O 타이밍 모델 범위](io_model.md)

## 계측과 검증

- 한 요청에는 커널 UID, 동적 워프 ID, 동적 접근 순번, 범위·페이지, lane mask를 붙인다. 캐시 fill에는 페이지의 세대 번호를, NVMe 명령에는 컨트롤러·큐·SQ 순번·CID를 붙인다. CID와 워프 슬롯은 재사용되고 하나의 doorbell이 여러 명령을 묶을 수 있다.
- 논리 접근, 메타데이터의 첫 상태, fill 소유 또는 기존 fill 합류, SQ 공개, fetch, CQ 게시, GPU의 완료 발견, VALID 공개, 최종 데이터 반환을 연결한다. 데이터가 준비된 뒤 실제 소비 명령이 발행될 때까지의 스케줄링 지연은 별도 기록한다. 컴파일러가 최종 load를 제거한 경로는 페이지 획득까지만 관측했다고 표시한다. [BaM 페이지 캐시](../../third_party/bam/include/page_cache.h) · [NVMe 컨트롤러](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gids_nvme_device.cc) · [GPU load 완료 처리](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc)
- 즉시 hit·miss 소유·fill 합류별로 요청 수, 평균·p50·p95 지연을 사이클 및 µs로 보고한다. SSD 명령 수와 명령당 지연은 별도 열로 둔다. `hit_cnt`는 BUSY 재시도 후 hit 경로로 끝난 접근도 포함할 수 있고 `miss_cnt`는 대표 lane이 함께 처리한 lane 수만큼 증가한다. 기존 두 카운터만으로 세 종류의 요청 수를 복원할 수 없다.
- 읽는 값을 확보하는 시점, GPU가 store를 받아들인 시점, dirty 페이지를 SSD에 반영한 시점은 서로 다른 완료 조건이다. dirty 축출이 demand read를 막았으면 그 읽기의 의존성으로 연결한다. 명시적 flush와 raw NVMe 벤치마크는 자체 완료 기준으로 따로 보고한다.
- 전체 실행시간의 그림 7 비교는 동일한 입력·알고리즘·측정 범위·필수 출력 및 flush 조건으로 세 실행을 맞춘다. 직접 HBM 대조군이 대체 커널이거나 BaM의 전부-hit 실행이 없으면 가능한 비교 조건을 명시한다. 워프 표본으로 나눈 **Compute · DRAM Cache · Storage · Others**는 GPU에서 어느 코드를 수행했는지 보여주는 보조 그림이다. 분모는 전체 GPU 커널 사이클이다.

## 한 워프의 cold·warm 읽기와 두 워프의 공유 fill 검증

2026-11-23 검증에는 캠페인과 동일한 A100 1.41 GHz·full VM 설정, 4 KiB BaM 페이지, 4개 캐시 슬롯, Optane 모델 SSD 1개를 썼다. 실제 `array_d_t::seq_read`를 실행해 각 lane이 반환받은 값을 저장했다. 한 워프의 두 번째 접근 인덱스는 첫 번째 반환값에 의존한다. 다음 커널에서는 두 워프가 같은 새 페이지를 동시에 읽는다. [검증 커널](../../gpu_emulator/src/bam_request_probe.cu)

| 요청 | DRAM Cache 경로 (사이클) | GPU I/O 스택 및 그 대기 | Storage 대기 | 요청부터 데이터 준비까지 |
| --- | ---: | ---: | ---: | ---: |
| 단일 워프 · cold miss | 11,377 | 44,632 | 38,352 | 94,361 |
| 같은 워프 · warm hit | 2,871 | 0 | 0 | 2,871 |
| 두 워프 · fill을 발행한 워프 | 7,780 | 41,777 | 38,352 | 87,909 |
| 두 워프 · 같은 fill에 합류한 워프 | 9,510 | 41,777 | 38,352 | 89,639 |

각 행의 분모는 해당 워프 요청의 경과 사이클이다. DRAM Cache는 논리 접근부터 최종 payload load의 레지스터가 scoreboard에서 해제될 때까지 중 GPU의 `read_data` 구간 바깥의 시간이다. 여기에는 주소 계산, 페이지 조회·공개, 데이터 load, 재시도·스케줄링 대기도 포함된다. GPU I/O 스택은 `read_data` 진입부터 복귀까지에서 명령의 장치 대기 구간을 제외한 시간이다. 각 명령의 Storage 대기는 해당 SQ 엔트리를 처음 공개한 doorbell 사이클부터 실제 CQ 게시가 GPU에 보인 사이클까지다. 공유 워프에는 처음 BUSY 재시도를 관측한 이후에 겹치는 구간만 배분한다. 이 워프의 GPU I/O 스택 열은 fill 소유 워프의 해당 작업이 끝나기를 기다린 시간이다.

이 구현은 두 cold fill 각각에서 4 KiB 읽기와 `enqueue_second`의 512 B 보조 읽기를 순차 제출했다. 두 명령은 각각 19,176사이클이었다. 공유 워프는 추가 명령을 발행하지 않았다. 두 워프는 같은 물리 명령 두 건에 의존하므로 워프별 Storage 대기 합을 장치 사용 시간으로 해석할 수 없다. [워프 요청별 CSV](../data/bam_request_latency_20261123/requests.csv) · [NVMe 명령별 원시 기록](../data/bam_request_latency_20261123/nvme.tsv)

warm hit의 시각은 요청 시작 96,543 → 페이지 상태 조회 발행 98,226 → hit 분기의 슬롯 오프셋 읽기 발행 98,694 → 실제 payload load 발행 99,201 → 레지스터 준비 99,414사이클이었다. 따라서 load 발행 전 2,658사이클과 최종 load의 213사이클을 구분할 수 있다. 이미 페이지를 확보한 `bam_ptr`가 같은 범위 안의 원소를 다시 읽으면 포인터에 저장한 범위와 주소를 재사용할 수 있다. [BaM 포인터 구현](../../third_party/bam/include/page_cache.h) · [워프 원시 기록](../data/bam_request_latency_20261123/warp_events.tsv)

동일 바이너리를 계측 OFF와 ON으로 실행해 패턴 데이터 128개, 커널별 100,056 / 91,990사이클, NVMe 읽기 4건을 검증했다. 각 요청은 커널·SM·동적 워프·접근 순번·lane mask로 식별한다. 명령 연결에는 소유 워프가 기록한 실제 SQ 엔트리 주소, 최종 load가 접근한 캐시 슬롯과 NVMe PRP, 제출·복귀 시각을 사용한다. 슬롯/CID 재사용 시 컨트롤러·큐·SQ 순번으로 명령을 구분한다. [검증 기록과 해시](../data/bam_request_latency_20261123/validation.json)

### 재현 방법

저장소 루트에서 다음 명령을 실행한다. 실행기는 tracer OFF/ON을 각각 수행하고, 두 실행의 커널 사이클·컨트롤러 통계와 세 요청 경로를 대조한 뒤 결과 디렉터리를 출력한다.

```bash
GIDS_GPGPU_BUILD="$PWD/AccelSim2-GIDS/gpu-simulator/build/bam_request_probe" \
  bash AccelSim2-GIDS/gids/scripts/build_runtime_artifacts.sh --jobs 12 --cuda /usr/local/cuda-12.3 --skip-gids-tools
bash AccelSim2-GIDS/gids/scripts/build_bam_request_probe.sh
python3 AccelSim2-GIDS/gids/scripts/run_bam_request_probe.py
```

다른 바이너리에 계측을 적용할 때는 해당 PTX의 파일명·행·이벤트를 `warp_points.tsv`에 지정하고 `GIDS_BAM_REQUEST_TRACE_DIR`로 그 디렉터리를 선택한다. 이 검증은 소스 라인 정보를 가진 빌드를 실행 바이너리의 PTX 명령열과 대조한 뒤 조회, BUSY, fill, SQ 엔트리 첫 워드 store, 최종 payload load 위치를 매핑한다. 이 검증 커널은 동기식 clean read 경로를 실행한다. 원본 벤치마크의 dirty 축출, 명시적 flush, raw I/O, `bam_ptr` 재사용에는 아래의 캠페인용 매핑을 적용한다. 하나의 GPU load가 여러 페이지를 읽으면 scoreboard 준비 시점은 그 load의 마지막 응답을 기준으로 한다. [매핑 생성기](../../AccelSim2-GIDS/gids/scripts/bam_request_probe_points.py) · [요청별 집계기](../../AccelSim2-GIDS/gids/scripts/analyze_bam_request_trace.py)

## BaM 원본 벤치마크 14종에 적용

원본 워크로드에서는 실행 바이너리를 고정하고 명령열이 같은 line-info 빌드로 PTX 계측 위치를 찾는다. A100과 GPU 주소 변환 설정, 입력, 프로그램별 캐시 바이트 수를 고정하고 BaM 페이지 크기(4 KiB, 2 KiB, 1 KiB, 512 B)와 SSD 개수(1, 2, 4, 10)를 바꾼다. 14 × 4 × 4 = 224개 조건이다. 원본 FP32 SSSP의 오류를 수정한 기존 검증 바이너리는 그대로 사용한다. [캠페인 매핑](../../AccelSim2-GIDS/gids/scripts/bam_campaign_request_points.py) · [실행 및 검증](../../AccelSim2-GIDS/gids/scripts/run_bam_request_matrix.py)

그래프는 같은 조건·같은 경로에서 측정한 워프·페이지 요청당 산술평균을 그린다. `data_ready`에서 각 막대는 DRAM Cache 처리, GPU I/O 스택과 그 의존 대기, 실제 NVMe 장치 대기의 합이다. `immediate_hit`에는 이미 확보한 페이지의 포인터 재사용이 포함될 수 있으며 CSV의 `pinned_reuse_count`로 그 건수를 확인할 수 있다. 검증된 fill 소유 워프에 연결되지 않은 BUSY 재시도는 별도로 집계한다. 비어 있는 표본 평균은 결측으로 둔다. [경로별 집계기](../../AccelSim2-GIDS/gids/scripts/analyze_bam_campaign_requests.py)

벤치마크에 따라 GPU가 관측하는 완료 지점이 다르다.

| 경로 | 측정 종료 시점 |
| --- | --- |
| 데이터 읽기 | 최종 payload load의 결과 레지스터가 준비된 사이클 |
| `array` | 사용하지 않는 최종 load를 컴파일러가 제거하므로 캐시 슬롯 주소의 레지스터 재구성 지점까지만 측정 |
| `vectoradd`의 C 쓰기 | 실제 payload store를 발행한 시점. 독립 flush의 쓰기는 수요 읽기와 분리 |
| `block`, `iodepth-block`, `readwrite` | 캐시를 우회한다. GPU의 SQ 엔트리 첫 워드 기록 → doorbell 공개 → CQ 완료 게시를 물리 명령당 별도로 측정 |

같은 fill 대기를 확정하려면 동일 페이지에서 소유권 획득이 확인된 뒤 VALID 공개 전에 합류 워프의 상태 읽기와 재시도가 관측되어야 한다. 추적 중간에 다른 fill이 같은 슬롯을 썼거나 이전 퇴출과의 시간 중첩을 구별할 수 없으면 `unresolved_busy`로 기록한다. 해당 요청의 총지연과 건수는 CSV에 남기고 구간별 사이클은 비워 둔다.

각 조건이 검증되면 보고서의 CSV에 표본 수, 평균 구간별 사이클, 전체 지연의 p50 및 p95, 명령을 실제 처리한 SSD 수가 추가된다. 실험 결과 폴더에서 `report/REPORT.ko.md`, `report/latency_by_workload.pdf`, `report/latency.csv`를 확인할 수 있다. [직접 NVMe 측정](../../AccelSim2-GIDS/gids/scripts/bam_direct_request_trace.py) · [그래프 생성](../../AccelSim2-GIDS/gids/scripts/plot_bam_request_campaign.py)
