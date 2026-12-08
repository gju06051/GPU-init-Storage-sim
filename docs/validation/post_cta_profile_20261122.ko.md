# CTA 탐색 개선 후의 호스트 병목과 다음 최적화

2026-11-22 · 시뮬레이션 호스트 · AMD EPYC 7313 · PTX 모드

동일한 06 replay를 반복하는 캠페인에서는 **PTX 모듈별 `ptxas` 리소스 정보 재사용**이 가장 큰 기회였다. 이미 생성한 두 결과를 재사용한 실험에서 한 실행이 약 37초 짧아졌다. 시뮬레이션 루프 자체의 다음 후보는 **CORE tick의 CTA 잔량 중복 조회**와 **비활성 PC 로거의 레인 순회**다. 전자는 적은 CTA가 오래 실행되는 array에서, 후자는 연산이 많은 ALU에서 비중이 크다.

## 측정 범위와 결과 검증

직전 CTA 검증의 후보 런타임을 사용했다. `libcudart.so` SHA-256은 `1682a8958b607a04d5e50bb28d7db908f05416cba47e0bfac9d21c0b4b21c9ef`이며 현재 `gpu-sim.cc`의 해시도 해당 빌드 기록과 일치했다. 같은 실행 파일·번들·설정·추적 옵션으로 네 입력을 각각 두 번 새로 실행했다. 매번 실제 `ptxas`가 실행됐다. CPU와 메모리는 array 2/NUMA0, ALU 9/NUMA0, replay 24/NUMA1, filter 17/NUMA1에 고정했다. [직전 CTA 검증 및 설정](cta_issue_20261122.ko.md)

| 입력 | 프로파일러 포함 경과 시간 1회 / 2회 (초) | 검증된 GPU 사이클 | 검증 범위 |
|---|---:|---:|---|
| BaM array | 7.332 / 7.329 | 94,623 | 스레드 명령 6,711개인 단일 CTA 입력. 읽은 값의 체크섬을 출력하지 않아 BaM·NVMe 통계와 요청 추적을 대조했다. |
| 의존 정수 ALU | 5.733 / 5.777 | 11,267 | 6,144개 값의 CPU 참조 검사 통과. 체크섬 `bea533e5c0606dbb`. |
| 06 replay | 59.245 / 58.896 | 3,748 + 94,172 + 2,102 + 9,956 = 109,978 | 2패스의 출력 바이너리 4개가 직전 CPU 참조 검증 실행과 바이트 단위로 같았다. |
| 04 filter 첫 30,000사이클 | 66.316 / 66.369 | 6,283 + 2,102 + 13,302 + 4,793 + 3,520 = 30,000 | 이전 분석과 같은 상한에서 다섯째 커널 중간에 종료했다. 이 구간까지의 상태와 추적을 검증했다. |

8회 모두 PC 샘플, PC 맵, 메모리 요청 추적, PTX 명령 통계, 설정, 추출 PTX, `ptxas` 출력 및 해당하는 워크로드 출력이 직전 CTA 검증 실행과 일치했다. 500 GPU 사이클 주기의 카운터는 호스트 시각 한 열을 제외하고 15,447개 필드를 매 행 대조했다. 입력별 189·22·219·60행이 같았다.

## 호스트 CPU가 시간을 쓰는 곳

`perf record -e cycles:u -F 299 --call-graph dwarf,8192`로 실행 스크립트와 자식 프로세스의 사용자 모드 CPU cycles를 표본 추출했다. 아래 비율은 두 반복의 event period를 합산한 값이다. **전체 실행**은 `ptxas`와 시뮬레이터의 여러 스레드를 포함한다. **GPU 루프**는 호스트 호출 스택에 `gpgpu_sim::cycle()`이 있는 표본으로 한정했다. 한 표본에 호출자와 하위 함수가 함께 잡힐 수 있다. 경과 시간과 CPU 점유율의 분모가 다르므로 표의 비율을 그대로 초 단위 절약량으로 읽을 수 없다. [반복별 표본 수·event period·비율](../data/post_cta_profile_20261122.csv)

| 전체 실행 CPU cycles 중 비중 | array | ALU | replay | filter 30k |
|---|---:|---:|---:|---:|
| GPU 루프 | 76.6% | 89.5% | 14.4% | 22.7% |
| 실제 ptxas 프로세스 | 5.0% | 0.1% | 32.2% | 28.7% |
| 빈 stream을 확인하는 대기 루프 | 7.5% | 0.9% | 28.6% | 32.4% |
| 기능 모델의 gpu_memset | 2.4% | 0.0% | 6.9% | 6.6% |

| GPU 루프 안의 비중 | array | ALU | replay | filter 30k |
|---|---:|---:|---:|---:|
| DRAM 채널 tick 전체 | 34.2% | 3.7% | 24.6% | 4.4% |
| 클러스터 순회에서 CTA 잔량 조회 | 12.7% | 1.5% | 9.0% | 0.5% |
| 워프 스케줄러와 그 안에서 실행되는 명령 처리 | 1.8% | 43.1% | 6.6% | 45.9% |
| PC 히스토그램의 레인 순회 | 0.0% | 13.0% | 0.3% | 5.3% |
| SIMD 파이프라인에서 확인된 레인 데이터 복사 경로 | 0.0% | 9.6% | 0.1% | 4.9% |
| 레지스터 읽기 중재기 | 0.2% | 6.0% | 1.0% | 3.4% |
| 기존 최적화 대상 select_kernel | 2.0% | 2.1% | 4.9% | 2.8% |

이전 fetch 버전의 같은 프로파일에서 `select_kernel()`은 array·ALU·replay·filter GPU 루프의 47.5%·11.2%·39.0%·7.3%였다. CTA 변경 후에는 네 입력 모두 다른 경로가 더 크다. ALU·filter의 스케줄러 수치는 발행한 명령의 기능 실행과 계측 작업을 포함한다. filter의 두 반복에서 `issue_warp` 아래를 제외한 스케줄러 표본은 GPU 루프의 약 9%였다.

## 우선순위

### 전체 워크로드 실행 시간을 줄이는 순서

1. **동일 PTX의 리소스 정보 재사용.** replay와 filter는 각각 두 모듈을 다시 어셈블했고 두 입력의 PTX와 출력 해시도 같았다. CPU 28에 고정한 별도 replay ABBA 비교에서 A는 실제 어셈블러를 호출해 57.94·58.43초, B는 검증된 두 텍스트 출력을 재사용해 20.91·21.39초였다. 중앙값 58.185 → 21.150초로 **63.65% 단축**됐다. GPU 카운터 첫·끝 표본의 호스트 시간은 8.765 → 8.653초였다. 네 실행에서 커널별 사이클, 출력 4개, 추적과 카운터가 같았다. 이 실험은 준비된 항목 두 개가 모두 적중하는 임시 래퍼를 사용했다. 첫 실행의 비용과 filter의 적중 시 단축률은 별도다. 구현한다면 PTX 바이트, 실행한 도구의 식별자, 실제 SM 타깃과 인자를 키에 포함하고, 성공한 출력만 원자적으로 저장한다. 캐시 미스와 손상은 실제 도구 호출로 처리하고 기존 리소스 파서는 그대로 사용한다. [호출과 파서](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/cuda-sim/ptx_loader.cc#L346)
2. **큰 GPU 메모리 초기화를 블록 단위로 묶기.** `gpu_memset`은 기능 모델의 전역 메모리에 한 바이트씩 쓰고, `memory_space_impl`은 블록 내 다중 바이트 쓰기를 이미 지원한다. replay·filter에서 전체 CPU의 6.6~6.9%가 이 memset 스택에 있었다. 기존 fill 값, 비정렬 시작·끝, 페이지 경계, watchpoint의 호출 효과를 유지할 수 있는 경로부터 묶는 편이 작다. H2D/D2H도 별도로 측정하고 성능 모델의 복사 알림 및 NUMA 추적은 보존한다. [바이트 순회](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/cuda-sim/cuda-sim.cc#L580) · [블록 쓰기 및 watchpoint](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/cuda-sim/memory.cc#L57)
3. **빈 stream을 기다리는 스레드의 폴링 축소.** 한 논리 CPU에 묶은 현재 측정에서 replay의 전체 CPU cycles 중 21.1~21.7%p는 첫·마지막 `ptxas` 표본 사이에 시뮬레이터가 빈 stream을 확인하던 비용이었다. 이 시간대는 1번 개선과 겹친다. 조건변수로 대기하도록 바꿀 때는 enqueue, 종료 요청, 동기화, 진행 상황 점검, 커널 완료 뒤 메모리 트래픽을 비우는 구간을 함께 검증해야 한다. 두 스트림에 거의 동시에 들어온 커널의 발행 시점도 확인할 필요가 있다. [대기 루프](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpusim_entrypoint.cc#L195) · [작업 삽입](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/stream_manager.cc#L496)

별도 replay 캐시 적중 프로파일(1회, 6,347표본)에서 GPU 루프 41.21%, 빈 stream 폴링 31.05%, 기능 모델 memset 20.55%가 남았다. 폴링 CPU cycles의 70.7%가 memset 표본도 잡힌 100ms 구간에 있었다. 두 스레드가 같은 코어를 나눠 쓰므로, 범위가 작은 메모리 초기화를 먼저 줄이고 폴링의 잔여 비용을 다시 재는 순서로 권한다.

### 시뮬레이터 본체를 줄이는 순서

1. **CORE tick의 CTA 잔량을 한 번만 확인.** 발행 단계와 별도로 코어를 진행시키는 루프가 유휴 클러스터마다 `get_more_cta_left()`를 호출한다. 최대 108개 클러스터가 같은 128개 커널 슬롯을 반복 확인한다. 비중은 array에서 GPU 루프의 11.2~14.3%, replay에서 8.8~9.2%였다. 체크아웃 밖의 임시 빌드에서 해당 루프만 한 번 조회하도록 바꿨다. 별도 예열 없이 A/B/B/A/A/B 각 3회에서 array 중앙값은 **7.12 → 6.32초(−11.24%)**, 호스트 명령은 12.86% 감소했다. ALU는 **5.54 → 5.63초(+1.62%)**였고 명령 수는 1.86% 감소했다. 두 입력의 모든 실행에서 사이클·PC·요청 추적·주기 카운터가 같았다. 실제 적용 단계에서는 CTA 상한과 동시 stream·동적 자식 커널 등록 시점을 확인하고, 값의 수명은 한 CORE 순회로 제한한다. [잔량 조회](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gpu-sim.cc#L3347) · [이후 CTA 발행](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/gpu-sim.cc#L3393)
2. **PC 히스토그램 로거가 꺼진 경우 레인 순회 생략.** 기능 실행은 활성 레인마다 `checkExecutionStatusAndUpdate()`를 부르고, 이 함수 끝에서 다시 모든 활성 레인을 돌며 PC를 기록한다. 이번 설정은 로거가 없어 최종 기록 함수가 곧바로 반환한다. GPU 루프의 ALU 13.0%, filter 5.3%가 이 내부 반복에 걸렸다. 로거 존재 여부로 PC 기록 구간만 가드하면 다른 스레드 종료 처리 등을 유지할 수 있다. 로거가 켜진 경우 반복 사이의 활성 마스크 변화와 기존 카운트가 중요하다. `gpgpu_cflog_interval=0`도 visualizer 설정에 따라 로거가 존재할 수 있다. 임시 빌드에서 이 구간에만 가드를 둔 뒤 CPU 13에서 각 1회 예열 후 ABBA로 ALU를 측정했다. 중앙값 **5.575 → 4.825초(−13.45%)**, 호스트 명령은 16.34% 감소했다. 두 빌드 모두 11,267 GPU 사이클과 출력 6,144개, PC·메모리 추적과 카운터가 같았다. visualizer를 켜고 interval 0으로 실행한 별도 ALU는 양쪽 모두 4,561 GPU 사이클, 동일한 압축 해제 출력과 CFLog 972행을 기록했다. interval 200 조건은 양쪽 모두 기존 통계 코드의 assertion으로 중단돼 종료 출력을 검증할 수 없었다. [레인별 호출](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/abstract_hardware_model.cc#L1200) · [중첩 순회](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc#L7302) · [로거 유무 검사](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/stat-tool.cc#L153)
3. **빈 DRAM 뱅크의 스케줄링·명령 발행 탐색 생략.** array는 40채널 합계 4,058,680 channel-tick 중 실제 non-NOP 명령 발행이 68번이었다. GPU 루프의 34.2%가 DRAM 전체, 8.8%가 그 안의 FR-FCFS 스케줄러, 8.3%가 row·column 명령 시도였다. replay에서는 각각 24.6%, 5.8%, 5.8%였다. 기본 FR-FCFS에서 유입을 반영한 후 요청이 없으면 뱅크 스캔을 줄이고, 뱅크에 발행할 요청이 없으면 명령 탐색을 줄이는 순서가 적절하다. 읽기·쓰기 큐 모드 전환, CL/WL 지연 파이프라인, 열린 행, 타이밍 카운트, 반환 backpressure 및 NOP·전력 통계는 tick마다 진행해야 한다. [DRAM 스케줄러](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/dram_sched.cc#L207) · [뱅크별 발행 및 통계](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/dram.cc#L363)
4. **계산 커널의 레인 데이터 복사와 operand collector 중재 비용.** SIMD 큐 진입·결과 포트 전달에서 명령을 값으로 복사한다. 레인 데이터 복사가 관측된 경로만 ALU 9.6%, filter 4.9%다. 저장소 소유권을 옮기거나 재사용할 때 ready cycle, 결과 포트 정체, 레인별 콜백·주소와 재사용 시 초기화를 검증해야 한다. 레지스터 뱅크 읽기 중재는 현 설정에서 뱅크별 FIFO 맨 앞 요청 하나만 후보이고 동일 collector에 여러 뱅크가 동시에 grant될 수 있다. 대각선 탐색 본문만 ALU 5.1%, filter 2.8%다. 뱅크 순회로 단순화하기 전 write 우선권, grant 순서, sub-core 설정을 대조한다. [SIMD 큐](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc#L3673) · [중재기](../../AccelSim2-GIDS/gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc#L5579)

이번 분석의 임시 빌드·래퍼 결과는 각 후보를 단독으로 시험한 값이다. 각 후보의 A는 CTA 개선 버전이며 B는 표기된 변경 하나만 적용했다. 서로 더해 전체 향상률을 예측할 수 없다. 특히 filter의 30,000사이클 실행은 시작 비용의 비중이 크므로 전체 필터 워크로드에는 별도 측정이 필요하다. [후보별 A/B 경과 시간과 명령 수](../data/post_cta_probes_20261122.csv)
