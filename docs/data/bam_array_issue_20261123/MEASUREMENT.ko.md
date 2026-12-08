# GPU 2와 GPU-init-Storage-sim의 BaM 요청 추적 기준

## 같은 입력 확인

`array`는 64개 CTA에 각각 64개 스레드를 띄운다. 4,096개 스레드가 각자 호스트에서 받은 인덱스 하나로 8바이트 원소를 조회한다. 1 MiB 배열에는 4 KiB 페이지가 256개 있다. 워프 안에서 같은 페이지를 찾는 레인을 한 그룹으로 세면 3,847그룹이다. GPU 2의 호스트 배열과 GPU-init-Storage-sim에서 H2D 직전에 읽은 32,768바이트의 SHA-256이 일치한다. [입력 검사](input.json)

BaM은 같은 페이지를 요청한 워프들을 하나의 fill에 합칠 수 있다. 이 실험에서는 원래 배열의 256페이지가 모두 4 KiB 읽기로 관측됐다. 코드에는 페이지를 들여온 후 완료 순서를 보장하기 위한 보조 512 B 읽기도 있다. 애플리케이션은 읽은 값을 지역 포인터 계산에만 사용하므로 컴파일러가 최종 데이터 load를 제거한다. `array`의 검증 분모는 원본 인덱스, primary 페이지의 LBA, 명령 길이, 큐·CID·CQ phase, 완료 수와 바이트다. `reduction`·`scan`에서는 출력 합도 비교했다. [BaM array 원본](../../../third_party/bam/benchmarks/array/main.cu) · [페이지 채움과 보조 읽기](../../../third_party/bam/include/page_cache.h)

## 발행자와 컨트롤러의 경계

- **발행 워프**는 해당 큐의 SQ ticket을 획득한 레인이 속한 워프다. 한 워프가 만든 SQ 엔트리를 다른 워프가 tail doorbell로 공개할 수 있다. SQ ticket, SQ tail, controller fetch, CQ post를 controller·queue·ticket으로 조인한다. 큐 번호는 `1 + %smid % 16`이며 컨트롤러까지 구분해 사용 큐를 센다.
- **워프 내 발행 간격**은 한 워프에서 서로 다른 동적 발행 시각 사이의 간격이다. 단일 명령에서 여러 레인이 함께 ticket을 얻은 경우는 한 시각이다. 한 번만 요청한 워프에는 간격 표본이 없다. GPU 상세 계측은 SQ enqueue 안에서 ticket atomic 직전과 doorbell 직후의 전역 타이머를 읽는다. 시뮬레이터는 ticket atomic과 doorbell에 대응하는 PTX 명령의 발행을 기록한다. GPU 전역 타이머의 정밀도와 계측 명령 자체가 이 비교에 영향을 준다.
- **컨트롤러 관측 창**은 모든 SSD 중 첫 fetch부터 마지막 CQ post까지다. 각 명령의 `[fetch, post)` 구간을 합쳐 미완료 명령이 하나 이상 있던 벽시계 시간을 구하고, 나머지를 미완료 0개 시간으로 집계했다. 후자에는 다음 요청을 만들거나 공개하는 시간, 이미 공개한 큐를 서비스 워프가 방문할 때까지의 시간 등이 들어갈 수 있다. 전자의 내부에서도 GPU 작업이 겹친다. 명령당 fetch→post 평균과 구간의 합집합은 분모가 다르다. [집계 코드](intervals.py)
- **큐 서비스 지연**은 측정 경계에 따라 SQ 공개→fetch, fetch→서비스 모델의 완료 예정 시각, 예정 시각→CQ post로 나뉜다. GPU 상주 에뮬레이터의 완료 게시에는 서비스 워프 스케줄링도 포함된다. SSD 개수는 동일한 A100에서 에뮬레이트한 컨트롤러 개수다.

## 관측이 실행에 미치는 영향

타이밍 기준은 CUPTI가 기록한 응용 커널 구간이다. 여러 커널이 있는 비교에서는 동일한 커널 목록과 시간 범위를 사용한다. GPU2 emulator는 같은 GPU에서 동시에 실행한다. GPU-init-Storage-sim은 simhost에서 GPU 없이 실행하고 코어 1.41 GHz 기준으로 사이클을 시간으로 환산한다. 원시 반복·예열·이상치 제외 결과는 별도로 보존한다. 명령 링은 커널 종료 후 읽으므로 원본 GPU 커널의 SASS를 유지한다. SQ 상세 추적은 레지스터 수를 늘리므로 발행 원인의 보조 관측에 사용한다.

`find_slot()`은 후보 슬롯을 검사할 때마다 `page_ticket`을 한 번 증가시킨다. 완료 수로 나눈 값은 fill당 후보 검사 수다. 첫 후보에서 성공해도 1회다. 실측은 원래 카운터를 호스트에서 읽고, 시뮬레이터 기준값은 원본 실행의 해당 PTX atomic에 참여한 스레드 수로 계산한다. 진단용 호스트 사전 복사는 커널 이전 캐시 상태를 바꿀 수 있다. 사전·사후 복사한 별도 시뮬레이션에서는 자체 PTX 실행 횟수와 카운터 차이가 일치했다. GPU 실측에서도 종료 후에만 카운터를 읽는 대조군을 별도로 뒀다. [카운터 교차 확인](slot_counter_crosscheck.csv)

## 워프 내부 atomic 반환 순서

CUDA는 같은 워프의 여러 레인이 같은 전역 주소를 갱신할 때 각 atomic이 수행된다고 규정하며, 어느 레인이 먼저 호출 결과를 받는지는 구현에 맡긴다. 이 실험에서 lane 순서를 검증한 조건은 GPU 2의 A100, GPU scope의 relaxed `fetch_add`, 32·64비트 부호 없는 정수다. 여러 워프가 경쟁하면 다른 워프에서 받은 값이 한 워프의 ticket 사이에 들어갈 수 있다. [CUDA 12.3.2 SIMT Architecture](https://docs.nvidia.com/cuda/archive/12.3.2/cuda-c-programming-guide/index.html#simt-architecture-notes) · [물리 GPU 독립 검사](native/atomic/verification.json)
