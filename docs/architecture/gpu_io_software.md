# GPU가 스토리지 I/O를 발행하는 소프트웨어

2026-12-01 기준, Brown University의 Peipei Zhou 연구실에서 공개한 논문·저장소와 제1저자 Zhuoping Yang의 프로젝트 목록에서 GPU 커널이 직접 NVMe 명령을 발행하는 라이브러리로 확인한 것은 **AGILE**이다. 같은 연구실의 공개 후속 작업으로는 AGILE의 호스트 드라이버와 그래프·비동기 I/O 예제가 있다. 조사한 공개 목록에서는 두 번째 독립 라이브러리를 찾지 못했다. [연구실 논문 목록](https://peipeizhou-eecs.github.io/publication/) · [ARC Lab 저장소](https://github.com/arc-research-lab) · [제1저자의 GPU I/O 프로젝트](https://zhuopingyang.com/)

## AGILE에서 비교할 수 있는 동작

AGILE은 GPU 스레드가 읽기를 요청한 뒤 다른 연산을 진행하고, 나중에 완료를 기다릴 수 있는 CUDA 라이브러리다. HBM 소프트웨어 캐시의 조회·교체와 NVMe 큐 동작이 모두 GPU에서 실행된다. SC ’25 논문은 RTX 5000 Ada와 물리 NVMe SSD를 사용했다. 저자가 보고한 최대 개선폭은 계산과 I/O 비율을 바꾼 실험에서 동기 실행 대비 1.88배, DLRM에서는 BaM 대비 1.75배다. 그래프의 3.12배는 캐시 API 오버헤드의 최대 감소폭이다. 각 수치의 분모와 측정 구간이 다르다. [SC ’25 논문](https://doi.org/10.1145/3712285.3759778)

| 연구 질문 | 공개 구현과 대조군 |
| --- | --- |
| 같은 계산을 수행할 때 I/O와 얼마나 겹치는가? | `demo/examples/ctc`에 동기·비동기 커널이 함께 있다. 같은 블록 읽기와 계산량에서 기다리는 위치를 바꿔 비교할 수 있다. [CTC 커널](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/demo/examples/ctc/src/main.cu) |
| 그래프에서 HBM 캐시 조회 비용이 얼마나 드는가? | 최신 호스트 API 예제에는 BFS와 PageRank 각각에 AGILE, BaM, GPU 메모리 버전이 있다. SC ’25의 SpMV 재현 스크립트는 PageRank 계열 커널을 1회 반복한다. [그래프 예제](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d/demo/examples) · [SpMV 실행 조건](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/experiments/run_spmv.sh) |
| 추천 모델에서도 중첩 효과가 유지되는가? | 논문용 `benchmarks/`에 Criteo DLRM 동기·비동기·프로파일링 코드가 있고 `baseline/benchmarks/`에 BaM 비교 구현이 있다. 이 디렉터리의 벤치마크는 구형 호스트 API를 사용한다고 저자들이 명시했다. [논문용 코드와 호환성 안내](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d/benchmarks) · [BaM 대조군](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d/baseline/benchmarks) |
| 저장장치 자체의 처리량은 얼마인가? | 무작위 읽기·쓰기 실험은 별도 마이크로벤치마크다. GPU-init-Storage-sim의 기존 보정 자료는 이 실험의 4 KiB, SSD 1·2·3개 처리량을 참조한다. [실험 스크립트](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d/experiments) · [GPU-init-Storage-sim 보정 범위](../../AccelSim2-GIDS/gids/docs/stage1_research_calibration.md) |

## 버전과 GPU-init-Storage-sim 호환 범위

논문 재현물은 Zenodo **v1**의 `AGILE-main.zip`이다. 다운로드한 ZIP의 MD5는 기록과 같은 `44fd652bf9f1825c8b5817e11e42e7da`이며, ZIP 주석의 Git 커밋은 `2b9e27c9b82dbfa93b926763b9124a4c1dc89de3`이다. Zenodo 메타데이터는 CC BY 4.0을 표시하고, ZIP 안의 `AGILE-main/LICENSE`는 PolyForm Noncommercial 1.0.0을 명시한다. 이후 GitHub 코드의 확인 시점은 `c644255b45f345fcd3c178159ab277ece2cb1d3d`이며 등록된 Git 태그는 없었다. 이 커밋의 루트 소스 라이선스는 **PolyForm Noncommercial 1.0.0**이다. [Zenodo v1](https://zenodo.org/records/17260393) · [논문 아티팩트 커밋](https://github.com/arc-research-lab/AGILE/commit/2b9e27c9b82dbfa93b926763b9124a4c1dc89de3) · [후속 커밋](https://github.com/arc-research-lab/AGILE/commit/c644255b45f345fcd3c178159ab277ece2cb1d3d) · [태그](https://github.com/arc-research-lab/AGILE/tags) · [소스 라이선스](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/LICENSE)

AGILE 원본은 GPU BAR1과 물리 SSD에 맞춰 장치·큐·버퍼를 준비한다. GPU-init-Storage-sim의 `page_read`는 이 호스트 초기화를 시뮬레이션 주소 등록으로 대체한다. GPU에서는 위 커밋의 CLOCK 캐시, 배열 접근, 프리페치와 완료 폴링 코드를 실행한다. 같은 페이지를 읽는 BaM과 요청 수, 캐시 재사용, 커널 사이클을 비교할 수 있다. 공통 실행기의 워크로드는 `page_read`다. 별도 논문 비교 실험으로 저자의 BFS·SpMV 커널과 DLRM 임베딩 파이프라인을 축소 실행했다. [논문 수치와 시뮬레이터 비교](../validation/agile_sc25_20261201/README.ko.md) [AGILE 호스트 초기화](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/demo/examples/bfs-agile/src/main.cu) · [시뮬레이터용 커널](../../gpu_emulator/agile/page_read.cu) · [NVMe 전송 연결](../../gpu_emulator/agile/sim_transport.cpp) · [실행·검증 범위](../getting-started/README.md#bam-and-agile)

### GPU-init-Storage-sim에서 확인한 실행 결과

2026-12-01에 같은 A100 40채널 GPU 설정, Optane 프로필, 900 ns fetch와 1,700 ns completion 설정으로 실행했다. 한 응용 워프가 4 KiB 페이지 2개를 4슬롯 캐시로 두 번 읽었다. 각 행에서 64비트 값 128개가 모두 기대값과 일치했다. [공통 설정](../../AccelSim2-GIDS/gids/configs/io_software/page_read.json) · [선행 읽기 설정](../../AccelSim2-GIDS/gids/configs/io_software/agile_prefetch.json)

| 소프트웨어 | 첫 패스 사이클 | 두 번째 패스 사이클 | NVMe 읽기 건수, 첫 패스 / 두 번째 패스 |
| --- | ---: | ---: | ---: |
| BaM | 176,112 | 9,562 | 4 / 0 |
| AGILE | 104,050 | 8,570 | 2 / 0 |
| AGILE, 1페이지 선행 읽기 | 87,409 | 9,556 | 2 / 0 |

BaM의 첫 패스에서는 4 KiB 데이터 읽기 2건에 512 B 순서 보장용 읽기 2건이 추가됐다. 캐시를 1슬롯으로 줄여 3페이지를 순회하면 두 번째 패스에도 BaM에서 6건, AGILE에서 3건의 읽기가 발생했고 양쪽 모두 192개 값을 검증했다. 별도 실험에서 SSD 지연을 90 µs로 늘리자 AGILE의 큐당 최대 동시 요청은 일반 읽기 1건, 선행 읽기 2건이었다. [캐시 교체 설정](../../AccelSim2-GIDS/gids/configs/io_software/page_read_eviction.json)

GPU 주소 변환을 `full`로 켜고 A100 TLB 프로필을 적용한 실행도 두 모드 모두 통과했다. 이 작은 입력에서 실제로 접근한 GPU VM 페이지는 BaM이 2개, AGILE이 1개다. TLB 용량 효과를 보려면 접근 범위를 늘려야 한다. GPU의 캐시 메타데이터 접근, 큐 처리, 응용 데이터 접근이 모두 카운터에 포함되고 SSD의 DMA는 별도 경로를 사용한다. [주소 변환 프로필](../../AccelSim2-GIDS/gids/configs/vm/ampere_a100.vm.config) · [실행 명령](../getting-started/README.md#bam-and-agile)

## 다른 연구팀의 파일 단위 접근

**GeminiFS**는 GPU 코드가 호스트 파일 시스템에서 관리하는 파일을 NVMe로 직접 접근하는 FAST ’25 연구다. 이 설계를 계승한 **xPU-IO의 Tutti**는 LLM KV 캐시를 대상으로 한다. CPU가 요청 묶음마다 I/O 커널을 실행하면 GPU 스레드가 LBA를 구하고 SQ 엔트리를 작성한 뒤 완료를 회수한다. 응용 커널 안에서 임의의 시점에 읽기를 발행하는 AGILE과 비교할 때에는 이 배치 커널 실행 시간도 측정 경계에 포함해야 한다. Tutti의 공개 태그 `V0.2.0`과 루트 Apache-2.0 라이선스를 확인했다. [GeminiFS 논문](https://www.usenix.org/conference/fast25/presentation/qiu) · [Tutti 릴리스 코드](https://github.com/xPU-IO/Tutti/tree/V0.2.0) · [Tutti 라이선스](https://github.com/xPU-IO/Tutti/blob/V0.2.0/LICENSE)
