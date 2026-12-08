# A100에서 메모리에 올려 실행한 workload 성능 (2026-10-14)

현재 framework workload **31개 case / 47개 port variant**에 대해, 같은 CUDA 커널의 GPU 메모리 직접 접근과 원래 framework 라이브러리 실행을 별도로 측정했다. 비교 대상인 BaM+emulator도 같은 A100에서 다시 측정했다. 전체 simulator validation은 이번 실행에 포함하지 않았다.

같은 고정 입력과 port binary를 사용한 후속 [SSD bandwidth·IOPS 2·4·8배 측정](a100_ssd_scaling_20261014.md)은 기존 emulator 구현과 PCIe 방식을 유지하며 지연시간을 고정한다.

## 측정 결과

Port는 **47개 variant × 2모드 × 3개 프로세스 × 6 passes = 1,692 passes 전부 PASS**다. 47개 variant의 warm BaM/direct 시간 배율은 중앙값 **1.88×**, 범위 **0.99–145.63×**다. Cold BaM/direct warm 배율의 중앙값은 **5.63×**다. 이는 각 variant 배율의 동등 가중 중앙값이며, 전체 workload를 합친 처리량 배율이 아니다.

| Port variant | GPU 메모리 direct warm (µs) | BaM warm (µs) | BaM cold (µs) | warm BaM/direct |
| --- | ---: | ---: | ---: | ---: |
| 01 refine | 17.408 | 34.816 | 306.176 | 2.00× |
| 02 IVF-Flat | 112.640 | 309.248 | 665.600 | 2.75× |
| 05 join + gather | 58.368 | 80.896 | 679.936 | 1.39× |
| 13 string match | 38.912 | 670.720 | 757.760 | 17.24× |
| 15 BFS | 1,372.160 | 1,358.850 | 1,382.400 | 0.99× |
| 19 scaler | 36.864 | 458.752 | 721.920 | 12.44× |
| 24 resize + normalize | 12.288 | 53.248 | 140.288 | 4.33× |
| 28 triangle count | 281.600 | 30,994.400 | 31,088.600 | 110.07× |
| 28 Jaccard | 100.352 | 14,614.500 | 14,677.000 | 145.63× |

Direct의 프로세스별 warm median 중 max/min은 47개 variant의 중앙값이 **1.032×**다. 짧은 작업에서는 이보다 큰 변동도 있어 전체 표에 실행 간 범위를 함께 넣었다. BFS처럼 1에 가까운 배율은 측정 구간의 host 제어 비용과 변동도 고려해야 하며, 0.99×를 BaM이 메모리 직접 접근보다 빠르다는 일반적인 결과로 해석하지 않는다.

전체 47개 배율 그림: [PNG](data/memory_resident_20261014/port_warm_ratios.png), [SVG](data/memory_resident_20261014/port_warm_ratios.svg). 가로선은 프로세스별 배율의 min–max이며 신뢰구간은 아니다. 분석 명령에 `--plot`을 붙이면 matplotlib로 재생성한다.

Native도 **31개 case × 3회 = 93개 실행 전부 PASS**다. 중복된 engine 기록을 제외하면 **70개 GPU API timing**과 **1개 pandas CPU 기준값**이 있다. GPU API 중 64개는 GPU에 입력/구조를 준비한 뒤 측정했고, 나머지 6개는 host 입력·전송·파일 처리 등을 포함한다. 아래는 대표 API의 실제 측정값이며, port와 알고리즘·측정 범위가 다른 경우가 있어 port 대비 속도 배율로 바꾸지 않았다.

| Native API | 대표 시간 (ms) | 3회 실행 median의 min–max (ms) | 입력/실행 범위 |
| --- | ---: | ---: | --- |
| 01 cuVS refine | 0.68858 | 0.66427–1.28350 | GPU 입력 상주 |
| 05 cuDF merge | 3.04629 | 2.25000–3.58163 | GPU 입력 상주, DataFrame API |
| 08 cuVS brute-force kNN | 0.36847 | 0.25250–0.42449 | GPU 입력 상주 |
| 11 Faiss IVF-PQ search | 0.15625 | 0.14215–0.16256 | GPU index, host query/결과 전송 포함 |
| 15 cuGraph BFS | 4.82507 | 4.70602–4.83591 | GPU graph 준비 후 API |
| 22 Polars GPU | 61.48923 | 58.55416–62.35835 | host 입력/결과, query 실행 |
| 22 Dask cuDF | 831.80194 | 821.78428–889.66441 | GPU 1 worker에 persist, scheduler 포함 |
| 22 Spark RAPIDS | 1,870.55212 | 442.80157–2,164.23503 | 파일 scan, SQL, GPU, collect |
| 24 DALI | 0.69469 | 0.55713–0.88563 | host 이미지 H2D + pipeline |
| 31 nvCOMP CRC32 | 0.02967 | 0.02927–0.03346 | GPU 입력 상주 |

71개 native timing의 실행 간 max/min 배율 중앙값은 **1.164×**다. Spark는 특히 **4.89×** 범위로 변동했으므로 단일 숫자만으로 안정적인 처리량을 주장하지 않는다. 이 측정만으로 변동 원인을 분리하지는 않았다.

## 결과를 읽는 방법

| 경로 | 실제 실행 | 입력 위치와 측정 범위 |
| --- | --- | --- |
| **Port direct** | A100에서 현재 port의 CUDA 커널 실행 | storage 입력을 미리 일반 device 배열에 복사. `Direct<T>`로 읽으며 BaM 및 emulator를 시작하지 않음 |
| **Port BaM+emulator** | A100에서 같은 port의 BaM 접근 코드와 SSD emulator 실행 | BaM page cache와 emulated NVMe를 거침. 첫 pass는 cold, 이후 pass는 warm |
| **Native framework** | A100에서 cuVS, cuDF, cuGraph, cuML, cuSpatial, nvCOMP, Faiss, DALI, query engine 실행 | 원래 라이브러리 API의 시간. 대부분 GPU 입력을 준비한 뒤 실행하나 일부는 host 입력/전송/파일 읽기가 포함됨 |

`direct`와 `native`는 모두 **실제 A100 실행 결과**다. `direct`는 같은 port에서 저장장치 접근 경로를 제거했을 때의 기준값이고, `native`는 원래 라이브러리의 성능이다. GPU device 메모리에 올린 데이터도 L1/L2 cache에서 서비스될 수 있으므로 `direct` 시간을 순수 HBM 대역폭 측정으로 해석하지 않는다.

**전체 수치:** [port 47개와 native API 전체 표](data/memory_resident_20261014/TABLES.ko.md). 분석용 파일:

- [port_comparison.csv](data/memory_resident_20261014/port_comparison.csv): direct first/warm, BaM cold/warm, 각 반복, 실행 간 범위, 배율, 입력 크기/hash.
- [native_timings.csv](data/memory_resident_20261014/native_timings.csv): API별 원래 framework 시간, 측정 범위, clock, warmup/반복 횟수, 실행 간 범위.
- [native_phases.csv](data/memory_resident_20261014/native_phases.csv): input load, H2D, 첫 호출, graph/index build, D2H 등 runner가 별도로 기록한 단계. 반복 API 시간과 합쳐 평균내지 않는다.
- [summary.json](data/memory_resident_20261014/summary.json): 집계 수치. [manifest.json](data/memory_resident_20261014/manifest.json): 각 명령, 실행 시각, GPU 점유/clock 확인, binary provenance.

## 측정 조건

- A100 80GB PCIe, 물리 GPU 2, 108 SM, driver 550.54.14. GPU 설정은 변경하지 않는다. 각 port 프로세스 전후에 다른 compute process가 없는지 검사한다. Native는 case별 container를 순서대로 실행하며 같은 GPU UUID를 사용한다.
- Port는 동일한 sm_80 binary, `no_stats.patch`로 BaM range 통계용 atomic을 끈다. binary SHA-256은 `8d3d2484a7f67a7f452c8965d348395dde6577327d452788785fe322f5dec299`. 실제 접근 경로의 atomic은 남는다.
- 입력 fixture와 workload 알고리즘은 기존 것을 유지한다. Port는 3개 독립 프로세스 × 6 passes: 각 프로세스 pass 1–5의 median을 구한 뒤 3개 median의 median을 대표값으로 쓴다. 첫 pass는 별도 저장한다. 모든 pass의 출력을 CPU reference와 검증한다.
- `block=128`, `grid-sms=106`, max grid cap=424 blocks를 두 port 모드에 동일하게 적용한다. `grid-sms`는 **grid 크기 상한**이며 GPU를 106 SM으로 제한하는 옵션이 아니다. Direct는 emulator가 없어 전체 108 SM에서 실행 가능하고, BaM은 emulator에 2 SM을 사용한다.
- BaM: Optane profile, page 4 KiB, cache 64 MiB, 16 queues, queue depth 1024, emulator 2 SM. 반복 간 순서를 direct→BaM, BaM→direct, direct→BaM으로 바꾼다.
- Port 시간은 workload stream의 `cudaEvent` 쌍으로 측정한다. 실행 전 setup/H2D와 pass 결과 저장은 구간 밖이다. `w->run()` 안의 reset, 제어용 복사, kernel launch 사이 host 공백은 포함되므로 **kernel 실행 시간의 합과는 다르다**. 예를 들어 PageRank는 매 pass의 초기 rank H2D, BFS/CC는 반복 종료 여부를 확인하는 작은 D2H가 구간 안에 있다. 입력 graph/배열을 올리는 setup H2D와 구분한다.
- Native는 case별 독립 실행 3회, 각 API는 기본 3 warmup + 20회 반복 후 median. 대표값은 독립 실행 median 3개의 median이다. 대부분 동기화 전후 host wall time이며 Python, allocation, launch와 API 내부 synchronization을 포함한다. Faiss/DALI/Dask/Spark는 API 또는 collect가 완료되는 시점을 사용한다. CSV에 runner의 clock 표기와 반복 수를 저장하며, 이 값들을 CUDA kernel event 시간으로 해석하지 않는다.
- Native framework는 기존 lock의 환경을 사용한다. glibc 호환성 때문에 전용 container에서 실행하며 `--pid=host`로 GPU context의 PID 확인을 맞춘다. Case 22의 Dask는 **한 A100, 한 worker**다. 기존 config/API 설명에 남은 2-GPU 문구보다 명령의 `--dask-gpus 0`과 실제 worker 기록을 따른다.
- Native가 export하는 derived 파일은 독립 사본에 저장한다. Port 입력과 기존 case별 `result.json`, 기존 simulator 결과는 덮어쓰지 않는다.

## Native에서 전송/입력이 포함되는 경우

| Case / API | 포함되는 비용 | 분류 |
| --- | --- | --- |
| 11 Faiss IVF-PQ search | index는 GPU 상주. NumPy query H2D와 결과 D2H 포함 | `gpu_index_host_queries` |
| 14 `read_csv_buffer` | host BytesIO에서 GPU로 복사한 뒤 parse | `host_memory_input` |
| 14 `read_csv_file` | 방금 쓴 파일의 OS page-cache read, H2D, parse | `host_file_page_cache` |
| 22 Polars GPU | host LazyFrame의 GPU 전송, IR 변환, 실행, host 결과 | `host_memory_input` |
| 22 Dask cuDF | worker GPU에 persist한 입력. graph/scheduling/compute/결과 회수 | `gpu_resident_distributed_api` |
| 22 Spark RAPIDS | SQL planning, OS page-cache Parquet scan, GPU 연산, collect | `host_file_page_cache` |
| 22 pandas | CPU reference | `cpu_reference` — GPU 성능에서 제외 |
| 24 DALI | host external_source H2D, resize, normalize, pipeline 비용 | `host_memory_input` |
| 나머지 API | GPU 입력/graph/index 준비 후 API 호출; 내부 allocation/launch/sync 포함 | `gpu_resident_api` |

위 구간들은 전부 실제 실행한 시간이다. 다만 파일 입력이 들어간 native 행을 GPU 메모리 상주 성능으로 합산하지 않는다. GPU 메모리 직접 접근의 통일된 기준값은 47개 variant 모두에 존재하는 `direct`다.

Native와 port의 연산 범위가 다른 경우도 있다. 예를 들어 03 CAGRA는 port에서 graph-search proxy, 07·23 codec은 공개 LZ4/Snappy 구현, 17 Louvain은 level 0만, 19 PCA는 covariance만, 20 UMAP은 kNN graph만 실행한다. 22는 query engine 전체와 port operator가 다르고, 25는 native의 학습과 port의 list construction 범위가 다르다. 따라서 **BaM/direct 배율만 같은 알고리즘의 비교로 제공**하고 native/port 배율은 일괄 산출하지 않는다. 세부 범위: [workload 목록](../../benchmarks/PROGRESS.md).

입력은 기존 **정확성 확인용 작은 fixture**다. 이 표는 해당 입력과 launch 조건의 성능이며, 대규모 production workload의 처리량을 대표하지 않는다. 독립 실행의 min–max를 함께 기록한 이유도 작은 작업에서 host/launch 영향이 커지기 때문이다.

## 재현과 원자료

A100 host의 repository root에서, 기존 환경과 inputs를 준비한 뒤 실행한다. 매번 새로운 run 이름을 사용한다.

```bash
A100_GPU=2 gpu_emulator/a100/host.sh env \
  UBENCH_ARCH=80 BUILD_DIR="$PWD/benchmarks/build_memory_20261014" \
  UBENCH_BAM_PATCHES="bam_emu/patches/bam_ptr_page_state_index.patch bam_emu/patches/cq_poll_null_outputs.patch bam_emu/patches/flush_skip_unused_slots.patch bam_emu/patches/experiments/no_stats.patch" \
  bash benchmarks/bam/build.sh ubench

A100_GPU=2 gpu_emulator/a100/host.sh python3 gpu_emulator/a100/run_memory_resident.py \
  --gpu 2 --run memory_resident_YYYYMMDD \
  --binary benchmarks/build_memory_20261014/ubench/bam_workloads

python3 gpu_emulator/a100/analyze_memory_resident.py \
  gpu_emulator/results/memory_resident_YYYYMMDD/snapshot
```

- 수집 runner: [run_memory_resident.py](../a100/run_memory_resident.py). 분석: [analyze_memory_resident.py](../a100/analyze_memory_resident.py).
- 보관 snapshot: [data/memory_resident_20261014](data/memory_resident_20261014/). `port/r1..r3`와 `native/r1..r3`의 JSON은 pass/sample 원수치와 정확성 검사를 포함한다.
- A100 raw logs/bundles: `./gpu_emulator/results/memory_resident_20261014/`, `./benchmarks/results/*/ubench/*_memory_resident_20261014_port_r*/`.
- Native 사본: `~/gids-a100/native/memory_resident_20261014_native_r{1,2,3}/benchmarks/`; logs: `gpu_emulator/results/memory_resident_20261014_native_r{1,2,3}/`.
- Hash 검사: build 당시 workload source와 binary, 고정 port 입력의 [inputs.json](data/memory_resident_20261014/inputs.json), native runner의 [source_hashes.json](data/memory_resident_20261014/source_hashes.json). 원격 checkout revision과 작업 중 runner 변경은 manifest에 따로 기록한다. 실행한 wrapper/collector 소스는 snapshot의 `execution_sources/`에도 보관한다.
- 결과 집계 검사: `python3 -m unittest discover -s gpu_emulator/a100 -p test_analyze_memory_resident.py -v`. 서로 다른 입력/실패/누락/중복을 허용하지 않고, first pass가 warm median에 섞이지 않는지 확인한다.
