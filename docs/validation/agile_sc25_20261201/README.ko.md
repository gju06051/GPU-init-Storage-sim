# AGILE SC ’25의 BaM 대비 성능과 GPU-init-Storage-sim 비교

**판정.** GPU-init-Storage-sim에서 DLRM 배치 16의 비동기 AGILE은 BaM보다 1.45배 빨랐다(논문 1.75배). 같은 배치의 동기 AGILE은 0.27배로 논문 1.30배와 방향이 반대였다. BFS·SpMV 네 조건에서는 모두 AGILE이 빨랐고, Kronecker SpMV의 전체 개선폭은 논문 약 2.99배와 시뮬레이터 1.53배로 갈렸다. 현재 결과는 소프트웨어 설계를 비교할 기준선으로 사용할 수 있으며, 논문 하드웨어에서 기대할 배속을 예측하려면 동일 입력으로 실기기 교차검증이 필요하다.

![논문과 축소 시뮬레이션의 BaM 대비 속도 향상](comparison.png)

## 비교 방법

저자 공개본에서 **Figure 8**은 각 배치의 BaM 추론 시간 / AGILE 추론 시간으로 읽었다. **Figure 11**은 각 그래프의 native GPU 실행시간이 1인 로그축 누적 막대다. 막대 경계를 시간으로 환산한 뒤 전체시간과 각 구간을 따로 나눴다. DLRM의 1.75배는 Config-1, 배치 16에서의 비동기 종단간 결과다. Fig. 11의 SpMV-K 캐시 비용 감소는 그림과 §4.5에서 약 3.17배이고 초록에는 3.12배로 적혀 있다. [저자 공개본 Fig. 8](https://zhuopingyang.com/pdf/SC25_AGILE.pdf#page=9) · [Fig. 11](https://zhuopingyang.com/pdf/SC25_AGILE.pdf#page=10) · [판독 좌표와 정밀도](paper_method.md)

GPU-init-Storage-sim의 GPU는 A100 80 GB PCIe, SSD는 Optane 프로필이다. 논문의 장비는 RTX 5000 Ada와 물리 NVMe SSD다. 시뮬레이터는 모델 파라미터를 이 논문의 배율에 맞춰 조정하지 않고 실행했다. 큐 하나, 깊이 64, 4 KiB 데이터 페이지, 명령 fetch 900 ns, completion 게시 1,700 ns를 썼다. 그래프와 용량 대조실험은 기본 SSD 지연 모델 `max`, DLRM은 `sum`을 썼으며 같은 비교쌍에서는 설정을 고정했다. 실험 시 저장소 기준 커밋은 `5954866f`이며, 현재 작업 트리의 AGILE 어댑터와 실험 코드를 사용했다. 모든 본 비교의 시뮬레이터 라이브러리 SHA-256은 `8764df6866779c5e99845a951e52536e8c7f6ea651a8c966a5ced7bacd9c9986`이다. 공식 논문의 DLRM 기본값은 128 큐·깊이 256·2 GB 캐시다. [논문 §4.1·4.4](https://zhuopingyang.com/pdf/SC25_AGILE.pdf#page=8)

## 그래프

저자가 공개한 CUDA BFS와 1회 PageRank/SpMV 커널을 사용했다. 측정한 BaM·AGILE 응용 커널의 소스는 논문 당시 아카이브와 현재 고정 커밋에서 동일하다. HBM 직접 접근 대조군은 후속 공개 버전의 GPU 예제를 사용했다. AGILE이 지정한 GAPBS 커밋의 생성기에 동일한 scale 7, edge factor 8을 주어 128개 정점의 Kronecker(K, 1,170개 CSR 항목)·Uniform(U, 1,924개 항목) 입력을 만들었다. 각 입력에 대해 HBM 직접 접근, BaM, AGILE을 모두 실행했다. BFS의 모든 정점 거리와 SpMV의 각 출력 및 norm을 독립 CPU 계산과 대조했다. 양쪽 모두 두 번째 패스의 NVMe 읽기는 0이었다. AGILE의 완료 큐는 그래프 커널마다 추가 CTA 하나가 폴링한다. 공개 아티팩트는 별도 스트림에 폴링 커널을 유지한다. 이 실험은 GPU 가상주소 변환을 끈 상태(`-vm_mode off`)에서 실행했다. [생성기 및 실행 코드](../../../scripts/experiments/agile_sc25/graph/README.md) · [논문 도형에서 읽은 원자료](paper_graph.tsv)

* **전체 배율** = BaM cold / AGILE cold. BFS는 전체 frontier를 순회하는 데 든 커널 사이클의 합이다.
* **캐시 구간 배율** = (BaM warm − native) / (AGILE warm − native). BaM과 AGILE에서 같은 그래프의 첫 native 실행시간을 차감했다.
* **I/O 구간 배율** = (BaM cold − BaM warm) / (AGILE cold − AGILE warm). 차분에는 큐 제출, 대기와 완료, 캐시 채우기, cold/warm 간 하드웨어 캐시 상태 차이가 들어갈 수 있다.

| 입력 | 전체, 논문 → GPU-init-Storage-sim | 캐시 구간, 논문 → GPU-init-Storage-sim | I/O 구간, 논문 → GPU-init-Storage-sim |
| --- | ---: | ---: | ---: |
| BFS-K | 1.85 → 1.31 | 1.91 → 1.27 | 1.89 → 1.85 |
| BFS-U | 1.32 → 1.51 | 2.29 → 1.34 | 1.15 → 2.14 |
| SpMV-K | 2.99 → 1.53 | 3.17 → 1.57 | 2.95 → 1.53 |
| SpMV-U | 1.13 → 1.50 | 2.10 → 1.36 | 1.05 → 1.75 |

네 조건 모두 AGILE이 빠르지만, 논문의 그래프별 격차는 재현되지 않았다. BFS는 논문에서 K의 이득이 U보다 크고 시뮬레이터에서는 U가 더 크다. SpMV 전체시간에서 논문의 K와 U는 약 2.99배와 1.13배로 갈리는데 축소 입력에서는 1.53배와 1.50배로 모인다. 이 실험에서 SpMV는 그래프당 데이터 페이지 4개, BFS는 2개만 읽는다. AGILE은 데이터 페이지만 읽었고 BaM은 각각 512 B의 순서 보장 읽기를 2건 추가했다. [사이클·요청 수와 계산 배율](graph_comparison.tsv)

**입력 크기 확인.** 같은 생성기·edge factor에서 정점만 512개(scale 9)로 늘려 SpMV를 다시 실행했다. U는 8,056개 CSR 항목·16페이지에서 1.25배(385,253 / 308,802사이클), K는 5,612개 항목·12페이지에서 1.56배(1,666,355 / 1,068,154사이클)였다. 두 입력 모두 warm 비교를 위해 16슬롯을 할당했다. U는 논문의 1.13배에 가까워졌고, K는 1.53배에서 1.56배로 조금 변했다. 크기를 네 배로 늘린 이 범위에서도 K의 2.99배를 설명할 수 없었다.

**실행 블록 크기 확인.** 같은 scale 9 SpMV-K에서 BaM 768스레드/블록, AGILE 1,024스레드/블록으로도 실행했다. 저자 스크립트의 AGILE `-bd 128`은 블록 개수 옵션이고, 실제 블록당 스레드 수는 `-td`의 기본값 1,024다. GPU-init-Storage-sim의 1,024스레드 버전에는 A100 레지스터 한도에 맞춰 CUDA `__launch_bounds__(1024)`를 지정했다. 이 조합의 cold 시간은 BaM 1,458,868사이클, AGILE 1,200,102사이클로 **1.22배**였고, 같은 제약으로 빌드한 AGILE에 32스레드를 주면 1,072,260사이클이었다. 512개 정점에서는 큰 블록을 쓴 양쪽 모두 응용 CTA가 하나에 그친다. 따라서 논문의 블록 크기만 적용해도 논문 배율을 복원하기 어렵다. [논문 재현 스크립트](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/experiments/run_spmv.sh) · [AGILE 실행 코드](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/benchmarks/graph-pr/main.cu)

메타데이터 처리 비용에 영향을 주는 구현 차이도 확인했다. GPU-init-Storage-sim 기본 BaM은 통계용 원자 연산을 끈다. 논문이 참조한 BaM에는 범위별 access·hit·miss·I/O 카운터가 있다. 다른 패치를 동일하게 유지하고 이 네 계측 위치를 복원하자 SpMV warm 사이클은 U에서 175,222 → 207,675(+18.5%), K에서 491,334 → 552,444(+12.4%)가 됐다. NVMe 요청 수와 바이트 수는 같았다. 이 변경만 적용해도 K의 전체 배율은 약 1.68배이며, 논문 판독치 2.99배와의 차이가 남는다. [논문의 BaM 커밋](https://github.com/ZaidQureshi/bam/blob/d20ef4ac5d4513a411422e41caf48562977504dc/include/page_cache.h)

AGILE도 논문 아카이브에서 현재 고정 커밋으로 넘어오면서 통계용 atomic의 기본 설정이 켜짐에서 꺼짐으로 바뀌었다. scale 7 SpMV-K에서 같은 소스로 AGILE 계측 on/off 버전을 다시 빌드해 비교했다. 양쪽 통계를 함께 켜자 AGILE warm 사이클은 320,292 → 322,346(+0.6%)이었고 양쪽의 SSD 요청 수와 출력은 그대로였다. 양쪽 통계를 끈 경우와 켠 경우를 비교하면 전체 배율은 1.53 → 1.68배, 캐시 구간만 보면 1.57 → 1.76배다. 논문의 실기기 바이너리에 사용한 실제 컴파일 설정은 확인할 수 없어, 이 값은 계측 유무의 영향을 보여주는 대조군으로 해석했다. [아카이브의 AGILE 빌드 기본값](https://github.com/arc-research-lab/AGILE/blob/2b9e27c9b82dbfa93b926763b9124a4c1dc89de3/include/agile_helper.h) · [현재 고정 커밋의 기본값](https://github.com/arc-research-lab/AGILE/blob/c644255b45f345fcd3c178159ab277ece2cb1d3d/include/agile_helper.h)

## DLRM

Fig. 8과 겹치는 배치 1·2·16에서, 26개 sparse ID와 FP32 1,024차원 임베딩을 읽었다. 원본 임베딩 평균·concatenation 커널을 실행하고 async에는 원본 prefetch 커널을 추가했다. 실험은 두 미니배치, 16행의 합성 임베딩 테이블, 32슬롯의 소프트웨어 캐시, dense 입력의 13→1,024 projection과 ReLU를 사용한다. 같은 배치에서 세 구현에 동일한 FP32 이미지와 ID를 공급했다. 동기 경로는 현재 배치에서 demand read를 하고 비동기 경로는 다음 배치의 요청을 먼저 제출한다. [구현과 검증 절차](../../../scripts/experiments/agile_sc25/dlrm/README.md) · [Fig. 8–10 수치](paper_dlrm.tsv)

GPU 시계로 첫 작업 직전부터 마지막 feature concatenation까지 측정했다. 배치 16에서도 테이블 크기를 고정했으므로 같은 ID를 여러 샘플이 재사용한다. 논문은 Criteo 1TB 데이터의 첫 3일을 사용해 어휘 집합을 만들고 전체 bottom/top cuBLAS MLP를 포함해 추론을 측정했다. 두 시간의 범위가 다르므로 배율의 근접성만으로 전체 추론의 시간 정확도를 보정할 수 없다.

| 배치 | Sync, 논문 → GPU-init-Storage-sim | Async, 논문 → GPU-init-Storage-sim | GPU-init-Storage-sim 사이클, BaM / sync / async |
| ---: | ---: | ---: | ---: |
| 1 | 1.26 → 1.02 | 1.46 → 1.80 | 1,172,201 / 1,143,947 / 652,939 |
| 2 | 1.25 → 0.75 | 1.46 → 1.72 | 1,191,317 / 1,593,134 / 692,418 |
| 16 | 1.30 → **0.27** | 1.75 → **1.45** | 1,270,897 / 4,736,804 / 873,820 |

배치 16에서 BaM과 AGILE async는 같은 4 KiB 데이터 페이지 16개를 읽었고 BaM은 512 B 순서 보장 읽기 8건을 더 발행했다. 큐에서 동시에 처리 중이던 최대 요청 수는 BaM 2건, AGILE async 4건이었다. 배치 1·2·16에서 비동기 실행은 모두 빨랐지만, 시뮬레이터의 이득은 1.80 → 1.72 → 1.45배로 줄었고 논문은 배치 16에서 최고점에 도달했다. [사이클·검증 출력 개수·NVMe 동시 요청 수](dlrm_comparison.tsv)

동기 실행은 배치 2와 16에서 논문과 방향까지 달랐다. 배치 16의 AGILE sync는 BaM보다 실행시간이 3.73배 길었다. sync와 async의 데이터 읽기는 모두 16건이고 전송량도 65,536 B였다. 같은 데이터량을 전송하면서 걸린 시간이 크게 달라졌으므로 NVMe 바이트 수만으로 이 격차를 설명할 수 없다. 세 모드 모두 배치 16에서 FP32 결과 65,536개가 CPU 계산과 일치했다.

## 캐시 용량 대조실험

Fig. 10에서는 작은 캐시에서 선행 요청이 아직 쓸 데이터를 축출해 async 이점이 사라진다. 공개 막대의 1 MB 지점은 sync 1.27배·async 0.95배, 64 MB 지점은 sync 1.31배·async 1.55배다. 이 메커니즘을 별도로 확인하기 위해 공통 페이지 읽기 커널에서 8페이지를 2회 순회하고, 선행 거리를 2페이지로 고정한 채 캐시 슬롯만 변경했다. [Fig. 10](https://zhuopingyang.com/pdf/SC25_AGILE.pdf#page=10) · [대조실험 코드](../../../scripts/experiments/agile_sc25/read_capacity.py)

| 4 KiB 캐시 슬롯 | AGILE demand / prefetch 배율 (BaM 기준) | AGILE demand / prefetch NVMe 읽기 건수 |
| ---: | ---: | ---: |
| 1 | 1.46 / 0.87 | 16 / 28 |
| 2 | 1.45 / 0.91 | 16 / 28 |
| 4 | 1.57 / 1.22 | 16 / 24 |
| 8 | 1.75 / 2.11 | 8 / 8 |

작은 캐시에서는 prefetch가 같은 페이지를 다시 가져오며 느려졌고, 전체 입력이 들어가는 8슬롯에서는 demand보다 빨라졌다. 이 대조실험의 최대 동시 NVMe 명령은 모든 행에서 1건이었다. 8슬롯의 2.11배는 단일 워프의 합성 접근 결과다. 논문 DLRM의 MB 단위 전환점이나 최대 동시 I/O를 예측하려면 실제 DLRM 접근열에서도 같은 실험을 해야 한다. [상세 사이클과 요청 수](capacity.tsv)

## 연구에 사용할 기준선

캐시 메타데이터 설계를 바꿀 때는 같은 그래프·바이너리 옵션·블록 크기에서 **warm − native 사이클**을 먼저 비교하고, warm NVMe 읽기가 0인지 확인할 수 있다. 이 차분에는 조회·원자 연산·분기와 GPU 메모리 동작도 들어간다. 현재 비교에서는 이 구간의 개선폭을 분리할 수 있었고 계측 옵션만으로 차이가 변하는 것도 확인했다.

논문 수치에 대한 정량 검증에는 같은 입력과 블록·큐 설정으로 **실기기와 GPU-init-Storage-sim에서 native, warm, cold 시간을 각각 측정**하는 단계가 남는다. 특히 SpMV-K의 격차는 정점 수, 통계 atomic, 블록 크기를 각각 바꾼 세 대조실험에서 남았다. 주소 변환 연구에서는 이 기준선의 `-vm_mode off`에서 출발해 같은 입력에 TLB와 페이지 워크를 켰을 때의 변화량을 별도로 측정하는 것이 적절하다.

## 재실행

저장소 루트에서 현재 GPU-init-Storage-sim 런타임과 BaM·AGILE 실험 바이너리를 빌드한다. AGILE 소스 체크아웃은 `c644255b45f345fcd3c178159ab277ece2cb1d3d`, GAPBS 체크아웃은 AGILE의 gitlink `b5e3e19c2845f22fb338f4a4bc4b1ccee861d026`을 사용한다. GAPBS에서 `make converter`를 실행한다. 각 설정의 로그와 바이너리·입력 해시는 실행 결과 디렉터리에 기록된다. [GPU-init-Storage-sim 빌드](../../getting-started/README.md#bam-and-agile) · [AGILE 소스](https://github.com/arc-research-lab/AGILE/tree/c644255b45f345fcd3c178159ab277ece2cb1d3d) · [GAPBS 소스](https://github.com/sbeamer/gapbs/tree/b5e3e19c2845f22fb338f4a4bc4b1ccee861d026)

```bash
exp=scripts/experiments/agile_sc25
out=results/agile_sc25_repeat
runtime=AccelSim2-GIDS/gpu-simulator/build/release/gpgpu-sim
agile=/path/to/AGILE
gapbs=/path/to/gapbs

python3 "$exp/graph/prepare_gap.py" --gapbs "$gapbs" --out "$out/graph"
for kind in spmv bfs; do
  python3 "$exp/graph/run.py" --agile "$agile" --sim "$runtime" --out "$out/graph" \
    --kind "$kind" --tag "release_$kind"
done
python3 "$exp/dlrm/run.py" --source "$agile" --runtime "$runtime" --output "$out/dlrm" --batches 1 2 16 --timeout 3600
python3 "$exp/read_capacity.py" --out "$out/capacity"
python3 "$exp/collect.py" "$out"
python3 "$exp/plot_comparison.py"
```

마지막 두 명령은 이 문서 옆의 비교표와 그림을 갱신한다. 그래프의 scale을 바꿀 때는 새 디렉터리에서 `prepare_gap.py --scale 9`처럼 지정한다.

BaM 통계 카운터의 영향은 별도 빌드에서 세 기능 패치를 유지하고 `no_stats.patch`만 제외해 재측정할 수 있다. 같은 그래프 이미지, 런타임과 설정으로 SpMV의 BaM만 다시 실행한다.

```bash
stats_build=build/agile_sc25_bam_stats_on
patches="bam_emu/patches/bam_ptr_page_state_index.patch bam_emu/patches/cq_poll_null_outputs.patch bam_emu/patches/flush_skip_unused_slots.patch"
make -C gpu_emulator BUILD="$stats_build" SIM_BAM_PATCHES="$patches" sim-stage
python3 "$exp/graph/run.py" --agile "$agile" --sim "$runtime" --out "$out/graph" \
  --kind spmv --tag bam_stats_on --modes bam --bam-headers "$PWD/gpu_emulator/$stats_build/sim_bam/bam_include"
python3 "$exp/logging_control.py" --runs "$out"
```
