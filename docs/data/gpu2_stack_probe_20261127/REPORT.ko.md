# BaM `cache` 전부-hit 경로 보정 보고서

2026-11-27~28에 작업하고 2026-11-30에 정리했다. 대상은 GPU-init-Storage-sim의 A100 설정(108 SM, 1.41 GHz, 보정된 주소 변환)과 BaM 통계 카운터를 끈 빌드다. A100 측정은 [측정 README](README.ko.md)에 자세히 있다.

## 요약

- **문제.** `cache -T 1`(`bam_ptr` 읽기)의 두 번째 반복은 모든 페이지가 DRAM Cache에 있는 전부-hit 구간이고, 제안 기법의 기준선이다. 시뮬레이터는 SM당 8워프 이상에서 A100보다 45~85 % 빨랐다(1,048,576스레드 156.8 µs, A100 466.9 µs).
- **원인 1, 워크로드.** sm_80에서 이 커널은 `__launch_bounds__(64,32)` 때문에 레지스터 32개로 컴파일되고 루프 상태를 스택에 둔다. 워프 하나가 페이지 하나를 읽을 때 스택 load 341회, store 162회(1,371 / 650섹터)를 한다. 시뮬레이터가 실행하는 PTX에는 이 접근이 없다.
- **원인 2, 하드웨어.** A100의 L1은 store를 모두 L2로 보내고, 모든 SM이 store하면 SM당 섹터 하나에 1.9~2.1사이클이 걸린다. 시뮬레이터의 store 경로는 1.5~1.6배 빨랐다. load는 사이클당 요청 하나이고 store와 따로 진행된다.
- **반영.** A100 canonical 설정에서 켜는 옵션 세 개(store 간격 2.05사이클, IVALL이 스택 라인을 남김, SM별 연속 스택 배치), `cache`의 스택 접근(`SIM_SM80_READ_APPS=cache`), 80번 이상 SM의 generic 주소 오류 수정.
- **결과.** 1,048,576스레드(A100과 같은 명령)에서 448.4 µs, A100 466.9 µs(−4 %, 커널 밖 시간을 빼면 −3~−2 %). 같은 probe의 store 루프는 A100의 0.97~1.01배다.
- **남은 차이.** 모든 워프가 같이 도는 한 wave(SM당 8~64워프)는 4~39 % 빠르고, SM당 2워프는 10~43 % 느리다.
- **영향.** 옵션을 끄면 이전 커밋과 시뮬레이션 통계가 같다. 옵션을 켜면 store가 있는 모든 커널이 바뀌므로 2026-11-30에 README의 검증을 이 설정으로 다시 돌렸다. 그룹별 중앙값과 상대 MSE는 0.01 안에서 움직였다(직접 커널 0.917 → 0.918, BaM device code 0.878 → 0.875, [재검증](../../validation/storepath_20261130.md)).

## 1. A100이 실행하는 것

`sequential_access_warp`(nvcc 12.3.107, sm_80, 통계 끔)는 레지스터 32개, 스택 프레임 176바이트다. 페이지 하나의 hit 경로를 기계어에서 따라가 센 접근 수([기계어 경로](sass/hit_path.md)):

| 부분 | 스택 load | 스택 store |
| --- | ---: | ---: |
| 진입 | 0 | 24 |
| 페이지 첫 접근, 모든 레인 | 27 | 24 |
| 페이지 첫 접근, master 레인만 | 7 | 2 |
| 요소 하나 읽기 (레인당 16회) | 19 | 7 |
| 끝 | 10 | 2 |
| **워프 하나, 페이지 하나** | **341 + master 7** | **162 + master 2** |

- 32레인의 word 접근 하나는 4섹터(128바이트)이므로 스택 load 1,371섹터, store 650섹터다. 전역 load는 153섹터(페이지 데이터 128)다.
- 요소 하나를 읽는 기계어는 77개다: `LDL` 19, `STL` 7, 페이지 데이터 load 1, `S2R` 4, `YIELD` 1, `BSSY`·`BSYNC` 4, `BMOV` 2, `BRA`·`CALL` 5, 나머지는 정수 연산.
- 시뮬레이터가 쓰던 sm_90 PTX는 레지스터 제한이 없어 스택 접근이 없다.

## 2. A100 측정 (GPU 2, 2026-11-27)

[`local_probe.cu`](probe/local_probe.cu)로 스택·전역 load와 store를 종류별로 반복하며 SM당 2~303워프에서 시간을 쟀고, 64워프에서 Nsight Compute 카운터를 읽었다.

- load: 스택과 전역(L1 hit) 모두 SM당 사이클당 요청 하나다. 섹터 수와 무관하다(1섹터인 `ldl_l8`도 16개에 16사이클).
- store: 4섹터 명령 하나에 SM 시간 7.6~8.5사이클, 섹터당 1.87~2.08사이클이다(SM당 32~303워프). 스택과 전역이 같다. store 섹터는 모두 L2로 가고, SM의 crossbar 요청 통로는 한 바퀴 8,677사이클 중 4,196사이클 동안 4,196섹터를 보내고 3,460사이클은 정체다.
- BaM 루프와 같은 load 19개와 store 7개를 섞은 `mix`는 store 7개만의 시간과 같다(워프·한 바퀴당 54~59사이클).
- acquire 뒤의 `CCTL.IVALL`: 전역 load는 64섹터 중 0섹터 hit, `mix`의 스택 load는 76.0섹터 중 72.6섹터 hit.
- `mix` 64워프(스택 155 KB): 스택 load 99.9 % hit.

## 3. 시뮬레이터에 넣은 것

| 항목 | 설정 (기본 → A100) | 동작 | 값의 근거 |
| --- | --- | --- | --- |
| store 간격 | `-gpgpu_l1_store_interval` 0 → 2.05 | L1D가 L2로 보내는 요청 큐에서 store 섹터는 차례가 있어야 나간다. 차례는 2.05사이클마다 하나 생기고, store가 큐 앞에서 기다리는 동안(interconnect가 받지 않을 때도) 큐 크기(16)까지 쌓인다. 빈 큐는 하나만 가진다. 큐는 FIFO라 기다리는 store 뒤의 load 요청도 기다린다. 통계 `L1D_total_cache_store_held_cycles` | §2 store: 32~64워프에서 섹터당 1.99~2.08, Nsight Compute 2.07 |
| IVALL과 스택 | `-gpgpu_cctl_ivall_keep_local` 0 → 1 | 스택 접근이 할당한 L1 라인에 표시를 두고, IVALL이 그 라인의 MODIFIED 섹터를 남긴다. 밀려났다가 L2에서 다시 온 라인은 버린다. 주소 변환을 시간까지 모델링하면 L1D는 물리 주소를 들고 있어 주소로는 구별할 수 없다 | §2 acquire 카운터 |
| 스택 배치 | `-gpgpu_local_mem_map` 1 → 0 | GPGPU-Sim의 기존 옵션. 기본 배치는 64스레드 CTA의 스택 라인을 SM마다 L1의 4개 set 중 2개에 모은다. 0은 SM의 스택 word를 나란히 두어 4개 set을 모두 쓴다 | §2 `mix` 64워프 99.9 % hit (기본 배치의 시뮬레이터 8~12 %) |
| `cache`의 스택 접근 | `SIM_SM80_READ_APPS=cache`로 빌드 | [`cache.patch`](../../../AccelSim2-GIDS/gids/bam_compat/patches/cache.patch)의 `GDIO_BAM_SM80_BAMPTR_SPILLS`: §1의 접근을 기계어의 프레임 오프셋에 같은 수의 `ld.local` / `st.local`로 넣고, 루프의 값이 실제로 그 word를 거친다. sm_80 PTX로 빌드하고 load 끌어올리기(`-gpgpu_ptx_hoist_mem`)는 끈다(빌드 기록이 실행기에 알림) | §1 |
| generic 주소 | 없음 (수정) | 스택·공유 메모리의 generic 주소 창이 80 SM 기준이라, 80번 이상 SM에서 지역 변수의 주소를 쓰면 시뮬레이터가 중단됐다(`generic_to_shared: Assertion isspace_shared`). SM 0~79는 주소를 그대로 두고, 그 위는 태그를 붙인 범위를 쓴다 | 108 SM에서 위 패치를 돌릴 때 발견 |

- store 간격 2.05는 SM당 32~64워프 측정에서 정했다. 여러 wave(128~303워프)의 A100은 섹터당 1.87~1.92로 조금 빠르다.
- 처음 구현은 차례를 하나까지만 쌓았다. 그러면 시뮬레이터 interconnect 자체의 정체와 겹쳐 64워프에서 섹터당 3.0사이클이 됐다(probe `stl`이 A100의 1.50배). 지금의 규칙으로 바꿨다.
- bam_a100 캠페인은 `a100_hbm2e_full_40ch`를 쓰므로 옵션 세 개는 모든 실행에 적용된다. `cache`의 스택 접근은 GPU 2 프로필 빌드(`--gpu2-emulator`, `--gpu2-copy-service`)에만 들어간다. 이 빌드가 `SIM_SM80_READ_APPS=cache sssp sssp_float`로 만들어지기 때문이다. 기본 빌드(`bam_a100_nostats`)의 `cache`에는 들어가지 않는다.
- 바뀐 파일: `gpu-cache.{h,cc}`(store 간격, IVALL), `gpu-sim.cc`·`shader.{h,cc}`(옵션, 통계), `cuda-sim.cc`(generic 주소), `generate_canonical_accelsim_configs.py`와 A100 canonical 설정 두 개(세 줄), `cache.patch`, `gpu_emulator/Makefile`, `gpu_emulator/tests/test_build.py`, 문서([모델 변경](../../simulator_model_changes.md#stores-to-the-l2-and-the-stack), [설정 표](../../../AccelSim2-GIDS/gids/configs/CONFIG_MATRIX.md)).

## 4. 보정 결과

표는 [`scripts/compare_sim.py`](scripts/compare_sim.py)가 [`sim/`](sim/)의 CSV에서 만든다. 변경 전은 옵션을 끈 시뮬레이터와 기본(sm_90) `cache`, 변경 후는 옵션 세 개와 스택 접근을 넣은 `cache`다.

### 4.1 probe, SM이 가득 찬 조건

launch 전체의 루프 한 바퀴 사이클에서 빈 루프(`none`)를 뺀 값이다. 괄호는 A100 대비 비율.

| 종류 | A100, SM당 32워프 | 변경 전 | 변경 후 | A100, SM당 64워프 | 변경 전 | 변경 후 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stl` | 4,350 | 2,944 (0.68) | 4,198 (0.97) | 8,345 | 5,214 (0.62) | 8,396 (1.01) |
| `mix` | 1,888 | 1,369 (0.73) | 2,096 (1.11) | 3,751 | 8,439 (2.25) | 3,882 (1.04) |

- 변경 전 64워프의 `mix`가 2.25배 느린 것은 기본 스택 배치 때문이다. 스택 load의 8~12 %만 hit했다(변경 후에는 루프 한 바퀴의 스택 load가 거의 모두 hit).
- 변경 전 64워프의 `none`은 실행마다 21,000~24,000사이클로 흔들려, 이 열의 변경 전 값은 ±0.05쯤 불확실하다.

### 4.2 BaM `cache` 전부-hit 구간 (µs)

| 스레드 | 6,912 | 27,648 | 55,296 | 110,592 | 221,184 | 1,048,576 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SM당 워프 | 2 | 8 | 16 | 32 | 64 | 303 |
| A100 (cudaEvent) | 18.4 | 27.6 | 41.0 | 75.8 | 152.6 | 466.9 |
| A100, 커널 밖 5.1~8.2 µs 제외 | 10~13 | 19~23 | 33~36 | 68~71 | 144~147 | 459~462 |
| 변경 전 | 10.6 | 10.7 | 11.6 | 13.5 | 21.6 | 156.8 |
| 변경 전, A100 대비 | −21~+3 % | −52~−45 % | −68~−65 % | −81~−80 % | −85 % | −66 % |
| 변경 후 | 14.6 | 18.6 | 26.5 | 43.0 | 101.6 | 448.4 |
| 변경 후, A100 대비 | +10~+43 % | −17~−4 % | −26~−19 % | −39~−36 % | −31~−30 % | −3~−2 % |

- A100 값은 2026-10 GPU 2 측정이다([원본 행](a100_october/cache_hit_pass.csv)). 6,912~221,184스레드는 `-p 65536` 한 번씩, 1,048,576스레드는 BaM artifact 명령(`-p 2097152`) 4회(440.3, 461.8, 472.1, 573.4 µs)의 중앙값이다. 시뮬레이터도 같은 명령을 썼다.
- cudaEvent 시간에는 시뮬레이터 사이클에 없는 커널 밖 시간 5.1~8.2 µs가 들어 있어 그만큼 뺀 범위와 비교했다. 작은 크기에서만 의미가 있다.
- 1,048,576스레드를 `-p 65536`으로 돌리면 변경 전 154.8, 변경 후 443.0 µs다.
- 변경 후 1,048,576스레드의 워프 하나: SM 시간 2,084사이클(A100 2,130~2,150), 스택 load 1,371섹터(95.1 % hit), store 650섹터, 전역 load 155섹터. §1의 기계어 수(1,371 / 650 / 153)와 같다.

### 4.3 한 wave와 여러 wave

워프 하나가 쓰는 SM 시간(시간 × 1,410 × 108 / 워프 수, 사이클):

| SM당 워프 | 8 | 16 | 32 | 64 | 303 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A100 | 3,420~3,970 | 2,890~3,160 | 2,980~3,120 | 3,180~3,250 | 2,130~2,150 |
| 변경 후 | 3,285 | 2,332 | 1,894 | 2,238 | 2,084 |

- A100은 모든 워프가 같이 시작하는 한 wave(16~64워프)에서 여러 wave보다 워프당 1.4~1.5배 오래 걸린다. 시뮬레이터에는 이 차이가 거의 없다.
- 가설(확인하지 않음): 요소마다 실행되는 `S2R` 4개처럼 PTX에 없는 명령이 SM의 직렬 자원을 쓰고, 한 wave에서는 모든 워프가 같은 때에 그 자원을 쓴다. `mix`에 `S2R`, 분기, L2 load를 더해 가르는 probe를 만들어 두었으나 실행하지 않았다.

### 4.4 SM당 2워프 (지연)

| 종류 | A100 | 변경 전 | 변경 후 |
| --- | ---: | ---: | ---: |
| `ldl` | 122 | 326 (2.67) | 326 (2.67) |
| `stl` | 340 | 256 (0.75) | 254 (0.75) |
| `stl_ldl` | 47 | 95 (2.02) | 94 (2.00) |
| `mix` | 165 | 290 (1.76) | 289 (1.75) |
| `gld` | 109 | 242 (2.21) | 242 (2.22) |
| `gst` | 278 | 258 (0.93) | 257 (0.92) |
| `chase` | 365 | 460 (1.26) | 526 (1.44) |
| `gchase` | 474 | 611 (1.29) | 610 (1.29) |
| `ldl64` | 149 | 330 (2.22) | 348 (2.34) |
| `ldl_acq` | 126 | 588 (4.66) | 322 (2.55) |
| `mix_acq` | 160 | 1,144 (7.16) | 285 (1.79) |
| `gld_acq` | 645 | 574 (0.89) | 553 (0.86) |

- 워프가 적을 때는 변경 전후가 거의 같다. load 종류가 A100보다 2.0~2.7배 느린 것은 시뮬레이터가 PTX 순서대로 실행하기 때문으로 본다. probe의 PTX는 접근마다 `cvta`가 있고 load와 덧셈이 번갈아 나온다. `cache.patch`는 load를 기계어처럼 묶어 넣었다.
- acquire가 있는 종류는 IVALL이 스택 라인을 남기면서 줄었다(`mix_acq` 7.16 → 1.79배).
- 스택 배치를 바꾸면서 `chase`(1.26 → 1.44배)와 `ldl64`(2.22 → 2.34배)는 조금 느려졌다. 원인은 확인하지 않았다.
- BaM의 6,912스레드 칸(+10~+43 %)이 이 지연 차이로 보인다. 이 칸은 A100의 커널 밖 시간에 따른 불확실성도 크다.

## 5. 검증

- 옵션을 끄면 이전 커밋(880604ad)의 시뮬레이터와 같다. `cache` 6,912스레드의 시뮬레이션 통계 8,468줄과 hit-scale probe 26개 커널의 97,319줄이 일치했다(호스트 시간 줄 제외).
- 스택 접근이 없는 커널에서는 IVALL 옵션과 스택 배치 옵션만 켜도 결과가 같다(`array` 16,384스레드, 사이클과 명령 수 일치).
- 저장소 소스로 따로 빌드한 시뮬레이터(옵션 켬)가 측정에 쓴 빌드와 통계 8,494줄이 같다. 저장소의 Makefile로 만든 `cache`도 측정에 쓴 것과 PTX·SASS가 같다.
- 시험: `gpu_emulator/tests/test_build.py` 8개, `scripts/tests` 42개 통과, `scripts/check_release.py --static-only` 통과.

## 6. 다른 실행에 미치는 영향

SSD가 병목인 BaM artifact 명령(커널 시간 µs, 두 커널이면 첫 번째 / 두 번째). `emu`는 캠페인의 GPU 2 에뮬레이터 프로필, `phys`는 GPU 위 에뮬레이터 없이 실행.

| 실행 | 변경 전 | 변경 후 | 변화 |
| --- | ---: | ---: | ---: |
| `array_optane_full` emu (1 M 스레드) | 3,585.1 | 3,566.7 | −0.5 % |
| `block_optane_t16384` emu | 3,584.0 | 3,614.0 | +0.8 % |
| `block_optane_t4096` emu | 1,083.1 | 1,111.1 | +2.6 % |
| `block_smoke` emu (1,024명령) | 473.4 | 455.6 | −3.8 % |
| `cache_smoke` emu (4,096스레드) | 150.9 / 9.3 | 150.9 / 9.3 | 0.0 % |
| `array_optane_16384` emu | 133.9 | 107.3 | −19.9 % |
| `array_optane_16384` emu, store 간격만 | 133.9 | 107.3 | −19.9 % |
| `array_optane_16384` emu, IVALL 옵션만 / 스택 배치만 | 133.9 | 133.9 | 0.0 % |
| `array_optane_16384` phys | 105.1 | 123.5 | +17.4 % |

- 전체 크기의 명령(array 1 M 스레드, block 16,384명령)은 1 % 안에서 움직였다. BaM artifact 대비로는 array가 +0.3 %에서 −0.2 %로, block이 +7.3 %에서 +8.2 %로 바뀌었다.
- 짧은 실행은 store 간격 하나로 −20~+17 % 바뀌었다. 같은 `array_optane_16384`가 emu에서는 빨라지고 phys에서는 느려졌으며 명령 수는 0.5 % 안에서만 달라졌다. 일의 양이 아니라 I/O의 순서가 바뀐 것으로 읽었다. 이런 짧은 실행은 검증 지점으로 쓰기 어렵다.
- store 간격은 store가 있는 모든 커널에 적용된다. README의 검증은 2026-11-30에 이 설정으로 다시 돌렸고, 그룹별 수치는 0.01 안에서 움직였다([재검증](../../validation/storepath_20261130.md)).

## 7. 기각한 설명

- **스택 섹터 하나에 1사이클.** 1 M 스레드에서 2,021 + 153 = 2,174섹터가 워프당 2,140사이클과 맞아 보였지만, probe에서 load는 섹터 수와 무관하게 요청당 1사이클이었다.
- **L1 뱅크 1개(`-gpgpu_l1_banks 1`).** A100의 `ivf_pq` 커널은 SM당 사이클당 L1 2.17섹터를 읽는다(검증 스냅샷 `points.json`).
- **스레드별로 연속인 프레임.** probe 카운터에서 word 접근 하나가 4섹터, 즉 스레드 순서로 나란히 놓인다.
- **load와 store가 한 통로를 나눠 씀.** `mix`의 시간이 store만의 시간과 같다.
- **차례를 하나만 쌓는 store 간격.** §3.

## 8. 남은 문제

1. 한 wave의 차이(§4.3). 원인을 가르려면 A100에서 probe를 돌려야 한다. A100 서버의 GPU 사용은 2026-11-30 지시로 보류 중이다.
2. 다른 레지스터 제한 커널. `pattern`, `block`, `vectoradd`, `pagerank`도 sm_80에서 스택을 쓰지만 넣지 않았다. `sssp`, `sssp_float`, `bfs`는 읽기 지점의 스택 접근만 들어 있다.
3. 레인별 atomic이 시뮬레이터에서 약 2배 빠르다(2026-11-25 probe). hit 경로에는 워프당 34개가 있다.
4. store 한계가 SM별인지 GPU 전체 공유인지(A100 필요).
5. 통계 카운터를 켠 빌드(프레임 184바이트, `ATOM.E.ADD.64`)의 스택 접근은 넣지 않았다. 기준선은 통계를 끈 빌드다.

## 9. 재현

시뮬레이터와 `cache`를 별도 디렉터리에 빌드한다.

```bash
HOST_CXX=/usr/bin/g++-11 GIDS_GPGPU_BUILD=$PWD/AccelSim2-GIDS/gpu-simulator/build/hitpath \
  bash AccelSim2-GIDS/gids/scripts/build_runtime_artifacts.sh --jobs 8 --cuda /usr/local/cuda-12.3 --skip-gids-tools
```

```bash
make -C gpu_emulator NVCC=/usr/local/cuda-12.3/bin/nvcc BUILD=build/hitpath SIM_SM80_READ_APPS=cache build/hitpath/simbam/cache
```

전부-hit 구간은 SSD를 거의 즉시 응답하게 두고 두 번째 반복만 본다. [`sim/profile.config`](sim/profile.config)는 측정에 쓴 설정(변경 전 canonical A100 설정 + `ampere_a100` 주소 변환 + 캠페인 옵션)이고, `-o`의 마지막 네 줄이 변경 후 옵션이다.

```bash
env GIDS_BACKEND=native GIDS_ENABLE=0 CUDA_VISIBLE_DEVICES= GPU_UBENCH_SSD_QUEUES=1024 GPU_UBENCH_SSD_DATA=pattern \
  GPU_UBENCH_SSD_BACKING=gpu GPU_UBENCH_SSD_PROFILE=optane GPU_UBENCH_SSD_LAT_MODEL=sum GPU_UBENCH_SSD_LAT_NS=1000 \
  GPU_UBENCH_SSD_MIOPS=1000 GPU_UBENCH_SSD_PS_PER_BYTE=0 \
  bash AccelSim2-GIDS/gids/ubench/run_sim_probe.sh AccelSim2-GIDS/gpu-simulator/build/hitpath/gpgpu-sim \
  docs/data/gpu2_stack_probe_20261127/sim/profile.config /tmp/hit_t221184 \
  -o "-gpgpu_nvme_emu_resident_ctas 0;-gpgpu_nvme_fetch_ns 0;-gpgpu_nvme_post_ns 0;-gpgpu_l1_store_interval 2.05;-gpgpu_cctl_ivall_keep_local 1;-gpgpu_local_mem_map 0;-gpgpu_ptx_hoist_mem 0" \
  -- gpu_emulator/build/hitpath/simbam/cache -k 1 -p 65536 -P 4096 -n 1 -b 64 -d 1024 -q 135 -e 8589934592 --gpu 0 -r 0 -T 1 -t 221184
```

- 각 실행의 런타임·프로그램·설정 해시, 인자와 옵션은 [`sim/runs.json`](sim/runs.json)에 있다. 실행 폴더는 저장소 밖(simhost의 `AccelSim2-GIDS/gids/results/bam_lanetrace_20261125/hit_probe`, `.../bam_artifact_current_20261124/runs`)이며, [`scripts/collect_sim.py`](scripts/collect_sim.py)가 거기서 `sim/`의 CSV를 만든다.
- 시뮬레이터용 probe는 같은 원본을 sm_90 PTX, 공유 cudart로 빌드했다.
- 1 M 스레드 실행은 시뮬레이터에서 5~6시간 걸린다(변경 전 약 2시간).
