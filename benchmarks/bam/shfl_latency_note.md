# Simulator SHFL latency is uninitialized (2026-10-01)

GIDS canonical config의 정수 opcode 목록에는 `<ADD,MAX,MUL,MAD,DIV,SHFL>` 6개 중 **5개만** 있습니다.

```text
-ptx_opcode_latency_int    4,4,4,4,21
-ptx_opcode_initiation_int 2,2,2,2,2
```

`ptx_instruction::set_opcode_and_latency` (`cuda-sim/cuda-sim.cc:750-770`)는 지역 배열 `int_latency[6]`·`int_init[6]`에 `sscanf`로 6개를 읽습니다. 값이 5개뿐이면 `[5]`(SHFL)가 초기화되지 않은 stack 값으로 남습니다. upstream `tested-cfgs/SM80_A100`·`SM90_H100`에서 온 같은 형식입니다.

pipeline 크기를 정하는 `shader_core_config::set_pipeline_latency` (`gpgpu-sim/shader.cc:5007`)는 같은 배열을 `std::array<unsigned, 6>{}`로 0 초기화합니다. 명령별 지연을 정하는 `cuda-sim.cc` 쪽만 초기화하지 않습니다.

## 확인

`sim_probe.cu`: warp 하나가 `__shfl_xor_sync` 64회를 직렬 실행합니다. A100 22 SM config, `bam_artifact_calibrated`.

| Config | k_shfl_xor cycles | shuffle 1회 |
| --- | --- | --- |
| canonical, run 1 | 1,504,177 | ~23,500 |
| canonical, run 2 | 1,456,113 | ~22,750 |
| canonical, run 3 | 1,629,105 | ~25,450 |
| SHFL 24 / 4 추가 | 3,377 | 정상 |

- 같은 binary·config인데 실행마다 값이 바뀝니다. 다른 opcode(FADD, ballot, u64 div, load chain)는 변하지 않습니다.
- 24 / 4는 A100에서도 확인한 값입니다(`shfl_probe.cu`: 직렬 23.9 cycle, 독립 issue 3.5 cycle).

## BaM block으로 확인

README의 block smoke 축소판(1,024 thread, request 1개, 512 B page, `native_l2_v2`, `bam_optane_512b_read`, A100 22 SM)을 같은 binary로 반복했습니다. 결과는 `results/shfl_block_check/`(git 제외)에 있습니다.

| Config | 실행 | cycles |
| --- | --- | ---: |
| canonical | 1 | 355,412 |
| canonical | 2 | 353,045 |
| SHFL 24 / 4 | 1 | 308,259 |
| SHFL 24 / 4 | 2 | 308,259 |

- canonical은 실행마다 다르고 15 % 느립니다. 차이(약 46K cycle)는 thread마다 I/O 앞에 있는 `__shfl_sync` 2회와 맞습니다.
- SHFL 값을 넣으면 반복 실행이 bit 단위로 같습니다.

## 영향

- shuffle을 쓰는 kernel의 시간은 shuffle마다 수만 cycle이 더해지고 실행마다 달라집니다. 정확한 값은 stack 내용에 따라 달라 예측할 수 없습니다.
- BaM 원본 benchmark 중 `block`·`iodepth-block`(접근마다 `__shfl_sync` 2회), `bfs`, `scan`이 해당합니다. bam_compat의 `array`·`cache`·`pattern`은 page cache가 일반 load라 해당하지 않습니다.
- 기존 campaign의 "block 행은 실행마다 1–5 % 달라지고 array 행은 bit 단위로 같다"는 관찰과 맞습니다. 기존 campaign 행 자체는 다시 실행하지 않았습니다.

## 조치

- 이 benchmark port는 `configs/a100_hbm2e_1stack_8ch.shfl24.gpgpusim.config`를 씁니다. canonical에서 두 줄만 다릅니다.
- simulator 원본과 canonical config는 수정하지 않았습니다. 기존 campaign 결과가 바뀌므로 수정 여부는 결정이 필요합니다.
- 제안: config에 6번째 값을 넣고, `set_opcode_and_latency`가 값이 모자라면 기본값으로 채우고 경고하게 합니다.

## 상태 (2026-10-05)

- 2026-10-05: `main`(`c6bd985`)에서 고쳐졌습니다. 빠진 opcode 값은 기본값을 쓰고, canonical config에 SHFL 24/4가 들어 있습니다. suite는 그 config를 쓰고, `configs/`의 사본은 bench-sim용으로만 남습니다([README](README.md#simulator-제약)).
