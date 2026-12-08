# 32-bit 주소 register의 상위 bit (2026-10-01)

GIDS simulator에서 shared memory 주소를 감소시키는 코드가 실제 GPU와 다른 값을 읽고 씁니다. 03 CAGRA proxy가 이 때문에 처음 GIDS 실행에서 FAIL했습니다.

## 재현

`sim_check.cu`의 `k_shared_shift`: thread 0이 shared 배열에서 `d[pos] = d[pos - 1]`로 3칸을 밀고 `d[2] = -1`을 씁니다.

| 실행 | d[0..6] |
| --- | --- |
| Expected result | 200 201 -1 202 203 204 206 |
| GIDS simulator | 200 201 -1 **203 204** 204 206 |

같은 binary의 `k_shared_neg`(`s[i - 1]` 읽기)와 `k_global_neg`(global 주소)는 두 곳에서 같습니다.

## 원인

두 동작이 겹칩니다.

1. 32-bit 정수 연산이 결과의 bit 32를 남깁니다.
   - `add_impl` S32/U32: `(a & 0xFFFFFFFF) + (b & 0xFFFFFFFF)`를 64-bit로 계산합니다. 음수 immediate 덧셈(`add.s32 %r, %r, -4`)은 carry가 생깁니다.
   - `sub_impl` S32: `(a & mask) - (b & mask) + 0x100000000`이라 빌림이 없으면 bit 32가 1입니다.
   - 32-bit 연산끼리는 입력을 mask하므로 값은 맞습니다.
2. `ld_exec`·`st_impl`은 주소로 register의 64-bit 값을 그대로 씁니다(`addr = reg.u64`, `cuda-sim/instructions.cc:3427`, `:5877`). 4 GiB 이상 global 주소를 보존하려는 2026-09-08 변경(`8a4bde0`)이며, 주석은 "32-bit 주소 register의 상위 bit는 0"이라고 가정합니다.

그래서 `add.s32`/`sub.s32`로 만든 shared 주소(32-bit register)가 4 GiB 위로 가서 다른 shared word를 읽고 씁니다. nvcc는 `p - 1` 같은 감소를 이런 연산으로 냅니다.

## 영향

- 감소하는 shared 주소 계산(삽입 이동, 역방향 loop, `base - k`)을 쓰는 kernel의 기능 결과가 틀릴 수 있습니다. 오류 없이 끝나므로 출력 검증으로만 드러납니다.
- global memory는 64-bit register를 쓰므로 해당하지 않습니다.
- 기존 BaM campaign kernel(scan의 CUB shared memory 등)이 해당하는지는 확인하지 않았습니다.

## 조치

- 03 CAGRA proxy의 후보 list를 global scratch(64-bit 주소)로 옮겼습니다. 실제 GPU 결과는 비트 단위로 같습니다.
- 나머지 port의 shared memory(IVF query, compaction warp count)는 증가 방향 주소만 써서 GIDS 출력이 기준값과 일치합니다.
- simulator 원본은 수정하지 않았습니다. 제안: ld/st/atom 주소를 주소 register 폭(32/64-bit)에 맞춰 자르거나, 32-bit 정수 연산 결과를 32 bit로 자릅니다. 기존 결과가 바뀔 수 있어 결정이 필요합니다.

## 상태 (2026-10-05)

- 2026-10-05: `main`(`c6bd985`)에서 고쳐졌습니다(32-bit 주소 register는 32-bit 주소를 냅니다). `sim_check`의 `shared_shift`가 기대값인 `200 201 -1 202 203 204 206`을 냅니다(`results/sim_check/main_c6bd985_20261005`). 03의 global scratch는 그대로 둡니다([README](README.md#simulator-제약)).
