# 64-bit 정수 → 실수 변환과 `ld.s8` (2026-10-01)

GIDS simulator가 두 정수 명령을 실제 GPU와 다르게 실행합니다. 오류 없이 끝나므로 출력 검증으로만 드러납니다.

## 재현

[sim_check2.cu](sim_check2.cu):

| 검사 | Expected result | GIDS simulator |
| --- | --- | --- |
| `(double)` of u64 1, 986, 32128, 2⁴⁰ (`cvt.rn.f64.u64`) | 1, 986, 32128, 2⁴⁰ | **0, 0, 0, 0** |
| `(double)` of s64 (`cvt.rn.f64.s64`) | 같은 값 | **0** |
| varint `80 80 04` (`ld.global.s8` + `setp.lt.s16`) | ip 3, 길이 65536 | **ip 1, 길이 0** |
| 64-bit `__shfl_sync` | 같음 | 같음 |

## 원인

- `u2f`·`s2f`(`cuda-sim/instructions.cc`)의 64-bit 입력 분기가 원본 `x` 대신 초기화하지 않은 `y`를 읽습니다(`y.f64 = y.u64`, f32도 같음). 32-bit 분기는 먼저 `y = zext(x, ...)`를 합니다.
- `ld_exec`은 S16·S32만 부호 확장하고 S8은 하지 않습니다. nvcc는 `b < 0x80` 같은 byte 비교를 `ld.s8` + 부호 검사로 냅니다.

## 영향

- 16 PageRank(`rank / degree`), 17 modularity(`degree / 2m`), 23 Snappy decode(varint)가 GIDS에서 FAIL했습니다.
- 64-bit 정수를 float/double로 바꾸는 모든 kernel이 0을 받습니다. 개수·크기를 나누는 평균·비율 계산이 해당합니다.

## 조치

- port: `u64_to_f64`/`s64_to_f64`(32-bit 절반씩 변환, 2⁵³ 미만 정확)를 쓰고, byte 비교는 mask 검사로 바꿨습니다.
- `build.sh`는 GIDS binary PTX에 `cvt.*.f*.[su]64`, `ld.*.s8`, `mul.hi.[su]64`, float `fma`/`mad`가 있으면 실패합니다.
- simulator 원본은 고치지 않았습니다. 제안: 64-bit 분기를 `y = x`로 시작하고 `ld_exec`에서 S8도 부호 확장합니다.

## 상태 (2026-10-05)

- 2026-10-05: `main`(`c6bd985`)에서 고쳐졌습니다. `sim_check2`의 64-bit 변환·varint가 모두 기대값입니다(`results/sim_check/main_c6bd985_20261005`). `u64_to_f64`/`s64_to_f64`는 이제 native 변환이고(`BW_SIM_WORKAROUNDS=0`), 16·17·27·30이 `main`에서 expected output 검사를 통과했습니다([README](README.md#simulator-제약)).
