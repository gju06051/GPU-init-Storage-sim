# fma.rn이 융합되지 않음 (2026-10-01)

GIDS simulator의 `fma.rn.f32`·`fma.rn.f64`는 곱셈 결과를 먼저 반올림한 뒤 더합니다. 실제 GPU는 한 번만 반올림하므로 마지막 bit가 다를 수 있습니다.

## 재현

[fma_probe.cu](fma_probe.cu): (1 + 2⁻¹²)² − (1 + 2⁻¹¹)의 정확한 값은 2⁻²⁴입니다. 곱을 먼저 반올림하면 0입니다.

| 실행 | `__fmaf_rn` | `a*b+c` (nvcc 기본 contraction) | `__fmul_rn`+`__fadd_rn` | `__fma_rn` (f64) |
| --- | --- | --- | --- | --- |
| Expected result | 0x1p-24 | 0x1p-24 | 0 | 0x1p-54 |
| GIDS simulator | **0** | **0** | 0 | **0** |

## 원인

- `fma_impl`은 `mad_def`를 부르고, F32/F64 분기는 host C++의 `d.f32 = a.f32 * b.f32 + c.f32`입니다(`cuda-sim/instructions.cc`, F32 분기 약 4027행).
- simulator `libcudart.so`에는 host FMA 명령(`vfmadd`)이 없습니다. 그래서 곱셈과 덧셈이 따로 반올림됩니다.

## 영향

- nvcc는 기본값(`--fmad=true`)으로 `a*b+c`를 `fma.rn`으로 합칩니다. 그래서 대부분의 float kernel 결과가 실제 GPU와 마지막 bit에서 달라질 수 있습니다.
- cycle 수에는 직접 영향이 없습니다. 다만 수렴 조건으로 반복 횟수가 정해지는 kernel(PageRank 등)은 반복 횟수와 시간이 달라질 수 있습니다.
- 이 suite의 port kernel은 `__fmul_rn`/`__fadd_rn`으로 곱셈과 덧셈을 나눠 씁니다. port binary PTX에 float `fma`/`mad`가 없어 GIDS 결과에는 영향이 없습니다.

## 조치

- port에서는 FMA를 쓰지 않습니다. 24 DALI port는 DALI의 `fmaf` 연산을 TwoSum과 round-to-odd로 맞춥니다. 실제 GPU와 simulator 모두 같은 값을 냅니다.
- simulator 원본은 수정하지 않았습니다. 제안: F32/F64 분기에 `std::fma`/`fmaf`를 씁니다. 기존 결과 값이 바뀔 수 있어 결정이 필요합니다.

## 상태 (2026-10-05)

- 2026-10-05: `main`(`c6bd985`)에서 `fma.rn`이 융합됩니다. `fma_probe`가 `0x1p-24`/`0x1p-54`를 냅니다(`results/sim_check/main_c6bd985_20261005`). 24의 `fma_exact`는 이제 `__fmaf_rn`이고(`BW_SIM_WORKAROUNDS=0`), `main`에서 expected output 검사를 통과했습니다([README](README.md#simulator-제약)).
