# GIDS가 cold page polling에서 멈춤: 11 IVF-PQ, 26 binary, hit probe (2026-10-01–03)

`11_faiss_ivfpq`의 `bam` mode가 GIDS simulator에서 끝나지 않습니다. 같은 binary의 `direct` mode는 PASS입니다.

## 증상

- `pq_scan` kernel(thread당 PQ code 1개, code 전체 32 KiB = 8 page)에서 cycle 233,472 이후 storage completion이 없습니다. 8개 read 중 2개가 끝나지 않습니다.
- 진행 기록이 그 뒤로 변하지 않습니다: transaction 3,037개 대기, 완료 140개. simulator cycle만 늘어 2,258 s 뒤 중단했습니다.
- 재현은 결정적입니다. stall dump(`GIDS_STALL_DUMP_CYCLES=200000`)에서 cycle 434,176과 634,880의 상태가 같습니다.

## Stall dump

- partition 5의 native table이 767/768로 차 있고 admission rejection이 1.1억 회입니다. 나머지 partition은 0/768입니다.
- 대기 중인 control 접근은 대부분 `0x8300000`–`0x830001c`의 4 B read입니다. 32 B 안의 word 8개로, code page 8개의 BaM page 상태로 보입니다.
- partition 3–5의 다른 control 요청은 230,800 cycle 동안 issue되지 못했습니다(`issued=0`).

## 해석

수천 개 warp가 아직 오지 않은 page의 상태 word를 polling합니다. 이 word들이 한 L2 line, 즉 partition 5에 모여 native table을 채웁니다. 그래서 남은 I/O를 끝낼 control 접근이 admission되지 못하는 livelock으로 보입니다. 실제 GPU의 BaM에서는 같은 접근이 끝납니다.

## 두 번째 재현: 26 binary quantization

- 처음 쓴 kernel은 thread 하나가 출력 byte 하나를 맡아 연속 원소 8개(32 B)를 읽었습니다. 한 warp가 1 KiB에 걸친 lane별 주소를 동시에 요청하는 비병합 접근입니다.
- GIDS `bam` mode가 시작부터 멈췄습니다. storage read 88개 중 16개만 끝났고, 8개 partition 모두 native control rejection이 약 10억 회였습니다. 2시간 timeout까지 진행이 없었습니다. `direct` mode는 PASS였습니다.
- warp가 연속 원소 32개를 읽고 ballot으로 bit를 묶는 병합 접근으로 바꿨습니다. cuVS kernel과 같은 접근입니다. 그 뒤 GIDS `bam`이 372,496 cycle에 끝나고 PASS했습니다.

## 세 번째 재현: hit probe cold start

- [hit_probe](hit_cost_analysis.md)에서 warp 352개가 cold page 64개를 읽기 시작했습니다.
- lane마다 다른 page를 읽는 shape: storage read 61개 중 8개만 끝났습니다. warp가 page 하나를 함께 읽는 shape: 64개 중 57개에서 멈췄습니다.
- 관찰한 몇 분 동안 storage completion 변화가 없어 중단했습니다.
- warp 하나가 page를 먼저 모두 읽게 하자(prewarm) 같은 측정이 끝났습니다.

## 상태

- simulator 원본은 고치지 않았습니다. 11의 GIDS `bam` 행은 FAIL로 남깁니다. 26은 port의 접근을 바꿔 피했습니다.
- 확인할 것: native table admission에 공정성이나 우선순위가 없는지, polling read가 control 완료 경로를 막는지.
- 재현: `bam/run_gids.py 11_faiss_ivfpq --modes bam --gids-env GIDS_STALL_DUMP_CYCLES=200000 --gids-env GIDS_STALL_DUMP_LIMIT=2 --gids-env GIDS_STALL_ABORT=1` (약 6분).

## 재검증: starvation guard 이후 (2026-10-04)

simulator는 `main` `861f072`입니다(`worktrees/repro-20261004` build). native table starvation guard(`GIDS_NATIVE_STARVATION_CYCLES`, 기본 4096)가 들어 있습니다. 실행 조건은 위 재현과 같습니다(`bam` mode, `bam_artifact_calibrated`, shfl24 config).
- `cold_start_check.py`가 진단 variant를 `92_cold_start`로만 등록합니다. catalog와 report에는 나오지 않습니다.
  - `binary_per_byte`: 26의 처음 kernel입니다(params `access=per_byte`, `k_ml.cuh`의 `binary_quantize_per_byte`).
  - `<hit probe>_cold`: warp 352개, page 64개, prewarm 없음(params `prewarm=0`).

| 행 | 결과 | cycles (pass 0 / pass 1) |
| --- | --- | --- |
| binary (병합 kernel, 대조) | PASS | 332,943 / 35,670 |
| binary_per_byte | PASS | 289,034 / 46,522 |
| chase_p1_w352_cold | PASS | 154,151 / 71,313 |
| indep_p1_w352_cold | PASS | 161,829 / 78,314 |
| chase_p32_w352_cold | PASS | 1,806,014 / 1,732,922 |
| indep_p32_w352_cold | PASS | 1,805,883 / 1,732,099 |

- 모든 행이 bit-exact이고, 종료 시 transaction·storage·control 대기가 0입니다.
- guard가 실제로 개입했습니다. `binary_per_byte`에서 hold 2.46억 회, admit 40.5만 회였습니다.
- p32 행은 prewarm이 없어도 cold pass가 warm pass보다 4 % 길 뿐입니다. 시간은 대부분 352 warp의 hit 경로 경합입니다([hit_cost_analysis.md](hit_cost_analysis.md), step당 약 27K cycle). 3,600 s timeout에는 걸리므로 4 h로 다시 실행했습니다.
- 대조: guard를 끄자(`GIDS_NATIVE_STARVATION_CYCLES=0`) 같은 build에서 정지가 그대로 재현됐습니다. `binary_per_byte`는 storage read 16개, `indep_p1_w352_cold`는 57개에서 20분간 멈췄습니다(위 기록과 같은 수).
- 결과: `results/92_cold_start/20261004T115822Z`(4행 PASS, p32 2행은 3,600 s timeout), `20261004T120753Z`(p32 4 h, PASS), `20261004T120828Z`(guard off 대조). binary는 `BUILD_DIR`을 따로 두어 `build/gids/bam_workloads`를 바꾸지 않았습니다.
