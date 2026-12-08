# 2026-10-14 재개 결과

사용자 지시에 따라 전체 validation과 canonical 설정 승격은 하지 않았습니다.
기존 전체 검증 결과 `9629ed0`은 그대로 유지합니다.

## 측정 및 수정

- BaM hit 보정: load 비용 1 / 1.5 각각 6개 cell 완료. 잘못된 데이터 0.
- atomic 보정: 비용 1 / 1.5 각각 40개, 총 80개 완료. 같은 40개 조건의
  중앙 절대 상대 처리량 오차는 38.0% → 16.5% / 12.1%입니다.
  `summary.json`의 `calibration_complete=true`, `atomic_missing`은 비어 있습니다.
- A100: hit 24개, emulator 비교 8개, 기존 hit probe 4개, ladder 32개,
  hit Nsight 3개, 남은 framework SourceCounters 5개를 수집했습니다.
- 명령어 probe 37개: latency 중앙 절대 상대 오차 62.5% → 0.67%,
  처리량 오차 258.4% → 4.70%. 전체 workload 정확도를 뜻하는 수치는 아닙니다.
- timed scoreboard에서 오래된 ALU writeback이 새 load의 예약을 해제하던
  오류를 수정했습니다. 재현 검사와 atomic 반환값 검사는 통과했습니다.
- 짧은 direct framework 검사 4개(sort_gather, pip_join, tfidf, scaler)는
  모두 출력 검증을 통과했습니다. 전체 validation은 실행하지 않았습니다.

## 확인된 한계

- 352-warp/32-page hit에서 A100 warp들은 L2 쪽에 따라 빠른/느린 집단으로
  나뉩니다. 느린 쪽은 실행마다 달라질 수 있습니다. 현재 모델은 이 차이를
  재현하지 못하며, 단일 emulator 배율로도 설명되지 않습니다.
- atomic line의 load 비용 1은 64-page 배치에, 1.5는 32-line 배치에 더
  가깝습니다. 하나의 상수로 모두 맞지는 않아 기본값으로 채택하지 않았습니다.
- 64-bit div/rem의 60-cycle 빠른 경로는 여전히 추정입니다. 일부 명령어의
  처리량 오차도 남아 있습니다. 이전의 “모두 2~3% 이내” 표현은 정정했습니다.
- `q1_finish`와 `reduce_partials`의 stall sample은 각각 4개와 6개뿐이므로
  비율로 병목을 단정하지 않습니다.

## 재현과 기록

- 상세 분석: `docs/a100_gaps_20261013.md`.
- 로컬 전체 원자료: `gpu_emulator/results/gap3_20261013/`, `gap3_20261014/`.
- 보정 도구: `gpu_emulator/a100/gap_calibrate_sim.sh`.
- A100 도구: `gpu_emulator/a100/gap_probes_a100.sh`.
- 비용 표: `gpu_emulator/a100/metrics/ptx_op_costs_a100_20261013.txt`.
- 보정은 m19, scoreboard 수정 후 검사는 m20_gap3 빌드입니다.
  m20 hit 재검사 2개는 m19 보정 결과와 정확히 같았습니다.
- 분할 실행의 원래 warm-up과 108-SM 설정을 유지했고, 겹치는 atomic 결과는
  기존 연속 실행을 우선했습니다. 대조값과 중복 작업 정지 기록은
  `atomic_partition.json`에 있습니다.
- A100 작업 종료 후 GPU 2에 내 계산 프로세스가 없음을 확인했습니다.
  마지막 조회는 utilization 0%, 표시 메모리 125 MiB였습니다.

새 모델 옵션은 기본 꺼짐입니다. 전체 validation과 기본 설정 변경은
후속 작업으로 남깁니다.
