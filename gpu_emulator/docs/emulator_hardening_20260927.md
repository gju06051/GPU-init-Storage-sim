# Emulator correctness hardening (2026-09-27)

이번 변경은 독립 SSD 데이터, 잘못된 요청의 실패 처리, 입력 데이터 무결성을
보완한다. 서비스 모델의 `max`/`sum` 의미와 정상 read/write 프로토콜은 유지한다.

## 수정한 문제

| 이전 문제 | 현재 동작 |
| --- | --- |
| 두 controller의 같은 LBA가 같은 backing을 참조 | controller마다 독립 backing 할당. 같은 초기 image를 각각 로드 |
| 여러 controller의 image save 결과가 모호함 | device별 save file 및 `saved_images` array 제공 |
| 여러 SSD에서도 image 메모리를 하나만 계산 | suite preflight가 controller 수만큼 GPU/host image 메모리 계산 |
| malformed 숫자/음수/overflow가 0이나 다른 값으로 해석됨 | read/write rate, 환경변수 숫자, 이미지 숫자를 엄격히 파싱하고 geometry/산술 범위 검사 |
| file/zero region이 겹치거나 범위를 넘을 수 있음 | 64 KiB padding을 포함한 overlap, 16 B 정렬, capacity, 빈 region 검사 |
| 파일이 짧게 읽혀도 성공 처리될 수 있음 | 실제 source 길이만 읽고 요청한 byte 수와 일치하는지 검사; padding은 별도로 zero 초기화 |
| 이미지 저장 중 실패가 성공처럼 보일 수 있음 | write와 close 실패를 예외로 전달 |
| Runtime 생성 중 오류가 나면 이전 CUDA 할당이 누출됨 | 생성 실패와 정상 해제에서 같은 resource cleanup 사용 |
| unknown opcode/namespace/LBA/PRP에 성공 CQE가 나갈 수 있음 | 지원하지 않는 요청은 diagnostic 출력 후 해당 CUDA context를 실패시킴 |
| 이전 shared image 측정의 의미가 불명확 | 과거 multi-controller copy/write record에 `shared_image` warning 표시 |

## 장치별 image와 호환성

초기 image spec은 기존 `GPU_UBENCH_SSD_IMAGE`를 사용하지만 backing은 controller마다
독립적으로 할당한다. 예를 들어 2개 SSD에 1 GiB image를 사용하면 backing에
2 GiB가 필요하다. `image_bytes`, `image_loaded_bytes`, `image_regions`는 전체
controller의 합이며, `image_regions_per_device`와 `image_scope=per_device`를
추가로 기록한다. GPU와 pinned host backing 모두 같은 정책이다.

장치가 하나면 기존 `<prefix>.r0` 파일 이름과 `saved_image` string을 유지한다.
여러 장치면 `<prefix>.d0.r0`, `<prefix>.d1.r0`처럼 저장하고 auto-runtime report의
`saved_images` array에 device 순서로 복원 가능한 image spec을 넣는다.
이 경우 단일 `saved_image`는 빈 문자열이므로 한 장치의 결과를 전체 결과로 오인하지 않는다.
직접 Runtime을 사용하는 경우 `save_image(prefix, device_index)`로 선택한다.

기존 image가 padding 후 겹치거나 namespace capacity를 초과하면 이제 오류다.
모호한 기존 배치를 그대로 읽는 대신 offsets/capacity를 수정해야 한다.

## 명령 검사의 의미

GPU에서 SQE를 읽은 뒤 payload를 만지기 전에 다음을 확인한다:

- READ/WRITE opcode와 controller의 namespace ID
- 시작 LBA와 block 수가 capacity 내에 있는지 (overflow 없이 검사)
- advertised 최대 transfer 2 MiB
- payload 모드에서 non-null, 16 B 정렬 PRP1 및 필요한 page-aligned PRP2
- PRP list를 사용하는 경우 각 entry의 non-null/page alignment

BaM polling caller는 NVMe error status를 일반적으로 전달하지 않으므로 error CQE만
추가하면 이를 성공으로 오인할 수 있다. 이번 구현은 diagnostic을 출력하고 CUDA
trap으로 실행을 실패시킨다. 일반 runner는 nonzero exit를 FAIL로 기록한다.
이는 오류의 조용한 무시를 방지하는 방식이며 NVMe error/recovery 모델은 아니다.
의도적인 malformed-command probe는 별도 프로세스에서 실행한다.

`data=none`은 payload가 없으므로 PRP pointer 검사를 생략한다. 임의 GPU 주소가
실제로 할당된 주소인지까지 확인하는 검사는 없으며, malformed pointer는 CUDA
memory fault로 실패할 수 있다. Host validator는 LBA/MPS를 지원하는 power-of-two
크기로 제한하고 capacity, queue limit, 서비스 산술 범위를 확인한다.

## 재현 가능한 검증

```bash
cd gpu_emulator
python3 -m pytest tests -q
make ARCHS="80 86" -j8 all bam exp build/emu_validate
python3 scripts/check_emulator.py --gpu 0
```

`check_emulator.py`는 기존 runner의 GPU 선택, busy check, timeout, manifest,
environment/build provenance 기록을 사용한다. 각 probe의 stdout/stderr도 저장한다.

1. GPU backing에서 SSD 0에 A를 쓰고 SSD 1은 zero인지 확인한다. SSD 1에 B를
   쓴 뒤 SSD 0=A, SSD 1=B인지 읽어 검사하고, 두 저장 파일 전체도 검증한다.
2. 같은 검사를 pinned host backing에서 수행한다.
3. Opcode, LBA, namespace, null PRP1, missing PRP2, invalid PRP-list entry를
   각각 별도 프로세스로 보낸다. 특정 diagnostic + nonzero exit가 필요하며
   timeout이나 다른 이유의 실패는 테스트 실패다.

로컬 원본: `results/hardening_checks_final`, `results/hardening_smoke`,
`results/hardening_bam`, `results/hardening_write_rate` (Git에서는 제외).

## 남은 범위

- controller별 서로 다른 초기 image/profile과 dynamic reconfiguration 중 데이터
  보존은 아직 지원하지 않는다. Auto-runtime 재생성은 image를 다시 로드한다.
- unmapped image 영역의 read-zero/write-drop 정책, FIFO completion, fetch 시점
  payload 이동은 그대로다. 파일을 backing으로 지정해도 durability 모델은 아니다.
- NVMe status/recovery, FUA/flush/trim, chained PRP lists, 실제 PCIe/SSD 내부 동작,
  workload와 emulator 사이의 L2/bandwidth 간섭은 별도의 모델링 과제다.


Current hardware evidence: [A100 results](a100_results_20261009.md).
