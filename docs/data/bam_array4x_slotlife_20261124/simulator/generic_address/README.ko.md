# 108개 SM에서 PTX64 스택 포인터 주소 변환 검증

SQ ticket 앞뒤를 계측한 4배 array에서 첫 1 SSD 시뮬레이션이 `generic_to_shared()`의 주소 범위 검사로 종료됐다. 원본 CUDA에서 4 KiB 읽기를 담당하는 레인은 함수 안의 48바이트 구조체에 시각을 저장한다. PTX는 구조체 주소를 `cvta.local.u64`로 범용 포인터로 변환하고 여기에 `st.u64`를 발행한다. A100 GPU 2 SASS와 시뮬레이터용 PTX의 ptxas 출력 모두 스택 프레임은 48바이트다. 기존 random 원본, CQ·도어벨 계측판, 512바이트 순차 대조군의 실행 커널에는 이 변환이 등장하지 않는다. [커널별 PTX 검사](kernel_scope.json)

기존 모델은 SM 80개분의 thread-local 및 shared 주소를 정적 범위로 예약한다. SM 80·스레드 0의 local+0이 `0xbf880000`으로 변환된다. 이 값은 shared 구역의 시작점이다. SM 81의 local+0은 `0xc1880000`, SM 80의 shared+0은 `0xc0000000`으로 변환되며 두 값 모두 모델의 global heap 주소 범위에 들어간다. 회귀 검사는 이전 라이브러리를 직접 호출해 이 세 경우의 주소 공간 분류를 재현한다. [원래 라이브러리 검사 결과](base_check.json)

SQ 단계 진단에서는 동결한 라이브러리의 범용 포인터 변환 함수만 교체했다. SM 0–79에는 기존 주소를 사용하고, SM 80 이상에는 64비트 포인터의 서로 다른 상위 주소 구역을 사용한다. 범용 주소를 다시 thread-local 또는 shared 오프셋으로 되돌린 뒤 동일한 타이밍 경로를 따른다. SM 108개, SM당 스레드 2,048개에서 local 오프셋 세 개의 왕복 663,552건, shared 왕복 324건, global 대조 주소 6개가 통과했다. 틀린 SM과 스레드로 변환하려는 경우도 검사했다. 이 실험의 적용 범위는 PTX64이고, 모델의 기존 스레드당 16 KiB local 및 SM당 96 KiB shared 주소 구역을 사용한다. [코드 차이](change.patch) · [검사 코드](check.cc) · [보정 라이브러리 검사 결과](fixed_check.json) · [라이브러리 SHA-256과 컴파일 옵션](build.json)

실험 디렉터리 `bam_array4x_slotlife_20261124/sim/recovery/invalid_80sm`에 첫 실패와 중단한 이전 시도의 로그를 보존했다. 동일한 CUDA 코드·입력·옵션으로 실행한 수정 후 결과는 `sim/sqstages/{1,4}`에 기록한다.

기존 1 SSD·192 thread·4 cache slot 원본 array도 새 라이브러리에서 재실행했다. 이전 원본과 커널 343,865사이클, NVMe 명령 13건이 같았다. NVMe 명령별 시각, PTX 명령 통계, warp 이벤트 파일의 SHA-256도 모두 일치했다. [원본 경로 재실행 검증](normal_parity.json)
