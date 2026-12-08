# A100을 1/8로 줄인 BaM 캠페인

[campaign.json](campaign.json)은 [bam_a100](../bam_a100/README.md) 캠페인을 1/8 크기 A100에서 돌린다. 전체 A100을 채우는 입력은 시뮬레이션 시간이 너무 길어서, GPU와 입력을 함께 1/8로 줄여 SM 하나가 받는 일을 같게 둔다.

| 항목 | 전체 (`bam_a100`) | 1/8 (`bam_a100_eighth`) |
| --- | --- | --- |
| GPU | 108 SM, 40 HBM2e 채널, 40 MiB L2 | 14 SM, 5 채널, 5 MiB L2 ([설정](../../accelsim/canonical/a100_hbm2e_eighth_5ch.gpgpusim.config)) |
| PCIe 링크 | 없음 | 방향당 3.125 GB/s (PCIe 4.0 x16을 25 GB/s로 잡은 1/8) |
| 주소 변환 | `ampere_a100` | `ampere_a100_eighth` (SM 14개의 GPC TLB 배치) |
| 프레임워크 캐시, 그리드 | 64 MiB, 106 SM 기준 | 8 MiB, 13 SM 기준 |
| 입력 티어 | `sim32m`, `sim128m`, `sim512m` | `sim4m`, `sim16m`, `sim64m` (같은 캐시 대비 비율) |
| SSD | Optane, 기본 4개 | 같음 |

SSD 성능은 줄이지 않는다. 4 KiB 페이지에서 Optane 4개는 1/8 링크를 채우고, 전체 A100에서 4개(약 24.5 GB/s)가 PCIe 4.0 x16을 거의 채우는 것과 같은 상태가 된다. 512 B처럼 명령 수가 한계인 조건은 1/8 쪽 SSD가 상대적으로 넉넉하다.

```bash
python3 AccelSim2-GIDS/gids/scripts/run_uarch_campaign.py --campaign AccelSim2-GIDS/gids/configs/campaigns/bam_a100_eighth/campaign.json \
  --configs 4k --tiers sim4m --no-numa --list
```

[full_link25.json](full_link25.json)은 같은 빌드의 전체 A100에 25 GB/s 링크를 둔 비교용 캠페인이다. 1/8 결과가 전체 A100을 대신하는지는 두 캠페인에서 같은 workload를 `sim32m`(전체)과 `sim4m`(1/8)으로 돌려 확인한다.
