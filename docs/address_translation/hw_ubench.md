# A100 address-translation microbenchmarks

The hardware reference is an A100 80GB PCIe (108 SMs), measured with the
repository's `gpu_tlb` probes. The canonical A100 profile uses these
measurements; H100 remains an extrapolation.

## Results

| Measurement | A100 result |
| --- | --- |
| L1 TLB | 16 entries per SM |
| GPC-level sharing | 8-SM domains in the measured groups |
| GPC hit over L1 | +10.2 cycles |
| Shared TLB hit over L1 | approximately +121 cycles on side A, +174 on side B |
| Page walk | about +431 cycles in the first-touch probe; +461 in the large chase |
| Range fill | one walk makes 16 mapped pages available at GPC level |
| Kernel-launch flush | no flush in the tested ordinary launch gaps |
| 2 MiB-page capacity | beyond about 2,048 ranges, accesses walk |

Dependent `.cg` pointer chases bypass L1 data caching. CUDA VMM aliases hold
physical data residency constant while changing virtual translations; timing
differences isolate translation costs. Shared-TLB latency depends on the
requesting SM's L2 side. First-touch and repeated-chase walk measurements
have different cache states and should not be substituted for one another.

These observations are specific to the measured driver, GPU and allocation
conditions. VMM mapping changes can invalidate translations and are distinct
from an ordinary kernel launch.

## Evidence and reproduction

- [Raw TLB records](../../gpu_emulator/docs/data/a100_20261009/config_ubench/cfg_tlb/tlb.json)
  and [additional sweeps](../../gpu_emulator/docs/data/a100_20261009/config_ubench/cfg_tlb_extra/).
- [A100 measurement tables](../../gpu_emulator/docs/data/a100_20261009/config_ubench/config_ubench_tables.md).
- [Final component ratios](../../gpu_emulator/docs/data/a100_20261009/component_ratios_20261103.json)
  and [README calibration](../readme_calibration.md).
- [Profile and assumptions](hw_profile.md), [model design](design.md),
  [simulator validation](validation.md).

```bash
cd AccelSim2-GIDS/gids/ubench/gpu_tlb
make ARCH=80
python3 run_gpu_tlb_ubench.py --gpu 0 --out a100.json --md a100.md
```

The command above runs hardware probes. To regenerate tables from already
recorded data, run `gpu_emulator/a100/analyze_config_ubench.py --data
gpu_emulator/docs/data/a100_20261009/config_ubench` from the repository root.
