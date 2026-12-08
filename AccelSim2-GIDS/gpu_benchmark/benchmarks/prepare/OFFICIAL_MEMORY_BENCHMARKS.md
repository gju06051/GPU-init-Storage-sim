# Official Memory Benchmark Notes

Official memory-style proxies are now used as native AccelSim controls or as
inputs for future GIDS storage-backed proxy design. A row becomes a GIDS row
only when one storage-backed allocation is registered through the GIDS window
API.

Use the native GIDS runner presets:

```bash
cd AccelSim2-GIDS
./gids/scripts/run_fixed_backend_matrix.py \
  --backend gids \
  --gids-base-backend native \
  --preset accelsim_gids_system_check \
  --benchmarks micro_l2_access_grain \
  --gids-dram-cache-path native \
  --gids-control-path native
```
