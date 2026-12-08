# Independent-thread-scheduling probes

How one warp's diverged lanes share the warp, on an A100 (2026-10-11) and in the
simulator: the measurements behind `-gpgpu_simt_its`, `-gpgpu_its_loop_joins` and
`-gpgpu_nanosleep_*`
([docs/independent_thread_scheduling_20261011.md](../../../../docs/independent_thread_scheduling_20261011.md);
A100 outputs in
[`gpu_emulator/docs/data/a100_20261009/its/`](../../../../gpu_emulator/docs/data/a100_20261009/its/)).

| Test | Output | What it shows |
| --- | --- | --- |
| `sleep` | `ITS sleep threads= ns= min= med= max=` | `__nanosleep`'s duration (`-gpgpu_nanosleep_min_ns`, `_scale`) |
| `release` | `ITS release mode= lanes=` (exit times), `release_lane0` (lane 0 per flag) | waiting lanes leave a spin loop while the lock holder still runs (yield) |
| `scan` | `ITS scan_seen` / `scan_done work= k= lanes=` | detection of completions posted at once, with `k` atomics (and fences) after it |
| `chains` | `ITS chains mode= n= lanes=` | diverged paths without yields run one after the other |
| `merge` | `ITS merge loop_heads= active_per_head=` | reconvergence in a loop that breaks out of its branches (`-gpgpu_its_loop_joins`) |
| `masks` | `ITS masks groups= match= atom= cycles= per_round=` | `__shfl_sync` / `__any_sync` with each thread group's own member mask (as BaM's page coalescing), optionally `__match_any_sync` masks and an atomic and fence per group: the groups do not run one after another (2026-10-12) |

```bash
ARCH=80 ubench/its/build.sh --sim        # its_gpu (sm_80), its_sim (the simulator: %clock64 / 4)
ubench/its/its_gpu [test]                 # on the GPU CUDA_VISIBLE_DEVICES names
python3 ubench/its/analyze_its.py A100=its_a100.txt sim=RUN/stdout.log
```
