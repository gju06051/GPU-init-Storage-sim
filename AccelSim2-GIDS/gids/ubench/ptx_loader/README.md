# PTX-loader probes

Functional checks of how the simulator lays out a kernel's PTX
([model changes](../../../../docs/simulator_model_changes.md#fix-extern-shared-arrays-after-the-static-ones)).

| Probe | What passes |
| --- | --- |
| `extern_shared.cu` | Static and `extern __shared__` arrays of one kernel do not overlap, and all extern arrays of a kernel start at one 16-byte-aligned address. It prints `EXTERN_SHARED <kernel> block= static= dyn= dyn16= mismatches= PASS` and exits 1 on a failure. |

```bash
ubench/ptx_loader/build.sh  # extern_shared_sim: sm_90 PTX, shared cudart
ubench/run_sim_probe.sh BUILD_DIR CONFIG RUN_DIR -- ubench/ptx_loader/extern_shared_sim
```
