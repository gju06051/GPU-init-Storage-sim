# Occupancy probes

How many CTAs an SM holds at once
([model changes](../../../../docs/simulator_model_changes.md#fix-dynamic-shared-memory-in-cta-limits)).

| Probe | What passes |
| --- | --- |
| `emulator_residency.cu` | Checks the SM IDs of 64 CTAs before controller registration, with one or two controllers, and after each unregister. A 108-CTA global barrier also verifies the grid limit for the remaining workload SMs. |
| `dynamic_shared.cu` | CTAs of 128 threads with 0 to 48 KB of dynamic shared memory, and 8 KB static with and without dynamic. The measured co-resident CTAs per SM equal CUDA 12.3's occupancy calculator for an A100 (`cuda_occupancy.h`: static + dynamic + 1 KB reserved, rounded up to 128 B, out of 164 KB) and the runtime's `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. It prints `DYNAMIC_SHARED case= static= dynamic= expected= runtime= peak_min= peak_max= bad= PASS` and exits 1 on a failure. |

```bash
ubench/occupancy/build.sh  # dynamic_shared_sim (sm_90 PTX, shared cudart), dynamic_shared_sm80
ubench/run_sim_probe.sh BUILD_DIR CONFIG RUN_DIR -- ubench/occupancy/dynamic_shared_sim
dynamic_shared_sm80 20000000  # on an A100: spin 20M clock ticks so each wave overlaps
```

Use an A100 configuration with 108 single-SM clusters and CTA issue stride 2
for the emulator residency check. Both runs must print `EMU_RESIDENCY … PASS`
in the run directory's `stdout.log`.

```bash
for reserved in 0 2; do
  ubench/run_sim_probe.sh BUILD_DIR CONFIG "RUN_DIR/residency-$reserved" \
    -o "-gpgpu_nvme_emu_resident_ctas $reserved;-gpgpu_max_cycle 2000000" \
    -- ubench/occupancy/emulator_residency_sim "$reserved"
done
```

- The simulator needs the A100 canonical configs (`-gpgpu_shmem_reserved_per_cta 1024`,
  `-gpgpu_shmem_alloc_granularity 128`). Without them it counts static + dynamic bytes only.
- On sm_90, `cuobjdump --dump-resource-usage` adds 1024 to SHARED for every kernel of a
  module that declares an `extern __shared__` array (this probe: 1024 and 9216). That is the
  driver's reserve. The simulator's ptxas counts are for sm_80
  (`-gpgpu_occupancy_sm_number 80`: 0 and 8192) and add the reserve once.
