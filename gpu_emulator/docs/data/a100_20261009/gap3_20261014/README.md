# Gap3 measurement snapshot

Evidence for [the October 13–14 gap analysis](../../../../../docs/a100_gaps_20261013.md).
These are experimental calibration probes, not a replacement for the published
whole-validation results. Whole validation was deferred by the user on October 14;
the canonical simulator config was not changed.

`summary.json` combines A100 measurements with simulated kernel cycles, explicitly
listing missing calibration cells, instruction probes, and campaign exit status.
It contains both the original model and the experimental options, the per-warp
L2-side groups, all instruction latency/throughput ratios, the selected framework
smoke results, and input/build SHA-256 hashes. `checks.json` records the build and
focused correctness checks.

Raw A100 records are preserved in these directories:

- `a100_round1/`: October 13 atomic, instruction, hit, and occupancy measurements.
- `a100_round2/`: October 14 hit measurements with per-warp spans and SM IDs. The
  final single-warp emulator pair is provisional because another GPU user arrived.
- `a100_remaining/`: the clean repeated emulator pairs, occupancy ladder, and
  hit-profile manifests after GPU 2 became free again. Use these emulator pairs.
  Its exit code 1 records the intentional interruption of the following full-set
  Louvain profile; it does not invalidate the preceding completed measurements.
- `a100_fw_source/`: all five missing framework source profiles, exit code 0.
  Each selects the first matching invocation in `direct pass 1`, application
  replay, no cache flushing, and the `SourceCounters` section. Full logs of both
  interrupted full-set attempts remain in the ignored result directories; the
  earlier campaign also retains its failure manifest here.

`ncu_*.json` contains source-sampling summaries imported from Nsight Compute
reports: sampled waiting PCs and stall reasons, not intrinsic instruction
latencies. BaM and direct-control kernels are separate records. A report with no
matching source records is an error, not evidence of zero stalls.

`instruction_partition.json` and `atomic_partition.json` describe any partitioned
simulator work and its controls. Instruction probes each launch one CTA; controls
checked a one-SM configuration against 108 SMs before partitioning. Atomic and hit
probes use the full 108-SM configuration. The original calibration build is m19;
the scoreboard ownership fix and focused checks use m20_gap3.

Simulator CUDA event times measure host time and must not be compared with A100
event times. The summary uses simulated `gpu_sim_cycle` for kernel throughput,
and divides simulated `%clock64` spans by four. Atomic throughput is GPU-wide
operations/core cycle; instruction throughput is warp operations/cycle on one SM.

Full simulator logs, simulator performance CSVs, and binary Nsight reports remain
in the ignored local directories `gpu_emulator/results/gap3_20261013/` and
`gpu_emulator/results/gap3_20261014/`. The committed snapshot omits those large
binary and host-time logs. Regeneration commands are in the linked analysis.
