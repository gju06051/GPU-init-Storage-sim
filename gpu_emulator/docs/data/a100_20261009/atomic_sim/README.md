# atomic_probe in the simulator (2026-10-12)

`gpu_emulator/src/atomic_probe.cu` built for the simulator (`make BUILD=build/sim build/sim/simprobe/atomic_probe`)
and run on the canonical A100 config by [`a100/atomic_sim.sh`](../../../../a100/atomic_sim.sh): six targets (one word,
one sector, one word per sector of a line, 8 and 32 adjacent lines, 4,096 lines), six operations, one lane a warp
(64, 1,024 and 6,912 warps, 64 atomics a thread) and 32 lanes (64 and 1,024 warps, 16 a thread). The A100's are
campaign step 3 (`../atomic`, `../atomic64`, 128 atomics a thread).

| File | Model |
| --- | --- |
| `base.json` | the 2026-10-11 model (GPGPU-Sim's atomics at the line's L2 sub-partition) |
| `m13.json` | this round's: 80 atomic units over 512-byte chunks (`-gpgpu_atomic_units`), loads issued ahead within 8 registers |

Each maps `target|op|lanes|warps` to atomics per SM cycle over the GPU (`a100/analyze_atomic.py --export`);
`python3 a100/analyze_atomic.py docs/data/a100_20261009/atomic_sim/base.json docs/data/a100_20261009/atomic_sim/m13.json`
prints them next to the A100's.
