# Independent thread scheduling on the A100 (2026-10-11)

GPU 2 of the shared A100 server, from `/workspace/measurement/tmp/its_20261011/`
([the model](../../../../../docs/independent_thread_scheduling_20261011.md)).

| File | What |
| --- | --- |
| `its_a100.txt`, `its_a100_2.txt` | `gids/ubench/its/its_probe.cu` (`ARCH=80 build.sh`): `sleep`, `release`, `merge`; then `scan` with fences and the fixed `chains` (the first run's `chains` loops were optimised away; `analyze_its.py` takes the later file's tests) |
| `raw_warp1q32.csv`, `.json` | `queue_bench --ssd=custom --lat-ns=0 --miops=0 --ps-per-byte=0 --io=4096 --path=raw --data=none --verify=0 --emu-sms=6 --threads=32 --reqs=8 --trace-every=1`: one row per command, lanes in order (slot = lane × 8 + iteration) |
| `its_masks_a100.txt` | `its_probe masks` (2026-10-12), three A100 runs (`/workspace/measurement/tmp/host_20261011/its/`): cycles a round of `__shfl_sync` + `__any_sync` with 1–32 member-mask groups, with `__match_any_sync` masks, with an atomic and a fence per group leader |
| `its_sim_20261011.txt`, `its_sim_20261012.txt` | the simulator's `ITS` lines on the canonical A100 config: the 2026-10-11 model (`release`, `scan`, `chains`, `merge`, `sleep`) and this round's (atomic units, a fence per thread group, loads issued ahead; with `masks`) |
| `queue_bench_sm80.sass.gz`, `its_probe_sm80.sass` | `cuobjdump -sass` of the two binaries: `BSSY`/`BSYNC`, `BREAK`, `YIELD` placement |
