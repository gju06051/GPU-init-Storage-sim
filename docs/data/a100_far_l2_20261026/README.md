# Far-L2 probes on the A100, 2026-10-26

Summaries of the campaigns behind [the far-L2 report](../../a100_far_l2_20261026.md): October 26's, and the
gap sweep and the page step of October 28. GPU 1 of the shared A100 80GB PCIe server (UUID
`GPU-fixture-B`, PCI 25:00.0), 1,410 MHz, MIG off; no other process used it before
or after any command.

| File | Content |
| --- | --- |
| `summary.json` | `analyze_far_l2.py --json`: L2 side of every SM, the targets' home side per offset, one row per `atomic_probe` cell (matrix, ladder), one per BaM hit run, the Nsight Compute cells |
| `summary.md` | the same as tables (`--md`) |
| `env.jsonl` | `env_probe` at the start and the end: SM clock, `%globaltimer` step, time slicing |
| `raw_sha256.txt` | SHA-256 of every raw file of the run |
| `sim_off.json`, `sim_t100.json` … `sim_t350.json`, `sim_t160.md` | `analyze_far_l2.py --sim`: the same cells on the simulator (canonical A100 config, 16 iterations) with `-gpgpu_l2_numa_copy_serialize` off and at T = 100–350 |
| `sim_raw_sha256.txt` | SHA-256 of the simulator runs' records, logs and configs |
| `sim_model_t80.json`, `sim_model_t80.md`, `sim_model_t160.json`, `sim_model_t70_t130.json` | the revised model (`-gpgpu_l2_numa_copy_turn_mode 3`, `-gpgpu_cctl_ivall_mshr 1`) at T = 80, 160 and 70–130 |
| `sim_parts_t160.json` | T = 160 with one part of the revision only: turn mode 3 (`m3_t160`), the L1 change (`iv_t160`), turn mode 1 (`m1_t160`) |
| `sim_model_gap.json`, `sim_model_gap.md` | `pair_gap_weak` with 0–8,000 cycles between the slot read and the release: the model off (`gap_off`), at T = 80 and at 160 |
| `sim_model_checks.json` | the controls with every option off (`ctl_off`), and turn mode 0 at T = 160 against the first version (`v0_t160`) |
| `sim_model_raw_sha256.txt` | SHA-256 of the revised model's runs' records, logs and configs |
| `frameworks_far80.json`, `frameworks_far80.md` | `compare_far_l2_frameworks.py`: the 47 framework variants in each mode with the model off, its L1 part only and the model at T = 80, against the A100 (kernel time, both passes) and against off, with the model's counters |
| `frameworks_raw_sha256.txt` | SHA-256 of the framework runs' records, logs and commands |
| `gap_summary.json`, `gap_summary.md` | `analyze_far_l2.py` on the October 28 gap sweep: L2 sides, the targets' home side, one row per gap and process (`pair_gap_weak`, 0–8,000 cycles) and three of `pair_acqrel_weak` (`ctl_r*`) |
| `gap_env.jsonl` | the gap sweep's `env_probe` at its start and end |
| `gap_raw_sha256.txt` | SHA-256 of every raw file of the gap sweep |
| `page_summary.json`, `page_summary.md` | `analyze_far_l2.py` on the October 28 page step: L2 sides, the targets' home side, one row per process of `pair_acqrel_weak` (`ctl_r*`) and `pair_page_weak` (`page_r*`), and BaM's hit cell with (`nostats/*`) and without (`nopage/*`) its read of the page, three runs each |
| `page_env.jsonl` | the page step's `env_probe` at its start and end |
| `page_raw_sha256.txt` | SHA-256 of every raw file of the page step |
| `sim_model_page.json`, `sim_model_page.md` | the page step's cells on the simulator: the model off (`page_off`, `nopage_off`), at T = 80 and at 160 |

The raw records (every warp's span, SM and chunk timestamps; the Nsight Compute reports) are 37 MB
and stay outside Git: `/workspace/measurement/tmp/farl2_20261026/results/` on the server and
`gpu_emulator/results/far_l2_20261026/results/` in the lab checkout (copied and checked against
`raw_sha256.txt`). The gap sweep's (3 MB) are in `gpu_emulator/results/far_l2_gap_20261027/` (checked against
`gap_raw_sha256.txt`, as was the server's copy before it was removed on October 28). The page step's (1.4 MB) are
in `/workspace/measurement/tmp/farl2_page_20261028/` on the server (`results/`, `chain.log`, `chain.sh`) and
`gpu_emulator/results/far_l2_page_20261028/` (checked against `page_raw_sha256.txt`).

The A100 binaries were built from `e6bf777` plus the `atomic_probe.cu` of `7931d75` (provenance
`b4960302a1b2-dirty-dba33438`) with `gpu_emulator/a100/far_l2_build.sh`; `far_l2_a100.sh` ran them.
Side a holds SM 0 (62 SMs); side b's 46 SMs equal the canonical configs' `-gpgpu_l2_far_sms`, measured on GPU 2.
The gap sweep's binaries were built with the same script from a clone at `df845fa` (provenance
`a48c269007f6`, the last commit to touch their sources) and run by its `gap` step. The page step's were built
from a clone at `609e087` (provenance `609e0871962a`; `nopage` is `nostats` plus `hit_no_page_read.patch`) and
run by its `page` step; their SASS equals the lab's builds.

The simulator runs are in the lab checkout's `gpu_emulator/results/far_l2_sim_20261026/` (one directory per
setting; `t160`, `set_t160`, `ladder_t160` and `hit_t160` make up T = 160) and
`gpu_emulator/results/hitdiag_20261026/` (`base`: option off before the first simulator change;
`offcheck`: option off after it). `v2_*` and `offcheck_v2` are a variant in which far loads crossing without a
copy also took a turn; it gave the same results in every cell and was not kept.

The revised model's runs are in `gpu_emulator/results/far_l2_v2_20261026/` (one directory per setting: `m3iv_t*` the
model at each T, `m3_t160`, `iv_t160`, `m1_t160` its parts, `gap_m3iv_t*` (0, 500, 1,000, 2,000 cycles) and
`gap2_m3iv_t*` (250, 4,000, 8,000) the gap sweep, `gap_off` all seven gaps with the model off, `ctl_off` and `v0_t160` the
checks), built from the commit that adds `-gpgpu_cctl_ivall_mshr`.

The framework runs, from the same build, are in `gpu_emulator/results/`: BaM's device code in
`fwcheck_off_20261026` and `simdev_off_20261026` (off), `simdev_l1only_20261026` and `simdev_far80_20261026`;
the direct kernels in `fwcheck_direct_20261026` and `direct_off_20261026` (off, the other variants from
m13d) and `direct_far80_20261026`.

The page step's simulator runs are in `gpu_emulator/results/far_l2_v2_20261026/` too: `page_off`,
`page_m3iv_t80` and `page_m3iv_t160` (`pair_acqrel_weak`, `pair_page_weak` and BaM's hit cell), `nopage_off`,
`nopage_m3iv_t80` and `nopage_m3iv_t160` (BaM's hit cell without its read of the page). `page_m3iv_t160`'s BaM
cell was stopped before it finished and is left out; the report uses `m3iv_t160`'s. They come from a simulator
build of `99e094c` and probe binaries whose PTX equals `609e087`'s (provenance `6c00e23685a3-dirty-d2a14807`).
