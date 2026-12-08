# Start-up reads of uninitialised memory: option widths, PTX sim mode, ptxinfo lexer

Found and fixed on October 4, 2026, on `fix/gids-uninit-reads` (from
`fix/gids-child-stream-id`, `63b1747`). No result moves: on the 16
preflight rows, `summary.csv` and stdout are identical.

## Symptom

After the [stream-ID fix](kernel_stream_id_fix_20261004.md), valgrind
memcheck (`--track-origins=yes`) on the AT graph cc preflight still reported
55 error contexts in the first 13,702 cycles. They fall into three groups:

| Group | Contexts | Read in |
| --- | --- | --- |
| `OPT_BOOL` options stored in `int`s | 9 | `param_to_shared`, `ptx_exec_inst` (every executed instruction), `gpgpu_t` constructor |
| `g_ptx_sim_mode` | 4 | `read_sim_environment_variables` |
| ptxinfo lexer column | 42 | `ptxinfo.l`, 7 rules |

## Causes

- **Option widths.** `option_parser_register` takes a `void *` and writes
  the type its `option_dtype` names: 1 byte for `OPT_BOOL`, 4 for
  `OPT_INT32`/`OPT_UINT32`, 8 for `OPT_INT64`/`OPT_UINT64`.
  - `-gpgpu_ptx_convert_to_ptxplus` and `-gpgpu_ptx_inst_debug_to_file` are
    `OPT_BOOL` but were `int` members of `gpgpu_functional_sim_config`
    (allocated by `new gpgpu_sim_config`). Their upper three bytes kept heap
    contents.
  - The getters test the whole `int`, so heap contents could have switched
    on ptxplus conversion or the instruction-debug file. The fix pins both
    to the configured 0. The outputs are unchanged, and none of the 45 old
    run directories has an `inst_debug.txt`, so the old builds also ran with
    both off.
- **PTX sim mode.** `read_sim_environment_variables` prints
  `g_ptx_sim_mode` before the options are registered. Without
  `PTX_SIM_MODE_FUNC`, nothing has set it at that point.
  - Registering `-gpgpu_ptx_sim_mode` (default 0) sets it right after, and
    `cudaLaunch` reads it only later. So every launch read a defined
    value.
  - Only the start-up line `simulation mode N` read heap contents; it
    printed 0 in every run.
- **ptxinfo lexer.** `ptxinfo_data::col` is reset only by the newline rule.
  Each token on line 1 tests `col + strlen(yytext) < 1024` and copies to
  `linebuf + col` before that. Only ptxas parse-error messages print
  `linebuf`.

## Audit of all option registrations

A temporary forced-include header turned `option_parser_register` into a
macro. Per call site, it `static_assert`s that the variable has the type the
parser writes for its `option_dtype`. The nine files that register options
were compiled with it (`-fsyntax-only`): 311 registrations, 67 of them
`OPT_BOOL`.

| Mismatch | Sites |
| --- | --- |
| `OPT_BOOL` into `int`: the two above, `-gpgpu_ptx_use_cuobjdump`, `-gpgpu_experimental_lib_support` | 4 |
| `OPT_UINT32` into `bool`: `-dram_dual_bus_interface`; each write also covers the next member, `seperate_write_queue_enabled` (offsets 492 and 493) | 1 |
| `OPT_INT32` into `size_t`: the stack, heap, sync-depth and pending-launch limits; upper four bytes unset (read only by `cudaDeviceGetLimit`) | 4 |
| `OPT_INT32` into `bool`: `-gpgpu_memlatency_stat` (see below) | 1 |
| Same size, other type (`unsigned`, `long`, enums, `const char *`) | 52 |

## Fix

| Commit | Change |
| --- | --- |
| `3cf41b5` | The four `OPT_BOOL` members are `bool`; the `cuda_sim` constructor sets `g_ptx_sim_mode` to 0; `ptxinfo_data` zero-initialises `linebuf` and `col` |
| `6e84b16` | `dual_bus_interface` is `unsigned`; the four limits are registered as `OPT_UINT64` |

The options parse as before: an `OPT_BOOL` option still takes a bare flag
and only 0 or 1, and `-dram_dual_bus_interface` still takes any unsigned
value.

## Not changed

- **`-gpgpu_memlatency_stat`** is `OPT_INT32` into a `bool`. The write
  covers only padding, but the canonical configs set 14, so the byte holds
  14.
  - GCC assumes a `bool` is 0 or 1, so
    `gpgpu_memlatency_stat & GPU_MEMLATSTAT_MC` (0x2) is always false. The
    per-bank MC statistics block is compiled out: its strings are not in
    `libcudart.so`.
  - Making the field an `int` would add that block ("Number of Memory Banks
    Accessed per Memory Operation per Warp", "position of mrq chosen") to the
    stdout of every run with these configs. That is a separate decision.
- **ptxinfo column across files.** `col` is not reset when the next ptxas
  output is parsed. Only an error message for line 1 of a later file would
  show it.
- **PTX parser line buffer.** `ptx_recognizer::col` and `linebuf` are also
  unset until the first newline, but only the parse-error printers
  (`ptx_error`) read them.

## Verification

| Check | Result |
| --- | --- |
| 8 preflights, translation off, vs the stream-ID evidence | `summary.csv` (843 columns), stdout and start-up section identical |
| 8 preflights, AT + `sm_ldst`, vs the stream-ID evidence | The same three identical |
| Memcheck on the AT cc row (`-O3 -g`), first 13,880 cycles | Before: 55 contexts (30.7 M errors in 13,702 cycles); after: 0 errors |
| Option audit after the fix | Only `-gpgpu_memlatency_stat` still has a width mismatch |
| `gids/scripts` unit tests (1,489) | The same 3 failures as on the integration tree |

`compare_stdout.py` drops everything before the first
`__cudaRegisterFunction`. That part holds the option dump and the
`simulation mode` line, so `compare_startup.py` compares it separately: as a
sorted multiset, since two threads interleave there, and the 289-line option
dump in order.

## Evidence

`AccelSim2-GIDS/gids/results/uninit_reads_20261004/` (git-ignored) holds:

- `scripts/`: the preflight runners, comparisons (`compare_all.sh`), the
  audit (`optaudit.h`, `run_audit.py`, `parse_audit.py`) and the memcheck
  wrapper.
- `preflight_red/`, `preflight_red_at/`: the 16 preflight rows
  (`uninit_fix`).
- `comparisons/`: `summary.csv`, stdout and start-up comparisons.
- `audit/`: the audit before and after the fix.
- `runs/valgrind_fix_g/`, `valgrind/`: the memcheck run and its logs.
