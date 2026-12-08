"""A100 GPU 2, local_probe under Nsight Compute (../gpu2/ncu_w64_raw.csv.gz): ten kernels at 221,184 threads (64 warps
an SM), 128 iterations, in launch order.  Prints the counters per warp per loop iteration (the frame set-up and the
last load are included: 44 stores and 1 load a warp, i.e. +0.34 and +0.01), the request interface per SM, and the
percentages as reported."""
import csv, gzip
from pathlib import Path
D = Path(__file__).resolve().parent.parent / "gpu2"
NAMES = ["ldl", "stl", "mix", "gld", "gst", "ldl64", "stl_l8", "ldl_acq", "mix_acq", "gld_acq"]
rows = list(csv.reader(gzip.open(D / "ncu_w64_raw.csv.gz", "rt"))); hdr = rows[0]
def num(x):
    try: return float(x.replace(",", ""))
    except ValueError: return float("nan")
tab = {n: {h: num(v) for h, v in zip(hdr, r)} for r, n in zip(rows[2:], NAMES)}
WARPS, ITERS, SMS = 221184 // 32, 128, 108
def show(title, metrics, scale, fmt="{:11.2f}"):
    print(title); print(f"{'':64s}" + "".join(f"{n:>11s}" for n in NAMES))
    for m in metrics:
        if m in hdr: print(f"  {m:62s}" + "".join(fmt.format(tab[n][m] * scale) for n in NAMES))
show("per warp per iteration:", [
    "smsp__inst_executed.sum", "smsp__inst_executed_op_local_ld.sum", "smsp__inst_executed_op_local_st.sum",
    "smsp__inst_executed_op_global_ld.sum", "smsp__inst_executed_op_global_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum", "l1tex__t_requests_pipe_lsu_mem_local_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read.sum", "l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_write.sum",
    "l1tex__lsu_writeback_active_mem_lg.sum", "l1tex__m_l1tex2xbar_write_sectors_mem_lg_op_st.sum",
    "l1tex__m_xbar2l1tex_read_sectors_mem_lg_op_ld.sum", "lts__t_sectors_op_write.sum", "lts__t_sectors_op_read.sum"], 1.0 / WARPS / ITERS)
show("\nthe SM's request interface to the crossbar, cycles per SM per iteration:",
     ["l1tex__m_l1tex2xbar_req_cycles_active.sum", "l1tex__m_l1tex2xbar_req_cycles_stalled.sum"], 1.0 / SMS / ITERS, "{:11.1f}")
show("\ncycles of one iteration (the slowest SM):", ["sm__cycles_elapsed.max"], 1.0 / ITERS, "{:11.1f}")
show("\npercentages:", [m for m in hdr if m.endswith(".pct") or "pct_of_peak" in m], 1.0, "{:11.1f}")
