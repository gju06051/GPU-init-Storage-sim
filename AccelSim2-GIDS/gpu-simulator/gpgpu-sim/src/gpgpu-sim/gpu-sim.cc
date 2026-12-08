// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, George L. Yuan,
// Ali Bakhoda, Andrew Turner, Ivan Sham, Vijay Kandiah, Nikos Hardavellas,
// Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "gpu-sim.h"

#include <execinfo.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "zlib.h"

#include "dram.h"
#include "gids_backend.h"
#include "mem_fetch.h"
#include "shader.h"
#include "shader_trace.h"

#include <sys/types.h>
#include <time.h>
#include <algorithm>
#include <cstdint>
#include "addrdec.h"
#include "gids_nvme_device.h"
#include "delayqueue.h"
#include "dram.h"
#include "gpu-cache.h"
#include "gpu-misc.h"
#include "icnt_wrapper.h"
#include "l2cache.h"
#include "shader.h"
#include "stat-tool.h"
#include "uarch_trace.h"

#include "../../libcuda/gpgpu_context.h"
#include "../abstract_hardware_model.h"
#include "../cuda-sim/cuda-sim.h"
#include "../cuda-sim/cuda_device_runtime.h"
#include "../cuda-sim/ptx-stats.h"
#include "../cuda-sim/ptx_ir.h"
#include "../debug.h"
#include "../gpgpusim_entrypoint.h"
#include "../statwrapper.h"
#include "../trace.h"
#include "mem_latency_stat.h"
#include "power_stat.h"
#include "stats.h"
#include "visualizer.h"

#ifdef GPGPUSIM_POWER_MODEL
#include "power_interface.h"
#else
class gpgpu_sim_wrapper {};
#endif

#include <stdio.h>
#include <string.h>
#include <iostream>
#include <sstream>
#include <string>

// #define MAX(a, b) (((a) > (b)) ? (a) : (b)) //redefined

bool g_interactive_debugger_enabled = false;

tr1_hash_map<new_addr_type, unsigned> address_random_interleaving;

/* Clock Domains */

#define CORE 0x01
#define L2 0x02
#define DRAM 0x04
#define ICNT 0x08

#define MEM_LATENCY_STAT_IMPL

#include "mem_latency_stat.h"

void power_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-accelwattch_xml_file", OPT_CSTR,
                         &g_power_config_name, "AccelWattch XML file",
                         "accelwattch_sass_sim.xml");

  option_parser_register(opp, "-power_simulation_enabled", OPT_BOOL,
                         &g_power_simulation_enabled,
                         "Turn on power simulator (1=On, 0=Off)", "0");

  option_parser_register(opp, "-power_per_cycle_dump", OPT_BOOL,
                         &g_power_per_cycle_dump,
                         "Dump detailed power output each cycle", "0");

  option_parser_register(opp, "-hw_perf_file_name", OPT_CSTR,
                         &g_hw_perf_file_name,
                         "Hardware Performance Statistics file", "hw_perf.csv");

  option_parser_register(
      opp, "-hw_perf_bench_name", OPT_CSTR, &g_hw_perf_bench_name,
      "Kernel Name in Hardware Performance Statistics file", "");

  option_parser_register(opp, "-power_simulation_mode", OPT_INT32,
                         &g_power_simulation_mode,
                         "Switch performance counter input for power "
                         "simulation (0=Sim, 1=HW, 2=HW-Sim Hybrid)",
                         "0");

  option_parser_register(opp, "-dvfs_enabled", OPT_BOOL, &g_dvfs_enabled,
                         "Turn on DVFS for power model", "0");
  option_parser_register(opp, "-aggregate_power_stats", OPT_BOOL,
                         &g_aggregate_power_stats,
                         "Accumulate power across all kernels", "0");

  // Accelwattch Hyrbid Configuration

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_RH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_RH],
      "Get L1 Read Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_RM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_RM],
      "Get L1 Read Misses for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_WH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_WH],
      "Get L1 Write Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L1_WM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L1_WM],
      "Get L1 Write Misses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_RH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_RH],
      "Get L2 Read Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_RM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_RM],
      "Get L2 Read Misses for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_WH", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_WH],
      "Get L2 Write Hits for Accelwattch-Hybrid from Accel-Sim", "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_L2_WM", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_L2_WM],
      "Get L2 Write Misses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_CC_ACC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_CC_ACC],
      "Get Constant Cache Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_SHARED_ACC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_SHRD_ACC],
      "Get Shared Memory Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(opp, "-accelwattch_hybrid_perfsim_DRAM_RD", OPT_BOOL,
                         &accelwattch_hybrid_configuration[HW_DRAM_RD],
                         "Get DRAM Reads for Accelwattch-Hybrid from Accel-Sim",
                         "0");
  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_DRAM_WR", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_DRAM_WR],
      "Get DRAM Writes for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_NOC", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_NOC],
      "Get Interconnect Acesses for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_PIPE_DUTY", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_PIPE_DUTY],
      "Get Pipeline Duty Cycle Acesses for Accelwattch-Hybrid from Accel-Sim",
      "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_NUM_SM_IDLE", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_NUM_SM_IDLE],
      "Get Number of Idle SMs for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_CYCLES", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_CYCLES],
      "Get Executed Cycles for Accelwattch-Hybrid from Accel-Sim", "0");

  option_parser_register(
      opp, "-accelwattch_hybrid_perfsim_VOLTAGE", OPT_BOOL,
      &accelwattch_hybrid_configuration[HW_VOLTAGE],
      "Get Chip Voltage for Accelwattch-Hybrid from Accel-Sim", "0");

  // Output Data Formats
  option_parser_register(
      opp, "-power_trace_enabled", OPT_BOOL, &g_power_trace_enabled,
      "produce a file for the power trace (1=On, 0=Off)", "0");

  option_parser_register(
      opp, "-power_trace_zlevel", OPT_INT32, &g_power_trace_zlevel,
      "Compression level of the power trace output log (0=no comp, 9=highest)",
      "6");

  option_parser_register(
      opp, "-steady_power_levels_enabled", OPT_BOOL,
      &g_steady_power_levels_enabled,
      "produce a file for the steady power levels (1=On, 0=Off)", "0");

  option_parser_register(opp, "-steady_state_definition", OPT_CSTR,
                         &gpu_steady_state_definition,
                         "allowed deviation:number of samples", "8:4");
}

void memory_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_perf_sim_memcpy", OPT_BOOL,
                         &m_perf_sim_memcpy, "Fill the L2 cache on memcpy",
                         "1");
  option_parser_register(opp, "-gpgpu_simple_dram_model", OPT_BOOL,
                         &simple_dram_model,
                         "simple_dram_model with fixed latency and BW", "0");
  option_parser_register(opp, "-gpgpu_simple_dram_clock_multiplier", OPT_UINT32,
                         &simple_dram_clock_multiplier,
                         "clock multiplier for simple dram model (default = 1)",
                         "1");
  assert(simple_dram_clock_multiplier != 0);
  option_parser_register(opp, "-gpgpu_dram_scheduler", OPT_INT32,
                         &scheduler_type, "0 = fifo, 1 = FR-FCFS (defaul)",
                         "1");
  option_parser_register(opp, "-gpgpu_dram_partition_queues", OPT_CSTR,
                         &gpgpu_L2_queue_config, "i2$:$2d:d2$:$2i", "8:8:8:8");

  option_parser_register(opp, "-l2_ideal", OPT_BOOL, &l2_ideal,
                         "Use a ideal L2 cache that always hit", "0");
  option_parser_register(
      opp, "-gpgpu_cache:dl2", OPT_CSTR, &m_L2_config.m_config_string,
      "unified banked L2 data cache config "
      " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>:<set_"
      "index_fn>,<mshr>:<N>:<merge>,<mq>:<fifo_entry>,<data_port_width>",
      "S:32:128:24,L:B:m:L:P,A:192:4,32:0,32");
  option_parser_register(opp, "-gpgpu_cache:dl2_texture_only", OPT_BOOL,
                         &m_L2_texure_only, "L2 cache used for texture only",
                         "1");
  option_parser_register(
      opp, "-gpgpu_n_mem", OPT_UINT32, &m_n_mem,
      "number of memory modules (e.g. memory controllers) in gpu", "8");
  option_parser_register(opp, "-gpgpu_n_sub_partition_per_mchannel", OPT_UINT32,
                         &m_n_sub_partition_per_memory_channel,
                         "number of memory subpartition in each memory module",
                         "1");
  option_parser_register(opp, "-chiplet_partition_stride", OPT_UINT32,
                         &chiplet_partition_stride,
                         "stride for chiplet partition indexing", "8192");
  option_parser_register(
      opp, "-inter_chiplet_queue_size", OPT_UINT32, &inter_chiplet_queue_size,
      "max entries in inter-chiplet request/reply queues", "128");
  option_parser_register(opp, "-inter_chiplet_queue_latency", OPT_UINT32,
                         &inter_chiplet_queue_latency,
                         "latency (in cycles) for inter-chiplet queue", "100");
  option_parser_register(opp, "-gpgpu_n_mem_per_ctrlr", OPT_UINT32,
                         &gpu_n_mem_per_ctrlr,
                         "number of memory chips per memory controller", "1");

  option_parser_register(opp, "-gpgpu_memlatency_stat", OPT_INT32,
                         &gpgpu_memlatency_stat,
                         "track and display latency statistics 0x2 enables MC, "
                         "0x4 enables queue logs",
                         "0");
  option_parser_register(opp, "-gpgpu_frfcfs_dram_sched_queue_size", OPT_INT32,
                         &gpgpu_frfcfs_dram_sched_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(opp, "-gpgpu_dram_return_queue_size", OPT_INT32,
                         &gpgpu_dram_return_queue_size,
                         "0 = unlimited (default); # entries per chip", "0");
  option_parser_register(opp, "-gpgpu_dram_buswidth", OPT_UINT32, &busW,
                         "default = 4 bytes (8 bytes per cycle at DDR)", "4");
  option_parser_register(
      opp, "-gpgpu_dram_burst_length", OPT_UINT32, &BL,
      "Burst length of each DRAM request (default = 4 data bus cycle)", "4");
  option_parser_register(opp, "-dram_data_command_freq_ratio", OPT_UINT32,
                         &data_command_freq_ratio,
                         "Frequency ratio between DRAM data bus and command "
                         "bus (default = 2 times, i.e. DDR)",
                         "2");
  option_parser_register(
      opp, "-gpgpu_dram_timing_opt", OPT_CSTR, &gpgpu_dram_timing_opt,
      "DRAM timing parameters = "
      "{nbk:tCCD:tRRD:tRCD:tRAS:tRP:tRC:CL:WL:tCDLR:tWR:nbkgrp:tCCDL:tRTPL}",
      "4:2:8:12:21:13:34:9:4:5:13:1:0:0");
  option_parser_register(opp, "-gpgpu_l2_rop_latency", OPT_UINT32, &rop_latency,
                         "ROP queue latency (default 85)", "85");
  option_parser_register(
      opp, "-gpgpu_l2_far_sms", OPT_CSTR, &l2_far_sms_opt,
      "SMs on the L2's second side, ids and ranges (e.g. 62-107); an access "
      "to the other half of the L2 sub-partitions pays -gpgpu_l2_far_latency",
      "");
  option_parser_register(opp, "-gpgpu_l2_far_latency", OPT_UINT32,
                         &l2_far_latency,
                         "extra ROP latency of an L2 access from the other "
                         "side (default 0: one L2 side)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_l2_numa_copies", OPT_UINT32, &l2_numa_copies,
      "L2 halves keep copies of each other's lines (GA100): a weak or .nc load "
      "from the other side leaves a copy that later weak loads hit without "
      "-gpgpu_l2_far_latency; strong loads, atomics and stores reach the "
      "line's half and drop or keep the copy as measured (numa_probe). 0: off; "
      "1: copies cost latency only (a directory per sub-partition); 2: lines "
      "live in their half's sub-partitions and channels "
      "(-gpgpu_l2_numa_home_stride) and copies are lines of the requesting "
      "half's L2, taking its room",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_numa_home_stride", OPT_UINT32, &l2_numa_home_stride,
      "bytes after which a line's L2 half alternates (GA100: 8192; default 0: "
      "the line's sub-partition decides)",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_numa_copy_lines", OPT_UINT32, &l2_numa_copy_lines,
      "copies each sub-partition tracks for the other half, 16-way LRU "
      "(default 0: as many as its L2 lines)",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_numa_copy_serialize", OPT_UINT32, &l2_numa_copy_serialize,
      "with -gpgpu_l2_numa_copies: L2 cycles each fill or drop of a line's "
      "copy holds that line's copy traffic, one turn per request; a weak load "
      "from the other half that makes a copy, or reads one still in a turn, "
      "replies once the turns before it are done (an A100's far half reading "
      "atomic lines with weak loads: docs/a100_far_l2_20261026.md). Default "
      "0: fills and drops overlap",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_numa_copy_turn_mode", OPT_UINT32, &l2_numa_copy_turn_mode,
      "with -gpgpu_l2_numa_copy_serialize, bits: 1, the sectors one warp "
      "instruction sends to a line share its turn (an A100 charges a warp's "
      "access to a line, not its sectors); 2, a turn starts when its request "
      "reaches the L2, so one that waits for no other turn replies in its far "
      "latency (default 0: each request's own turn, from when its reply would "
      "be ready)",
      "0");
  option_parser_register(
      opp, "-gpgpu_l2_dram_fill_bytes", OPT_UINT32, &l2_dram_fill_bytes,
      "bytes an L2 read miss fetches from DRAM: 64 also fetches the other "
      "sector of the 64-byte half line if it is not in the L2 (an A100, "
      "numa_probe); default 0: the missing sector alone",
      "0");
  option_parser_register(
      opp, "-gpgpu_atomic_units", OPT_UINT32, &atomic_units,
      "units that perform the SMs' global atomics, chosen by address chunk "
      "(-gpgpu_atomic_unit_shift); a unit serves one request at a time (an "
      "A100's 80 L2 slices: atomic_probe); default 0: an atomic is an L2 access",
      "0");
  option_parser_register(opp, "-gpgpu_atomic_unit_shift", OPT_UINT32,
                         &atomic_unit_shift,
                         "log2 of the address chunk one atomic unit serves "
                         "(an A100: 9, adjacent lines share a slice)",
                         "9");
  option_parser_register(opp, "-gpgpu_atomic_unit_queue", OPT_UINT32,
                         &atomic_unit_queue,
                         "L2 cycles of work an atomic unit has queued before "
                         "the L2 sub-partition holds its next atomic at the "
                         "head of its input queue (back-pressure; default 0: "
                         "no limit, the replies wait in the L2)",
                         "0");
  option_parser_register(opp, "-gpgpu_atomic_unit_lines", OPT_UINT32,
                         &atomic_unit_lines,
                         "lines an atomic unit keeps: a request on one of them "
                         "costs -gpgpu_atomic_cost_hit",
                         "4");
  option_parser_register(opp, "-gpgpu_atomic_cost_hit", OPT_FLOAT,
                         &atomic_cost_hit,
                         "L2 cycles of an atomic on a line the unit keeps", "1");
  option_parser_register(opp, "-gpgpu_atomic_cost_red", OPT_FLOAT,
                         &atomic_cost_red,
                         "L2 cycles of a reduction on another line", "1");
  option_parser_register(opp, "-gpgpu_atomic_cost_ret", OPT_FLOAT,
                         &atomic_cost_ret,
                         "L2 cycles of an atomic returning its old value on "
                         "another line",
                         "1");
  option_parser_register(opp, "-gpgpu_atomic_cost_cas", OPT_FLOAT,
                         &atomic_cost_cas,
                         "L2 cycles of a compare-and-swap on another line", "1");
  option_parser_register(opp, "-gpgpu_atomic_cost_load", OPT_FLOAT,
                         &atomic_cost_load,
                         "L2 cycles a sector a load of a line an atomic unit "
                         "keeps takes the unit, after the unit's queued "
                         "atomics (default 0: loads do not see the units)",
                         "0");
  option_parser_register(opp, "-dram_latency", OPT_UINT32, &dram_latency,
                         "DRAM latency (default 30)", "30");
  option_parser_register(opp, "-dram_dual_bus_interface", OPT_UINT32,
                         &dual_bus_interface,
                         "dual_bus_interface (default = 0) ", "0");
  option_parser_register(opp, "-dram_bnk_indexing_policy", OPT_UINT32,
                         &dram_bnk_indexing_policy,
                         "dram_bnk_indexing_policy (0 = normal indexing, 1 = "
                         "Xoring with the higher bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_bnkgrp_indexing_policy", OPT_UINT32,
                         &dram_bnkgrp_indexing_policy,
                         "dram_bnkgrp_indexing_policy (0 = take higher bits, 1 "
                         "= take lower bits) (Default = 0)",
                         "0");
  option_parser_register(opp, "-dram_seperate_write_queue_enable", OPT_BOOL,
                         &seperate_write_queue_enabled,
                         "Seperate_Write_Queue_Enable", "0");
  option_parser_register(opp, "-dram_write_queue_size", OPT_CSTR,
                         &write_queue_size_opt, "Write_Queue_Size", "32:28:16");
  option_parser_register(
      opp, "-dram_elimnate_rw_turnaround", OPT_BOOL, &elimnate_rw_turnaround,
      "elimnate_rw_turnaround i.e set tWTR and tRTW = 0", "0");
  option_parser_register(opp, "-icnt_flit_size", OPT_UINT32, &icnt_flit_size,
                         "icnt_flit_size", "32");
  // SST mode activate
  option_parser_register(opp, "-SST_mode", OPT_BOOL, &SST_mode, "SST mode",
                         "0");
  // LRC config
  option_parser_register(opp, "-gpgpu_lrc_enabled", OPT_BOOL, &lrc_enabled,
                         "Enable load request coalescer", "0");
  option_parser_register(opp, "-gpgpu_lrc_max_entries", OPT_UINT32,
                         &lrc_max_entries,
                         "Maximum number of entries in the LRC queue", "256");
  option_parser_register(
      opp, "-gpgpu_lrc_max_merged", OPT_UINT32, &lrc_max_merged,
      "Maximum number of requests that can be merged in a single entry", "32");
  m_address_mapping.addrdec_setoption(opp);
}

void shader_core_config::reg_options(class OptionParser *opp) {
  option_parser_register(opp, "-gpgpu_simd_model", OPT_INT32, &model,
                         "1 = post-dominator", "1");
  option_parser_register(
      opp, "-gpgpu_shader_core_pipeline", OPT_CSTR,
      &gpgpu_shader_core_pipeline_opt,
      "shader core pipeline config, i.e., {<nthread>:<warpsize>}", "1024:32");
  option_parser_register(opp, "-gpgpu_tex_cache:l1", OPT_CSTR,
                         &m_L1T_config.m_config_string,
                         "per-shader L1 texture cache  (READ-ONLY) config "
                         " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
                         "alloc>,<mshr>:<N>:<merge>,<mq>:<rf>}",
                         "8:128:5,L:R:m:N,F:128:4,128:2");
  option_parser_register(
      opp, "-gpgpu_const_cache:l1", OPT_CSTR, &m_L1C_config.m_config_string,
      "per-shader L1 constant memory cache  (READ-ONLY) config "
      " {<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>,<mshr>:<N>:<"
      "merge>,<mq>} ",
      "64:64:2,L:R:f:N,A:2:32,4");
  option_parser_register(
      opp, "-gpgpu_cache:il1", OPT_CSTR, &m_L1I_config.m_config_string,
      "shader L1 instruction cache config "
      " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_"
      "alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<mq>} ",
      "N:64:128:16,L:R:f:N:L,S:2:48,4");
  option_parser_register(opp, "-gpgpu_cache:dl1", OPT_CSTR,
                         &m_L1D_config.m_config_string,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_l1_cache_write_ratio", OPT_UINT32,
                         &m_L1D_config.m_wr_percent, "L1D write ratio", "0");
  option_parser_register(opp, "-gpgpu_l1_banks", OPT_UINT32,
                         &m_L1D_config.l1_banks, "The number of L1 cache banks",
                         "1");
  option_parser_register(opp, "-gpgpu_l1_banks_byte_interleaving", OPT_UINT32,
                         &m_L1D_config.l1_banks_byte_interleaving,
                         "l1 banks byte interleaving granularity", "32");
  option_parser_register(opp, "-gpgpu_l1_banks_hashing_function", OPT_UINT32,
                         &m_L1D_config.l1_banks_hashing_function,
                         "l1 banks hashing function", "0");
  option_parser_register(opp, "-gpgpu_l1_latency", OPT_UINT32,
                         &m_L1D_config.l1_latency, "L1 Hit Latency", "1");
  option_parser_register(
      opp, "-gpgpu_l1_bypass_latency", OPT_UINT32,
      &m_L1D_config.l1_bypass_latency,
      "cycles a global access that bypasses the L1D (ld.global.cg) spends in "
      "the L1 pipeline before the interconnect, as it passes the L1TEX stage "
      "on the hardware (an A100 takes the same time for a .cg load and a weak "
      "load that hit the L2, numa_probe); default 0: straight to the "
      "interconnect",
      "0");
  option_parser_register(
      opp, "-gpgpu_l1_store_interval", OPT_FLOAT,
      &m_L1D_config.l1_store_interval,
      "cycles between the store sectors an SM's write-through L1D sends to "
      "the L2 (an A100 with every SM storing: 2.0-2.1 a 32-byte sector, stack "
      "and global stores alike, local_probe); a waiting store holds the read "
      "requests behind it; default 0: one request a cycle, stores included",
      "0");
  option_parser_register(opp, "-gpgpu_smem_latency", OPT_UINT32, &smem_latency,
                         "smem Latency", "3");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefL1", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefL1,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_cache:dl1PrefShared", OPT_CSTR,
                         &m_L1D_config.m_config_stringPrefShared,
                         "per-shader L1 data cache config "
                         " {<sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<"
                         "alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<"
                         "mq>:<fifo_entry>,<data_port_width> | none}",
                         "none");
  option_parser_register(opp, "-gpgpu_gmem_skip_L1D", OPT_BOOL, &gmem_skip_L1D,
                         "global memory access skip L1D cache (implements "
                         "-Xptxas -dlcm=cg, default=no skip)",
                         "0");

  option_parser_register(opp, "-gpgpu_perfect_mem", OPT_BOOL,
                         &gpgpu_perfect_mem,
                         "enable perfect memory mode (no cache miss)", "0");
  option_parser_register(
      opp, "-n_regfile_gating_group", OPT_UINT32, &n_regfile_gating_group,
      "group of lanes that should be read/written together)", "4");
  option_parser_register(
      opp, "-gpgpu_clock_gated_reg_file", OPT_BOOL, &gpgpu_clock_gated_reg_file,
      "enable clock gated reg file for power calculations", "0");
  option_parser_register(
      opp, "-gpgpu_clock_gated_lanes", OPT_BOOL, &gpgpu_clock_gated_lanes,
      "enable clock gated lanes for power calculations", "0");
  option_parser_register(opp, "-gpgpu_shader_registers", OPT_UINT32,
                         &gpgpu_shader_registers,
                         "Number of registers per shader core. Limits number "
                         "of concurrent CTAs. (default 8192)",
                         "8192");
  option_parser_register(
      opp, "-gpgpu_registers_per_block", OPT_UINT32, &gpgpu_registers_per_block,
      "Maximum number of registers per CTA. (default 8192)", "8192");
  option_parser_register(opp, "-gpgpu_ignore_resources_limitation", OPT_BOOL,
                         &gpgpu_ignore_resources_limitation,
                         "gpgpu_ignore_resources_limitation (default 0)", "0");
  option_parser_register(
      opp, "-gpgpu_shader_cta", OPT_UINT32, &max_cta_per_core,
      "Maximum number of concurrent CTAs in shader (default 32)", "32");
  option_parser_register(
      opp, "-gpgpu_num_cta_barriers", OPT_UINT32, &max_barriers_per_cta,
      "Maximum number of named barriers per CTA (default 16)", "16");
  option_parser_register(opp, "-gpgpu_n_clusters", OPT_UINT32, &n_simt_clusters,
                         "number of processing clusters", "10");
  option_parser_register(opp, "-gpgpu_n_cores_per_cluster", OPT_UINT32,
                         &n_simt_cores_per_cluster,
                         "number of simd cores per cluster", "3");
  option_parser_register(opp, "-gpgpu_n_cluster_ejection_buffer_size",
                         OPT_UINT32, &n_simt_ejection_buffer_size,
                         "number of packets in ejection buffer", "8");
  option_parser_register(
      opp, "-gpgpu_n_ldst_response_buffer_size", OPT_UINT32,
      &ldst_unit_response_queue_size,
      "number of response packets in ld/st unit ejection buffer", "2");
  option_parser_register(
      opp, "-gpgpu_shmem_per_block", OPT_UINT32, &gpgpu_shmem_per_block,
      "Size of shared memory per thread block or CTA (default 48kB)", "49152");
  option_parser_register(
      opp, "-gpgpu_shmem_reserved_per_cta", OPT_UINT32,
      &gpgpu_shmem_reserved_per_cta,
      "Shared memory the driver reserves for each CTA that uses shared memory, "
      "counted in CTA limits and the L1 carve-out (sm_80+: 1024)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_alloc_granularity", OPT_UINT32,
      &gpgpu_shmem_alloc_granularity,
      "Unit a CTA's shared memory (static + dynamic + reserve) is rounded up "
      "to (sm_80+: 128; 0 = none)",
      "0");
  option_parser_register(
      opp, "-gpgpu_shmem_size", OPT_UINT32, &gpgpu_shmem_size,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_shmem_option", OPT_CSTR,
                         &gpgpu_shmem_option,
                         "Option list of shared memory sizes", "0");
  option_parser_register(
      opp, "-gpgpu_unified_l1d_size", OPT_UINT32,
      &m_L1D_config.m_unified_cache_size,
      "Size of unified data cache(L1D + shared memory) in KB", "0");
  option_parser_register(opp, "-gpgpu_adaptive_cache_config", OPT_BOOL,
                         &adaptive_cache_config, "adaptive_cache_config", "0");
  option_parser_register(
      opp, "-gpgpu_shmem_sizeDefault", OPT_UINT32, &gpgpu_shmem_sizeDefault,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(
      opp, "-gpgpu_shmem_size_PrefL1", OPT_UINT32, &gpgpu_shmem_sizePrefL1,
      "Size of shared memory per shader core (default 16kB)", "16384");
  option_parser_register(opp, "-gpgpu_shmem_size_PrefShared", OPT_UINT32,
                         &gpgpu_shmem_sizePrefShared,
                         "Size of shared memory per shader core (default 16kB)",
                         "16384");
  option_parser_register(
      opp, "-gpgpu_shmem_num_banks", OPT_UINT32, &num_shmem_bank,
      "Number of banks in the shared memory in each shader core (default 16)",
      "16");
  option_parser_register(
      opp, "-gpgpu_shmem_limited_broadcast", OPT_BOOL, &shmem_limited_broadcast,
      "Limit shared memory to do one broadcast per cycle (default on)", "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_mem_unit_ports", OPT_INT32, &mem_unit_ports,
      "The number of memory transactions allowed per core cycle", "1");
  option_parser_register(opp, "-gpgpu_shmem_warp_parts", OPT_INT32,
                         &mem_warp_parts,
                         "Number of portions a warp is divided into for shared "
                         "memory bank conflict check ",
                         "2");
  option_parser_register(
      opp, "-gpgpu_warpdistro_shader", OPT_INT32, &gpgpu_warpdistro_shader,
      "Specify which shader core to collect the warp size distribution from",
      "-1");
  option_parser_register(
      opp, "-gpgpu_warp_issue_shader", OPT_INT32, &gpgpu_warp_issue_shader,
      "Specify which shader core to collect the warp issue distribution from",
      "0");
  option_parser_register(opp, "-gpgpu_local_mem_map", OPT_BOOL,
                         &gpgpu_local_mem_map,
                         "Mapping from local memory space address to simulated "
                         "GPU physical address space (default = enabled)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_reg_banks", OPT_INT32,
                         &gpgpu_num_reg_banks,
                         "Number of register banks (default = 8)", "8");
  option_parser_register(
      opp, "-gpgpu_reg_bank_use_warp_id", OPT_BOOL, &gpgpu_reg_bank_use_warp_id,
      "Use warp ID in mapping registers to banks (default = off)", "0");
  option_parser_register(opp, "-gpgpu_sub_core_model", OPT_BOOL,
                         &sub_core_model,
                         "Sub Core Volta/Pascal model (default = off)", "0");
  option_parser_register(opp, "-gpgpu_enable_specialized_operand_collector",
                         OPT_BOOL, &enable_specialized_operand_collector,
                         "enable_specialized_operand_collector", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sp,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_units_dp,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_units_sfu,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_int",
                         OPT_INT32, &gpgpu_operand_collector_num_units_int,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_tensor_core",
                         OPT_INT32,
                         &gpgpu_operand_collector_num_units_tensor_core,
                         "number of collector units (default = 4)", "4");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_units_mem,
                         "number of collector units (default = 2)", "2");
  option_parser_register(opp, "-gpgpu_operand_collector_num_units_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_units_gen,
                         "number of collector units (default = 0)", "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_in_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_in_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_in_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_in_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sp,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_dp",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_dp,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_sfu",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_sfu,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_int",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_int,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_operand_collector_num_out_ports_tensor_core", OPT_INT32,
      &gpgpu_operand_collector_num_out_ports_tensor_core,
      "number of collector unit in ports (default = 1)", "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_mem",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_mem,
                         "number of collector unit in ports (default = 1)",
                         "1");
  option_parser_register(opp, "-gpgpu_operand_collector_num_out_ports_gen",
                         OPT_INT32, &gpgpu_operand_collector_num_out_ports_gen,
                         "number of collector unit in ports (default = 0)",
                         "0");
  option_parser_register(opp, "-gpgpu_coalesce_arch", OPT_INT32,
                         &gpgpu_coalesce_arch,
                         "Coalescing arch (GT200 = 13, Fermi = 20)", "13");
  option_parser_register(opp, "-gpgpu_a100_atomic_add_lane_order", OPT_BOOL,
                         &a100_atomic_add_lane_order,
                         "A100 lane order for contending relaxed GPU "
                         "atom.add.u32/u64 (coalescing arch 80, whole warp)", "0");
  option_parser_register(opp, "-gpgpu_a100_atomic_or_lane_order", OPT_BOOL,
                         &a100_atomic_or_lane_order,
                         "A100 lane order for returning GPU-scope acquire or "
                         "relaxed atom.or.b32 on one global word", "0");
  option_parser_register(opp, "-gpgpu_num_sched_per_core", OPT_INT32,
                         &gpgpu_num_sched_per_core,
                         "Number of warp schedulers per core", "1");
  option_parser_register(opp, "-gpgpu_max_insn_issue_per_warp", OPT_INT32,
                         &gpgpu_max_insn_issue_per_warp,
                         "Max number of instructions that can be issued per "
                         "warp in one cycle by scheduler (either 1 or 2)",
                         "2");
  option_parser_register(opp, "-gpgpu_dual_issue_diff_exec_units", OPT_BOOL,
                         &gpgpu_dual_issue_diff_exec_units,
                         "should dual issue use two different execution unit "
                         "resources (Default = 1)",
                         "1");
  // PTX memory ordering: RTX 3090 (sm_86) measurements in core cycles,
  // docs/memory_order_timing_20261003.md. 0 restores the untimed ordering
  // (fences wait for the warp's loads only; flush_l1 invalidates at each).
  option_parser_register(
      opp, "-gpgpu_memory_order_model", OPT_BOOL, &memory_order_model,
      "time PTX memory ordering: fences, release and acquire accesses, L1 "
      "bypass of .gpu/.sys relaxed, acquire and volatile loads (default = 1)",
      "1");
  option_parser_register(opp, "-gpgpu_fence_latency_cta", OPT_UINT32,
                         &fence_latency_cta,
                         ".cta fence (MEMBAR.CTA) latency (default = 7)", "7");
  option_parser_register(
      opp, "-gpgpu_fence_latency_gpu", OPT_UINT32, &fence_latency_gpu,
      ".gpu fence latency after global-memory instructions on the SM since "
      "the warp's previous fence, CCTL.IVALL included (default = 320)",
      "320");
  option_parser_register(
      opp, "-gpgpu_fence_latency_gpu_idle", OPT_UINT32,
      &fence_latency_gpu_idle,
      ".gpu fence latency with none since then (default = 198)", "198");
  option_parser_register(
      opp, "-gpgpu_fence_latency_gpu_store", OPT_UINT32,
      &fence_latency_gpu_store,
      "explicit .gpu fence latency when the SM's global-memory instructions "
      "since the warp's previous fence were stores only (an A100: 338 against "
      "401 after a load, mo_fence.cu; a release access's MEMBAR keeps "
      "-gpgpu_fence_latency_gpu); default 0: -gpgpu_fence_latency_gpu",
      "0");
  option_parser_register(
      opp, "-gpgpu_fence_latency_gpu_atomic", OPT_UINT32,
      &fence_latency_gpu_atomic,
      "explicit .gpu fence latency when they include an atomic or reduction "
      "(an A100: 421); default 0: -gpgpu_fence_latency_gpu",
      "0");
  option_parser_register(opp, "-gpgpu_fence_latency_sys", OPT_UINT32,
                         &fence_latency_sys,
                         ".sys fence latency (default = 2210)", "2210");
  option_parser_register(
      opp, "-gpgpu_fence_interval_cta", OPT_UINT32, &fence_interval_cta,
      "cycles between .cta fences on one SM (default = 7)", "7");
  option_parser_register(
      opp, "-gpgpu_fence_interval_gpu", OPT_UINT32, &fence_interval_gpu,
      "cycles between .gpu/.sys fences on one SM (default = 9)", "9");
  option_parser_register(
      opp, "-gpgpu_cctl_ivall_latency", OPT_UINT32, &cctl_ivall_latency,
      "CCTL.IVALL after a .gpu/.sys acquire access (default = 6)", "6");
  option_parser_register(
      opp, "-gpgpu_cctl_ivall_mshr", OPT_BOOL, &cctl_ivall_mshr,
      "an L1 invalidation (CCTL.IVALL after an acquire or a fence) also covers "
      "the misses in flight: a load after it does not merge into a miss sent "
      "before it, whose fill leaves no line (default = 0: they merge and fill)",
      "0");
  option_parser_register(
      opp, "-gpgpu_cctl_ivall_keep_local", OPT_BOOL, &cctl_ivall_keep_local,
      "an L1 invalidation (CCTL.IVALL) leaves the sectors of thread-local "
      "memory that the SM's own stores wrote, as an A100 does (local_probe: "
      "stack reloads go on hitting under an acquire per iteration); default = "
      "0: it drops every line",
      "0");
  // docs/red_nonblocking_20261003.md
  option_parser_register(
      opp, "-gpgpu_red_nonblocking", OPT_BOOL, &red_nonblocking,
      "a red (atomic without a destination) performs its read-modify-writes "
      "at issue and does not hold its warp (default = 1)",
      "1");
  option_parser_register(
      opp, "-gpgpu_dep_latency_model", OPT_BOOL, &dep_latency_model,
      "an ALU-class instruction's result is there for a dependent one its "
      "dependent-issue latency after issue (-gpgpu_ptx_op_costs, else its "
      "class latency), not after writeback; an instruction of several SASS "
      "instructions takes that many issue cycles (default = 0)",
      "0");
  option_parser_register(
      opp, "-gpgpu_pc_sample_period", OPT_UINT32, &gpgpu_pc_sample_period,
      "every N core cycles each scheduler counts each of its warps' state "
      "(pc_sample_state, shader.h) at its next PC; the counts go to "
      "-gpgpu_pc_sample_file at each kernel's statistics. Sampling reads "
      "state only and does not change timing (default = 0, off)",
      "0");
  option_parser_register(
      opp, "-gpgpu_pc_sample_file", OPT_CSTR, &gpgpu_pc_sample_file,
      "-gpgpu_pc_sample_period's rows (kernel uid, kernel, PC, state, "
      "stage, samples); <file>.map gives each PC's PTX file, line and text",
      "gids_pc_samples.tsv");
  option_parser_register(
      opp, "-gpgpu_uarch_trace", OPT_UINT32, &gpgpu_uarch_trace,
      "1: split every memory request's life into stages (translation, SM, "
      "each mem_fetch_status) per request class and, with "
      "-gpgpu_pc_sample_period, name the stage of the request a stalled "
      "warp waits for; request rows go to -gpgpu_uarch_trace_file at each "
      "kernel's statistics (uarch_trace.h). Reads state only and does not "
      "change timing (default = 0, off)",
      "0");
  option_parser_register(
      opp, "-gpgpu_uarch_trace_file", OPT_CSTR, &gpgpu_uarch_trace_file,
      "-gpgpu_uarch_trace's request rows (kernel uids, kernels, class, "
      "field, key, value)",
      "gids_uarch_requests.tsv");
  option_parser_register(
      opp, "-gpgpu_atom_nonblocking", OPT_BOOL, &atom_nonblocking,
      "an atomic with a destination performs its read-modify-writes and "
      "writes its destination at issue; the scoreboard holds the destination "
      "until the reply returns, the warp goes on (default = 0)",
      "0");
  option_parser_register(opp, "-gpgpu_simt_core_sim_order", OPT_INT32,
                         &simt_core_sim_order,
                         "Select the simulation order of cores in a cluster "
                         "(0=Fix, 1=Round-Robin)",
                         "1");
  option_parser_register(
      opp, "-gpgpu_pipeline_widths", OPT_CSTR, &pipeline_widths_string,
      "Pipeline widths "
      "ID_OC_SP,ID_OC_DP,ID_OC_INT,ID_OC_SFU,ID_OC_MEM,OC_EX_SP,OC_EX_DP,OC_EX_"
      "INT,OC_EX_SFU,OC_EX_MEM,EX_WB,ID_OC_TENSOR_CORE,OC_EX_TENSOR_CORE",
      "1,1,1,1,1,1,1,1,1,1,1,1,1");
  option_parser_register(opp, "-gpgpu_tensor_core_avail", OPT_UINT32,
                         &gpgpu_tensor_core_avail,
                         "Tensor Core Available (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sp_units", OPT_UINT32,
                         &gpgpu_num_sp_units, "Number of SP units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_dp_units", OPT_UINT32,
                         &gpgpu_num_dp_units, "Number of DP units (default=0)",
                         "0");
  option_parser_register(opp, "-gpgpu_num_int_units", OPT_UINT32,
                         &gpgpu_num_int_units,
                         "Number of INT units (default=0)", "0");
  option_parser_register(opp, "-gpgpu_num_sfu_units", OPT_UINT32,
                         &gpgpu_num_sfu_units, "Number of SF units (default=1)",
                         "1");
  option_parser_register(opp, "-gpgpu_num_tensor_core_units", OPT_UINT32,
                         &gpgpu_num_tensor_core_units,
                         "Number of tensor_core units (default=1)", "0");
  option_parser_register(
      opp, "-gpgpu_num_mem_units", OPT_UINT32, &gpgpu_num_mem_units,
      "Number if ldst units (default=1) WARNING: not hooked up to anything",
      "1");
  option_parser_register(
      opp, "-gpgpu_scheduler", OPT_CSTR, &gpgpu_scheduler_string,
      "Scheduler configuration: < lrr | gto | two_level_active > "
      "If "
      "two_level_active:<num_active_warps>:<inner_prioritization>:<outer_"
      "prioritization>"
      "For complete list of prioritization values see shader.h enum "
      "scheduler_prioritization_type"
      "Default: gto",
      "gto");

  option_parser_register(
      opp, "-gpgpu_concurrent_kernel_sm", OPT_BOOL, &gpgpu_concurrent_kernel_sm,
      "Support concurrent kernels on a SM (default = disabled)", "0");
  option_parser_register(opp, "-gpgpu_perfect_inst_const_cache", OPT_BOOL,
                         &perfect_inst_const_cache,
                         "perfect inst and const cache mode, so all inst and "
                         "const hits in the cache(default = disabled)",
                         "0");
  option_parser_register(
      opp, "-gpgpu_inst_fetch_throughput", OPT_INT32, &inst_fetch_throughput,
      "the number of fetched intruction per warp each cycle", "1");
  option_parser_register(opp, "-gpgpu_reg_file_port_throughput", OPT_INT32,
                         &reg_file_port_throughput,
                         "the number ports of the register file", "1");

  for (unsigned j = 0; j < SPECIALIZED_UNIT_NUM; ++j) {
    std::stringstream ss;
    ss << "-specialized_unit_" << j + 1;
    option_parser_register(opp, ss.str().c_str(), OPT_CSTR,
                           &specialized_unit_string[j],
                           "specialized unit config"
                           " {<enabled>,<num_units>:<latency>:<initiation>,<ID_"
                           "OC_SPEC>:<OC_EX_SPEC>,<NAME>}",
                           "0,4,4,4,4,BRA");
  }
  option_parser_register(
      opp, "-gpgpu_opndcoll_model", OPT_UINT32, &opndcoll_model,
      "Detailed operand collector model (0=DETAILED, 1=SIMPLE)", "0");
  option_parser_register(opp, "-gpgpu_trywait_max_retries", OPT_UINT32,
                         &gpgpu_trywait_max_retries,
                         "Max TRYWAIT retry attempts before giving up "
                         "(default: 5)",
                         "5");
  option_parser_register(opp, "-gpgpu_trywait_retry_cycles", OPT_UINT32,
                         &gpgpu_trywait_retry_cycles,
                         "Stall cycles between TRYWAIT retries "
                         "(default: 200)",
                         "200");
  option_parser_register(opp, "-gpgpu_n_chiplet_partition", OPT_INT32,
                         &n_chiplet, "Number of chiplet partitions. Default: 2",
                         "1");
  option_parser_register(opp, "-gpgpu_chiplet_interleave", OPT_UINT32,
                         &chiplet_interleave,
                         "Chiplet TPC mapping: 0 = contiguous (first/second "
                         "half), 1 = interleaved (even/odd TPC). Default: 0",
                         "0");
  option_parser_register(
      opp, "-chiplet_mem_stride", OPT_INT32, &chiplet_mem_stride,
      "Memory stride for chiplet partitioning. Default: 8192", "8192");
}

void gpgpu_sim_config::reg_options(option_parser_t opp) {
  gpgpu_functional_sim_config::reg_options(opp);
  m_shader_config.reg_options(opp);
  m_memory_config.reg_options(opp);
  power_config::reg_options(opp);
  m_vm_config.reg_options(opp);
  option_parser_register(opp, "-gpgpu_max_cycle", OPT_INT64, &gpu_max_cycle_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_insn", OPT_INT64, &gpu_max_insn_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_cta", OPT_INT32, &gpu_max_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(opp, "-gpgpu_max_completed_cta", OPT_INT32,
                         &gpu_max_completed_cta_opt,
                         "terminates gpu simulation early (0 = no limit)", "0");
  option_parser_register(
      opp, "-gpgpu_runtime_stat", OPT_CSTR, &gpgpu_runtime_stat,
      "display runtime statistics such as dram utilization {<freq>:<flag>}",
      "10000:0");
  option_parser_register(
      opp, "-gpgpu_host_timing", OPT_BOOL, &gpgpu_host_timing,
      "accept legacy GIDS host-stage timing switch; Accel-Sim 2.0 uses its "
      "native performance counters",
      "0");
  option_parser_register(
      opp, "-gpgpu_gids_completion_driven_drain", OPT_BOOL,
      &gpgpu_gids_completion_driven_drain,
      "after -gpgpu_max_cycle is reached, keep cycling while GIDS has "
      "outstanding work (0=off, 1=on)",
      "0");
  option_parser_register(
      opp, "-gpgpu_gids_completion_drain_max_extra_cycle", OPT_INT64,
      &gpgpu_gids_completion_drain_max_extra_cycle,
      "maximum extra cycles for GIDS completion drain (0 = unlimited)",
      "0");
  option_parser_register(opp, "-liveness_message_freq", OPT_INT64,
                         &liveness_message_freq,
                         "Minimum number of seconds between simulation "
                         "liveness messages (0 = always print)",
                         "1");
  option_parser_register(opp, "-gpgpu_compute_capability_major", OPT_UINT32,
                         &gpgpu_compute_capability_major,
                         "Major compute capability version number", "7");
  option_parser_register(opp, "-gpgpu_compute_capability_minor", OPT_UINT32,
                         &gpgpu_compute_capability_minor,
                         "Minor compute capability version number", "0");
  option_parser_register(opp, "-gpgpu_flush_l1_cache", OPT_BOOL,
                         &gpgpu_flush_l1_cache,
                         "Flush L1 cache at the end of each kernel call", "0");
  option_parser_register(opp, "-gpgpu_flush_l2_cache", OPT_BOOL,
                         &gpgpu_flush_l2_cache,
                         "Flush L2 cache at the end of each kernel call", "0");
  option_parser_register(
      opp, "-gpgpu_deadlock_detect", OPT_BOOL, &gpu_deadlock_detect,
      "Stop the simulation at deadlock (1=on (default), 0=off)", "1");
  option_parser_register(
      opp, "-gpgpu_ptx_instruction_classification", OPT_INT32,
      &(gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification),
      "if enabled will classify ptx instruction types per kernel (Max 255 "
      "kernels now)",
      "0");
  option_parser_register(
      opp, "-gpgpu_ptx_sim_mode", OPT_INT32,
      &(gpgpu_ctx->func_sim->g_ptx_sim_mode),
      "Select between Performance (default) or Functional simulation (1)", "0");
  option_parser_register(opp, "-gpgpu_clock_domains", OPT_CSTR,
                         &gpgpu_clock_domains,
                         "Clock Domain Frequencies in MhZ {<Core Clock>:<ICNT "
                         "Clock>:<L2 Clock>:<DRAM Clock>}",
                         "500.0:2000.0:2000.0:2000.0");
  option_parser_register(
      opp, "-gpgpu_max_concurrent_kernel", OPT_INT32, &max_concurrent_kernel,
      "maximum kernels that can run concurrently on GPU, set this value "
      "according to max resident grids for your compute capability",
      "32");
  option_parser_register(
      opp, "-gpgpu_cta_issue_restart", OPT_UINT32, &gpgpu_cta_issue_restart,
      "a kernel launched while no other kernel runs issues its first block to "
      "the first SM of the issue order, so every launch of a grid places its "
      "blocks alike, as an A100 does (cta_place); default 0: the round robin "
      "continues from the previous kernel",
      "0");
  option_parser_register(
      opp, "-gpgpu_kernel_start_latency", OPT_UINT32,
      &gpgpu_kernel_start_latency,
      "cycles a kernel waits after its launch on the GPU before its first "
      "block, counted in the kernel's time (an A100 takes ~1 us for an empty "
      "one-block kernel, kernel_launch); unlike -gpgpu_kernel_launch_latency "
      "the GIDS runner leaves it as configured; default 0",
      "0");
  option_parser_register(
      opp, "-gpgpu_nvme_fetch_ns", OPT_UINT32, &gpgpu_nvme_fetch_ns,
      "NVMe device for BaM's own device code (gidsSimNvmeRegister): ns from "
      "a store to an SQ tail doorbell to the fetch of the new commands; "
      "default 0",
      "0");
  option_parser_register(
      opp, "-gpgpu_nvme_post_ns", OPT_UINT32, &gpgpu_nvme_post_ns,
      "NVMe device: ns from a command's due time (the service model) to its "
      "completion entry; default 0",
      "0");
  option_parser_register(
      opp, "-gpgpu_nvme_emu_warps", OPT_UINT32, &gpgpu_nvme_emu_warps,
      "Persistent GPU emulator warps shared by all registered NVMe queues "
      "(0 selects independent event-driven controllers)", "0");
  option_parser_register(
      opp, "-gpgpu_nvme_emu_a100_copy_service", OPT_BOOL,
      &gpgpu_nvme_emu_a100_copy_service,
      "Model measured A100 GPU-resident queue service and CQ publication for "
      "copy-mode controllers (16 service warps; default off)", "0");
  option_parser_register(
      opp, "-gpgpu_nvme_emu_resident_ctas", OPT_UINT32,
      &gpgpu_nvme_emu_resident_ctas,
      "Full-SM persistent emulator CTAs across all registered controllers. "
      "Each occupies one SM in configured block placement order (0 disables).",
      "0");
  option_parser_register(
      opp, "-gpgpu_nvme_emu_fetch_work_ns", OPT_UINT32,
      &gpgpu_nvme_emu_fetch_work_ns,
      "Queue service warp occupancy per fetched command, including payload copy (ns)", "0");
  option_parser_register(
      opp, "-gpgpu_nvme_emu_post_work_ns", OPT_UINT32,
      &gpgpu_nvme_emu_post_work_ns,
      "Queue service warp occupancy per posted completion (ns)", "0");
  option_parser_register(
      opp, "-gpgpu_nvme_emu_visit_ns", OPT_UINT32, &gpgpu_nvme_emu_visit_ns,
      "Fixed GPU emulator work per active queue visit (ns); combine a ready "
      "fetch and ready completion in the same visit when enabled", "0");
  option_parser_register(
      opp, "-gpgpu_nvme_emu_payload_ps_per_byte", OPT_UINT32,
      &gpgpu_nvme_emu_payload_ps_per_byte,
      "GPU emulator work moving the payload per transferred byte (ps/B)", "0");
  option_parser_register(
      opp, "-gpgpu_nvme_link_gbps", OPT_FLOAT, &gpgpu_nvme_link_gbps,
      "the GPU's PCIe link on the device-code NVMe path: GB/s (10^9 B/s) of "
      "payload a direction, shared by every controller; a command completes no "
      "earlier than its payload's turn on the link (a rate envelope with no "
      "latency of its own); default 0: no link",
      "0");
  option_parser_register(
      opp, "-gpgpu_simt_its", OPT_BOOL, &gpgpu_simt_its,
      "independent thread scheduling (Volta and later): convergence barriers "
      "at post-dominators that a yielding thread (a spinning loop's back edge, "
      "nanosleep) leaves, one group of a warp issuing until it yields, waits "
      "or sleeps, warp-synchronous instructions waiting for their member "
      "mask; default 0: the post-dominator stack",
      "0");
  option_parser_register(
      opp, "-gpgpu_its_taken_first", OPT_BOOL, &gpgpu_its_taken_first,
      "with -gpgpu_simt_its, run a divergent branch's taken path first "
      "(default 0: the fall-through path, as an A100 runs the if-side first)",
      "0");
  option_parser_register(
      opp, "-gpgpu_its_yield_load", OPT_BOOL, &gpgpu_its_yield_load,
      "with -gpgpu_simt_its, a yielding loop whose first memory access is a "
      "load yields right after that load, as ptxas places YIELD (the A100's "
      "SASS of the its probes and BaM's queues); a loop that begins with an "
      "atomic or a fence yields at its back edge. Default 0: every yielding "
      "loop at its back edge",
      "0");
  option_parser_register(
      opp, "-gpgpu_its_yield_after_load", OPT_BOOL,
      &gpgpu_its_yield_after_load,
      "with -gpgpu_simt_its, a group that takes a spinning loop's back edge "
      "yields after its next load or branch (ptxas hoists the loop's first "
      "loads above YIELD, so they are in flight while other groups run); "
      "default 0: at the back edge",
      "0");
  option_parser_register(
      opp, "-gpgpu_its_group_fence", OPT_BOOL, &gpgpu_its_group_fence,
      "with -gpgpu_simt_its and -gpgpu_memory_order_model, a fence holds only "
      "the group that issued it when the warp has no store, reduction or load "
      "in flight to drain, as on an A100 (gids/ubench/its scan with fences); "
      "default 0: the whole warp",
      "0");
  option_parser_register(
      opp, "-gpgpu_its_loop_joins", OPT_BOOL, &gpgpu_its_loop_joins,
      "with -gpgpu_simt_its, a divergent branch in a loop that one path breaks "
      "out of reconverges at its join inside the loop (the loop head where the "
      "paths meet only at their back edges), the breaking threads leaving that "
      "barrier and waiting after the loop (ptxas's BSSY/BSYNC and BREAK; an "
      "A100 keeps such a merge loop's warp together, gids/ubench/its merge); "
      "default 0: at the post-dominator after the loop alone",
      "0");
  option_parser_register(
      opp, "-gpgpu_nanosleep_min_ns", OPT_UINT32, &gpgpu_nanosleep_min_ns,
      "shortest nanosleep in ns (an A100: ~1000 for any operand up to 512, "
      "gids/ubench/its); default 0: the operand",
      "0");
  option_parser_register(
      opp, "-gpgpu_nanosleep_scale", OPT_FLOAT, &gpgpu_nanosleep_scale,
      "nanosleep lasts this many times its operand (an A100: ~2); default 1",
      "1");
  option_parser_register(
      opp, "-gpgpu_cta_issue_rate", OPT_FLOAT, &gpgpu_cta_issue_rate,
      "blocks the GPU issues per cycle over all SMs, fractions accumulating "
      "(an A100: about one, kernel_launch); default 0: one per SIMT cluster "
      "per cycle",
      "0");
  option_parser_register(
      opp, "-gpgpu_cta_issue_stride", OPT_UINT32, &gpgpu_cta_issue_stride,
      "block issue order over the SIMT clusters: every stride-th cluster from "
      "0, then from 1, and so on (A100, RTX 3090: 2, one SM per TPC first); "
      "default 1: cluster order",
      "1");
  option_parser_register(
      opp, "-gpgpu_cflog_interval", OPT_INT32, &gpgpu_cflog_interval,
      "Interval between each snapshot in control flow logger", "0");
  option_parser_register(opp, "-visualizer_enabled", OPT_BOOL,
                         &g_visualizer_enabled,
                         "Turn on visualizer output (1=On, 0=Off)", "1");
  option_parser_register(opp, "-visualizer_outputfile", OPT_CSTR,
                         &g_visualizer_filename,
                         "Specifies the output log file for visualizer", NULL);
  option_parser_register(
      opp, "-visualizer_zlevel", OPT_INT32, &g_visualizer_zlevel,
      "Compression level of the visualizer output log (0=no comp, 9=highest)",
      "6");
  // size_t limits: OPT_INT32 left their upper four bytes unset
  option_parser_register(opp, "-gpgpu_stack_size_limit", OPT_UINT64,
                         &stack_size_limit, "GPU thread stack size", "1024");
  option_parser_register(opp, "-gpgpu_heap_size_limit", OPT_UINT64,
                         &heap_size_limit, "GPU malloc heap size ", "8388608");
  option_parser_register(opp, "-gpgpu_runtime_sync_depth_limit", OPT_UINT64,
                         &runtime_sync_depth_limit,
                         "GPU device runtime synchronize depth", "2");
  option_parser_register(opp, "-gpgpu_runtime_pending_launch_count_limit",
                         OPT_UINT64, &runtime_pending_launch_count_limit,
                         "GPU device runtime pending launch count", "2048");
  option_parser_register(opp, "-trace_enabled", OPT_BOOL, &Trace::enabled,
                         "Turn on traces", "0");
  option_parser_register(opp, "-trace_components", OPT_CSTR, &Trace::config_str,
                         "comma seperated list of traces to enable. "
                         "Complete list found in trace_streams.tup. "
                         "Default none",
                         "none");
  option_parser_register(
      opp, "-trace_sampling_core", OPT_INT32, &Trace::sampling_core,
      "The core which is printed using CORE_DPRINTF. Default 0", "0");
  option_parser_register(opp, "-trace_sampling_memory_partition", OPT_INT32,
                         &Trace::sampling_memory_partition,
                         "The memory partition which is printed using "
                         "MEMPART_DPRINTF. Default -1 (i.e. all)",
                         "-1");
  gpgpu_ctx->stats->ptx_file_line_stats_options(opp);

  // Jin: kernel launch latency
  option_parser_register(opp, "-gpgpu_kernel_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_kernel_launch_latency),
                         "Kernel launch latency in cycles. Default: 0", "0");
  option_parser_register(opp, "-gpgpu_cdp_enabled", OPT_BOOL,
                         &(gpgpu_ctx->device_runtime->g_cdp_enabled),
                         "Turn on CDP", "0");

  option_parser_register(opp, "-gpgpu_TB_launch_latency", OPT_INT32,
                         &(gpgpu_ctx->device_runtime->g_TB_launch_latency),
                         "thread block launch latency in cycles. Default: 0",
                         "0");
}

/////////////////////////////////////////////////////////////////////////////

void increment_x_then_y_then_z(dim3 &i, const dim3 &bound) {
  i.x++;
  if (i.x >= bound.x) {
    i.x = 0;
    i.y++;
    if (i.y >= bound.y) {
      i.y = 0;
      if (i.z < bound.z) i.z++;
    }
  }
}

void gpgpu_sim::launch(kernel_info_t *kinfo) {
  unsigned kernelID = kinfo->get_uid();
  unsigned long long streamID = kinfo->get_streamID();

  kernel_time_t kernel_time = {gpu_tot_sim_cycle + gpu_sim_cycle, 0};
  if (gpu_kernel_time.find(streamID) == gpu_kernel_time.end()) {
    std::map<unsigned, kernel_time_t> new_val;
    new_val.insert(std::pair<unsigned, kernel_time_t>(kernelID, kernel_time));
    gpu_kernel_time.insert(
        std::pair<unsigned long long, std::map<unsigned, kernel_time_t>>(
            streamID, new_val));
  } else {
    gpu_kernel_time.at(streamID).insert(
        std::pair<unsigned, kernel_time_t>(kernelID, kernel_time));
    ////////// assume same kernel ID do not appear more than once
  }

  unsigned cta_size = kinfo->threads_per_cta();
  if (cta_size > m_shader_config->n_thread_per_shader) {
    printf(
        "Execution error: Shader kernel CTA (block) size is too large for "
        "microarch config.\n");
    printf("                 CTA size (x*y*z) = %u, max supported = %u\n",
           cta_size, m_shader_config->n_thread_per_shader);
    printf(
        "                 => either change -gpgpu_shader argument in "
        "gpgpusim.config file or\n");
    printf(
        "                 modify the CUDA source to decrease the kernel block "
        "size.\n");
    abort();
  }
  unsigned n = 0;
  for (n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done()) {
      m_running_kernels[n] = kinfo;
      break;
    }
  }
  assert(n < m_running_kernels.size());
  // the launch's own cost on the GPU before the first block
  // (-gpgpu_kernel_start_latency), counted down with the kernel's TB latency
  kinfo->m_kernel_TB_latency += m_config.gpgpu_kernel_start_latency;
  if (m_config.gpgpu_cta_issue_restart) {
    // On an idle GPU the new grid's blocks start at the first SM of the issue
    // order again (-gpgpu_cta_issue_restart), so a pass that repeats a kernel
    // runs each block on the SM that ran it before.
    bool busy = false;
    for (unsigned k = 0; k < m_running_kernels.size(); k++)
      busy = busy || (k != n && m_running_kernels[k] != NULL &&
                      !m_running_kernels[k]->done());
    if (!busy) {
      m_last_cluster_issue = m_shader_config->n_simt_clusters - 1;
      for (unsigned c = 0; c < m_shader_config->n_simt_clusters; c++)
        m_cluster[c]->restart_cta_issue();
    }
  }
  // Optional TLB/PWC invalidation at kernel launch.  Mappings never change
  // during a run, so in-flight translations stay valid and are not touched.
  if (m_vm && m_config.m_vm_config.flush_at_kernel_launch)
    m_vm->flush_all(gpu_sim_cycle + gpu_tot_sim_cycle);
}

bool gpgpu_sim::can_start_kernel() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if ((NULL == m_running_kernels[n]) || m_running_kernels[n]->done())
      return true;
  }
  return false;
}

bool gpgpu_sim::kernel_outstanding() const {
  if (m_functional_sim || !m_finished_kernel.empty()) return true;
  for (unsigned n = 0; n < m_running_kernels.size(); n++)
    if (m_running_kernels[n]) return true;
  return false;
}

bool gpgpu_sim::hit_max_cta_count() const {
  if (m_config.gpu_max_cta_opt != 0) {
    if ((gpu_tot_issued_cta + m_total_cta_launched) >= m_config.gpu_max_cta_opt)
      return true;
  }
  return false;
}

bool gpgpu_sim::kernel_more_cta_left(kernel_info_t *kernel) const {
  if (hit_max_cta_count()) return false;

  if (kernel && !kernel->no_more_ctas_to_run()) return true;

  return false;
}

static bool has_unissued_cta(const std::vector<kernel_info_t *> &kernels) {
  for (const kernel_info_t *kernel : kernels) {
    if (kernel && !kernel->no_more_ctas_to_run()) return true;
  }
  return false;
}

bool gpgpu_sim::get_more_cta_left() const {
  return !hit_max_cta_count() && has_unissued_cta(m_running_kernels);
}

void gpgpu_sim::decrement_kernel_latency() {
  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    if (m_running_kernels[n] && m_running_kernels[n]->m_kernel_TB_latency)
      m_running_kernels[n]->m_kernel_TB_latency--;
  }
}

kernel_info_t *gpgpu_sim::select_kernel() {
  if (m_running_kernels[m_last_issued_kernel] &&
      !m_running_kernels[m_last_issued_kernel]->no_more_ctas_to_run() &&
      !m_running_kernels[m_last_issued_kernel]->m_kernel_TB_latency) {
    unsigned launch_uid = m_running_kernels[m_last_issued_kernel]->get_uid();
    if (std::find(m_executed_kernel_uids.begin(), m_executed_kernel_uids.end(),
                  launch_uid) == m_executed_kernel_uids.end()) {
      m_running_kernels[m_last_issued_kernel]->start_cycle =
          gpu_sim_cycle + gpu_tot_sim_cycle;
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(
          m_running_kernels[m_last_issued_kernel]->name());
      gids_record_kernel_resources(*m_running_kernels[m_last_issued_kernel]);
    }
    return m_running_kernels[m_last_issued_kernel];
  }

  for (unsigned n = 0; n < m_running_kernels.size(); n++) {
    unsigned idx =
        (n + m_last_issued_kernel + 1) % m_config.max_concurrent_kernel;
    if (kernel_more_cta_left(m_running_kernels[idx]) &&
        !m_running_kernels[idx]->m_kernel_TB_latency) {
      m_last_issued_kernel = idx;
      m_running_kernels[idx]->start_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      // record this kernel for stat print if it is the first time this kernel
      // is selected for execution
      unsigned launch_uid = m_running_kernels[idx]->get_uid();
      assert(std::find(m_executed_kernel_uids.begin(),
                       m_executed_kernel_uids.end(),
                       launch_uid) == m_executed_kernel_uids.end());
      m_executed_kernel_uids.push_back(launch_uid);
      m_executed_kernel_names.push_back(m_running_kernels[idx]->name());
      gids_record_kernel_resources(*m_running_kernels[idx]);

      return m_running_kernels[idx];
    }
  }
  return NULL;
}

unsigned gpgpu_sim::finished_kernel() {
  if (m_finished_kernel.empty()) {
    last_streamID = -1;
    return 0;
  }
  unsigned result = m_finished_kernel.front();
  m_finished_kernel.pop_front();
  return result;
}

void gpgpu_sim::set_kernel_done(kernel_info_t *kernel) {
  unsigned uid = kernel->get_uid();
  last_uid = uid;
  unsigned long long streamID = kernel->get_streamID();
  last_streamID = streamID;
  gpu_kernel_time.at(streamID).at(uid).end_cycle =
      gpu_tot_sim_cycle + gpu_sim_cycle;
  m_finished_kernel.push_back(uid);
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); k++) {
    if (*k == kernel) {
      kernel->end_cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      *k = NULL;
      break;
    }
  }
  assert(k != m_running_kernels.end());
}

void gpgpu_sim::stop_all_running_kernels() {
  std::vector<kernel_info_t *>::iterator k;
  for (k = m_running_kernels.begin(); k != m_running_kernels.end(); ++k) {
    if (*k != NULL) {       // If a kernel is active
      set_kernel_done(*k);  // Stop the kernel
      assert(*k == NULL);
    }
  }
}

void exec_gpgpu_sim::createSIMTCluster() {
  m_cluster = new simt_core_cluster *[m_shader_config->n_simt_clusters];
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i] =
        new exec_simt_core_cluster(this, i, m_shader_config, m_memory_config,
                                   m_shader_stats, m_memory_stats);
}

// SST get its own simt_cluster
void sst_gpgpu_sim::createSIMTCluster() {
  m_cluster = new simt_core_cluster *[m_shader_config->n_simt_clusters];
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i] =
        new sst_simt_core_cluster(this, i, m_shader_config, m_memory_config,
                                  m_shader_stats, m_memory_stats);
  SST_gpgpu_reply_buffer.resize(m_shader_config->n_simt_clusters);
}

// Crash handler for debugging - prints backtrace on SIGSEGV/SIGABRT
static void crash_handler(int sig) {
  void *array[50];
  int size = backtrace(array, 50);
  const char *sig_name = (sig == SIGSEGV)   ? "SIGSEGV"
                         : (sig == SIGABRT) ? "SIGABRT"
                                            : "UNKNOWN";
  fprintf(stderr, "\n=== CRASH: %s (signal %d) ===\n", sig_name, sig);
  fprintf(stderr, "Backtrace:\n");
  backtrace_symbols_fd(array, size, STDERR_FILENO);
  fprintf(stderr, "=== END BACKTRACE ===\n");
  _exit(1);
}

static void install_crash_handlers() {
  static bool installed = false;
  if (!installed) {
    signal(SIGSEGV, crash_handler);
    signal(SIGABRT, crash_handler);
    installed = true;
  }
}

gpgpu_sim::gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
    : gpgpu_t(config, ctx), m_config(config) {
  install_crash_handlers();
  gpgpu_ctx = ctx;
  m_shader_config = &m_config.m_shader_config;
  m_memory_config = &m_config.m_memory_config;
  ctx->ptx_parser->set_ptx_warp_size(m_shader_config);
  ptx_file_line_stats_create_exposed_latency_tracker(m_config.num_shader());

#ifdef GPGPUSIM_POWER_MODEL
  m_gpgpusim_wrapper = new gpgpu_sim_wrapper(
      config.g_power_simulation_enabled, config.g_power_config_name,
      config.g_power_simulation_mode, config.g_dvfs_enabled);
#endif

  m_shader_stats = new shader_core_stats(m_shader_config);
  m_memory_stats = new memory_stats_t(m_config.num_shader(), m_shader_config,
                                      m_memory_config, this);
  average_pipeline_duty_cycle = (float *)malloc(sizeof(float));
  active_sms = (float *)malloc(sizeof(float));
  m_power_stats =
      new power_stat_t(m_shader_config, average_pipeline_duty_cycle, active_sms,
                       m_shader_stats, m_memory_config, m_memory_stats);

  gpu_sim_insn = 0;
  gpu_tot_sim_insn = 0;
  gpu_tot_issued_cta = 0;
  gpu_completed_cta = 0;
  m_total_cta_launched = 0;
  gpu_deadlock = false;
  m_gids_max_cycle_drain_started = false;
  m_gids_max_cycle_drain_limit_hit = false;
  m_gids_max_cycle_drain_start_cycle = 0;
  m_gids_kernel_resource_totals.launches = 0;
  m_gids_kernel_resource_totals.extra_limited_launches = 0;
  m_gids_kernel_resource_totals.occupancy_reduced_launches = 0;
  m_gids_kernel_resource_totals.max_cta_per_sm_min = 0;
  m_gids_kernel_resource_totals.effective_regs_per_thread_max = 0;
  m_gids_kernel_resource_totals.effective_smem_per_cta_max = 0;

  gpu_stall_icnt2mem = 0;
  gpu_stall_mem2icnt = 0;
  gpu_stall_icnt2core = 0;
  gpu_stall_core2icnt = 0;
  partiton_reqs_in_parallel = 0;
  partiton_reqs_in_parallel_total = 0;
  partiton_reqs_in_parallel_util = 0;
  partiton_reqs_in_parallel_util_total = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_tot_sim_cycle_parition_util = 0;
  partiton_replys_in_parallel = 0;
  partiton_replys_in_parallel_total = 0;
  last_streamID = -1;

  gpu_kernel_time.clear();

  // TODO: somehow move this logic to the sst_gpgpu_sim constructor?
  if (!m_config.is_SST_mode()) {
    // Init memory if not in SST mode
    m_memory_partition_unit.resize(m_memory_config->m_n_mem);
    m_memory_sub_partition.resize(m_memory_config->m_n_mem_sub_partition);

    for (uint32_t i = 0; i < m_memory_config->m_n_sub_partition_per_chiplet;
         i++) {
      unsigned idx0 = i;
      unsigned idx1 = i + m_memory_config->m_n_sub_partition_per_chiplet;
      m_request_0_to_1.push_back(LatencyQueue<mem_fetch *>(
          "request_" + std::to_string(idx0) + "_to_" + std::to_string(idx1),
          m_memory_config->inter_chiplet_queue_size,
          m_memory_config->inter_chiplet_queue_latency, gpu_sim_cycle,
          gpu_tot_sim_cycle));
      m_request_1_to_0.push_back(LatencyQueue<mem_fetch *>(
          "request_" + std::to_string(idx1) + "_to_" + std::to_string(idx0),
          m_memory_config->inter_chiplet_queue_size,
          m_memory_config->inter_chiplet_queue_latency, gpu_sim_cycle,
          gpu_tot_sim_cycle));
      m_reply_0_to_1.push_back(LatencyQueue<mem_fetch *>(
          "reply_" + std::to_string(idx0) + "_to_" + std::to_string(idx1),
          m_memory_config->inter_chiplet_queue_size,
          m_memory_config->inter_chiplet_queue_latency, gpu_sim_cycle,
          gpu_tot_sim_cycle));
      m_reply_1_to_0.push_back(LatencyQueue<mem_fetch *>(
          "reply_" + std::to_string(idx1) + "_to_" + std::to_string(idx0),
          m_memory_config->inter_chiplet_queue_size,
          m_memory_config->inter_chiplet_queue_latency, gpu_sim_cycle,
          gpu_tot_sim_cycle));
    }
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      m_memory_partition_unit[i] = new memory_partition_unit(
          i, m_memory_config, m_memory_stats, this, m_request_0_to_1,
          m_request_1_to_0, m_reply_0_to_1, m_reply_1_to_0);
      for (unsigned p = 0;
           p < m_memory_config->m_n_sub_partition_per_memory_channel; p++) {
        unsigned submpid =
            i * m_memory_config->m_n_sub_partition_per_memory_channel + p;
        m_memory_sub_partition[submpid] =
            m_memory_partition_unit[i]->get_sub_partition(p);
      }
    }

    icnt_wrapper_init();
    icnt_create(m_shader_config->n_simt_clusters,
                m_memory_config->m_n_mem_sub_partition);
  }
  time_vector_create(NUM_MEM_REQ_STAT);

  // GPU address translation.  Constructed only when enabled so that the
  // default (-vm_mode off) simulator executes exactly the original code.
  m_vm = NULL;
  m_last_vm_progress = 0;
  if (m_config.m_vm_config.enabled()) {
    m_config.m_vm_config.print(stdout);
    // Later PTX extraction children inherit stdout. Finish these records before
    // their unbuffered output can split a partially flushed configuration line.
    fflush(stdout);
    if (m_config.is_SST_mode()) {
      fprintf(stderr, "GPU VM: -vm_mode is not supported in SST mode\n");
      abort();
    }
    if (m_config.m_vm_config.timed() &&
        m_shader_config->m_L1D_config.l1_latency == 0) {
      fprintf(stderr,
              "GPU VM: timed translation requires -gpgpu_l1_latency > 0\n");
      abort();
    }
    std::vector<unsigned> sm_tpc(m_shader_config->num_shader());
    for (unsigned sid = 0; sid < sm_tpc.size(); ++sid)
      sm_tpc[sid] = m_shader_config->sid_to_cluster(sid);
    m_vm = new gpu_vm::gmmu(m_config.m_vm_config, m_memory_config, gpgpu_ctx,
                            sm_tpc, m_shader_config->n_simt_clusters);
    // GIDS native children routed through the SMs are translated like the
    // warps' own accesses: map the backend's modeled HBM region (the same
    // layout in every partition) at -vm_gids_va_base.  A heap-placed region
    // (GIDS_REGION_PLACEMENT=heap) is already device memory: it is mapped
    // like a cudaMalloc range, whatever path the children take.
    unsigned long long gids_base = 0, gids_end = 0;
    if (m_memory_config->m_n_mem &&
        m_memory_partition_unit[0]->gids_backend_region(&gids_base, &gids_end)) {
      if (gids_backend_t::region_placement_heap())
        m_vm->adopt_gids_heap_region(gids_base, gids_end);
      else if (gids_backend_t::native_child_path() !=
               gids_backend_t::NATIVE_CHILD_CLUSTER_ICNT)
        m_vm->map_gids_region(gids_base, gids_end);
    }
  }
  // -gpgpu_uarch_trace: off (0) leaves every mem_fetch hook inactive
  uarch_trace::init(this, m_shader_config->gpgpu_uarch_trace != 0,
                    m_shader_config->gpgpu_uarch_trace != 0 &&
                        m_shader_config->gpgpu_pc_sample_period != 0);
  fprintf(stdout,
          "GPGPU-Sim uArch: performance model initialization complete.\n");

  m_running_kernels.resize(config.max_concurrent_kernel, NULL);
  m_last_issued_kernel = 0;
  {
    const unsigned n = m_shader_config->n_simt_clusters;
    const unsigned stride = config.gpgpu_cta_issue_stride;
    if (stride > 1)
      for (unsigned r = 0; r < stride; r++)
        for (unsigned c = r; c < n; c += stride) m_cta_issue_order.push_back(c);
  }
  m_last_cluster_issue = m_shader_config->n_simt_clusters -
                         1;  // this causes first launch to use simt cluster 0
  m_cta_issue_credit = 0;
  m_nvme_device = NULL;
  *average_pipeline_duty_cycle = 0;
  *active_sms = 0;

  last_liveness_message_time = 0;

  // Jin: functional simulation for CDP
  m_functional_sim = false;
  m_functional_sim_kernel = NULL;

  // register counters
  perf_counters.add_absolute_counter("gpu_tot_sim_cycle", gpu_tot_sim_cycle);
  perf_counters.add_absolute_counter("gpu_sim_cycle", gpu_sim_cycle);
  perf_counters.add_absolute_counter("gpu_tot_sim_insn", gpu_tot_sim_insn);
  perf_counters.add_absolute_counter("gpu_sim_insn", gpu_sim_insn);
  perf_counters.add_absolute_counter("gpu_tot_issued_cta", gpu_tot_issued_cta);
  perf_counters.add_absolute_counter("gpu_completed_cta", gpu_completed_cta);
  perf_counters.add_absolute_counter("gpgpu_n_shmem_bkconflict",
                                     m_shader_stats->gpgpu_n_shmem_bkconflict);
  // Register additional shader stats counters
  perf_counters.add_absolute_counter(
      "gpgpu_n_l1cache_bkconflict", m_shader_stats->gpgpu_n_l1cache_bkconflict);
  perf_counters.add_absolute_counter(
      "gpgpu_n_intrawarp_mshr_merge",
      m_shader_stats->gpgpu_n_intrawarp_mshr_merge);
  perf_counters.add_absolute_counter("gpgpu_n_cmem_portconflict",
                                     m_shader_stats->gpgpu_n_cmem_portconflict);
  perf_counters.add_absolute_counter("gpgpu_n_stall_shd_mem",
                                     m_shader_stats->gpgpu_n_stall_shd_mem);
  perf_counters.add_absolute_counter("gpgpu_n_mem_read_local",
                                     m_shader_stats->gpgpu_n_mem_read_local);
  perf_counters.add_absolute_counter("gpgpu_n_mem_write_local",
                                     m_shader_stats->gpgpu_n_mem_write_local);
  perf_counters.add_absolute_counter("gpgpu_n_mem_read_global",
                                     m_shader_stats->gpgpu_n_mem_read_global);
  perf_counters.add_absolute_counter("gpgpu_n_mem_write_global",
                                     m_shader_stats->gpgpu_n_mem_write_global);
  perf_counters.add_absolute_counter("gpgpu_n_mem_texture",
                                     m_shader_stats->gpgpu_n_mem_texture);
  perf_counters.add_absolute_counter("gpgpu_n_mem_const",
                                     m_shader_stats->gpgpu_n_mem_const);
  perf_counters.add_absolute_counter("gpgpu_n_load_insn",
                                     m_shader_stats->gpgpu_n_load_insn);
  perf_counters.add_absolute_counter("gpgpu_n_store_insn",
                                     m_shader_stats->gpgpu_n_store_insn);
  perf_counters.add_absolute_counter("gpgpu_n_shmem_insn",
                                     m_shader_stats->gpgpu_n_shmem_insn);
  perf_counters.add_absolute_counter("gpgpu_n_sstarr_insn",
                                     m_shader_stats->gpgpu_n_sstarr_insn);
  perf_counters.add_absolute_counter("gpgpu_n_tex_insn",
                                     m_shader_stats->gpgpu_n_tex_insn);
  perf_counters.add_absolute_counter("gpgpu_n_const_mem_insn",
                                     m_shader_stats->gpgpu_n_const_insn);
  perf_counters.add_absolute_counter("gpgpu_n_param_mem_insn",
                                     m_shader_stats->gpgpu_n_param_insn);

  perf_counters.add_absolute_counter("partiton_replys_in_parallel",
                                     partiton_replys_in_parallel);
  perf_counters.add_absolute_counter("partiton_reqs_in_parallel",
                                     partiton_reqs_in_parallel);
  perf_counters.add_absolute_counter("partiton_reqs_in_parallel_util",
                                     partiton_reqs_in_parallel_util);
  perf_counters.add_absolute_counter("partiton_replys_in_parallel_total",
                                     partiton_replys_in_parallel_total);
  perf_counters.add_absolute_counter("partiton_reqs_in_parallel_total",
                                     partiton_reqs_in_parallel_total);
  perf_counters.add_absolute_counter("partiton_reqs_in_parallel_util_total",
                                     partiton_reqs_in_parallel_util_total);
  perf_counters.add_absolute_counter("gpu_sim_cycle_parition_util",
                                     gpu_sim_cycle_parition_util);
  perf_counters.add_absolute_counter("gpu_tot_sim_cycle_parition_util",
                                     gpu_tot_sim_cycle_parition_util);
  perf_counters.add_absolute_counter("gpu_stall_icnt2core",
                                     gpu_stall_icnt2core);
  perf_counters.add_absolute_counter("gpu_stall_icnt2mem", gpu_stall_icnt2mem);
  perf_counters.add_absolute_counter("gpu_stall_core2icnt",
                                     gpu_stall_core2icnt);
  perf_counters.add_absolute_counter("gpu_stall_mem2icnt", gpu_stall_mem2icnt);
  perf_counters.add_absolute_counter("ldst_global_writebacks",
                                     m_shader_stats->ldst_global_writebacks);

  for (unsigned i = 0; i < m_config.num_shader(); i++) {
    perf_counters.add_absolute_counter(
        "gpgpu_n_tensor_core_inst_issued_" + std::to_string(i),
        m_shader_stats->m_tensor_core_inst_issued[i]);
    perf_counters.add_absolute_counter("m_num_sim_winsn_" + std::to_string(i),
                                       m_shader_stats->m_num_sim_winsn[i]);
  }

  perf_counters.add_absolute_counter("shader_cycle_distro_0",
                                     m_shader_stats->shader_cycle_distro[0]);

  perf_counters.add_absolute_counter("shader_cycle_distro_1",
                                     m_shader_stats->shader_cycle_distro[1]);

  perf_counters.add_absolute_counter("shader_cycle_distro_2",
                                     m_shader_stats->shader_cycle_distro[2]);

  perf_counters.add_ratio_counter("occupancy", gpu_occupancy_ratio);

  // Register LRC counters
  perf_counters.add_statistics_counter(
      m_memory_stats->LRC_subpartition_num_icnt_to_lrc_sectors);
  perf_counters.add_statistics_counter(
      m_memory_stats->LRC_subpartition_num_lrc_to_l2_sectors);
  perf_counters.add_statistics_counter(
      m_memory_stats->LRC_subpartition_l2_stall_due_to_lrc_full);
  perf_counters.add_statistics_counter(
      m_memory_stats->LRC_subpartition_lrc_queue_size);
  perf_counters.add_statistics_counter(
      m_memory_stats->LRC_subpartition_current_max_coalesced_count);
  perf_counters.add_statistics_counter(
      m_memory_stats->LRC_subpartition_current_avg_coalesced_count);

  // Register inter-chiplet counters
  perf_counters.add_statistics_counter(m_memory_stats->interchip_read_requests);
  perf_counters.add_statistics_counter(
      m_memory_stats->interchip_write_requests);
  perf_counters.add_statistics_counter(m_memory_stats->chiplet_queue_full);
  perf_counters.add_statistics_counter(m_memory_stats->chiplet_write_fail);
  perf_counters.add_statistics_counter(m_memory_stats->L2_dram_queue_full);

  // DRAM traffic per memory controller
  perf_counters.add_statistics_counter(m_memory_stats->dram_reads_per_mc);
  perf_counters.add_statistics_counter(m_memory_stats->dram_writes_per_mc);
}

void sst_gpgpu_sim::SST_receive_mem_reply(unsigned core_id, void *mem_req) {
  assert(core_id < m_shader_config->n_simt_clusters);
  mem_fetch *mf = (mem_fetch *)mem_req;

  (SST_gpgpu_reply_buffer[core_id]).push_back(mf);
}

mem_fetch *sst_gpgpu_sim::SST_pop_mem_reply(unsigned core_id) {
  if (SST_gpgpu_reply_buffer[core_id].size() > 0) {
    mem_fetch *temp = SST_gpgpu_reply_buffer[core_id].front();
    SST_gpgpu_reply_buffer[core_id].pop_front();
    return temp;
  } else
    return NULL;
}

int gpgpu_sim::shared_mem_size() const {
  return m_shader_config->gpgpu_shmem_size;
}

int gpgpu_sim::shared_mem_per_block() const {
  return m_shader_config->gpgpu_shmem_per_block;
}

int gpgpu_sim::num_registers_per_core() const {
  return m_shader_config->gpgpu_shader_registers;
}

int gpgpu_sim::num_registers_per_block() const {
  return m_shader_config->gpgpu_registers_per_block;
}

int gpgpu_sim::wrp_size() const { return m_shader_config->warp_size; }

int gpgpu_sim::shader_clock() const { return m_config.core_freq / 1000; }

int gpgpu_sim::max_cta_per_core() const {
  return m_shader_config->max_cta_per_core;
}

int gpgpu_sim::get_max_cta(const kernel_info_t &k) const {
  return m_shader_config->max_cta(k, workload_sm_count());
}

void gpgpu_sim::set_prop(cudaDeviceProp *prop) { m_cuda_properties = prop; }

int gpgpu_sim::compute_capability_major() const {
  return m_config.gpgpu_compute_capability_major;
}

int gpgpu_sim::compute_capability_minor() const {
  return m_config.gpgpu_compute_capability_minor;
}

const struct cudaDeviceProp *gpgpu_sim::get_prop() const {
  return m_cuda_properties;
}

enum divergence_support_t gpgpu_sim::simd_model() const {
  return m_shader_config->model;
}

void gpgpu_sim_config::init_clock_domains(void) {
  sscanf(gpgpu_clock_domains, "%lf:%lf:%lf:%lf", &core_freq, &icnt_freq,
         &l2_freq, &dram_freq);
  core_freq = core_freq MhZ;
  icnt_freq = icnt_freq MhZ;
  l2_freq = l2_freq MhZ;
  dram_freq = dram_freq MhZ;
  core_period = 1 / core_freq;
  icnt_period = 1 / icnt_freq;
  dram_period = 1 / dram_freq;
  l2_period = 1 / l2_freq;
  printf("GPGPU-Sim uArch: clock freqs: %lf:%lf:%lf:%lf\n", core_freq,
         icnt_freq, l2_freq, dram_freq);
  printf("GPGPU-Sim uArch: clock periods: %.20lf:%.20lf:%.20lf:%.20lf\n",
         core_period, icnt_period, l2_period, dram_period);
}

void gpgpu_sim::reinit_clock_domains(void) {
  core_time = 0;
  dram_time = 0;
  icnt_time = 0;
  l2_time = 0;
}

bool gpgpu_sim::active() {
  if (m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt &&
      !gids_continue_after_max_cycle())
    return false;
  if (m_config.gpu_max_insn_opt &&
      (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt)
    return false;
  if (m_config.gpu_max_cta_opt &&
      (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt))
    return false;
  if (m_config.gpu_max_completed_cta_opt &&
      (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt))
    return false;
  if (m_config.gpu_deadlock_detect && gpu_deadlock) return false;
  if (gids_async.pending()) return true;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    if (m_cluster[i]->get_not_completed() > 0) return true;
  ;
  if (m_vm && m_vm->busy()) return true;
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    if (m_memory_partition_unit[i]->busy() > 0) return true;
  ;
  if (icnt_busy()) return true;
  if (get_more_cta_left()) return true;
  return false;
}

bool gpgpu_sim::gids_has_pending_work() const {
  if (gids_async.pending()) return true;
  for (std::vector<memory_partition_unit *>::const_iterator it =
           m_memory_partition_unit.begin();
       it != m_memory_partition_unit.end(); ++it) {
    if (*it && (*it)->gids_pending()) return true;
  }
  return false;
}

void gpgpu_sim::gids_notify_warp_exit(unsigned sm_id, unsigned warp_id) {
  for (std::vector<memory_partition_unit *>::const_iterator it =
           m_memory_partition_unit.begin();
       it != m_memory_partition_unit.end(); ++it) {
    if (*it) (*it)->gids_notify_warp_exit(sm_id, warp_id);
  }
}

unsigned long long gpgpu_sim::gids_schedule_dirty_flush() {
  unsigned long long scheduled = 0;
  for (std::vector<memory_partition_unit *>::const_iterator it =
           m_memory_partition_unit.begin();
       it != m_memory_partition_unit.end(); ++it) {
    if (*it) scheduled += (*it)->gids_schedule_dirty_flush();
  }
  return scheduled;
}

bool gpgpu_sim::gids_enabled() const {
  for (std::vector<memory_partition_unit *>::const_iterator it =
           m_memory_partition_unit.begin();
       it != m_memory_partition_unit.end(); ++it) {
    if (*it && (*it)->gids_enabled()) return true;
  }
  return false;
}

void gpgpu_sim::gids_add_control_issue_debt(unsigned sm_id,
                                            unsigned long long cycle,
                                            unsigned long long count) {
  // Debt is booked from the backends' cycle(), after createSIMTCluster.
  if (count == 0 || sm_id >= m_shader_config->num_shader()) return;
  simt_core_cluster *cluster =
      m_cluster[m_shader_config->sid_to_cluster(sm_id)];
  shader_core_ctx *core =
      cluster->get_shader_cores()[m_shader_config->sid_to_cid(sm_id)];
  core->gids_add_control_issue_debt(cycle, count);
}

void gpgpu_sim::gids_count_control_issue_debt_unattributed(
    unsigned long long count) {
  if (m_shader_stats)
    m_shader_stats->gids_control_issue_debt_unattributed += count;
}

void gpgpu_sim::print_gids_progress(FILE *fp, const char *reason,
                                   double wall_seconds, int signal_number,
                                   unsigned long long sequence,
                                   bool kernel_interval_active) const {
  // update_stats() folds gpu_sim_cycle into gpu_tot_sim_cycle before the next
  // init() resets it. Do not double-count that interval in an idle snapshot.
  const unsigned long long kernel_cycle =
      kernel_interval_active ? gpu_sim_cycle : 0;
  const char *detail = getenv("GIDS_PROGRESS_DETAIL");
  const char *cadence = getenv("GIDS_PROGRESS_DETAIL_EVERY");
  const unsigned long long detail_every = cadence ? strtoull(cadence, NULL, 10) : 60;
  const bool detailed = !detail || strcmp(detail, "compact") ||
      strcmp(reason, "periodic") || (detail_every && sequence % detail_every == 0);
  fprintf(fp,
          "{\"schema_version\":1,\"evidence_class\":\"diagnostic_partial\","
          "\"partial\":true,\"sequence\":%llu,\"reason\":\"%s\","
          "\"cycle\":%llu,\"kernel_cycle\":%llu,\"wall_seconds\":%.6f,"
          "\"signal\":%d,\"detail\":\"%s\",",
          sequence, reason, gpu_tot_sim_cycle + kernel_cycle, kernel_cycle,
          wall_seconds, signal_number, detailed ? "full" : "compact");
  gids_async.progress(fp, gpu_tot_sim_cycle + kernel_cycle);
  fprintf(fp, ",\"partitions\":[");
  bool first = true;
  for (std::vector<memory_partition_unit *>::const_iterator it =
           m_memory_partition_unit.begin();
       it != m_memory_partition_unit.end(); ++it) {
    if (!*it || !(*it)->gids_enabled()) continue;
    if (!first) fprintf(fp, ",");
    (*it)->print_gids_progress(fp, detailed);
    first = false;
  }
  fprintf(fp, "]}\n");
}

unsigned gpgpu_sim::gids_memory_partition_for_addr(new_addr_type addr,
                                                    unsigned tpc) const {
  if (!m_memory_config || m_memory_config->m_n_mem == 0) return 0;
  addrdec_t raw_addr;
  m_memory_config->m_address_mapping.addrdec_tlx(addr, &raw_addr, tpc);
  unsigned partition_id =
      raw_addr.sub_partition /
      m_memory_config->m_n_sub_partition_per_memory_channel;
  if (partition_id >= m_memory_config->m_n_mem) {
    partition_id = raw_addr.chip % m_memory_config->m_n_mem;
  }
  return partition_id;
}

memory_partition_unit *gpgpu_sim::gids_memory_partition_for_addr_ptr(
    new_addr_type addr, unsigned tpc) const {
  if (m_memory_partition_unit.empty()) return NULL;
  unsigned partition_id = gids_memory_partition_for_addr(addr, tpc);
  if (partition_id >= m_memory_partition_unit.size()) return NULL;
  return m_memory_partition_unit[partition_id];
}

bool gpgpu_sim::gids_continue_after_max_cycle() {
  if (!m_config.gpgpu_gids_completion_driven_drain) return false;

  const unsigned long long cycle = gpu_tot_sim_cycle + gpu_sim_cycle;
  const bool gids_pending = gids_has_pending_work();
  // Only enter completion-driven drain for a GIDS request.  Once entered,
  // however, keep draining the ordinary GPU pipeline as well: the backend can
  // become empty while its final completion is still in an L2/ICNT/shader
  // response queue.
  if (!m_gids_max_cycle_drain_started && !gids_pending) return false;

  if (!m_gids_max_cycle_drain_started) {
    m_gids_max_cycle_drain_started = true;
    m_gids_max_cycle_drain_start_cycle = cycle;
    printf("GPGPU-Sim: GIDS completion-driven max-cycle drain started at "
           "cycle %llu (max_cycle=%llu)\n",
           cycle, m_config.gpu_max_cycle_opt);
    fflush(stdout);
  }

  const unsigned long long limit =
      m_config.gpgpu_gids_completion_drain_max_extra_cycle;
  if (limit != 0 && cycle - m_gids_max_cycle_drain_start_cycle >= limit) {
    if (!m_gids_max_cycle_drain_limit_hit) {
      m_gids_max_cycle_drain_limit_hit = true;
      printf("GPGPU-Sim: GIDS completion-driven drain hit extra-cycle limit "
             "at cycle %llu (start=%llu limit=%llu)\n",
             cycle, m_gids_max_cycle_drain_start_cycle, limit);
      fflush(stdout);
    }
    return false;
  }
  if (gids_pending) return true;

  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
    if (m_cluster[i]->get_not_completed() > 0) return true;
  }
  if (m_vm && m_vm->busy()) return true;
  for (std::vector<memory_partition_unit *>::const_iterator it =
           m_memory_partition_unit.begin();
       it != m_memory_partition_unit.end(); ++it) {
    if (*it && (*it)->busy()) return true;
  }
  if (icnt_busy()) return true;
  if (get_more_cta_left()) return true;
  return false;
}

bool gpgpu_sim::gids_drain_finished_clean() {
  if (!m_config.gpgpu_gids_completion_driven_drain ||
      !m_gids_max_cycle_drain_started || m_gids_max_cycle_drain_limit_hit ||
      gids_has_pending_work()) {
    return false;
  }
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) {
    if (m_cluster[i]->get_not_completed() > 0) return false;
  }
  if (m_vm && m_vm->busy()) return false;
  for (std::vector<memory_partition_unit *>::const_iterator it =
           m_memory_partition_unit.begin();
       it != m_memory_partition_unit.end(); ++it) {
    if (*it && (*it)->busy()) return false;
  }
  if (icnt_busy()) return false;
  if (get_more_cta_left()) return false;
  return true;
}

bool gpgpu_sim::cycle_insn_cta_max_hit() {
  const bool cycle_hit =
      m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt;
  const bool gids_drain_clean = cycle_hit && gids_drain_finished_clean();
  return (cycle_hit && !gids_drain_clean) ||
         (m_config.gpu_max_insn_opt &&
          (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt) ||
         (m_config.gpu_max_cta_opt &&
          (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt)) ||
         (m_config.gpu_max_completed_cta_opt &&
          (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt));
}

bool sst_gpgpu_sim::active() {
  if (m_config.gpu_max_cycle_opt &&
      (gpu_tot_sim_cycle + gpu_sim_cycle) >= m_config.gpu_max_cycle_opt)
    return false;
  if (m_config.gpu_max_insn_opt &&
      (gpu_tot_sim_insn + gpu_sim_insn) >= m_config.gpu_max_insn_opt)
    return false;
  if (m_config.gpu_max_cta_opt &&
      (gpu_tot_issued_cta >= m_config.gpu_max_cta_opt))
    return false;
  if (m_config.gpu_max_completed_cta_opt &&
      (gpu_completed_cta >= m_config.gpu_max_completed_cta_opt))
    return false;
  if (m_config.gpu_deadlock_detect && gpu_deadlock) return false;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    if (m_cluster[i]->get_not_completed() > 0) return true;
  if (get_more_cta_left()) return true;
  return false;
}

void gpgpu_sim::init() {
  // run a CUDA grid on the GPU microarchitecture simulator
  gpu_sim_cycle = 0;
  gpu_sim_insn = 0;
  last_gpu_sim_insn = 0;
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;

// McPAT initialization function. Called on first launch of GPU
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    init_mcpat(m_config, m_gpgpusim_wrapper, m_config.gpu_stat_sample_freq,
               gpu_tot_sim_insn, gpu_sim_insn);
  }
#endif

  reinit_clock_domains();
  gpgpu_ctx->func_sim->set_param_gpgpu_num_shaders(m_config.num_shader());
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i]->reinit();
  m_shader_stats->new_grid();
  // initialize the control-flow, memory access, memory latency logger
  if (m_config.g_visualizer_enabled) {
    create_thread_CFlogger(gpgpu_ctx, m_config.num_shader(),
                           m_shader_config->n_thread_per_shader, 0,
                           m_config.gpgpu_cflog_interval);
  }
  shader_CTA_count_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
  if (m_config.gpgpu_cflog_interval != 0) {
    insn_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size);
    shader_warp_occ_create(m_config.num_shader(), m_shader_config->warp_size,
                           m_config.gpgpu_cflog_interval);
    shader_mem_acc_create(m_config.num_shader(), m_memory_config->m_n_mem, 4,
                          m_config.gpgpu_cflog_interval);
    shader_mem_lat_create(m_config.num_shader(), m_config.gpgpu_cflog_interval);
    shader_cache_access_create(m_config.num_shader(), 3,
                               m_config.gpgpu_cflog_interval);
    set_spill_interval(m_config.gpgpu_cflog_interval * 40);
  }

  if (g_network_mode) icnt_init();
}

void gpgpu_sim::update_stats() {
  m_memory_stats->memlatstat_lat_pw();
  gpu_tot_sim_cycle += gpu_sim_cycle;
  gpu_tot_sim_insn += gpu_sim_insn;
  gpu_tot_issued_cta += m_total_cta_launched;
  partiton_reqs_in_parallel_total += partiton_reqs_in_parallel;
  partiton_replys_in_parallel_total += partiton_replys_in_parallel;
  partiton_reqs_in_parallel_util_total += partiton_reqs_in_parallel_util;
  gpu_tot_sim_cycle_parition_util += gpu_sim_cycle_parition_util;
  gpu_tot_occupancy += gpu_occupancy;

  gpu_sim_cycle = 0;
  partiton_reqs_in_parallel = 0;
  partiton_replys_in_parallel = 0;
  partiton_reqs_in_parallel_util = 0;
  gpu_sim_cycle_parition_util = 0;
  gpu_sim_insn = 0;
  m_total_cta_launched = 0;
  gpu_completed_cta = 0;
  gpu_occupancy = occupancy_stats();
  clear_mbarrier_trywait_stats();
}

void gpgpu_sim::print_mbarrier_trywait_stats() const {
  for (unsigned c = 0; c < m_shader_config->n_simt_clusters; c++) {
    shader_core_ctx **cores = m_cluster[c]->get_shader_cores();
    for (unsigned core = 0; core < m_shader_config->n_simt_cores_per_cluster;
         core++) {
      unsigned sid = m_shader_config->cid_to_sid(core, c);
      for (unsigned w = 0; w < m_shader_config->max_warps_per_shader; w++) {
        const shd_warp_t *warp = cores[core]->get_warp(w);
        const auto &cycles = warp->get_mbarrier_trywait_cycles();
        if (!cycles.empty()) {
          printf("MBARRIER_TRYWAIT,%u,%u", sid, w);
          for (uint64_t cyc : cycles) {
            printf(",%llu", (unsigned long long)cyc);
          }
          printf("\n");
        }
      }
    }
  }
}

void gpgpu_sim::clear_mbarrier_trywait_stats() {
  for (unsigned c = 0; c < m_shader_config->n_simt_clusters; c++) {
    shader_core_ctx **cores = m_cluster[c]->get_shader_cores();
    for (unsigned core = 0; core < m_shader_config->n_simt_cores_per_cluster;
         core++) {
      for (unsigned w = 0; w < m_shader_config->max_warps_per_shader; w++) {
        cores[core]
            ->get_warp_nonconst(w)
            ->get_mbarrier_trywait_cycles_mut()
            .clear();
      }
    }
  }
}

PowerscalingCoefficients *gpgpu_sim::get_scaling_coeffs() {
  return m_gpgpusim_wrapper->get_scaling_coeffs();
}

int gpgpu_sim::nvme_register(const gids_nvme_sim_controller *c, uint64_t *id,
                             std::string *error) {
  if (!c) return GIDS_NVME_SIM_INVALID_VALUE;
  const unsigned reserved = m_config.gpgpu_nvme_emu_resident_ctas;
  if (reserved >= m_shader_config->num_shader()) {
    if (error) *error = "NVMe emulator CTAs must leave at least one workload SM";
    return GIDS_NVME_SIM_INVALID_VALUE;
  }
  if (!m_nvme_device) {
    gids_nvme_device::timing t;
    t.fetch_ps = 1000ull * m_config.gpgpu_nvme_fetch_ns;
    t.post_ps = 1000ull * m_config.gpgpu_nvme_post_ns;
    t.emu_warps = m_config.gpgpu_nvme_emu_warps;
    t.a100_copy_service = m_config.gpgpu_nvme_emu_a100_copy_service;
    t.fetch_work_ps = 1000ull * m_config.gpgpu_nvme_emu_fetch_work_ns;
    t.post_work_ps = 1000ull * m_config.gpgpu_nvme_emu_post_work_ns;
    t.visit_ps = 1000ull * m_config.gpgpu_nvme_emu_visit_ns;
    t.payload_ps_per_byte = m_config.gpgpu_nvme_emu_payload_ps_per_byte;
    t.link_ps_per_byte = m_config.gpgpu_nvme_link_gbps > 0
        ? (uint64_t)llround(1000.0 / m_config.gpgpu_nvme_link_gbps) : 0;
    // the device's writes land in the L2 (a DMA, as the copy engine's)
    m_nvme_device = new gids_nvme_device(
        get_global_memory(), t, [this](uint64_t addr, uint64_t len) {
          perf_memcpy_to_gpu(addr, len);
          l2_numa_host_write(addr, len);
        });
  }
  const int status = m_nvme_device->add(*c, id, error);
  if (status == GIDS_NVME_SIM_SUCCESS && reserved &&
      m_nvme_emu_occupied_sms.empty()) {
    // GPU-backed SSDs share one persistent emulator grid. Its max-shared-
    // memory CTAs occupy the first placements until the last controller exits.
    const unsigned clusters = m_shader_config->n_simt_clusters;
    m_nvme_emu_occupied_sms.assign(m_shader_config->num_shader(), false);
    for (unsigned cta = 0; cta < reserved; ++cta) {
      const unsigned pos = cta % clusters;
      const unsigned cluster =
          m_cta_issue_order.empty() ? pos : m_cta_issue_order[pos];
      const unsigned sid = m_shader_config->cid_to_sid(cta / clusters, cluster);
      m_nvme_emu_occupied_sms[sid] = true;
    }
  }
  return status;
}

int gpgpu_sim::nvme_unregister(uint64_t id) {
  if (!m_nvme_device) return GIDS_NVME_SIM_INVALID_VALUE;
  m_nvme_device->print(stdout);
  const int status = m_nvme_device->remove(id);
  if (status == GIDS_NVME_SIM_SUCCESS && m_nvme_device->empty())
    m_nvme_emu_occupied_sms.clear();
  return status;
}

void gpgpu_sim::nvme_mmio_store(uint64_t addr, uint64_t value, unsigned bytes) {
  if (!m_nvme_device) return;
  const uint64_t cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
  m_nvme_device->mmio_store(addr, value, bytes,
                            (uint64_t)(cycle * m_config.core_period * 1e12), cycle);
}

// the unit of the address's chunk: consecutive chunks go to consecutive units,
// folded with the chunk's higher bits so that strides spread too (an A100
// hashes chunks over its L2 slices evenly)
static unsigned atomic_unit_of(unsigned long long addr, unsigned shift,
                               unsigned units) {
  const unsigned long long c = addr >> shift;
  return (c ^ (c >> 8) ^ (c >> 16) ^ (c >> 24)) % units;
}

bool gpgpu_sim::atomic_unit_room(const mem_fetch *mf, unsigned long long now) {
  const memory_config *mc = m_memory_config;
  if (!mc->atomic_unit_queue) return true;
  if (m_atomic_units.empty()) m_atomic_units.resize(mc->atomic_units);
  const atomic_unit_t &u = m_atomic_units[atomic_unit_of(
      mf->get_addr(), mc->atomic_unit_shift, mc->atomic_units)];
  return u.free_at <= (double)(now + mc->atomic_unit_queue);
}

unsigned long long gpgpu_sim::atomic_unit_done(const mem_fetch *mf,
                                               unsigned long long now) {
  const memory_config *mc = m_memory_config;
  if (m_atomic_units.empty()) m_atomic_units.resize(mc->atomic_units);
  const unsigned long long addr = mf->get_addr();
  const unsigned long long line = addr >> 7;
  atomic_unit_t &u = m_atomic_units[atomic_unit_of(addr, mc->atomic_unit_shift,
                                                   mc->atomic_units)];
  const warp_inst_t *inst = mf->get_inst_ptr();
  float cost;
  auto it = std::find(u.lines.begin(), u.lines.end(), line);
  if (it != u.lines.end()) {
    cost = mc->atomic_cost_hit;
    u.lines.erase(it);
    m_atomic_unit_kept++;
  } else {
    cost = inst && inst->atom_cas ? mc->atomic_cost_cas
           : inst && inst->red_op ? mc->atomic_cost_red
                                  : mc->atomic_cost_ret;
    if (mc->atomic_unit_lines && u.lines.size() >= mc->atomic_unit_lines)
      u.lines.pop_front();
  }
  if (mc->atomic_unit_lines) u.lines.push_back(line);
  const double start = std::max((double)now, u.free_at);
  u.free_at = start + cost;
  m_atomic_unit_ops++;
  m_atomic_unit_wait += start - now;
  return (unsigned long long)ceil(u.free_at);
}

unsigned long long gpgpu_sim::atomic_unit_load(const mem_fetch *mf,
                                               unsigned long long now) {
  const memory_config *mc = m_memory_config;
  if (m_atomic_units.empty()) m_atomic_units.resize(mc->atomic_units);
  const unsigned long long addr = mf->get_addr();
  atomic_unit_t &u = m_atomic_units[atomic_unit_of(addr, mc->atomic_unit_shift,
                                                   mc->atomic_units)];
  if (std::find(u.lines.begin(), u.lines.end(), addr >> 7) == u.lines.end())
    return 0;
  // an A100 slice reads such a line a sector at a time (atomic_probe red_ldsec
  // with 32 lanes on 8 lines)
  const unsigned sectors =
      std::max<unsigned>(1, mf->get_access_sector_mask().count());
  const double start = std::max((double)now, u.free_at);
  u.free_at = start + mc->atomic_cost_load * sectors;
  m_atomic_unit_loads++;
  m_atomic_unit_load_wait += start - now;
  return (unsigned long long)ceil(u.free_at);
}

void gpgpu_sim::print_atomic_unit_stats(FILE *fout) const {
  fprintf(fout,
          "atomic_units: ops=%llu on_kept_lines=%llu mean_wait=%.1f cycles "
          "loads=%llu load_mean_wait=%.1f cycles\n",
          m_atomic_unit_ops, m_atomic_unit_kept,
          m_atomic_unit_ops ? m_atomic_unit_wait / m_atomic_unit_ops : 0.0,
          m_atomic_unit_loads,
          m_atomic_unit_loads ? m_atomic_unit_load_wait / m_atomic_unit_loads
                              : 0.0);
}

bool gpgpu_sim::nvme_busy() const {
  return m_nvme_device && m_nvme_device->busy();
}

void gpgpu_sim::print_stats(unsigned long long streamID) {
  // gpu_print_stat clears the executed kernels; -gpgpu_uarch_trace tags its
  // rows with them
  std::vector<unsigned> ut_uids;
  std::vector<std::string> ut_names;
  if (uarch_trace::g_requests) {
    ut_uids = m_executed_kernel_uids;
    ut_names = m_executed_kernel_names;
  }
  gpgpu_ctx->stats->ptx_file_line_stats_write_file();
  gpu_print_stat(streamID);
  if (m_nvme_device) m_nvme_device->print(stdout);
  if (m_shader_config->gpgpu_pc_sample_period) dump_pc_samples();
  if (uarch_trace::g_requests)
    uarch_trace::dump(m_shader_config->gpgpu_uarch_trace_file, ut_uids,
                      ut_names);
  if (m_config.simt_its()) {
    const its_simt_stack::stats_t &s = its_simt_stack::g_stats;
    printf(
        "its_simt_stack: group_switches=%llu yields=%llu barrier_releases=%llu "
        "sync_waits=%llu forced=%llu fence_holds=%llu bar_cuts=%llu\n",
        s.switches, s.yields, s.releases, s.sync_waits, s.forced,
        s.fence_holds, s.cuts);
  }
  if (m_memory_config->atomic_units) print_atomic_unit_stats(stdout);

  if (g_network_mode) {
    printf(
        "----------------------------Interconnect-DETAILS----------------------"
        "----------\n");
    icnt_display_stats();
    icnt_display_overall_stats();
    printf(
        "----------------------------END-of-Interconnect-DETAILS---------------"
        "----------\n");
  }
}

// -gpgpu_pc_sample_period: append every core's counts since the last call to
// -gpgpu_pc_sample_file, and a <file>.map row for each PC not mapped yet.
void gpgpu_sim::dump_pc_samples() {
  std::unordered_map<uint64_t, uint64_t> counts;
  std::map<unsigned, std::string> names;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    m_cluster[i]->drain_pc_samples(counts, names);
  const std::string path = m_shader_config->gpgpu_pc_sample_file;
  const std::string map_path = path + ".map";
  const bool first = !m_pc_sample_files_started;
  FILE *f = fopen(path.c_str(), first ? "w" : "a");
  FILE *m = fopen(map_path.c_str(), first ? "w" : "a");
  if (!f || !m) {
    fprintf(stderr, "GPGPU-Sim: cannot write %s\n", path.c_str());
    if (f) fclose(f);
    if (m) fclose(m);
    return;
  }
  if (first) {
    fprintf(f, "# -gpgpu_pc_sample_period %u\n",
            m_shader_config->gpgpu_pc_sample_period);
    fprintf(f, "kernel_uid\tkernel\tpc\tstate\tstage\tsamples\n");
    fprintf(m, "pc\tptx_file\tptx_line\tinstruction\n");
    m_pc_sample_files_started = true;
  }
  std::vector<std::pair<uint64_t, uint64_t> > rows(counts.begin(),
                                                   counts.end());
  std::sort(rows.begin(), rows.end());
  for (const auto &r : rows) {
    const unsigned uid = pc_sample_key_uid(r.first);
    const unsigned state = pc_sample_key_state(r.first);
    const unsigned stage = pc_sample_key_stage(r.first);
    const unsigned pc = pc_sample_key_pc(r.first);
    const auto name = names.find(uid);
    fprintf(f, "%u\t%s\t%u\t%s\t%s\t%llu\n", uid,
            name != names.end() ? name->second.c_str() : "?", pc,
            state < PCS_N_STATES ? pc_sample_state_names[state] : "?",
            uarch_trace::stage_name(stage), (unsigned long long)r.second);
    if (!m_pc_sample_mapped.insert(pc).second) continue;
    const ptx_instruction *pI = gpgpu_ctx->pc_to_instruction(pc);
    std::string text = pI ? pI->get_source() : "?";
    for (char &ch : text)
      if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
    fprintf(m, "%u\t%s\t%u\t%s\n", pc, pI ? pI->source_file() : "?",
            pI ? pI->source_line() : 0, text.c_str());
  }
  fclose(f);
  fclose(m);
}

void gpgpu_sim::deadlock_check() {
  if (m_config.gpu_deadlock_detect && gpu_deadlock) {
    fflush(stdout);
    printf(
        "\n\nGPGPU-Sim uArch: ERROR ** deadlock detected: last writeback core "
        "%u @ gpu_sim_cycle %u (+ gpu_tot_sim_cycle %u) (%u cycles ago)\n",
        gpu_sim_insn_last_update_sid, (unsigned)gpu_sim_insn_last_update,
        (unsigned)(gpu_tot_sim_cycle - gpu_sim_cycle),
        (unsigned)(gpu_sim_cycle - gpu_sim_insn_last_update));
    unsigned num_cores = 0;
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      unsigned not_completed = m_cluster[i]->get_not_completed();
      if (not_completed) {
        if (!num_cores) {
          printf(
              "GPGPU-Sim uArch: DEADLOCK  shader cores no longer committing "
              "instructions [core(# threads)]:\n");
          printf("GPGPU-Sim uArch: DEADLOCK  ");
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores < 8) {
          m_cluster[i]->print_not_completed(stdout);
        } else if (num_cores >= 8) {
          printf(" + others ... ");
        }
        num_cores += m_shader_config->n_simt_cores_per_cluster;
      }
    }
    printf("\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
      if (m_cluster[i]->get_not_completed())
        m_cluster[i]->print_deadlock_state(stdout);
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      bool busy = m_memory_partition_unit[i]->busy();
      if (busy)
        printf("GPGPU-Sim uArch DEADLOCK:  memory partition %u busy\n", i);
    }
    if (icnt_busy()) {
      printf("GPGPU-Sim uArch DEADLOCK:  iterconnect contains traffic\n");
      icnt_display_state(stdout);
    }
    printf(
        "\nRe-run the simulator in gdb and use debug routines in .gdbinit to "
        "debug this\n");
    fflush(stdout);
    abort();
  }
}

/// printing the names and uids of a set of executed kernels (usually there is
/// only one)
std::string gpgpu_sim::executed_kernel_info_string() {
  std::stringstream statout;

  statout << "kernel_name = ";
  for (unsigned int k = 0; k < m_executed_kernel_names.size(); k++) {
    statout << m_executed_kernel_names[k] << " ";
  }
  statout << std::endl;
  statout << "kernel_launch_uid = ";
  for (unsigned int k = 0; k < m_executed_kernel_uids.size(); k++) {
    statout << m_executed_kernel_uids[k] << " ";
  }
  statout << std::endl;

  return statout.str();
}

std::string gpgpu_sim::executed_kernel_name() {
  std::stringstream statout;
  if (m_executed_kernel_names.size() == 1)
    statout << m_executed_kernel_names[0];
  else {
    for (unsigned int k = 0; k < m_executed_kernel_names.size(); k++) {
      statout << m_executed_kernel_names[k] << " ";
    }
  }
  return statout.str();
}
void gpgpu_sim::set_cache_config(std::string kernel_name,
                                 FuncCache cacheConfig) {
  m_special_cache_config[kernel_name] = cacheConfig;
}

FuncCache gpgpu_sim::get_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return iter->second;
    }
  }
  return (FuncCache)0;
}

bool gpgpu_sim::has_special_cache_config(std::string kernel_name) {
  for (std::map<std::string, FuncCache>::iterator iter =
           m_special_cache_config.begin();
       iter != m_special_cache_config.end(); iter++) {
    std::string kernel = iter->first;
    if (kernel_name.compare(kernel) == 0) {
      return true;
    }
  }
  return false;
}

void gpgpu_sim::set_cache_config(std::string kernel_name) {
  if (has_special_cache_config(kernel_name)) {
    change_cache_config(get_cache_config(kernel_name));
  } else {
    change_cache_config(FuncCachePreferNone);
  }
}

void gpgpu_sim::change_cache_config(FuncCache cache_config) {
  if (cache_config != m_shader_config->m_L1D_config.get_cache_status()) {
    printf("FLUSH L1 Cache at configuration change between kernels\n");
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      m_cluster[i]->cache_invalidate();
    }
  }

  switch (cache_config) {
    case FuncCachePreferNone:
      m_shader_config->m_L1D_config.init(
          m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
      m_shader_config->gpgpu_shmem_size =
          m_shader_config->gpgpu_shmem_sizeDefault;
      break;
    case FuncCachePreferL1:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefL1 == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefL1 == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;

      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefL1,
            FuncCachePreferL1);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefL1;
      }
      break;
    case FuncCachePreferShared:
      if ((m_shader_config->m_L1D_config.m_config_stringPrefShared == NULL) ||
          (m_shader_config->gpgpu_shmem_sizePrefShared == (unsigned)-1)) {
        printf("WARNING: missing Preferred L1 configuration\n");
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_string, FuncCachePreferNone);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizeDefault;
      } else {
        m_shader_config->m_L1D_config.init(
            m_shader_config->m_L1D_config.m_config_stringPrefShared,
            FuncCachePreferShared);
        m_shader_config->gpgpu_shmem_size =
            m_shader_config->gpgpu_shmem_sizePrefShared;
      }
      break;
    default:
      break;
  }
}

void gpgpu_sim::clear_executed_kernel_info() {
  m_executed_kernel_names.clear();
  m_executed_kernel_uids.clear();
  m_executed_kernel_resources.clear();
}

// GIDS_BAM_EXTRA_REGS_PER_THREAD / GIDS_BAM_EXTRA_SHMEM_PER_CTA: one record
// per kernel launch, taken when select_kernel first picks it (the ptxas
// counts are final by then), with the knobs applied and at their defaults
// (the launch's dynamic shared bytes count in both).
// Pure bookkeeping: max_cta() is not called here, so the CTA/core print and
// the adaptive L1 reconfiguration keep their historical position.
void gpgpu_sim::gids_record_kernel_resources(const kernel_info_t &kernel) {
  gids_kernel_resources_t record;
  record.launch_uid = kernel.get_uid();
  record.name = kernel.name();
  record.threads_per_cta = kernel.threads_per_cta();
  record.num_blocks = kernel.num_blocks();
  const struct gpgpu_ptx_sim_info *kernel_info =
      ptx_sim_kernel_info(kernel.entry());
  record.baseline = m_shader_config->gids_cta_resource_limits(
      record.threads_per_cta, kernel_info->regs, kernel_info->smem,
      kernel.dynamic_shared_mem(), 0, 0);
  record.limits = m_shader_config->gids_cta_resource_limits(kernel);
  record.baseline_max_cta_per_sm = m_shader_config->gids_grid_clamped_max_cta(
      record.baseline.max_cta, record.num_blocks, workload_sm_count());
  record.max_cta_per_sm = m_shader_config->gids_grid_clamped_max_cta(
      record.limits.max_cta, record.num_blocks, workload_sm_count());
  m_executed_kernel_resources.push_back(record);

  gids_kernel_resource_totals_t &totals = m_gids_kernel_resource_totals;
  totals.launches++;
  if (record.limits.max_cta < record.baseline.max_cta)
    totals.extra_limited_launches++;
  if (record.max_cta_per_sm < record.baseline_max_cta_per_sm)
    totals.occupancy_reduced_launches++;
  if (totals.launches == 1 || record.max_cta_per_sm < totals.max_cta_per_sm_min)
    totals.max_cta_per_sm_min = record.max_cta_per_sm;
  if (record.limits.effective_regs_per_thread >
      totals.effective_regs_per_thread_max)
    totals.effective_regs_per_thread_max =
        record.limits.effective_regs_per_thread;
  if (record.limits.effective_smem_per_cta > totals.effective_smem_per_cta_max)
    totals.effective_smem_per_cta_max = record.limits.effective_smem_per_cta;
}

namespace {
// A CTA/SM limit of (unsigned)-1 means the resource is not used.
std::string gids_cta_limit_text(unsigned limit) {
  if (limit == (unsigned)-1) return "none";
  char buffer[16];
  snprintf(buffer, sizeof(buffer), "%u", limit);
  return buffer;
}
}  // namespace

// The kernel-launch statistics block's view of the knobs: the resolved
// extras with the cumulative totals, then one line per launch of this block
// -- the ptxas counts, the effective counts, the four limits, the
// resource-limited CTA/SM count with and without the extras and the value
// after the grid clamp (what issue_block2core enforces), and the resources
// that bind.  Every value is a plain token (name last: mangled names carry
// no whitespace).  dynamic_smem / reserved_smem appear only for a launch
// that has them, so the lines of launches without shared memory stay as
// they were.
void gpgpu_sim::print_gids_kernel_resources(FILE *fp) const {
  const gids_kernel_resource_totals_t &totals = m_gids_kernel_resource_totals;
  fprintf(fp,
          "GIDS BaM kernel resources: extra_regs_per_thread=%u "
          "extra_shmem_per_cta=%u kernels=%zu launches=%llu "
          "extra_limited_launches=%llu occupancy_reduced_launches=%llu "
          "max_cta_per_sm_min=%llu effective_regs_per_thread_max=%llu "
          "effective_smem_per_cta_max=%llu\n",
          gids_backend_t::bam_extra_regs_per_thread(),
          gids_backend_t::bam_extra_shmem_per_cta(),
          m_executed_kernel_resources.size(), totals.launches,
          totals.extra_limited_launches, totals.occupancy_reduced_launches,
          totals.max_cta_per_sm_min, totals.effective_regs_per_thread_max,
          totals.effective_smem_per_cta_max);
  for (size_t i = 0; i < m_executed_kernel_resources.size(); ++i) {
    const gids_kernel_resources_t &r = m_executed_kernel_resources[i];
    std::string limited_by;
    if (r.limits.max_cta == r.limits.limit_threads) limited_by += ",threads";
    if (r.limits.max_cta == r.limits.limit_shmem) limited_by += ",shmem";
    if (r.limits.max_cta == r.limits.limit_regs) limited_by += ",regs";
    if (r.limits.max_cta == r.limits.limit_cta) limited_by += ",cta_limit";
    if (r.max_cta_per_sm < r.limits.max_cta) limited_by += ",grid";
    std::string launch_smem;
    if (r.limits.dynamic_smem_per_cta)
      launch_smem +=
          " dynamic_smem=" + std::to_string(r.limits.dynamic_smem_per_cta);
    if (r.limits.reserved_smem_per_cta)
      launch_smem +=
          " reserved_smem=" + std::to_string(r.limits.reserved_smem_per_cta);
    fprintf(fp,
            "GIDS kernel resources uid=%u threads_per_cta=%u num_blocks=%u "
            "regs=%u effective_regs=%u regs_per_cta=%u smem=%u%s "
            "effective_smem=%u limit_threads=%u limit_shmem=%s limit_regs=%s "
            "limit_cta=%u max_cta_resource=%u max_cta_per_sm=%u "
            "baseline_max_cta_resource=%u baseline_max_cta_per_sm=%u "
            "limited_by=%s name=%s\n",
            r.launch_uid, r.threads_per_cta, r.num_blocks,
            r.limits.regs_per_thread, r.limits.effective_regs_per_thread,
            r.limits.regs_per_cta, r.limits.smem_per_cta, launch_smem.c_str(),
            r.limits.effective_smem_per_cta, r.limits.limit_threads,
            gids_cta_limit_text(r.limits.limit_shmem).c_str(),
            gids_cta_limit_text(r.limits.limit_regs).c_str(),
            r.limits.limit_cta, r.limits.max_cta, r.max_cta_per_sm,
            r.baseline.max_cta, r.baseline_max_cta_per_sm,
            limited_by.empty() ? "none" : limited_by.c_str() + 1,
            r.name.c_str());
  }
}

void gpgpu_sim::gpu_print_stat(unsigned long long streamID) {
  gids_async.print();
  FILE *statfout = stdout;

  std::string kernel_info_str = executed_kernel_info_string();
  fprintf(statfout, "%s", kernel_info_str.c_str());

  printf("kernel_stream_id = %llu\n", streamID);
  print_gids_kernel_resources(statfout);

  printf("gpu_sim_cycle = %lld\n", gpu_sim_cycle);
  printf("gpu_sim_insn = %lld\n", gpu_sim_insn);
  printf("gpu_ipc = %12.4f\n", (float)gpu_sim_insn / gpu_sim_cycle);
  printf("gpu_tot_sim_cycle = %lld\n", gpu_tot_sim_cycle + gpu_sim_cycle);
  printf("gpu_tot_sim_insn = %lld\n", gpu_tot_sim_insn + gpu_sim_insn);
  printf("gpu_tot_ipc = %12.4f\n", (float)(gpu_tot_sim_insn + gpu_sim_insn) /
                                       (gpu_tot_sim_cycle + gpu_sim_cycle));
  printf("gpu_tot_issued_cta = %lld\n",
         gpu_tot_issued_cta + m_total_cta_launched);
  printf("gpu_occupancy = %.4f%% \n", gpu_occupancy.get_occ_fraction() * 100);
  printf("gpu_tot_occupancy = %.4f%% \n",
         (gpu_occupancy + gpu_tot_occupancy).get_occ_fraction() * 100);
  if (m_vm) vm_print_stats(statfout);

  fprintf(statfout, "max_total_param_size = %llu\n",
          gpgpu_ctx->device_runtime->g_max_total_param_size);

  // performance counter for stalls due to congestion.
  printf("gpu_stall_dramfull = %lu\n", gpu_stall_icnt2mem);
  printf("gpu_stall_icnt2sh    = %lu\n", gpu_stall_mem2icnt);

  // printf("partiton_reqs_in_parallel = %lld\n", partiton_reqs_in_parallel);
  // printf("partiton_reqs_in_parallel_total    = %lld\n",
  // partiton_reqs_in_parallel_total );
  printf("partiton_level_parallism = %12.4f\n",
         (float)partiton_reqs_in_parallel / gpu_sim_cycle);
  printf("partiton_level_parallism_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel + partiton_reqs_in_parallel_total) /
             (gpu_tot_sim_cycle + gpu_sim_cycle));
  // printf("partiton_reqs_in_parallel_util = %lld\n",
  // partiton_reqs_in_parallel_util);
  // printf("partiton_reqs_in_parallel_util_total    = %lld\n",
  // partiton_reqs_in_parallel_util_total ); printf("gpu_sim_cycle_parition_util
  // = %lld\n", gpu_sim_cycle_parition_util);
  // printf("gpu_tot_sim_cycle_parition_util    = %lld\n",
  // gpu_tot_sim_cycle_parition_util );
  printf("partiton_level_parallism_util = %12.4f\n",
         (float)partiton_reqs_in_parallel_util / gpu_sim_cycle_parition_util);
  printf("partiton_level_parallism_util_total  = %12.4f\n",
         (float)(partiton_reqs_in_parallel_util +
                 partiton_reqs_in_parallel_util_total) /
             (gpu_sim_cycle_parition_util + gpu_tot_sim_cycle_parition_util));
  // printf("partiton_replys_in_parallel = %lld\n",
  // partiton_replys_in_parallel); printf("partiton_replys_in_parallel_total =
  // %lld\n", partiton_replys_in_parallel_total );
  printf("L2_BW  = %12.4f GB/Sec\n",
         ((float)(partiton_replys_in_parallel * 32) /
          (gpu_sim_cycle * m_config.core_period)) /
             1000000000);
  printf("L2_BW_total  = %12.4f GB/Sec\n",
         ((float)((partiton_replys_in_parallel +
                   partiton_replys_in_parallel_total) *
                  32) /
          ((gpu_tot_sim_cycle + gpu_sim_cycle) * m_config.core_period)) /
             1000000000);

  time_t curr_time;
  time(&curr_time);
  unsigned long long elapsed_time =
      MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
  printf("gpu_total_sim_rate=%u\n",
         (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time));

  // shader_print_l1_miss_stat( stdout );
  shader_print_cache_stats(stdout);

  cache_stats core_cache_stats;
  core_cache_stats.clear();
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_cache_stats(core_cache_stats);
  }
  printf("\nTotal_core_cache_stats:\n");
  core_cache_stats.print_stats(stdout, streamID,
                               "Total_core_cache_stats_breakdown");
  printf("\nTotal_core_cache_fail_stats:\n");
  core_cache_stats.print_fail_stats(stdout, streamID,
                                    "Total_core_cache_fail_stats_breakdown");
  shader_print_scheduler_stat(stdout, false);
  print_mbarrier_trywait_stats();

  m_shader_stats->print(stdout);
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    if (m_config.g_power_simulation_mode > 0) {
      // if(!m_config.g_aggregate_power_stats)
      mcpat_reset_perf_count(m_gpgpusim_wrapper);
      calculate_hw_mcpat(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                         m_power_stats, m_config.gpu_stat_sample_freq,
                         gpu_tot_sim_cycle, gpu_sim_cycle, gpu_tot_sim_insn,
                         gpu_sim_insn, m_config.g_power_simulation_mode,
                         m_config.g_dvfs_enabled, m_config.g_hw_perf_file_name,
                         m_config.g_hw_perf_bench_name, executed_kernel_name(),
                         m_config.accelwattch_hybrid_configuration,
                         m_config.g_aggregate_power_stats);
    }
    m_gpgpusim_wrapper->print_power_kernel_stats(
        gpu_sim_cycle, gpu_tot_sim_cycle, gpu_tot_sim_insn + gpu_sim_insn,
        kernel_info_str, true);
    // if(!m_config.g_aggregate_power_stats)
    mcpat_reset_perf_count(m_gpgpusim_wrapper);
  }
#endif

  // performance counter that are not local to one shader
  m_memory_stats->memlatstat_print(m_memory_config->m_n_mem,
                                   m_memory_config->nbk);
  // LRC stats for all L2s
  m_memory_stats->print_lrc_stats();
  // Inter-chiplet stats
  m_memory_stats->print_interchip_stats();
  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
    m_memory_partition_unit[i]->print(stdout);

  // L2 cache stats
  if (!m_memory_config->m_L2_config.disabled()) {
    cache_stats l2_stats;
    struct cache_sub_stats l2_css;
    struct cache_sub_stats total_l2_css;
    l2_stats.clear();
    l2_css.clear();
    total_l2_css.clear();

    printf("\n========= L2 cache stats =========\n");
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      m_memory_sub_partition[i]->accumulate_L2cache_stats(l2_stats);
      m_memory_sub_partition[i]->get_L2cache_sub_stats(l2_css);

      fprintf(stdout,
              "L2_cache_bank[%d]: Access = %llu, Miss = %llu, Miss_rate = "
              "%.3lf, Pending_hits = %llu, Reservation_fails = %llu\n",
              i, l2_css.accesses, l2_css.misses,
              (double)l2_css.misses / (double)l2_css.accesses,
              l2_css.pending_hits, l2_css.res_fails);

      total_l2_css += l2_css;
    }
    if (!m_memory_config->m_L2_config.disabled() &&
        m_memory_config->m_L2_config.get_num_lines()) {
      // L2c_print_cache_stat();
      printf("L2_total_cache_accesses = %llu\n", total_l2_css.accesses);
      printf("L2_total_cache_misses = %llu\n", total_l2_css.misses);
      if (total_l2_css.accesses > 0)
        printf("L2_total_cache_miss_rate = %.4lf\n",
               (double)total_l2_css.misses / (double)total_l2_css.accesses);
      printf("L2_total_cache_pending_hits = %llu\n", total_l2_css.pending_hits);
      printf("L2_total_cache_reservation_fails = %llu\n",
             total_l2_css.res_fails);
      printf("L2_total_cache_breakdown:\n");
      l2_stats.print_stats(stdout, streamID, "L2_cache_stats_breakdown");
      printf("L2_total_cache_reservation_fail_breakdown:\n");
      l2_stats.print_fail_stats(stdout, streamID,
                                "L2_cache_stats_fail_breakdown");
      total_l2_css.print_port_stats(stdout, "L2_cache");
    }
    if (m_memory_config->l2_far_latency) {
      // The L2 halves, cumulative over the run: sectors SMs sent to the L2,
      // those that paid -gpgpu_l2_far_latency (on an A100,
      // lts__t_sectors_srcunit_ltcfabric against _srcunit_tex) and the copies
      // of -gpgpu_l2_numa_copies.
      memory_sub_partition::numa_stats_t n;
      for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++)
        n += m_memory_sub_partition[i]->numa_stats();
      printf("L2_numa_sectors = %llu\n", n.sectors);
      printf("L2_numa_crossed_sectors = %llu\n", n.crossed);
      printf("L2_numa_copy_hit_sectors = %llu\n", n.copy_hits);
      printf("L2_numa_copies_made = %llu\n", n.copies_made);
      printf("L2_numa_copies_dropped = %llu\n", n.copies_dropped);
      printf("L2_numa_copy_evictions = %llu\n", n.copy_evictions);
      if (m_memory_config->l2_numa_copy_serialize) {
        printf("L2_numa_copy_turns = %llu\n", n.copy_turns);
        printf("L2_numa_copy_holds = %llu\n", n.copy_holds);
        printf("L2_numa_copy_hold_cycles = %llu\n", n.copy_hold_cycles);
        if (m_memory_config->l2_numa_copy_turn_mode & 1)
          printf("L2_numa_copy_shared = %llu\n", n.copy_shared);
      }
    }
  }

  if (m_config.gpgpu_cflog_interval != 0) {
    spill_log_to_file(stdout, 1, gpu_sim_cycle);
    insn_warp_occ_print(stdout);
  }
  if (gpgpu_ctx->func_sim->gpgpu_ptx_instruction_classification) {
    StatDisp(gpgpu_ctx->func_sim->g_inst_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
    StatDisp(gpgpu_ctx->func_sim->g_inst_op_classification_stat
                 [gpgpu_ctx->func_sim->g_ptx_kernel_count]);
  }

#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    m_gpgpusim_wrapper->detect_print_steady_state(
        1, gpu_tot_sim_insn + gpu_sim_insn);
  }
#endif

  // Interconnect power stat print
  long total_simt_to_mem = 0;
  long total_mem_to_simt = 0;
  long temp_stm = 0;
  long temp_mts = 0;
  for (unsigned i = 0; i < m_config.num_cluster(); i++) {
    m_cluster[i]->get_icnt_stats(temp_stm, temp_mts);
    total_simt_to_mem += temp_stm;
    total_mem_to_simt += temp_mts;
  }
  printf("\nicnt_total_pkts_mem_to_simt=%ld\n", total_mem_to_simt);
  printf("icnt_total_pkts_simt_to_mem=%ld\n", total_simt_to_mem);

  time_vector_print();
  fflush(stdout);

  clear_executed_kernel_info();
}

// performance counter that are not local to one shader
unsigned gpgpu_sim::threads_per_core() const {
  return m_shader_config->n_thread_per_shader;
}

void shader_core_ctx::mem_instruction_stats(const warp_inst_t &inst) {
  unsigned active_count = inst.active_count();
  // this breaks some encapsulation: the is_[space] functions, if you change
  // those, change this.
  switch (inst.space.get_type()) {
    case undefined_space:
    case reg_space:
      break;
    case shared_space:
      m_stats->gpgpu_n_shmem_insn += active_count;
      break;
    case sstarr_space:
      m_stats->gpgpu_n_sstarr_insn += active_count;
      break;
    case const_space:
      m_stats->gpgpu_n_const_insn += active_count;
      break;
    case param_space_kernel:
    case param_space_local:
      m_stats->gpgpu_n_param_insn += active_count;
      break;
    case tex_space:
      m_stats->gpgpu_n_tex_insn += active_count;
      break;
    case global_space:
    case local_space:
      if (inst.is_store())
        m_stats->gpgpu_n_store_insn += active_count;
      else
        m_stats->gpgpu_n_load_insn += active_count;
      break;
    default:
      abort();
  }
}
bool shader_core_ctx::can_issue_1block(kernel_info_t &kernel) {
  // Jin: concurrent kernels on one SM
  if (m_config->gpgpu_concurrent_kernel_sm) {
    if (m_gpu->get_max_cta(kernel) < 1) return false;

    return occupy_shader_resource_1block(kernel, false);
  } else {
    return (get_n_active_cta() < m_gpu->get_max_cta(kernel));
  }
}

int shader_core_ctx::find_available_hwtid(unsigned int cta_size, bool occupy) {
  unsigned int step;
  for (step = 0; step < m_config->n_thread_per_shader; step += cta_size) {
    unsigned int hw_tid;
    for (hw_tid = step; hw_tid < step + cta_size; hw_tid++) {
      if (m_occupied_hwtid.test(hw_tid)) break;
    }
    if (hw_tid == step + cta_size)  // consecutive non-active
      break;
  }
  if (step >= m_config->n_thread_per_shader)  // didn't find
    return -1;
  else {
    if (occupy) {
      for (unsigned hw_tid = step; hw_tid < step + cta_size; hw_tid++)
        m_occupied_hwtid.set(hw_tid);
    }
    return step;
  }
}

bool shader_core_ctx::occupy_shader_resource_1block(kernel_info_t &k,
                                                    bool occupy) {
  unsigned threads_per_cta = k.threads_per_cta();
  unsigned int padded_cta_size = threads_per_cta;
  unsigned int warp_size = m_config->warp_size;
  if (padded_cta_size % warp_size)
    padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

  if (m_occupied_n_threads + padded_cta_size > m_config->n_thread_per_shader)
    return false;

  if (find_available_hwtid(padded_cta_size, false) == -1) return false;

  // The CTA's effective footprint (GIDS_BAM_EXTRA_REGS_PER_THREAD /
  // GIDS_BAM_EXTRA_SHMEM_PER_CTA included), the same arithmetic as
  // shader_core_config::max_cta.
  const shader_core_config::gids_cta_resource_limits_t limits =
      m_config->gids_cta_resource_limits(k);

  if (m_occupied_shmem + limits.effective_smem_per_cta >
      m_config->gpgpu_shmem_size)
    return false;

  unsigned int used_regs = limits.regs_per_cta;
  if (m_occupied_regs + used_regs > m_config->gpgpu_shader_registers)
    return false;

  if (m_occupied_ctas + 1 > m_config->max_cta_per_core) return false;

  if (occupy) {
    m_occupied_n_threads += padded_cta_size;
    m_occupied_shmem += limits.effective_smem_per_cta;
    m_occupied_regs += used_regs;
    m_occupied_ctas++;

    SHADER_DPRINTF(LIVENESS,
                   "GPGPU-Sim uArch: Occupied %u threads, %u shared mem, %u "
                   "registers, %u ctas, on shader %d\n",
                   m_occupied_n_threads, m_occupied_shmem, m_occupied_regs,
                   m_occupied_ctas, m_sid);
  }

  return true;
}

void shader_core_ctx::release_shader_resource_1block(unsigned hw_ctaid,
                                                     kernel_info_t &k) {
  if (m_config->gpgpu_concurrent_kernel_sm) {
    unsigned threads_per_cta = k.threads_per_cta();
    unsigned int padded_cta_size = threads_per_cta;
    unsigned int warp_size = m_config->warp_size;
    if (padded_cta_size % warp_size)
      padded_cta_size = ((padded_cta_size / warp_size) + 1) * (warp_size);

    assert(m_occupied_n_threads >= padded_cta_size);
    m_occupied_n_threads -= padded_cta_size;

    int start_thread = m_occupied_cta_to_hwtid[hw_ctaid];

    for (unsigned hwtid = start_thread; hwtid < start_thread + padded_cta_size;
         hwtid++)
      m_occupied_hwtid.reset(hwtid);
    m_occupied_cta_to_hwtid.erase(hw_ctaid);

    const shader_core_config::gids_cta_resource_limits_t limits =
        m_config->gids_cta_resource_limits(k);

    assert(m_occupied_shmem >= limits.effective_smem_per_cta);
    m_occupied_shmem -= limits.effective_smem_per_cta;

    unsigned int used_regs = limits.regs_per_cta;
    assert(m_occupied_regs >= used_regs);
    m_occupied_regs -= used_regs;

    assert(m_occupied_ctas >= 1);
    m_occupied_ctas--;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////

/**
 * Launches a cooperative thread array (CTA).
 *
 * @param kernel
 *    object that tells us which kernel to ask for a CTA from
 */

unsigned exec_shader_core_ctx::sim_init_thread(
    kernel_info_t &kernel, ptx_thread_info **thread_info, int sid, unsigned tid,
    unsigned threads_left, unsigned num_threads, core_t *core,
    unsigned hw_cta_id, unsigned hw_warp_id, gpgpu_t *gpu) {
  return ptx_sim_init_thread(kernel, thread_info, sid, tid, threads_left,
                             num_threads, core, hw_cta_id, hw_warp_id, gpu);
}

void shader_core_ctx::issue_block2core(kernel_info_t &kernel) {
  if (!m_config->gpgpu_concurrent_kernel_sm)
    set_max_cta(kernel);
  else
    assert(occupy_shader_resource_1block(kernel, true));

  kernel.inc_running();

  // find a free CTA context
  unsigned free_cta_hw_id = (unsigned)-1;

  unsigned max_cta_per_core;
  if (!m_config->gpgpu_concurrent_kernel_sm)
    max_cta_per_core = kernel_max_cta_per_shader;
  else
    max_cta_per_core = m_config->max_cta_per_core;
  for (unsigned i = 0; i < max_cta_per_core; i++) {
    if (m_cta_status[i] == 0) {
      free_cta_hw_id = i;
      break;
    }
  }
  assert(free_cta_hw_id != (unsigned)-1);

  // determine hardware threads and warps that will be used for this CTA
  int cta_size = kernel.threads_per_cta();

  // hw warp id = hw thread id mod warp size, so we need to find a range
  // of hardware thread ids corresponding to an integral number of hardware
  // thread ids
  int padded_cta_size = cta_size;
  if (cta_size % m_config->warp_size)
    padded_cta_size =
        ((cta_size / m_config->warp_size) + 1) * (m_config->warp_size);

  unsigned int start_thread, end_thread;

  if (!m_config->gpgpu_concurrent_kernel_sm) {
    start_thread = free_cta_hw_id * padded_cta_size;
    end_thread = start_thread + cta_size;
  } else {
    start_thread = find_available_hwtid(padded_cta_size, true);
    assert((int)start_thread != -1);
    end_thread = start_thread + cta_size;
    assert(m_occupied_cta_to_hwtid.find(free_cta_hw_id) ==
           m_occupied_cta_to_hwtid.end());
    m_occupied_cta_to_hwtid[free_cta_hw_id] = start_thread;
  }

  // reset the microarchitecture state of the selected hardware thread and warp
  // contexts
  reinit(start_thread, end_thread, false);

  // initalize scalar threads and determine which hardware warps they are
  // allocated to bind functional simulation state of threads to hardware
  // resources (simulation)
  warp_set_t warps;
  unsigned nthreads_in_block = 0;
  function_info *kernel_func_info = kernel.entry();
  symbol_table *symtab = kernel_func_info->get_symtab();
  unsigned ctaid = kernel.get_next_cta_id_single();
  checkpoint *g_checkpoint = new checkpoint();
  for (unsigned i = start_thread; i < end_thread; i++) {
    m_threadState[i].m_cta_id = free_cta_hw_id;
    unsigned warp_id = i / m_config->warp_size;
    nthreads_in_block += sim_init_thread(
        kernel, &m_thread[i], m_sid, i, cta_size - (i - start_thread),
        m_config->n_thread_per_shader, this, free_cta_hw_id, warp_id,
        m_cluster->get_gpu());
    m_threadState[i].m_active = true;
    // load thread local memory and register file
    if (m_gpu->resume_option == 1 && kernel.get_uid() == m_gpu->resume_kernel &&
        ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
      char fname[2048];
      snprintf(fname, 2048, "checkpoint_files/thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      m_thread[i]->resume_reg_thread(fname, symtab);
      char f1name[2048];
      snprintf(f1name, 2048, "checkpoint_files/local_mem_thread_%d_%d_reg.txt",
               i % cta_size, ctaid);
      g_checkpoint->load_global_mem(m_thread[i]->m_local_mem, f1name);
    }
    //
    warps.set(warp_id);
  }
  assert(nthreads_in_block > 0 &&
         nthreads_in_block <=
             m_config->n_thread_per_shader);  // should be at least one, but
                                              // less than max
  m_cta_status[free_cta_hw_id] = nthreads_in_block;

  if (m_gpu->resume_option == 1 && kernel.get_uid() == m_gpu->resume_kernel &&
      ctaid >= m_gpu->resume_CTA && ctaid < m_gpu->checkpoint_CTA_t) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/shared_mem_%d.txt", ctaid);

    g_checkpoint->load_global_mem(m_thread[start_thread]->m_shared_mem, f1name);
  }
  // now that we know which warps are used in this CTA, we can allocate
  // resources for use in CTA-wide barrier operations
  m_barriers.allocate_barrier(free_cta_hw_id, warps);

  // initialize the SIMT stacks and fetch hardware
  init_warps(free_cta_hw_id, start_thread, end_thread, ctaid, cta_size, kernel);
  m_n_active_cta++;

  shader_CTA_count_log(m_sid, 1);
  SHADER_DPRINTF(LIVENESS,
                 "GPGPU-Sim uArch: cta:%2u, start_tid:%4u, end_tid:%4u, "
                 "initialized @(%lld,%lld), kernel_uid:%u, kernel_name:%s\n",
                 free_cta_hw_id, start_thread, end_thread, m_gpu->gpu_sim_cycle,
                 m_gpu->gpu_tot_sim_cycle, kernel.get_uid(),
                 kernel.get_name().c_str());
}

///////////////////////////////////////////////////////////////////////////////////////////

void dram_t::dram_log(int task) {
  if (task == SAMPLELOG) {
    StatAddSample(mrqq_Dist, que_length());
  } else if (task == DUMPLOG) {
    printf("Queue Length DRAM[%d] ", id);
    StatDisp(mrqq_Dist);
  }
}

// Find next clock domain and increment its time
int gpgpu_sim::next_clock_domain(void) {
  double smallest = min3(core_time, icnt_time, dram_time);
  int mask = 0x00;
  if (l2_time <= smallest) {
    smallest = l2_time;
    mask |= L2;
    l2_time += m_config.l2_period;
  }
  if (icnt_time <= smallest) {
    mask |= ICNT;
    icnt_time += m_config.icnt_period;
  }
  if (dram_time <= smallest) {
    mask |= DRAM;
    dram_time += m_config.dram_period;
  }
  if (core_time <= smallest) {
    mask |= CORE;
    core_time += m_config.core_period;
  }
  return mask;
}

void gpgpu_sim::issue_block2core() {
  // -gpgpu_cta_issue_rate: the blocks the GPU may issue this cycle; the credit
  // holds a fraction between cycles and at most one block more while nothing
  // waits
  const float rate = m_config.gpgpu_cta_issue_rate;
  unsigned budget = ~0u;
  if (rate > 0) {
    m_cta_issue_credit = std::min(m_cta_issue_credit + rate, rate + 1.0f);
    budget = static_cast<unsigned>(m_cta_issue_credit);
    if (!budget) return;
  }
  // Credit accrues while the last CTAs drain. Skip cluster selection only
  // when every grid is exhausted; the issue limit is a separate condition.
  if (!has_unissued_cta(m_running_kernels)) return;

  unsigned last_issued = m_last_cluster_issue;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    unsigned pos = (i + last_issued + 1) % m_shader_config->n_simt_clusters;
    unsigned idx = m_cta_issue_order.empty() ? pos : m_cta_issue_order[pos];
    unsigned num = m_cluster[idx]->issue_block2core();
    if (num) {
      m_last_cluster_issue = pos;
      m_total_cta_launched += num;
      if (rate > 0) {
        m_cta_issue_credit -= num;
        budget = num < budget ? budget - num : 0;
        if (!budget) break;
      }
      if (!has_unissued_cta(m_running_kernels)) break;
    }
  }
}

unsigned long long g_single_step =
    0;  // set this in gdb to single step the pipeline

void gpgpu_sim::cycle() {
  int clock_mask = next_clock_domain();

  if (clock_mask & ICNT) {
    // shader core loading (pop from ICNT into core) follows CORE clock
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
      m_cluster[i]->icnt_cycle();
  }

  // L2 chiplet replies
  if (clock_mask & L2) {
    // m_inter_chiplet_reply_queue -> m_dram_L2_queue
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      m_memory_sub_partition[i]->handle_chiplet_reply();
    }
  }

  unsigned partiton_replys_in_parallel_per_cycle = 0;

  if (clock_mask & L2) {
    // pop from L2 to interconnect
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      // The mf that gets send down to L2
      mem_fetch *base_mf = m_memory_sub_partition[i]->top();
      if (base_mf) {
        if (base_mf->get_src_chiplet() ==
            m_memory_sub_partition[i]->get_chiplet_id()) {
          // Handle LRC if it is enabled and the base_mf is a read reply
          bool gids_pre_l2_return =
              base_mf->is_gids_pre_l2_direct() ||
              (base_mf->get_original_mf() &&
               base_mf->get_original_mf()->is_gids_pre_l2_direct());
          if (m_memory_sub_partition[i]->lrc_enabled() &&
              base_mf->is_read_reply() && !gids_pre_l2_return &&
              !base_mf->is_vm_pte()) {
            // With LRC enabled, we need to send back all the request
            // via multicast to each mf's originator
            handle_lrc_reply(i, base_mf, partiton_replys_in_parallel_per_cycle);
          } else {
            // With LRC disable or write ack, just send back the base_mf to ICNT
            // Counter gpu_stall_icnt2sh and
            // partiton_replys_in_parallel_per_cycle will be updated inside
            // handle_mf_reply
            bool success = handle_mf_reply(
                i, base_mf, partiton_replys_in_parallel_per_cycle);
            if (success) {
              // If reply sending succeeds
              m_memory_sub_partition[i]->pop();
            }
          }
        } else {
          // go to the other chiplet
          bool success = m_memory_sub_partition[i]->push_chiplet_reply(base_mf);
          if (success) {
            m_memory_sub_partition[i]->pop();
          }
        }
      } else {
        m_memory_sub_partition[i]->pop();
      }
    }
  }
  partiton_replys_in_parallel += partiton_replys_in_parallel_per_cycle;

  if (clock_mask & DRAM) {
    // Reset all native-HBM sidecar channel ports before any backend cycles.
    // A backend owned by an earlier partition may target a later partition;
    // resetting inside the per-partition loop would make the available width
    // depend on iteration order and could grant one channel twice per tick.
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      m_memory_partition_unit[i]->begin_gids_native_dram_cycle();
    }
    gids_async.cycle(this);
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      if (m_memory_config->simple_dram_model)
        m_memory_partition_unit[i]->simple_dram_model_cycle();
      else
        m_memory_partition_unit[i]
            ->dram_cycle();  // Issue the dram command (scheduler + delay model)
      // Update performance counters for DRAM
      if (m_config.g_power_simulation_enabled) {
        m_memory_partition_unit[i]->set_dram_power_stats(
            m_power_stats->pwr_mem_stat->n_cmd[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_activity[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_nop[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_act[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_pre[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_rd[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_wr[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_wr_WB[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_req[CURRENT_STAT_IDX][i]);
      }
    }
  }

  // L2 operations follow L2 clock domain
  unsigned partiton_reqs_in_parallel_per_cycle = 0;
  if (clock_mask & L2) {
    m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX].clear();
    for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; i++) {
      // move memory request from interconnect into memory partition (if not
      // backed up) Note:This needs to be called in DRAM clock domain if there
      // is no L2 cache in the system In the worst case, we may need to push
      // SECTOR_CHUNCK_SIZE requests, so ensure you have enough buffer for them
      if (m_memory_sub_partition[i]->full(SECTOR_CHUNCK_SIZE)) {
        // Only count as a stall if ICNT actually has a packet waiting for
        // this sub-partition; otherwise the L2 being full is not blocking
        // anything.
        if (icnt_has_packet(m_shader_config->mem2device(i)))
          gpu_stall_icnt2mem++;
      } else if (m_memory_sub_partition[i]->lrc_full(SECTOR_CHUNCK_SIZE)) {
        m_memory_stats->add_l2_stall_due_to_lrc_full(i);

      } else {
        mem_fetch *mf = (mem_fetch *)icnt_pop(m_shader_config->mem2device(i));
        m_memory_sub_partition[i]->push(mf, gpu_sim_cycle + gpu_tot_sim_cycle);
        if (mf) partiton_reqs_in_parallel_per_cycle++;
      }

      m_memory_sub_partition[i]->cache_cycle(global_cycle());

      if (m_config.g_power_simulation_enabled) {
        m_memory_sub_partition[i]->accumulate_L2cache_stats(
            m_power_stats->pwr_mem_stat->l2_cache_stats[CURRENT_STAT_IDX]);
      }
    }
  }
  partiton_reqs_in_parallel += partiton_reqs_in_parallel_per_cycle;
  if (partiton_reqs_in_parallel_per_cycle > 0) {
    partiton_reqs_in_parallel_util += partiton_reqs_in_parallel_per_cycle;
    gpu_sim_cycle_parition_util++;
  }

  if (clock_mask & ICNT) {
    icnt_transfer();
  }

  if (clock_mask & CORE) {
    if (m_nvme_device) {
      const uint64_t cycle = gpu_sim_cycle + gpu_tot_sim_cycle;
      m_nvme_device->advance((uint64_t)(cycle * m_config.core_period * 1e12), cycle);
    }
    if (m_vm) vm_cycle();
    // L1 cache + shader core pipeline stages
    m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX].clear();
    // Kernels are launched and CTAs are issued outside this cluster loop.
    const bool more_ctas_left = get_more_cta_left();
    for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
      if (m_cluster[i]->get_not_completed() || more_ctas_left ||
          m_cluster[i]->gids_child_busy()) {
        m_cluster[i]->core_cycle();
        *active_sms += m_cluster[i]->get_n_active_sms();
      }
      // Update core icnt/cache stats for AccelWattch
      if (m_config.g_power_simulation_enabled) {
        m_cluster[i]->get_icnt_stats(
            m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
            m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
        m_cluster[i]->get_cache_stats(
            m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
      }
      m_cluster[i]->get_current_occupancy(
          gpu_occupancy.aggregate_warp_slot_filled,
          gpu_occupancy.aggregate_theoretical_warp_slots);
    }
    float temp = 0;
    for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
      temp += m_shader_stats->m_pipeline_duty_cycle[i];
    }
    temp = temp / m_shader_config->num_shader();
    *average_pipeline_duty_cycle = ((*average_pipeline_duty_cycle) + temp);
    // cout<<"Average pipeline duty cycle:
    // "<<*average_pipeline_duty_cycle<<endl;

    if (g_single_step &&
        ((gpu_sim_cycle + gpu_tot_sim_cycle) >= g_single_step)) {
      raise(SIGTRAP);  // Debug breakpoint
    }
    gpu_sim_cycle++;

    if (g_interactive_debugger_enabled) gpgpu_debug();

      // McPAT main cycle (interface with McPAT)
#ifdef GPGPUSIM_POWER_MODEL
    if (m_config.g_power_simulation_enabled) {
      if (m_config.g_power_simulation_mode == 0) {
        mcpat_cycle(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                    m_power_stats, m_config.gpu_stat_sample_freq,
                    gpu_tot_sim_cycle, gpu_sim_cycle, gpu_tot_sim_insn,
                    gpu_sim_insn, m_config.g_dvfs_enabled);
      }
    }
#endif

    issue_block2core();
    decrement_kernel_latency();

    // Depending on configuration, invalidate the caches once all of threads are
    // completed.
    int all_threads_complete = 1;
    if (m_config.gpgpu_flush_l1_cache) {
      for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
        if (m_cluster[i]->get_not_completed() == 0)
          m_cluster[i]->cache_invalidate();
        else
          all_threads_complete = 0;
      }
    }

    if (m_config.gpgpu_flush_l2_cache) {
      if (!m_config.gpgpu_flush_l1_cache) {
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          if (m_cluster[i]->get_not_completed() != 0) {
            all_threads_complete = 0;
            break;
          }
        }
      }

      if (all_threads_complete && !m_memory_config->m_L2_config.disabled()) {
        printf("Flushed L2 caches...\n");
        if (m_memory_config->m_L2_config.get_num_lines()) {
          int dlc = 0;
          for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
            dlc = m_memory_sub_partition[i]->flushL2();
            assert(dlc == 0);  // TODO: need to model actual writes to DRAM here
            printf("Dirty lines flushed from L2 %d is %d\n", i, dlc);
          }
        }
      }
    }

    if (!(gpu_sim_cycle % m_config.gpu_stat_sample_freq)) {
      time_t days, hrs, minutes, sec;
      time_t curr_time;
      time(&curr_time);
      unsigned long long elapsed_time =
          MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
      if ((elapsed_time - last_liveness_message_time) >=
              m_config.liveness_message_freq &&
          DTRACE(LIVENESS)) {
        days = elapsed_time / (3600 * 24);
        hrs = elapsed_time / 3600 - 24 * days;
        minutes = elapsed_time / 60 - 60 * (hrs + 24 * days);
        sec = elapsed_time - 60 * (minutes + 60 * (hrs + 24 * days));

        unsigned long long active = 0, total = 0;
        for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
          m_cluster[i]->get_current_occupancy(active, total);
        }
        DPRINTFG(LIVENESS,
                 "uArch: inst.: %lld (ipc=%4.1f, occ=%0.4f%% [%llu / %llu]) "
                 "sim_rate=%u (inst/sec) elapsed = %u:%u:%02u:%02u / %s",
                 gpu_tot_sim_insn + gpu_sim_insn,
                 (double)gpu_sim_insn / (double)gpu_sim_cycle,
                 float(active) / float(total) * 100, active, total,
                 (unsigned)((gpu_tot_sim_insn + gpu_sim_insn) / elapsed_time),
                 (unsigned)days, (unsigned)hrs, (unsigned)minutes,
                 (unsigned)sec, ctime(&curr_time));
        fflush(stdout);
        last_liveness_message_time = elapsed_time;
      }
      visualizer_printstat();
      m_memory_stats->memlatstat_lat_pw();
      if (m_config.gpgpu_runtime_stat &&
          (m_config.gpu_runtime_stat_flag != 0)) {
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_BW_STAT) {
          for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
            m_memory_partition_unit[i]->print_stat(stdout);
          printf("maxmrqlatency = %d \n", m_memory_stats->max_mrq_latency);
          printf("maxmflatency = %d \n", m_memory_stats->max_mf_latency);
        }
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SHD_INFO)
          shader_print_runtime_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_L1MISS)
          shader_print_l1_miss_stat(stdout);
        if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SCHED)
          shader_print_scheduler_stat(stdout, false);
      }
    }

    if (!((gpu_tot_sim_cycle + gpu_sim_cycle) %
          m_config.gpu_stat_sample_freq)) {
      // update the counters before printing
      gpu_occupancy_ratio = gpu_occupancy.get_occ_fraction();
      perf_counters.print_counters();
    }

    if (!(gpu_sim_cycle % 50000)) {
      // deadlock detection
      // With address translation, a warp instruction can legitimately wait
      // for many serialized page walks; completed translations and walks are
      // forward progress.  A translation deadlock (pending work, no
      // completion in the window) is still detected.
      const unsigned long long vm_progress = m_vm ? m_vm->progress() : 0;
      const bool vm_progressed = m_vm && vm_progress != m_last_vm_progress;
      m_last_vm_progress = vm_progress;
      // -gpgpu_atomic_units: reductions the SMs sent long ago still draining
      // through a contended unit are forward progress too
      const bool atomics_progressed =
          m_atomic_unit_ops + m_atomic_unit_released != m_last_atomic_unit_ops;
      m_last_atomic_unit_ops = m_atomic_unit_ops + m_atomic_unit_released;
      if (m_config.gpu_deadlock_detect && gpu_sim_insn == last_gpu_sim_insn) {
        if (!gids_has_pending_work() && !m_gids_max_cycle_drain_started &&
            !vm_progressed && !atomics_progressed)
          gpu_deadlock = true;
      } else {
        last_gpu_sim_insn = gpu_sim_insn;
      }
    }
    try_snap_shot(gpu_sim_cycle);
    spill_log_to_file(stdout, 0, gpu_sim_cycle);
    gids_stall_watch();

#if (CUDART_VERSION >= 5000)
    // launch device kernel
    gpgpu_ctx->device_runtime->launch_one_device_kernel();
#endif
  }
}

void sst_gpgpu_sim::cycle() {
  SST_cycle();
  return;
}

void shader_core_ctx::dump_warp_state(FILE *fout) const {
  fprintf(fout, "\n");
  fprintf(fout, "per warp functional simulation status:\n");
  for (unsigned w = 0; w < m_config->max_warps_per_shader; w++)
    m_warp[w]->print(fout);
}

void gpgpu_sim::perf_memcpy_to_gpu(size_t dst_start_addr, size_t count) {
  if (m_memory_config->m_perf_sim_memcpy) {
    // if(!m_config.trace_driven_mode)    //in trace-driven mode, CUDA runtime
    // can start nre data structure at any position 	assert (dst_start_addr %
    // 32
    //== 0);

    for (unsigned counter = 0; counter < count; counter += 32) {
      // The copy engine writes physical memory: translate functionally so the
      // warmed L2 lines are the ones translated kernel accesses will probe.
      const size_t wr_addr = vm_device_physical(dst_start_addr + counter);
      addrdec_t raw_addr;
      mem_access_sector_mask_t mask;
      mask.set(wr_addr % 128 / 32);
      unsigned tpc = 0;
      m_memory_config->m_address_mapping.addrdec_tlx(wr_addr, &raw_addr, tpc);
      const unsigned partition_id =
          raw_addr.sub_partition /
          m_memory_config->m_n_sub_partition_per_memory_channel;
      m_memory_partition_unit[partition_id]->handle_memcpy_to_gpu(
          wr_addr, raw_addr.sub_partition, mask);
    }
  }
}

void gpgpu_sim::l2_numa_host_write(size_t dst_start_addr, size_t count) {
  if (!count || !m_memory_config->l2_far_latency ||
      !m_memory_config->l2_numa_copies || m_memory_config->is_SST_mode())
    return;
  const size_t last = (dst_start_addr + count - 1) & ~static_cast<size_t>(31);
  for (size_t a = dst_start_addr & ~static_cast<size_t>(31); a <= last; a += 32) {
    const size_t pa = vm_device_physical(a);
    addrdec_t raw_addr;
    m_memory_config->m_address_mapping.addrdec_tlx(pa, &raw_addr, 0);
    m_memory_sub_partition[raw_addr.sub_partition]->numa_drop_copy(pa);
  }
}

bool gpgpu_sim::gids_sm_child_accepting(unsigned sid) const {
  return m_cluster[m_shader_config->sid_to_cluster(sid)]->gids_child_accepting(
      sid);
}

void gpgpu_sim::gids_sm_child_submit(unsigned sid, mem_fetch *mf) {
  m_cluster[m_shader_config->sid_to_cluster(sid)]->gids_child_submit(sid, mf);
}

void gpgpu_sim::vm_notify_device_malloc(unsigned long long addr, size_t size) {
  if (m_vm) m_vm->notify_malloc(addr, size);
}

// GMMU tick (core clock) followed by the PTE-read injection: each walk's PTE
// reads leave through the interconnect port of the cluster that owns the SM
// whose miss started the walk (Zoon17 routes walker requests through the
// requesting SM's L1D miss path), at most -vm_pte_inject_per_cluster per
// cycle, and only when that port's injection buffer has room.
void gpgpu_sim::vm_cycle() {
  const unsigned long long now = gpu_sim_cycle + gpu_tot_sim_cycle;
  m_vm->cycle(now);
  const unsigned budget = m_config.m_vm_config.pte_inject_per_cluster;
  for (unsigned c = 0; c < m_shader_config->n_simt_clusters; ++c) {
    std::deque<gpu_vm::gmmu::pte_pending> &q = m_vm->pte_out(c);
    unsigned injected = 0;
    while (!q.empty() && injected < budget && q.front().ready <= now) {
      mem_fetch *mf = q.front().mf;
      if (m_cluster[c]->icnt_injection_buffer_full(mf->size(), false)) break;
      m_cluster[c]->icnt_inject_request_packet(mf);
      q.pop_front();
      ++injected;
    }
  }
}

void gpgpu_sim::vm_print_stats(FILE *fp) const {
  m_vm->print_stats(fp);
  m_vm->report_leftovers(fp);
}

void gpgpu_sim::dump_pipeline(int mask, int s, int m) const {
  /*
     You may want to use this function while running GPGPU-Sim in gdb.
     One way to do that is add the following to your .gdbinit file:

        define dp
           call g_the_gpu.dump_pipeline_impl((0x40|0x4|0x1),$arg0,0)
        end

     Then, typing "dp 3" will show the contents of the pipeline for shader
     core 3.
  */

  printf("Dumping pipeline state...\n");
  if (!mask) mask = 0xFFFFFFFF;
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    if (s != -1) {
      i = s;
    }
    if (mask & 1)
      m_cluster[m_shader_config->sid_to_cluster(i)]->display_pipeline(
          i, stdout, 1, mask & 0x2E);
    if (s != -1) {
      break;
    }
  }
  if (mask & 0x10000) {
    for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
      if (m != -1) {
        i = m;
      }
      printf("DRAM / memory controller %u:\n", i);
      if (mask & 0x100000) m_memory_partition_unit[i]->print_stat(stdout);
      if (mask & 0x1000000) m_memory_partition_unit[i]->visualize();
      if (mask & 0x10000000) m_memory_partition_unit[i]->print(stdout);
      if (m != -1) {
        break;
      }
    }
  }
  fflush(stdout);
}

bool gpgpu_sim::handle_mf_reply(unsigned subpartition_id, mem_fetch *mf,
                                unsigned &parallel_reply_count) {
  // Aside from sending back the mf, we also need to mark it as
  // a reply
  if (!mf->is_reply()) {
    mf->set_reply();
  }
  unsigned response_size =
      mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
  if (::icnt_has_buffer(m_shader_config->mem2device(subpartition_id),
                        response_size)) {
    // if (!mf->get_is_write())
    mf->set_return_timestamp(gpu_sim_cycle + gpu_tot_sim_cycle);
    mf->set_status(IN_ICNT_TO_SHADER, gpu_sim_cycle + gpu_tot_sim_cycle);
    ::icnt_push(m_shader_config->mem2device(subpartition_id), mf->get_tpc(), mf,
                response_size);
    // Also update the parallel_reply_count
    parallel_reply_count++;
    return true;
  } else {
    // If reply sending fails
    gpu_stall_mem2icnt++;
    return false;
  }
}

void gpgpu_sim::handle_lrc_reply(unsigned subpartition_id, mem_fetch *mf,
                                 unsigned &parallel_reply_count) {
  // First we get the list of mfs associated with the base_mf
  // We use the first matched entry as L2 <-> ICNT queues are FIFO
  LRCEntry &entry =
      m_memory_sub_partition[subpartition_id]->get_lrc()->get_entry(
          mf->get_addr(), mf->get_request_uid());

  // This entry should always be non empty
  assert(entry.size() > 0 && "LRC entry is empty");

  // Now we implement multicast to send coalesced mf back to
  // each originator by iterating the merged vector
  // We also filter out already sent replies and set reply_sent
  // to true for each mf that is successfully sent
  bool all_success = true;
  for (auto it = entry.begin(); it != entry.end(); it++) {
    mem_fetch *merged_mf = it->first;
    bool &reply_sent = it->second;

    // If reply is already sent, skip this mf
    if (reply_sent) {
      continue;
    }

    // Else send mf back
    bool success =
        handle_mf_reply(subpartition_id, merged_mf, parallel_reply_count);

    if (success) {
      // Set reply_sent to true for this mf
      reply_sent = true;
    } else {
      // If reply sending fails due to interconnect,
      // abort multicast and retry later
      all_success = false;
      break;
    }
  }

  // If we are all done with sending mf back, we should
  // remove the LRC entry from the queue and pop the base_mf
  // note that we don't send the base_mf back to ICNT as it
  // is the first one in the list and was already sent back
  // at this time
  // If we are not done, emulated multicast will happen the
  // next cycle if ICNT buffer is not full
  if (all_success) {
    m_memory_sub_partition[subpartition_id]->get_lrc()->remove_entry(
        mf->get_addr(), mf->get_request_uid());
    m_memory_sub_partition[subpartition_id]->pop();

    // Update LRC queue size after popping of an entry from LRC
    m_memory_stats->update_lrc_queue_size(
        subpartition_id,
        m_memory_sub_partition[subpartition_id]->get_lrc()->size());
    // Update the maximum coalescing size for this sub-partition
    // m_memory_stats->update_current_max_coalesced_count(
    //     subpartition_id, m_memory_sub_partition[subpartition_id]
    //                          ->get_lrc()
    //                          ->max_coalescing_count());
    // Update the average coalescing size for this sub-partition
    m_memory_stats->update_current_avg_coalesced_count(
        subpartition_id, m_memory_sub_partition[subpartition_id]
                             ->get_lrc()
                             ->avg_coalescing_count());
  }
}

const shader_core_config *gpgpu_sim::getShaderCoreConfig() {
  return m_shader_config;
}

const memory_config *gpgpu_sim::getMemoryConfig() { return m_memory_config; }

simt_core_cluster *gpgpu_sim::getSIMTCluster() { return *m_cluster; }

void sst_gpgpu_sim::SST_gpgpusim_numcores_equal_check(unsigned sst_numcores) {
  if (m_shader_config->n_simt_clusters != sst_numcores) {
    assert(
        "\nSST core is not equal the GPGPU-sim cores. Open gpgpu-sim.config "
        "file and ensure n_simt_clusters"
        "is the same as SST gpu cores.\n" &&
        0);
  } else {
    printf("\nSST GPU core is equal the GPGPU-sim cores = %d\n", sst_numcores);
  }
}

void sst_gpgpu_sim::SST_cycle() {
  // shader core loading (pop from ICNT into core) follows CORE clock
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++)
    static_cast<sst_simt_core_cluster *>(m_cluster[i])->icnt_cycle_SST();

  // L1 cache + shader core pipeline stages
  m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX].clear();
  const bool more_ctas_left = get_more_cta_left();
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; i++) {
    if (m_cluster[i]->get_not_completed() || more_ctas_left) {
      m_cluster[i]->core_cycle();
      *active_sms += m_cluster[i]->get_n_active_sms();
    }
    // Update core icnt/cache stats for GPUWattch
    m_cluster[i]->get_icnt_stats(
        m_power_stats->pwr_mem_stat->n_simt_to_mem[CURRENT_STAT_IDX][i],
        m_power_stats->pwr_mem_stat->n_mem_to_simt[CURRENT_STAT_IDX][i]);
    m_cluster[i]->get_cache_stats(
        m_power_stats->pwr_mem_stat->core_cache_stats[CURRENT_STAT_IDX]);
  }
  float temp = 0;
  for (unsigned i = 0; i < m_shader_config->num_shader(); i++) {
    temp += m_shader_stats->m_pipeline_duty_cycle[i];
  }
  temp = temp / m_shader_config->num_shader();
  *average_pipeline_duty_cycle = ((*average_pipeline_duty_cycle) + temp);
  // cout<<"Average pipeline duty cycle: "<<*average_pipeline_duty_cycle<<endl;

  if (g_single_step && ((gpu_sim_cycle + gpu_tot_sim_cycle) >= g_single_step)) {
    asm("int $03");
  }
  gpu_sim_cycle++;
  if (g_interactive_debugger_enabled) gpgpu_debug();

    // McPAT main cycle (interface with McPAT)
#ifdef GPGPUSIM_POWER_MODEL
  if (m_config.g_power_simulation_enabled) {
    mcpat_cycle(m_config, getShaderCoreConfig(), m_gpgpusim_wrapper,
                m_power_stats, m_config.gpu_stat_sample_freq, gpu_tot_sim_cycle,
                gpu_sim_cycle, gpu_tot_sim_insn, gpu_sim_insn,
                m_config.g_dvfs_enabled);
  }
#endif

  issue_block2core();

  if (!(gpu_sim_cycle % m_config.gpu_stat_sample_freq)) {
    time_t days, hrs, minutes, sec;
    time_t curr_time;
    time(&curr_time);
    unsigned long long elapsed_time =
        MAX(curr_time - gpgpu_ctx->the_gpgpusim->g_simulation_starttime, 1);
    if ((elapsed_time - last_liveness_message_time) >=
        m_config.liveness_message_freq) {
      days = elapsed_time / (3600 * 24);
      hrs = elapsed_time / 3600 - 24 * days;
      minutes = elapsed_time / 60 - 60 * (hrs + 24 * days);
      sec = elapsed_time - 60 * (minutes + 60 * (hrs + 24 * days));

      last_liveness_message_time = elapsed_time;
    }
    visualizer_printstat();
    m_memory_stats->memlatstat_lat_pw();
    if (m_config.gpgpu_runtime_stat && (m_config.gpu_runtime_stat_flag != 0)) {
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_BW_STAT) {
        for (unsigned i = 0; i < m_memory_config->m_n_mem; i++)
          m_memory_partition_unit[i]->print_stat(stdout);
        printf("maxmrqlatency = %d \n", m_memory_stats->max_mrq_latency);
        printf("maxmflatency = %d \n", m_memory_stats->max_mf_latency);
      }
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SHD_INFO)
        shader_print_runtime_stat(stdout);
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_L1MISS)
        shader_print_l1_miss_stat(stdout);
      if (m_config.gpu_runtime_stat_flag & GPU_RSTAT_SCHED)
        shader_print_scheduler_stat(stdout, false);
    }
  }

  if (!(gpu_sim_cycle % 20000)) {
    // deadlock detection
    if (m_config.gpu_deadlock_detect && gpu_sim_insn == last_gpu_sim_insn) {
      gpu_deadlock = true;
    } else {
      last_gpu_sim_insn = gpu_sim_insn;
    }
  }
  try_snap_shot(gpu_sim_cycle);
  spill_log_to_file(stdout, 0, gpu_sim_cycle);

#if (CUDART_VERSION >= 5000)
  // launch device kernel
  gpgpu_ctx->device_runtime->launch_one_device_kernel();
#endif
}


// ---- GIDS_STALL_DUMP_CYCLES diagnostics ----
void gpgpu_sim::gids_stall_dump_state(unsigned long long now) {
  for (unsigned i = 0; i < m_shader_config->n_simt_clusters; ++i) m_cluster[i]->dump_gids_stall(stderr, now);
  for (unsigned i = 0; i < m_memory_partition_unit.size(); ++i)
    if (m_memory_partition_unit[i] && m_memory_partition_unit[i]->gids_enabled())
      m_memory_partition_unit[i]->dump_gids_stall(stderr, now);
  // Reply-network injection space at each sub-partition (a data reply).
  fprintf(stderr, "GIDS_STALL icnt reply_space");
  for (unsigned i = 0; i < m_memory_config->m_n_mem_sub_partition; ++i)
    fprintf(stderr, " %u", (unsigned)::icnt_has_buffer(m_shader_config->mem2device(i), 136));
  fprintf(stderr, "\n");
}

void gpgpu_sim::gids_stall_watch() {
  static const unsigned long long threshold =
      getenv("GIDS_STALL_DUMP_CYCLES") ? strtoull(getenv("GIDS_STALL_DUMP_CYCLES"), NULL, 10) : 0;
  // GIDS_STALL_DUMP_AT=c1,c2,...: also dump at the first check at or after
  // each listed cycle (deterministic runs: the state at a known onset).
  static std::vector<unsigned long long> dump_at;
  static bool dump_at_parsed = false;
  static size_t dump_at_next = 0;
  if (!dump_at_parsed) {
    dump_at_parsed = true;
    if (const char *list = getenv("GIDS_STALL_DUMP_AT")) {
      for (const char *p = list; *p;) {
        char *end = NULL;
        const unsigned long long c = strtoull(p, &end, 10);
        if (end == p) break;
        dump_at.push_back(c);
        p = *end ? end + 1 : end;
      }
      std::sort(dump_at.begin(), dump_at.end());
    }
  }
  if (!threshold && dump_at.empty()) return;
  const unsigned long long now = gpu_sim_cycle + gpu_tot_sim_cycle;
  if (now & 4095) return;
  if (dump_at_next < dump_at.size() && now >= dump_at[dump_at_next]) {
    while (dump_at_next < dump_at.size() && now >= dump_at[dump_at_next]) ++dump_at_next;
    unsigned long long done = 0, inflight = 0;
    for (unsigned i = 0; i < m_memory_partition_unit.size(); ++i)
      if (m_memory_partition_unit[i] && m_memory_partition_unit[i]->gids_enabled())
        m_memory_partition_unit[i]->gids_stall_totals(&done, &inflight);
    fprintf(stderr, "GIDS_STALL scheduled dump at cycle %llu (done %llu inflight %llu)\n", now,
            done, inflight);
    gids_stall_dump_state(now);
    fprintf(stderr, "GIDS_STALL scheduled dump end\n");
    fflush(stderr);
  }
  if (!threshold) return;
  static unsigned long long last_done = ~0ULL, last_change = 0, next_dump = 0;
  static unsigned dumps = 0;
  unsigned long long done = 0, inflight = 0;
  for (unsigned i = 0; i < m_memory_partition_unit.size(); ++i)
    if (m_memory_partition_unit[i] && m_memory_partition_unit[i]->gids_enabled())
      m_memory_partition_unit[i]->gids_stall_totals(&done, &inflight);
  if (done != last_done || inflight == 0) {
    last_done = done;
    last_change = now;
    next_dump = now + threshold;
    return;
  }
  if (now < next_dump) return;
  const unsigned limit = getenv("GIDS_STALL_DUMP_LIMIT") ? atoi(getenv("GIDS_STALL_DUMP_LIMIT")) : 3;
  fprintf(stderr, "GIDS_STALL dump %u at cycle %llu: no storage completion since cycle %llu (done %llu inflight %llu)\n",
          dumps + 1, now, last_change, done, inflight);
  gids_stall_dump_state(now);
  print_gids_progress(stderr, "stall", 0.0, 0, dumps, true);
  fflush(stderr);
  ++dumps;
  next_dump = now + threshold;
  if (dumps >= limit && getenv("GIDS_STALL_ABORT")) {
    fprintf(stderr, "GIDS_STALL abort after %u dumps\n", dumps);
    fflush(stderr);
    exit(3);
  }
}
