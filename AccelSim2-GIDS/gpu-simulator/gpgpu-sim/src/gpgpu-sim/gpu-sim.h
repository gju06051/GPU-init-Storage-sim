// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, Vijay Kandiah,
// Nikos Hardavellas Mahmoud Khairy, Junrui Pan, Timothy G. Rogers The
// University of British Columbia, Northwestern University, Purdue University
// All rights reserved.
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

#ifndef GPU_SIM_H
#define GPU_SIM_H

#include <stdint.h>
#include <stdio.h>
#include <fstream>
#include <iostream>
#include <deque>
#include <list>
#include "../abstract_hardware_model.h"
#include "../option_parser.h"
#include "../trace.h"
#include "addrdec.h"
#include "gpu-cache.h"
#include "gids_async.h"
#include "gpu_vm.h"
#include "l2cache.h"
#include "shader.h"

// constants for statistics printouts
#define GPU_RSTAT_SHD_INFO 0x1
#define GPU_RSTAT_BW_STAT 0x2
#define GPU_RSTAT_WARP_DIS 0x4
#define GPU_RSTAT_DWF_MAP 0x8
#define GPU_RSTAT_L1MISS 0x10
#define GPU_RSTAT_PDOM 0x20
#define GPU_RSTAT_SCHED 0x40
#define GPU_MEMLATSTAT_MC 0x2

// constants for configuring merging of coalesced scatter-gather requests
#define TEX_MSHR_MERGE 0x4
#define CONST_MSHR_MERGE 0x2
#define GLOBAL_MSHR_MERGE 0x1

// clock constants
#define MhZ *1000000

#define CREATELOG 111
#define SAMPLELOG 222
#define DUMPLOG 333

class gpgpu_context;

extern tr1_hash_map<new_addr_type, unsigned> address_random_interleaving;

// SST communication functions
/**
 * @brief Check if SST requests buffer is full
 *
 * @param core_id
 * @return true
 * @return false
 */
extern bool is_SST_buffer_full(unsigned core_id);
__attribute__((weak)) bool is_SST_buffer_full(unsigned core_id) {
  return false;
}

/**
 * @brief Send loads to SST memory backend
 *
 * @param core_id
 * @param address
 * @param size
 * @param mem_req
 */
extern void send_read_request_SST(unsigned core_id, uint64_t address,
                                  size_t size, void *mem_req);
__attribute__((weak)) void send_read_request_SST(unsigned core_id,
                                                 uint64_t address, size_t size,
                                                 void *mem_req) {}
/**
 * @brief Send stores to SST memory backend
 *
 * @param core_id
 * @param address
 * @param size
 * @param mem_req
 */
extern void send_write_request_SST(unsigned core_id, uint64_t address,
                                   size_t size, void *mem_req);
__attribute__((weak)) void send_write_request_SST(unsigned core_id,
                                                  uint64_t address, size_t size,
                                                  void *mem_req) {}

enum dram_ctrl_t { DRAM_FIFO = 0, DRAM_FRFCFS = 1 };

enum hw_perf_t {
  HW_BENCH_NAME = 0,
  HW_KERNEL_NAME,
  HW_L1_RH,
  HW_L1_RM,
  HW_L1_WH,
  HW_L1_WM,
  HW_CC_ACC,
  HW_SHRD_ACC,
  HW_DRAM_RD,
  HW_DRAM_WR,
  HW_L2_RH,
  HW_L2_RM,
  HW_L2_WH,
  HW_L2_WM,
  HW_NOC,
  HW_PIPE_DUTY,
  HW_NUM_SM_IDLE,
  HW_CYCLES,
  HW_VOLTAGE,
  HW_TOTAL_STATS
};

struct power_config {
  power_config() { m_valid = true; }
  void init() {
    // initialize file name if it is not set
    time_t curr_time;
    time(&curr_time);
    char *date = ctime(&curr_time);
    char *s = date;
    while (*s) {
      if (*s == ' ' || *s == '\t' || *s == ':') *s = '-';
      if (*s == '\n' || *s == '\r') *s = 0;
      s++;
    }
    char buf1[1024];
    // snprintf(buf1, 1024, "accelwattch_power_report__%s.log", date);
    snprintf(buf1, 1024, "accelwattch_power_report.log");
    g_power_filename = strdup(buf1);
    char buf2[1024];
    snprintf(buf2, 1024, "gpgpusim_power_trace_report__%s.log.gz", date);
    g_power_trace_filename = strdup(buf2);
    char buf3[1024];
    snprintf(buf3, 1024, "gpgpusim_metric_trace_report__%s.log.gz", date);
    g_metric_trace_filename = strdup(buf3);
    char buf4[1024];
    snprintf(buf4, 1024, "gpgpusim_steady_state_tracking_report__%s.log.gz",
             date);
    g_steady_state_tracking_filename = strdup(buf4);
    // for(int i =0; i< hw_perf_t::HW_TOTAL_STATS; i++){
    //   accelwattch_hybrid_configuration[i] = 0;
    // }

    if (g_steady_power_levels_enabled) {
      sscanf(gpu_steady_state_definition, "%lf:%lf",
             &gpu_steady_power_deviation, &gpu_steady_min_period);
    }

    // NOTE: After changing the nonlinear model to only scaling idle core,
    // NOTE: The min_inc_per_active_sm is not used any more
    // if (g_use_nonlinear_model)
    //   sscanf(gpu_nonlinear_model_config, "%lf:%lf", &gpu_idle_core_power,
    //          &gpu_min_inc_per_active_sm);
  }
  void reg_options(class OptionParser *opp);

  char *g_power_config_name;

  bool m_valid;
  bool g_power_simulation_enabled;
  bool g_power_trace_enabled;
  bool g_steady_power_levels_enabled;
  bool g_power_per_cycle_dump;
  bool g_power_simulator_debug;
  char *g_power_filename;
  char *g_power_trace_filename;
  char *g_metric_trace_filename;
  char *g_steady_state_tracking_filename;
  int g_power_trace_zlevel;
  char *gpu_steady_state_definition;
  double gpu_steady_power_deviation;
  double gpu_steady_min_period;

  char *g_hw_perf_file_name;
  char *g_hw_perf_bench_name;
  int g_power_simulation_mode;
  bool g_dvfs_enabled;
  bool g_aggregate_power_stats;
  bool accelwattch_hybrid_configuration[hw_perf_t::HW_TOTAL_STATS];

  // Nonlinear power model
  bool g_use_nonlinear_model;
  char *gpu_nonlinear_model_config;
  double gpu_idle_core_power;
  double gpu_min_inc_per_active_sm;
};

class memory_config {
 public:
  memory_config(gpgpu_context *ctx) {
    m_valid = false;
    gpgpu_dram_timing_opt = NULL;
    gpgpu_L2_queue_config = NULL;
    l2_far_sms_opt = NULL;
    l2_far_latency = 0;
    l2_numa_copies = 0;
    l2_numa_home_stride = 0;
    l2_numa_copy_lines = 0;
    l2_numa_copy_serialize = 0;
    l2_numa_copy_turn_mode = 0;
    l2_dram_fill_bytes = 0;
    atomic_units = 0;
    atomic_unit_shift = 9;
    atomic_unit_lines = 4;
    atomic_unit_queue = 0;
    atomic_cost_hit = atomic_cost_red = atomic_cost_ret = atomic_cost_cas = 1;
    atomic_cost_load = 0;
    gpgpu_ctx = ctx;
  }
  // L2 sides (an A100's L2 is two halves): the SMs listed in -gpgpu_l2_far_sms
  // are on side B, every other SM on side A; the first half of the L2
  // sub-partitions is side A, the second half side B. An access from the other
  // side pays -gpgpu_l2_far_latency in the ROP queue.
  bool l2_side_b(unsigned sid) const {
    return sid < l2_far_sm.size() && l2_far_sm[sid];
  }
  // The L2 half a line belongs to: with -gpgpu_l2_numa_home_stride N the halves
  // alternate every N bytes of address (GA100: 8 KB, DGNA arXiv 2607.19922),
  // else the line's sub-partition decides (the second half of them is side B).
  bool l2_home_side_b(new_addr_type addr, unsigned sub_partition) const {
    if (l2_numa_home_stride) return (addr / l2_numa_home_stride) & 1;
    return sub_partition >= m_n_mem_sub_partition / 2;
  }
  void parse_l2_far_sms() {
    l2_far_sm.clear();
    if (!l2_far_sms_opt) return;
    const char *p = l2_far_sms_opt;
    while (*p) {
      char *end = NULL;
      unsigned long a = strtoul(p, &end, 10);
      if (end == p) {
        fprintf(stderr, "-gpgpu_l2_far_sms: expected ids and ranges, got '%s'\n",
                l2_far_sms_opt);
        abort();
      }
      unsigned long b = a;
      p = end;
      if (*p == '-') {
        b = strtoul(p + 1, &end, 10);
        if (end == p + 1 || b < a) {
          fprintf(stderr, "-gpgpu_l2_far_sms: bad range in '%s'\n",
                  l2_far_sms_opt);
          abort();
        }
        p = end;
      }
      if (l2_far_sm.size() <= b) l2_far_sm.resize(b + 1, false);
      for (unsigned long i = a; i <= b; ++i) l2_far_sm[i] = true;
      if (*p == ',') ++p;
    }
  }
  void init(const shader_core_config *shader_config = nullptr) {
    assert(gpgpu_dram_timing_opt);
    parse_l2_far_sms();
    if (strchr(gpgpu_dram_timing_opt, '=') == NULL) {
      // dram timing option in ordered variables (legacy)
      // Disabling bank groups if their values are not specified
      nbkgrp = 1;
      tCCDL = 0;
      tRTPL = 0;
      sscanf(gpgpu_dram_timing_opt, "%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d",
             &nbk, &tCCD, &tRRD, &tRCD, &tRAS, &tRP, &tRC, &CL, &WL, &tCDLR,
             &tWR, &nbkgrp, &tCCDL, &tRTPL);
    } else {
      // named dram timing options (unordered)
      option_parser_t dram_opp = option_parser_create();

      option_parser_register(dram_opp, "nbk", OPT_UINT32, &nbk,
                             "number of banks", "");
      option_parser_register(dram_opp, "CCD", OPT_UINT32, &tCCD,
                             "column to column delay", "");
      option_parser_register(
          dram_opp, "RRD", OPT_UINT32, &tRRD,
          "minimal delay between activation of rows in different banks", "");
      option_parser_register(dram_opp, "RCD", OPT_UINT32, &tRCD,
                             "row to column delay", "");
      option_parser_register(dram_opp, "RAS", OPT_UINT32, &tRAS,
                             "time needed to activate row", "");
      option_parser_register(dram_opp, "RP", OPT_UINT32, &tRP,
                             "time needed to precharge (deactivate) row", "");
      option_parser_register(dram_opp, "RC", OPT_UINT32, &tRC, "row cycle time",
                             "");
      option_parser_register(dram_opp, "CDLR", OPT_UINT32, &tCDLR,
                             "switching from write to read (changes tWTR)", "");
      option_parser_register(dram_opp, "WR", OPT_UINT32, &tWR,
                             "last data-in to row precharge", "");

      option_parser_register(dram_opp, "CL", OPT_UINT32, &CL, "CAS latency",
                             "");
      option_parser_register(dram_opp, "WL", OPT_UINT32, &WL, "Write latency",
                             "");

      // Disabling bank groups if their values are not specified
      option_parser_register(dram_opp, "nbkgrp", OPT_UINT32, &nbkgrp,
                             "number of bank groups", "1");
      option_parser_register(
          dram_opp, "CCDL", OPT_UINT32, &tCCDL,
          "column to column delay between accesses to different bank groups",
          "0");
      option_parser_register(
          dram_opp, "RTPL", OPT_UINT32, &tRTPL,
          "read to precharge delay between accesses to different bank groups",
          "0");

      option_parser_delimited_string(dram_opp, gpgpu_dram_timing_opt, "=:;");
      fprintf(stdout, "DRAM Timing Options:\n");
      option_parser_print(dram_opp, stdout);
      option_parser_destroy(dram_opp);
    }

    int nbkt = nbk / nbkgrp;
    unsigned i;
    for (i = 0; nbkt > 0; i++) {
      nbkt = nbkt >> 1;
    }
    bk_tag_length = i - 1;
    assert(nbkgrp > 0 && "Number of bank groups cannot be zero");
    tRCDWR = tRCD - (WL + 1);
    if (elimnate_rw_turnaround) {
      tRTW = 0;
      tWTR = 0;
    } else {
      tRTW = (CL + (BL / data_command_freq_ratio) + 2 - WL);
      tWTR = (WL + (BL / data_command_freq_ratio) + tCDLR);
    }
    tWTP = (WL + (BL / data_command_freq_ratio) + tWR);
    dram_atom_size =
        BL * busW * gpu_n_mem_per_ctrlr;  // burst length x bus width x # chips
                                          // per partition

    assert(m_n_sub_partition_per_memory_channel > 0);
    assert((nbk % m_n_sub_partition_per_memory_channel == 0) &&
           "Number of DRAM banks must be a perfect multiple of memory sub "
           "partition");
    m_n_mem_sub_partition = m_n_mem * m_n_sub_partition_per_memory_channel;
    n_chiplet = shader_config->n_chiplet;
    chiplet_interleave = shader_config->chiplet_interleave;
    m_n_sub_partition_per_chiplet = m_n_mem_sub_partition / n_chiplet;
    n_simt_clusters_per_chiplet = shader_config->n_simt_clusters_per_chiplet;
    fprintf(stdout, "Total number of memory sub partition = %u\n",
            m_n_mem_sub_partition);

    m_address_mapping.init(m_n_mem, m_n_sub_partition_per_memory_channel,
                           shader_config);
    if (l2_far_latency && l2_numa_copies == 2) {
      if (!l2_numa_home_stride || m_n_mem_sub_partition % 2) {
        fprintf(stderr,
                "-gpgpu_l2_numa_copies 2 needs -gpgpu_l2_numa_home_stride and "
                "an even number of sub-partitions\n");
        abort();
      }
      m_address_mapping.set_numa_home_stride(l2_numa_home_stride);
    }
    m_L2_config.init(&m_address_mapping);
    if (l2_dram_fill_bytes && l2_dram_fill_bytes != m_L2_config.get_atom_sz()) {
      if (l2_dram_fill_bytes != 2 * m_L2_config.get_atom_sz() ||
          m_L2_config.get_line_sz() < l2_dram_fill_bytes) {
        fprintf(stderr,
                "-gpgpu_l2_dram_fill_bytes %u: one or two of the L2's sectors\n",
                l2_dram_fill_bytes);
        abort();
      }
      m_L2_config.set_fill_sz(l2_dram_fill_bytes);
    }

    m_valid = true;

    sscanf(write_queue_size_opt, "%d:%d:%d",
           &gpgpu_frfcfs_dram_write_queue_size, &write_high_watermark,
           &write_low_watermark);
  }
  void reg_options(class OptionParser *opp);

  /**
   * @brief Check if the config script is in SST mode
   *
   * @return true
   * @return false
   */
  bool is_SST_mode() const { return SST_mode; }

  unsigned get_src_chiplet(unsigned tpc) const {
    if (chiplet_interleave == CHIPLET_INTERLEAVED) return (tpc / 8) % n_chiplet;
    return tpc / n_simt_clusters_per_chiplet;
  }

  unsigned get_dest_chiplet(new_addr_type addr) const {
    return ((addr >> __builtin_ctz(chiplet_partition_stride)) &
            (n_chiplet - 1)) ^
           1;
  }

  bool m_valid;
  mutable l2_cache_config m_L2_config;
  bool m_L2_texure_only;

  char *gpgpu_dram_timing_opt;
  char *gpgpu_L2_queue_config;
  bool l2_ideal;
  unsigned gpgpu_frfcfs_dram_sched_queue_size;
  unsigned gpgpu_dram_return_queue_size;
  enum dram_ctrl_t scheduler_type;
  bool gpgpu_memlatency_stat;
  unsigned m_n_mem;
  unsigned m_n_sub_partition_per_memory_channel;
  unsigned m_n_mem_sub_partition;
  unsigned chiplet_partition_stride;
  unsigned gpu_n_mem_per_ctrlr;
  unsigned m_n_sub_partition_per_chiplet;
  unsigned n_simt_clusters_per_chiplet;
  unsigned n_chiplet;
  chiplet_tpc_mapping chiplet_interleave;
  unsigned inter_chiplet_queue_size;
  unsigned inter_chiplet_queue_latency;

  unsigned rop_latency;
  char *l2_far_sms_opt;
  unsigned l2_far_latency;
  std::vector<bool> l2_far_sm;
  unsigned l2_numa_copies;       // -gpgpu_l2_numa_copies: 0 off, 1, 2
  unsigned l2_numa_home_stride;  // -gpgpu_l2_numa_home_stride
  unsigned l2_numa_copy_lines;   // -gpgpu_l2_numa_copy_lines
  // -gpgpu_l2_numa_copy_serialize: L2 cycles a fill or drop of a line's copy
  // holds that line's copy traffic (0: fills and drops overlap)
  unsigned l2_numa_copy_serialize;
  // -gpgpu_l2_numa_copy_turn_mode: bit 0, the sectors one warp instruction
  // sends to a line share a turn; bit 1, a turn starts when its request
  // reaches the L2 instead of once its reply would be ready
  unsigned l2_numa_copy_turn_mode;
  unsigned l2_dram_fill_bytes;   // -gpgpu_l2_dram_fill_bytes
  // -gpgpu_atomic_units: the SMs' global atomics are performed by one of this
  // many units, the unit chosen by the address's (1 << atomic_unit_shift)-byte
  // chunk (an A100's L2 slices: 80, 512 B); a unit does one request at a time,
  // atomic_cost_hit L2 cycles on one of the last atomic_unit_lines lines it
  // served, else atomic_cost_red (a reduction), _ret (an atomic returning its
  // old value) or _cas (a compare-and-swap). 0: off (an atomic is an L2 access).
  unsigned atomic_units;
  unsigned atomic_unit_shift;
  unsigned atomic_unit_lines;
  unsigned atomic_unit_queue;  // L2 cycles of work a unit takes before the
                               // L2 holds its next atomic at the queue head
  float atomic_cost_hit, atomic_cost_red, atomic_cost_ret, atomic_cost_cas;
  // A load (an SM's global read) of a line its chunk's unit keeps waits for
  // the unit and takes it for this many L2 cycles a sector, as an A100 slice
  // serves a line's reads and atomics one after another (atomic_probe
  // red_ldsec, cas; docs/a100_gaps_20261013.md). 0: loads do not see the
  // units.
  float atomic_cost_load;
  unsigned dram_latency;

  // DRAM parameters

  unsigned tCCDL;  // column to column delay when bank groups are enabled
  unsigned tRTPL;  // read to precharge delay when bank groups are enabled for
                   // GDDR5 this is identical to RTPS, if for other DRAM this is
                   // different, you will need to split them in two

  unsigned tCCD;    // column to column delay
  unsigned tRRD;    // minimal time required between activation of rows in
                    // different banks
  unsigned tRCD;    // row to column delay - time required to activate a row
                    // before a read
  unsigned tRCDWR;  // row to column delay for a write command
  unsigned tRAS;    // time needed to activate row
  unsigned tRP;     // row precharge ie. deactivate row
  unsigned
      tRC;  // row cycle time ie. precharge current, then activate different row
  unsigned tCDLR;  // Last data-in to Read command (switching from write to
                   // read)
  unsigned tWR;    // Last data-in to Row precharge

  unsigned CL;    // CAS latency
  unsigned WL;    // WRITE latency
  unsigned BL;    // Burst Length in bytes (4 in GDDR3, 8 in GDDR5)
  unsigned tRTW;  // time to switch from read to write
  unsigned tWTR;  // time to switch from write to read
  unsigned tWTP;  // time to switch from write to precharge in the same bank
  unsigned busW;

  unsigned nbkgrp;  // number of bank groups (has to be power of 2)
  unsigned
      bk_tag_length;  // number of bits that define a bank inside a bank group

  unsigned nbk;

  bool elimnate_rw_turnaround;

  unsigned
      data_command_freq_ratio;  // frequency ratio between DRAM data bus and
                                // command bus (2 for GDDR3, 4 for GDDR5)
  unsigned
      dram_atom_size;  // number of bytes transferred per read or write command

  linear_to_raw_address_translation m_address_mapping;

  unsigned icnt_flit_size;

  unsigned dram_bnk_indexing_policy;
  unsigned dram_bnkgrp_indexing_policy;
  unsigned dual_bus_interface;  // OPT_UINT32: a bool here took 4 bytes

  bool seperate_write_queue_enabled;
  char *write_queue_size_opt;
  unsigned gpgpu_frfcfs_dram_write_queue_size;
  unsigned write_high_watermark;
  unsigned write_low_watermark;
  bool m_perf_sim_memcpy;
  bool simple_dram_model;
  unsigned simple_dram_clock_multiplier;
  bool SST_mode;
  bool lrc_enabled;
  unsigned lrc_max_entries;
  unsigned lrc_max_merged;
  gpgpu_context *gpgpu_ctx;
};

extern bool g_interactive_debugger_enabled;

class gpgpu_sim_config : public power_config,
                         public gpgpu_functional_sim_config {
 public:
  gpgpu_sim_config(gpgpu_context *ctx)
      : m_shader_config(ctx), m_memory_config(ctx) {
    m_valid = false;
    gpgpu_ctx = ctx;
  }
  void reg_options(class OptionParser *opp);
  void init() {
    gpu_stat_sample_freq = 10000;
    gpu_runtime_stat_flag = 0;
    sscanf(gpgpu_runtime_stat, "%d:%x", &gpu_stat_sample_freq,
           &gpu_runtime_stat_flag);
    m_shader_config.init();
    ptx_set_tex_cache_linesize(m_shader_config.m_L1T_config.get_line_sz());
    m_memory_config.init(&m_shader_config);
    init_clock_domains();
    power_config::init();
    Trace::init();
    m_vm_config.finalize();
    if (m_vm_config.enabled())
      m_memory_config.m_address_mapping.set_route_mask(
          (static_cast<new_addr_type>(1) << m_vm_config.pa_namespace_bit) - 1);

    // initialize file name if it is not set
    time_t curr_time;
    time(&curr_time);
    char *date = ctime(&curr_time);
    char *s = date;
    while (*s) {
      if (*s == ' ' || *s == '\t' || *s == ':') *s = '-';
      if (*s == '\n' || *s == '\r') *s = 0;
      s++;
    }
    char buf[1024];
    snprintf(buf, 1024, "gpgpusim_visualizer__%s.log.gz", date);
    g_visualizer_filename = strdup(buf);

    m_valid = true;
  }
  unsigned get_core_freq() const { return core_freq; }
  double get_core_period() const { return core_period; }
  bool simt_its() const { return gpgpu_simt_its; }
  bool its_taken_first() const { return gpgpu_its_taken_first; }
  bool its_yield_after_load() const { return gpgpu_its_yield_after_load; }
  bool its_yield_load() const { return gpgpu_its_yield_load; }
  bool its_loop_joins() const { return gpgpu_its_loop_joins; }
  bool its_group_fence() const { return gpgpu_its_group_fence; }
  // cycles one nanosleep of ns nanoseconds takes (-gpgpu_nanosleep_*)
  unsigned long long nanosleep_cycles(unsigned long long ns) const {
    if (gpgpu_nanosleep_scale == 1.0f && gpgpu_nanosleep_min_ns == 0)
      return (ns * (unsigned long long)get_core_freq()) / 1000000000ULL;
    double eff = (double)ns * gpgpu_nanosleep_scale;
    if (eff < (double)gpgpu_nanosleep_min_ns) eff = gpgpu_nanosleep_min_ns;
    return (unsigned long long)(eff * core_freq / 1e9);
  }
  unsigned num_shader() const { return m_shader_config.num_shader(); }
  unsigned num_cluster() const { return m_shader_config.n_simt_clusters; }
  unsigned get_max_concurrent_kernel() const { return max_concurrent_kernel; }

  /**
   * @brief Check if we are in SST mode
   *
   * @return true
   * @return false
   */
  bool is_SST_mode() const { return m_memory_config.SST_mode; }

  unsigned checkpoint_option;
  // GPU address translation (docs/address_translation/design.md).
  gpu_vm::config m_vm_config;

  size_t stack_limit() const { return stack_size_limit; }
  size_t heap_limit() const { return heap_size_limit; }
  size_t sync_depth_limit() const { return runtime_sync_depth_limit; }
  size_t pending_launch_count_limit() const {
    return runtime_pending_launch_count_limit;
  }

  bool flush_l1() const { return gpgpu_flush_l1_cache; }

 private:
  void init_clock_domains(void);

  // backward pointer
  class gpgpu_context *gpgpu_ctx;
  bool m_valid;
  shader_core_config m_shader_config;
  memory_config m_memory_config;
  // clock domains - frequency
  double core_freq;
  double icnt_freq;
  double dram_freq;
  double l2_freq;
  double core_period;
  double icnt_period;
  double dram_period;
  double l2_period;

  // GPGPU-Sim timing model options
  unsigned long long gpu_max_cycle_opt;
  unsigned long long gpu_max_insn_opt;
  unsigned gpu_max_cta_opt;
  unsigned gpu_max_completed_cta_opt;
  char *gpgpu_runtime_stat;
  bool gpgpu_flush_l1_cache;
  bool gpgpu_flush_l2_cache;
  bool gpu_deadlock_detect;
  int gpgpu_frfcfs_dram_sched_queue_size;
  int gpgpu_cflog_interval;
  char *gpgpu_clock_domains;
  unsigned max_concurrent_kernel;
  // Block placement (gids/ubench/memory_order/cta_place.cu on an A100 and an
  // RTX 3090): every launch of a grid places its blocks alike, starting at
  // the first SM of an order that takes one SM per TPC first.
  unsigned gpgpu_cta_issue_restart;  // -gpgpu_cta_issue_restart
  unsigned gpgpu_cta_issue_stride;   // -gpgpu_cta_issue_stride
  // Kernel launch on the GPU (gids/ubench/memory_order/kernel_launch.cu on an
  // A100): a kernel waits this many cycles after its launch before its first
  // block, counted in its time, and the GPU issues at most this many blocks per
  // cycle over all SMs.
  unsigned gpgpu_kernel_start_latency;  // -gpgpu_kernel_start_latency
  float gpgpu_cta_issue_rate;           // -gpgpu_cta_issue_rate
  // The NVMe device for BaM's own device code (gids_nvme_device.h): a doorbell
  // store to the command fetch, and the due time to the completion entry.
  unsigned gpgpu_nvme_fetch_ns;  // -gpgpu_nvme_fetch_ns
  unsigned gpgpu_nvme_post_ns;   // -gpgpu_nvme_post_ns
  unsigned gpgpu_nvme_emu_warps;
  bool gpgpu_nvme_emu_a100_copy_service;
  unsigned gpgpu_nvme_emu_resident_ctas;
  unsigned gpgpu_nvme_emu_fetch_work_ns;
  unsigned gpgpu_nvme_emu_post_work_ns;
  unsigned gpgpu_nvme_emu_visit_ns;
  unsigned gpgpu_nvme_emu_payload_ps_per_byte;
  float gpgpu_nvme_link_gbps;  // the GPU's PCIe link, GB/s a direction (0: none)
  // Independent thread scheduling (its_simt_stack in abstract_hardware_model.h,
  // gids/ubench/its on an A100) and nanosleep's duration: an A100 sleeps
  // max(min_ns, scale * the operand) ns (its_probe: ~1 us up to 512 ns).
  bool gpgpu_simt_its;           // -gpgpu_simt_its
  bool gpgpu_its_taken_first;    // -gpgpu_its_taken_first
  bool gpgpu_its_yield_after_load;  // -gpgpu_its_yield_after_load
  bool gpgpu_its_yield_load;        // -gpgpu_its_yield_load
  bool gpgpu_its_loop_joins;        // -gpgpu_its_loop_joins
  bool gpgpu_its_group_fence;       // -gpgpu_its_group_fence
  unsigned gpgpu_nanosleep_min_ns;  // -gpgpu_nanosleep_min_ns
  float gpgpu_nanosleep_scale;      // -gpgpu_nanosleep_scale

  // visualizer
  bool g_visualizer_enabled;
  char *g_visualizer_filename;
  int g_visualizer_zlevel;

  // statistics collection
  int gpu_stat_sample_freq;
  int gpu_runtime_stat_flag;
  // Accepted for compatibility with the GIDS experiment harness.  Accel-Sim
  // 2.0's performance-counter path supersedes the 1.0 wall-clock stage dump.
  bool gpgpu_host_timing;
  // GIDS workloads can reach the ordinary cycle cap with storage/control
  // completions still in flight.  The optional bounded drain keeps cycling
  // only until that work retires; it does not relax instruction/CTA limits.
  bool gpgpu_gids_completion_driven_drain;
  unsigned long long gpgpu_gids_completion_drain_max_extra_cycle;

  // Device Limits
  size_t stack_size_limit;
  size_t heap_size_limit;
  size_t runtime_sync_depth_limit;
  size_t runtime_pending_launch_count_limit;

  // gpu compute capability options
  unsigned int gpgpu_compute_capability_major;
  unsigned int gpgpu_compute_capability_minor;
  unsigned long long liveness_message_freq;

  friend class gpgpu_sim;
  friend class sst_gpgpu_sim;
};

struct occupancy_stats {
  occupancy_stats()
      : aggregate_warp_slot_filled(0), aggregate_theoretical_warp_slots(0) {}
  occupancy_stats(unsigned long long wsf, unsigned long long tws)
      : aggregate_warp_slot_filled(wsf),
        aggregate_theoretical_warp_slots(tws) {}

  unsigned long long aggregate_warp_slot_filled;
  unsigned long long aggregate_theoretical_warp_slots;

  float get_occ_fraction() const {
    return float(aggregate_warp_slot_filled) /
           float(aggregate_theoretical_warp_slots);
  }

  occupancy_stats &operator+=(const occupancy_stats &rhs) {
    aggregate_warp_slot_filled += rhs.aggregate_warp_slot_filled;
    aggregate_theoretical_warp_slots += rhs.aggregate_theoretical_warp_slots;
    return *this;
  }

  occupancy_stats operator+(const occupancy_stats &rhs) const {
    return occupancy_stats(
        aggregate_warp_slot_filled + rhs.aggregate_warp_slot_filled,
        aggregate_theoretical_warp_slots +
            rhs.aggregate_theoretical_warp_slots);
  }
};

class gpgpu_context;
class ptx_instruction;

class watchpoint_event {
 public:
  watchpoint_event() {
    m_thread = NULL;
    m_inst = NULL;
  }
  watchpoint_event(const ptx_thread_info *thd, const ptx_instruction *pI) {
    m_thread = thd;
    m_inst = pI;
  }
  const ptx_thread_info *thread() const { return m_thread; }
  const ptx_instruction *inst() const { return m_inst; }

 private:
  const ptx_thread_info *m_thread;
  const ptx_instruction *m_inst;
};

class gpgpu_sim : public gpgpu_t {
  // -gpgpu_atomic_units: when each unit is next free (L2 cycles) and the
  // lines it served last
  struct atomic_unit_t {
    double free_at = 0;
    std::deque<unsigned long long> lines;
  };
  std::vector<atomic_unit_t> m_atomic_units;
  unsigned long long m_atomic_unit_ops = 0, m_atomic_unit_kept = 0;
  unsigned long long m_atomic_unit_loads = 0;  // -gpgpu_atomic_cost_load
  double m_atomic_unit_load_wait = 0;
  unsigned long long m_last_atomic_unit_ops = 0;  // at the last deadlock check
 public:
  // an atomic reply leaving its hold in the L2 (forward progress)
  unsigned long long m_atomic_unit_released = 0;

 private:
  double m_atomic_unit_wait = 0;  // cycles atomics waited for their unit

 public:
  gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx);

  void set_prop(struct cudaDeviceProp *prop);

  void launch(kernel_info_t *kinfo);
  bool can_start_kernel();
  // A launched kernel has not yet been retired by the stream manager.
  bool kernel_outstanding() const;
  unsigned finished_kernel();
  void set_kernel_done(kernel_info_t *kernel);
  void stop_all_running_kernels();

  void init();
  void cycle();
  bool active();
  bool cycle_insn_cta_max_hit();
  void print_stats(unsigned long long streamID);
  void update_stats();
  void deadlock_check();
  bool gids_has_pending_work() const;
  bool gids_enabled() const;
  // gidsSimNvmeRegister / Unregister (gids/include/gids/nvme_sim_abi.h) and
  // the st.mmio stores of the program's warps (instructions.cc st_impl)
  int nvme_register(const struct gids_nvme_sim_controller *c, uint64_t *id,
                    std::string *error);
  int nvme_unregister(uint64_t id);
  void nvme_mmio_store(uint64_t addr, uint64_t value, unsigned bytes);
  bool nvme_busy() const;
  unsigned workload_sm_count() const {
    return m_shader_config->num_shader() - (m_nvme_emu_occupied_sms.empty()
        ? 0 : m_config.gpgpu_nvme_emu_resident_ctas);
  }
  bool nvme_emulator_occupies_sm(unsigned sid) const {
    return !m_nvme_emu_occupied_sms.empty() && m_nvme_emu_occupied_sms[sid];
  }
  // Shader -> every GIDS backend: hardware warp slot (sm_id, warp_id) was
  // reclaimed (GIDS_BAM_PAGE_PIN release, probe-group close).
  void gids_notify_warp_exit(unsigned sm_id, unsigned warp_id);
  // gidsSimStorageFlush: dirty software-cache slots scheduled for write-back.
  unsigned long long gids_schedule_dirty_flush();
  gids_async_engine gids_async;
  // Read-only view of the shader-side counters for the GIDS backend's
  // evidence lines (GIDS_SM_MAX_OUTSTANDING request table).
  const class shader_core_stats *gids_shader_stats() const {
    return m_shader_stats;
  }
  // GIDS_CONTROL_ISSUE_ACCOUNTING (M3-4): a backend books `count` control
  // micro-op issue slots on shader `sm_id` for simulated `cycle` (routed to
  // shader_core_ctx::gids_add_control_issue_debt through the core's
  // cluster), or counts micro-ops it could not attribute to an SM on the
  // device-wide shader counter.
  void gids_add_control_issue_debt(unsigned sm_id, unsigned long long cycle,
                                   unsigned long long count);
  void gids_count_control_issue_debt_unattributed(unsigned long long count);
  // GIDS_BAM_EXTRA_REGS_PER_THREAD / GIDS_BAM_EXTRA_SHMEM_PER_CTA evidence
  // (M3-3): the CTA/SM resource limits of every kernel launch, recorded when
  // select_kernel first picks the launch (next to m_executed_kernel_names /
  // _uids and cleared with them) and printed per launch by gpu_print_stat in
  // the kernel-launch statistics block.  `baseline` is the same arithmetic
  // with both extras at 0 (the kernel's own counts: ptxas's and the launch's
  // dynamic shared bytes), so the effect of the knobs on the launch is
  // visible line by line; the cumulative totals are read by
  // gids_backend_t::print for its per-partition evidence line.
  struct gids_kernel_resources_t {
    unsigned launch_uid;
    std::string name;
    unsigned threads_per_cta;
    unsigned num_blocks;
    shader_core_config::gids_cta_resource_limits_t baseline;  // extras = 0
    shader_core_config::gids_cta_resource_limits_t limits;    // extras applied
    unsigned baseline_max_cta_per_sm;  // baseline.max_cta after the grid clamp
    unsigned max_cta_per_sm;           // limits.max_cta after the grid clamp
  };
  struct gids_kernel_resource_totals_t {
    unsigned long long launches;
    // launches whose resource-limited CTA/SM count the extras lowered
    unsigned long long extra_limited_launches;
    // launches that actually ran with fewer co-resident CTAs per SM (the
    // grid clamp can hide a lowered limit: fewer CTAs than shaders)
    unsigned long long occupancy_reduced_launches;
    unsigned long long max_cta_per_sm_min;  // over launches; 0 before any
    unsigned long long effective_regs_per_thread_max;
    unsigned long long effective_smem_per_cta_max;
  };
  void gids_record_kernel_resources(const kernel_info_t &kernel);
  const gids_kernel_resource_totals_t &gids_kernel_resource_totals() const {
    return m_gids_kernel_resource_totals;
  }
  const std::vector<gids_kernel_resources_t> &gids_executed_kernel_resources()
      const {
    return m_executed_kernel_resources;
  }
  void print_gids_kernel_resources(FILE *fp) const;
  unsigned long long gids_progress_cycle(bool kernel_interval_active) const {
    return gpu_tot_sim_cycle + (kernel_interval_active ? gpu_sim_cycle : 0);
  }
  // GIDS_STALL_DUMP_CYCLES=N: when no storage request has completed for N
  // cycles while some are in flight, dump the ejection FIFOs, the native
  // tables, the partition queues and the DRAM-issue credit holders to stderr
  // (GIDS_STALL_DUMP_LIMIT dumps, default 3, N cycles apart;
  // GIDS_STALL_ABORT=1 exits after the last).  GIDS_STALL_DUMP_AT=c1,c2,...
  // also dumps at those cycles.  Diagnostics only: nothing here changes
  // simulated state.
  void gids_stall_watch();
  void gids_stall_dump_state(unsigned long long now);
  void print_gids_progress(FILE *fp, const char *reason, double wall_seconds,
                           int signal_number, unsigned long long sequence,
                           bool kernel_interval_active) const;
  bool gids_continue_after_max_cycle();
  bool gids_drain_finished_clean();
  bool gids_max_cycle_drain_active() const {
    return m_gids_max_cycle_drain_started && !m_gids_max_cycle_drain_limit_hit;
  }
  void inc_completed_cta() { gpu_completed_cta++; }
  void get_pdom_stack_top_info(unsigned sid, unsigned tid, unsigned *pc,
                               unsigned *rpc);

  int shared_mem_size() const;
  int shared_mem_per_block() const;
  int compute_capability_major() const;
  int compute_capability_minor() const;
  int num_registers_per_core() const;
  int num_registers_per_block() const;
  int wrp_size() const;
  int shader_clock() const;
  int max_cta_per_core() const;
  int get_max_cta(const kernel_info_t &k) const;
  const struct cudaDeviceProp *get_prop() const;
  enum divergence_support_t simd_model() const;

  unsigned threads_per_core() const;
  bool get_more_cta_left() const;
  bool kernel_more_cta_left(kernel_info_t *kernel) const;
  bool hit_max_cta_count() const;
  kernel_info_t *select_kernel();
  PowerscalingCoefficients *get_scaling_coeffs();
  void decrement_kernel_latency();

  const gpgpu_sim_config &get_config() const { return m_config; }
  void gpu_print_stat(unsigned long long streamID);
  void dump_pipeline(int mask, int s, int m) const;

  void perf_memcpy_to_gpu(size_t dst_start_addr, size_t count);
  // A host-side write (cudaMemcpy to or within the device, cudaMemset): drops
  // the other L2 half's copies of the sectors it writes (-gpgpu_l2_numa_copies).
  void l2_numa_host_write(size_t dst_start_addr, size_t count);
  class memory_sub_partition *numa_sub_partition(unsigned id) const {
    return m_memory_sub_partition[id];
  }
  unsigned gids_memory_partition_for_addr(new_addr_type addr,
                                          unsigned tpc = 0) const;
  class memory_partition_unit *gids_memory_partition_for_addr_ptr(
      new_addr_type addr, unsigned tpc = 0) const;

  // The next three functions added to be used by the functional simulation
  // function

  //! Get shader core configuration
  /*!
   * Returning the configuration of the shader core, used by the functional
   * simulation only so far
   */
  const shader_core_config *getShaderCoreConfig();

  //! Get shader core Memory Configuration
  /*!
   * Returning the memory configuration of the shader core, used by the
   * functional simulation only so far
   */
  const memory_config *getMemoryConfig();

  //! Get shader core SIMT cluster
  /*!
   * Returning the cluster of of the shader core, used by the functional
   * simulation so far
   */
  simt_core_cluster *getSIMTCluster();

  simt_core_cluster **get_simt_core_clusters() const { return m_cluster; }
  unsigned get_n_simt_core_clusters() const {
    return m_shader_config->n_simt_clusters;
  }

  void hit_watchpoint(unsigned watchpoint_num, ptx_thread_info *thd,
                      const ptx_instruction *pI);

  /**
   * @brief Check if we are in SST mode
   *
   * @return true
   * @return false
   */
  bool is_SST_mode() { return m_config.is_SST_mode(); }

  inline unsigned long long global_cycle() const {
    return gpu_sim_cycle + gpu_tot_sim_cycle;
  }

  // -gpgpu_atomic_units: the cycle by which the unit of the atomic `mf`,
  // arriving at its L2 sub-partition at `now`, has performed it
  unsigned long long atomic_unit_done(const class mem_fetch *mf,
                                      unsigned long long now);
  // ... and whether its unit has room for it now (-gpgpu_atomic_unit_queue)
  bool atomic_unit_room(const class mem_fetch *mf, unsigned long long now);
  // -gpgpu_atomic_cost_load: the L2 cycle a load of a kept line is served by
  // its unit, or 0 when the line is not one of the unit's
  unsigned long long atomic_unit_load(const class mem_fetch *mf,
                                      unsigned long long now);
  void print_atomic_unit_stats(FILE *fout) const;

  // ---- GPU address translation (gpu_vm) ----
  // m_vm is NULL unless -vm_mode is ideal / ideal_l2tlb / full.
  gpu_vm::gmmu *vm() const { return m_vm; }
  const gpu_vm::config &vm_config() const { return m_config.m_vm_config; }
  virtual void vm_notify_device_malloc(unsigned long long addr, size_t size);
  // GIDS_NATIVE_CHILD_PATH=sm_tlb|sm_ldst: a native replay/control child the
  // owning partition hands to the SM of the warp it serves.
  bool gids_sm_child_accepting(unsigned sid) const;
  void gids_sm_child_submit(unsigned sid, class mem_fetch *mf);
  // Physical address a copy / DMA engine uses for device virtual address va
  // (functional translation, no TLB timing); identity when translation is off.
  new_addr_type vm_device_physical(new_addr_type va) {
    return m_vm ? m_vm->functional_pa(va) : va;
  }

  // backward pointer
  class gpgpu_context *gpgpu_ctx;

  // mbarrier try_wait stats
  void print_mbarrier_trywait_stats() const;
  void clear_mbarrier_trywait_stats();

 protected:
  // clocks
  void reinit_clock_domains(void);
  int next_clock_domain(void);
  void issue_block2core();
  void print_dram_stats(FILE *fout) const;
  void shader_print_runtime_stat(FILE *fout);
  void shader_print_l1_miss_stat(FILE *fout) const;
  void shader_print_cache_stats(FILE *fout) const;
  void shader_print_scheduler_stat(FILE *fout, bool print_dynamic_info) const;
  void visualizer_printstat();
  void print_shader_cycle_distro(FILE *fout) const;

  void gpgpu_debug();

  // Handle MF reply from memory controller to interconnect
  // also update the parallel_reply_count and gpu_stall_icnt2sh count inside
  bool handle_mf_reply(unsigned subpartition_id, mem_fetch *mf,
                       unsigned &parallel_reply_count);

  // Handle LRC reply and update the parallel_reply_count
  // also update the gpu_stall_icnt2sh count inside by calling handle_mf_reply
  void handle_lrc_reply(unsigned subpartition_id, mem_fetch *mf,
                        unsigned &parallel_reply_count);

 protected:
  ///// data /////
  class simt_core_cluster **m_cluster;
  std::vector<class memory_partition_unit *> m_memory_partition_unit;
  std::vector<class memory_sub_partition *> m_memory_sub_partition;

  std::vector<LatencyQueue<mem_fetch *>> m_request_0_to_1;
  std::vector<LatencyQueue<mem_fetch *>> m_request_1_to_0;
  std::vector<LatencyQueue<mem_fetch *>> m_reply_0_to_1;
  std::vector<LatencyQueue<mem_fetch *>> m_reply_1_to_0;

  std::vector<kernel_info_t *> m_running_kernels;
  unsigned m_last_issued_kernel;

  std::list<unsigned> m_finished_kernel;
  // m_total_cta_launched == per-kernel count. gpu_tot_issued_cta == global
  // count.
  unsigned long long m_total_cta_launched;
  unsigned long long gpu_tot_issued_cta;
  unsigned long long gpu_completed_cta;

  unsigned m_last_cluster_issue;  // a position in m_cta_issue_order
  // blocks the GPU may still issue (-gpgpu_cta_issue_rate accumulates per cycle)
  float m_cta_issue_credit;
  // the simulated NVMe controllers' device side (created at the first
  // gidsSimNvmeRegister)
  class gids_nvme_device *m_nvme_device;
  std::vector<bool> m_nvme_emu_occupied_sms;
  // -gpgpu_pc_sample_period: dump_pc_samples() state
  void dump_pc_samples();
  bool m_pc_sample_files_started = false;
  std::set<unsigned> m_pc_sample_mapped;
  // the clusters in block-issue order (-gpgpu_cta_issue_stride; empty: in
  // cluster order)
  std::vector<unsigned> m_cta_issue_order;
  float *average_pipeline_duty_cycle;
  float *active_sms;
  // time of next rising edge
  double core_time;
  double icnt_time;
  double dram_time;
  double l2_time;

  // debug
  bool gpu_deadlock;
  bool m_gids_max_cycle_drain_started;
  bool m_gids_max_cycle_drain_limit_hit;
  unsigned long long m_gids_max_cycle_drain_start_cycle;

  //// configuration parameters ////
  const gpgpu_sim_config &m_config;

  const struct cudaDeviceProp *m_cuda_properties;
  const shader_core_config *m_shader_config;
  const memory_config *m_memory_config;

  // stats
  class shader_core_stats *m_shader_stats;
  class memory_stats_t *m_memory_stats;
  // NULL until the translation model is built, which happens after the
  // memory partitions; a GIDS backend may allocate device memory
  // (GIDS_REGION_PLACEMENT=heap) while they are constructed.
  gpu_vm::gmmu *m_vm = nullptr;
  unsigned long long m_last_vm_progress;
  void vm_cycle();
  void vm_print_stats(FILE *fp) const;
  class power_stat_t *m_power_stats;
  class gpgpu_sim_wrapper *m_gpgpusim_wrapper;
  unsigned long long last_gpu_sim_insn;

  unsigned long long last_liveness_message_time;

  std::map<std::string, FuncCache> m_special_cache_config;

  std::vector<std::string>
      m_executed_kernel_names;  //< names of kernel for stat printout
  std::vector<unsigned>
      m_executed_kernel_uids;  //< uids of kernel launches for stat printout
  std::vector<gids_kernel_resources_t>
      m_executed_kernel_resources;  //< M3-3 per-launch CTA/SM limits
  gids_kernel_resource_totals_t m_gids_kernel_resource_totals;
  std::map<unsigned, watchpoint_event> g_watchpoint_hits;

  std::string executed_kernel_info_string();  //< format the kernel information
                                              // into a string for stat printout
  std::string executed_kernel_name();
  void clear_executed_kernel_info();  //< clear the kernel information after
                                      // stat printout
  virtual void createSIMTCluster() = 0;

 public:
  unsigned long long gpu_sim_insn;
  unsigned long long gpu_tot_sim_insn;
  unsigned long long gpu_sim_insn_last_update;
  unsigned gpu_sim_insn_last_update_sid;
  occupancy_stats gpu_occupancy;
  occupancy_stats gpu_tot_occupancy;

  float gpu_occupancy_ratio;

  typedef struct {
    unsigned long long start_cycle;
    unsigned long long end_cycle;
  } kernel_time_t;
  std::map<unsigned long long, std::map<unsigned, kernel_time_t>>
      gpu_kernel_time;
  unsigned long long last_streamID;
  unsigned long long last_uid;
  cache_stats aggregated_l1_stats;
  cache_stats aggregated_l2_stats;

  PerfCounter perf_counters;

  // performance counter for stalls due to congestion.
  unsigned long long gpu_stall_icnt2mem;
  unsigned long long gpu_stall_mem2icnt;
  unsigned long long gpu_stall_icnt2core;
  unsigned long long gpu_stall_core2icnt;
  unsigned long long partiton_reqs_in_parallel;
  unsigned long long partiton_reqs_in_parallel_total;
  unsigned long long partiton_reqs_in_parallel_util;
  unsigned long long partiton_reqs_in_parallel_util_total;
  unsigned long long gpu_sim_cycle_parition_util;
  unsigned long long gpu_tot_sim_cycle_parition_util;
  unsigned long long partiton_replys_in_parallel;
  unsigned long long partiton_replys_in_parallel_total;

  FuncCache get_cache_config(std::string kernel_name);
  void set_cache_config(std::string kernel_name, FuncCache cacheConfig);
  bool has_special_cache_config(std::string kernel_name);
  void change_cache_config(FuncCache cache_config);
  void set_cache_config(std::string kernel_name);

  // Jin: functional simulation for CDP
 protected:
  // set by stream operation every time a functoinal simulation is done
  bool m_functional_sim;
  kernel_info_t *m_functional_sim_kernel;

 public:
  bool is_functional_sim() { return m_functional_sim; }
  kernel_info_t *get_functional_kernel() { return m_functional_sim_kernel; }
  std::vector<kernel_info_t *> get_running_kernels() {
    return m_running_kernels;
  }
  void functional_launch(kernel_info_t *k) {
    m_functional_sim = true;
    m_functional_sim_kernel = k;
  }
  void finish_functional_sim(kernel_info_t *k) {
    assert(m_functional_sim);
    assert(m_functional_sim_kernel == k);
    m_functional_sim = false;
    m_functional_sim_kernel = NULL;
  }
};

class exec_gpgpu_sim : public gpgpu_sim {
 public:
  exec_gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
      : gpgpu_sim(config, ctx) {
    createSIMTCluster();
  }

  virtual void createSIMTCluster();
};

/**
 * @brief A GPGPUSim class customized to SST Balar interfacing
 *
 */
class sst_gpgpu_sim : public gpgpu_sim {
 public:
  sst_gpgpu_sim(const gpgpu_sim_config &config, gpgpu_context *ctx)
      : gpgpu_sim(config, ctx) {
    createSIMTCluster();
  }

  // SST memory handling
  std::vector<std::deque<mem_fetch *>>
      SST_gpgpu_reply_buffer; /** SST mem response queue */

  /**
   * @brief Receive mem request's response from SST and put
   *        it in a buffer (SST_gpgpu_reply_buffer)
   *
   * @param core_id
   * @param mem_req
   */
  void SST_receive_mem_reply(unsigned core_id, void *mem_req);

  /**
   * @brief Pop the head of the buffer queue to get the
   *        memory response
   *
   * @param core_id
   * @return mem_fetch*
   */
  mem_fetch *SST_pop_mem_reply(unsigned core_id);

  virtual void createSIMTCluster();

  // SST Balar interfacing
  /**
   * @brief Advance core and collect stats
   *
   */
  void SST_cycle();

  /**
   * @brief Wrapper of SST_cycle()
   *
   */
  void cycle();

  /**
   * @brief Whether the GPU is active, removed test for
   *        memory system since that is handled in SST
   *
   * @return true
   * @return false
   */
  bool active();

  /**
   * @brief SST mode use SST memory system instead, so the memcpy
   *        is empty here
   *
   * @param dst_start_addr
   * @param count
   */
  void perf_memcpy_to_gpu(size_t dst_start_addr, size_t count){};

  /**
   * @brief Check if the SST config matches up with the
   *        gpgpusim.config in core number
   *
   * @param sst_numcores SST core count
   */
  void SST_gpgpusim_numcores_equal_check(unsigned sst_numcores);
};

#endif
