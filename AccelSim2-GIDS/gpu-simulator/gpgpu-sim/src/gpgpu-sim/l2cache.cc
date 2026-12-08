// Copyright (c) 2009-2021, Tor M. Aamodt, Vijay Kandiah, Nikos Hardavellas,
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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cstdint>
#include <list>
#include <map>
#include <set>
#include <string>

#include "../abstract_hardware_model.h"
#include "../option_parser.h"
#include "../statwrapper.h"
#include "basic_components.h"
#include "dram.h"
#include "gpu-cache.h"
#include "gpu-sim.h"
#include "gids_backend.h"
#include "gids_native_replay_policy.h"
#include "histogram.h"
#include "l2cache.h"
#include "l2cache_trace.h"
#include "mem_fetch.h"
#include "mem_latency_stat.h"
#include "shader.h"

mem_fetch *partition_mf_allocator::alloc(new_addr_type addr,
                                         mem_access_type type, unsigned size,
                                         bool wr, unsigned long long cycle,
                                         unsigned long long streamID) const {
  assert(wr);
  mem_access_t access(type, addr, size, wr, m_memory_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, NULL, streamID, WRITE_PACKET_SIZE, -1,
                                -1, -1, m_memory_config, cycle);
  return mf;
}

mem_fetch *partition_mf_allocator::alloc(
    new_addr_type addr, mem_access_type type, const active_mask_t &active_mask,
    const mem_access_byte_mask_t &byte_mask,
    const mem_access_sector_mask_t &sector_mask, unsigned size, bool wr,
    unsigned long long cycle, unsigned wid, unsigned sid, unsigned tpc,
    mem_fetch *original_mf, unsigned long long streamID) const {
  mem_access_t access(type, addr, size, wr, active_mask, byte_mask, sector_mask,
                      m_memory_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, NULL, streamID,
                                wr ? WRITE_PACKET_SIZE : READ_PACKET_SIZE, wid,
                                sid, tpc, m_memory_config, cycle, original_mf);
  return mf;
}
memory_partition_unit::memory_partition_unit(
    unsigned partition_id, const memory_config *config,
    class memory_stats_t *stats, class gpgpu_sim *gpu,
    std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
    std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0)
    : m_id(partition_id),
      m_config(config),
      m_stats(stats),
      m_arbitration_metadata(config),
      m_gpu(gpu) {
  m_gids_native_dram_issue_budget = 0;
  m_gids_native_dram_queue_max = 0;
  m_gids_native_dram_issue_rejections = 0;
  m_gids_native_dram_capacity_rejections = 0;
  m_gids_native_replay_issued = 0;
  m_gids_native_control_l2_issued = 0;
  m_gids_native_control_l2_completed = 0;
  m_gids_native_control_l2_hits = 0;
  m_gids_native_control_l2_misses = 0;
  m_gids_native_control_l2_writes = 0;
  m_gids_native_control_l2_admission_rejections = 0;
  m_gids_native_starving_refused_cycle = ~0ULL;
  m_gids_native_starvation_holds = 0;
  m_gids_native_starvation_admits = 0;
  m_gids_native_control_l2_unsupported_sector = 0;
  m_gids_native_control_l2_unsupported_cluster = 0;
  m_gids_native_control_l2_lo = ~(new_addr_type)0;
  m_gids_native_control_l2_hi = 0;
  m_gids_native_control_l2_window_writebacks = 0;
  m_gids_backend_pushes = 0;
  m_gids_native_replay_completed = 0;
  m_gids_native_replay_writes = 0;
  m_gids_native_replay_writes_completed = 0;
  m_gids_native_replay_l2_hits = 0;
  m_gids_native_replay_l2_misses = 0;
  m_gids_native_child_sm_submitted = 0;
  m_gids_native_child_sm_rejections = 0;
  m_gids_native_replay_l1d_served = 0;
  m_gids_native_replay_admission_rejections = 0;
  m_gids_native_replay_parent_local_returns = 0;
  unsigned partitions_per_chiplet =
      config->m_n_mem / config->m_address_mapping.get_n_chiplet_partition();
  m_chiplet_id = partition_id / partitions_per_chiplet;

  m_dram = new dram_t(m_id, m_config, m_stats, this, gpu);
  m_gids_backend =
      gids_backend_t::create_if_enabled(m_id, m_config, m_stats, this, gpu);

  m_sub_partition = new memory_sub_partition
      *[m_config->m_n_sub_partition_per_memory_channel];
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    unsigned sub_partition_id =
        m_id * m_config->m_n_sub_partition_per_memory_channel + p;
    m_sub_partition[p] = new memory_sub_partition(
        sub_partition_id, m_config, stats, gpu, request_0_to_1, request_1_to_0,
        reply_0_to_1, reply_1_to_0);
    assert(m_sub_partition[p]->get_chiplet_id() == m_chiplet_id);
    m_sub_partition[p]->set_gids_partition(this);
  }
}

void memory_partition_unit::handle_memcpy_to_gpu(
    size_t addr, unsigned global_subpart_id, mem_access_sector_mask_t mask) {
  unsigned p = global_sub_partition_id_to_local_id(global_subpart_id);
  std::string mystring = mask.to_string<char, std::string::traits_type,
                                        std::string::allocator_type>();
  MEMPART_DPRINTF(
      "Copy Engine Request Received For Address=%zx, local_subpart=%u, "
      "global_subpart=%u, sector_mask=%s \n",
      addr, p, global_subpart_id, mystring.c_str());
  m_sub_partition[p]->force_l2_tag_update(
      addr, m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle, mask);
}

memory_partition_unit::~memory_partition_unit() {
  delete m_dram;
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    delete m_sub_partition[p];
  }
  delete m_gids_backend;
  delete[] m_sub_partition;
}

memory_partition_unit::arbitration_metadata::arbitration_metadata(
    const memory_config *config)
    : m_last_borrower(config->m_n_sub_partition_per_memory_channel - 1),
      m_private_credit(config->m_n_sub_partition_per_memory_channel, 0),
      m_shared_credit(0) {
  // each sub partition get at least 1 credit for forward progress
  // the rest is shared among with other partitions
  m_private_credit_limit = 1;
  m_shared_credit_limit = config->gpgpu_frfcfs_dram_sched_queue_size +
                          config->gpgpu_dram_return_queue_size -
                          (config->m_n_sub_partition_per_memory_channel - 1);
  if (config->seperate_write_queue_enabled)
    m_shared_credit_limit += config->gpgpu_frfcfs_dram_write_queue_size;
  if (config->gpgpu_frfcfs_dram_sched_queue_size == 0 or
      config->gpgpu_dram_return_queue_size == 0) {
    m_shared_credit_limit =
        0;  // no limit if either of the queue has no limit in size
  }
  assert(m_shared_credit_limit >= 0);
}

bool memory_partition_unit::arbitration_metadata::has_credits(
    int inner_sub_partition_id) const {
  int spid = inner_sub_partition_id;
  if (m_private_credit[spid] < m_private_credit_limit) {
    return true;
  } else if (m_shared_credit_limit == 0 ||
             m_shared_credit < m_shared_credit_limit) {
    return true;
  } else {
    return false;
  }
}

void memory_partition_unit::arbitration_metadata::borrow_credit(
    int inner_sub_partition_id) {
  int spid = inner_sub_partition_id;
  if (m_private_credit[spid] < m_private_credit_limit) {
    m_private_credit[spid] += 1;
  } else if (m_shared_credit_limit == 0 ||
             m_shared_credit < m_shared_credit_limit) {
    m_shared_credit += 1;
  } else {
    assert(0 && "DRAM arbitration error: Borrowing from depleted credit!");
  }
  m_last_borrower = spid;
}

void memory_partition_unit::arbitration_metadata::return_credit(
    int inner_sub_partition_id) {
  int spid = inner_sub_partition_id;
  if (m_private_credit[spid] > 0) {
    m_private_credit[spid] -= 1;
  } else {
    m_shared_credit -= 1;
  }
  assert((m_shared_credit >= 0) &&
         "DRAM arbitration error: Returning more than available credits!");
}

void memory_partition_unit::arbitration_metadata::print(FILE *fp) const {
  fprintf(fp, "private_credit = ");
  for (unsigned p = 0; p < m_private_credit.size(); p++) {
    fprintf(fp, "%d ", m_private_credit[p]);
  }
  fprintf(fp, "(limit = %d)\n", m_private_credit_limit);
  fprintf(fp, "shared_credit = %d (limit = %d)\n", m_shared_credit,
          m_shared_credit_limit);
}

bool memory_partition_unit::busy() const {
  bool busy = false;
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    if (m_sub_partition[p]->busy()) {
      busy = true;
    }
  }
  if (gids_pending()) busy = true;
  return busy;
}

bool memory_partition_unit::gids_pending() const {
  return (m_gids_backend && m_gids_backend->has_pending_work()) ||
         !m_gids_native_dram_reqs.empty() || !m_gids_native_replay_reqs.empty();
}

void memory_partition_unit::print_gids_progress(FILE *fp, bool detailed) const {
  assert(m_gids_backend);
  fprintf(fp, "{\"partition\":%u,\"native_hbm_pending\":%llu", m_id,
          static_cast<unsigned long long>(m_gids_native_dram_reqs.size()));
  if (m_gids_native_replay_issued || m_gids_native_replay_parent_local_returns) {
    fprintf(fp, ",\"native_replay_issued\":%llu,\"native_replay_completed\":%llu,"
                "\"native_replay_pending\":%llu",
            m_gids_native_replay_issued, m_gids_native_replay_completed,
            static_cast<unsigned long long>(m_gids_native_replay_reqs.size()));
  }
  m_gids_backend->print_progress_fields(fp, detailed);
  fprintf(fp, "}");
}

void memory_partition_unit::cache_cycle(unsigned cycle) {
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    m_sub_partition[p]->cache_cycle(cycle);
  }
}

void memory_partition_unit::visualizer_print(gzFile visualizer_file) const {
  if (m_gids_backend && !m_gids_backend->native_sidecar())
    m_gids_backend->visualizer_print(visualizer_file);
  else
    m_dram->visualizer_print(visualizer_file);
  if (m_gids_backend && m_gids_backend->native_sidecar())
    m_gids_backend->visualizer_print(visualizer_file);
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    m_sub_partition[p]->visualizer_print(visualizer_file);
  }
}

void memory_partition_unit::print_stat(FILE *fp) {
  if (m_gids_backend && !m_gids_backend->native_sidecar())
    m_gids_backend->print_stat(fp);
  else
    m_dram->print_stat(fp);
  if (m_gids_backend && m_gids_backend->native_sidecar())
    m_gids_backend->print_stat(fp);
  print_gids_native_replay_stat(fp);
}

void memory_partition_unit::print_gids_native_replay_stat(FILE *fp) const {
  // A supported direct_raw profile and idle native partitions deliberately
  // perform zero replays. Emit measured zeros there, not missing counters.
  // Flags-off sidecar output stays unchanged because its marker remains false.
  if (m_gids_native_replay_issued || m_gids_native_replay_parent_local_returns ||
      (m_gids_backend && m_gids_backend->native_replay_config_validated())) {
    fprintf(fp, "gids_native_replay[%u]_hierarchy_level = native_l2_icnt\n", m_id);
    fprintf(fp, "gids_native_replay[%u]_issued = %llu\n", m_id,
            m_gids_native_replay_issued);
    fprintf(fp, "gids_native_replay[%u]_completed = %llu\n", m_id,
            m_gids_native_replay_completed);
    fprintf(fp, "gids_native_replay[%u]_writes = %llu\n", m_id,
            m_gids_native_replay_writes);
    fprintf(fp, "gids_native_replay[%u]_writes_completed = %llu\n", m_id,
            m_gids_native_replay_writes_completed);
    fprintf(fp, "gids_native_replay[%u]_pending = %llu\n", m_id,
            static_cast<unsigned long long>(m_gids_native_replay_reqs.size()));
    fprintf(fp, "gids_native_replay[%u]_l2_hits = %llu\n", m_id,
            m_gids_native_replay_l2_hits);
    fprintf(fp, "gids_native_replay[%u]_l2_misses = %llu\n", m_id,
            m_gids_native_replay_l2_misses);
    fprintf(fp, "gids_native_replay[%u]_control_l2_issued = %llu\n", m_id,
            m_gids_native_control_l2_issued);
    fprintf(fp, "gids_native_replay[%u]_control_l2_completed = %llu\n", m_id,
            m_gids_native_control_l2_completed);
    fprintf(fp, "gids_native_replay[%u]_control_l2_hits = %llu\n", m_id,
            m_gids_native_control_l2_hits);
    fprintf(fp, "gids_native_replay[%u]_control_l2_misses = %llu\n", m_id,
            m_gids_native_control_l2_misses);
    fprintf(fp, "gids_native_replay[%u]_control_l2_writes = %llu\n", m_id,
            m_gids_native_control_l2_writes);
    fprintf(fp, "gids_native_replay[%u]_control_l2_admission_rejections = %llu\n", m_id,
            m_gids_native_control_l2_admission_rejections);
    fprintf(fp, "gids_native_replay[%u]_starvation_holds = %llu\n", m_id,
            m_gids_native_starvation_holds);
    fprintf(fp, "gids_native_replay[%u]_starvation_admits = %llu\n", m_id,
            m_gids_native_starvation_admits);
    fprintf(fp, "gids_native_replay[%u]_control_l2_unsupported_sector = %llu\n", m_id,
            m_gids_native_control_l2_unsupported_sector);
    fprintf(fp, "gids_native_replay[%u]_control_l2_unsupported_cluster = %llu\n", m_id,
            m_gids_native_control_l2_unsupported_cluster);
    fprintf(fp, "gids_native_replay[%u]_admission_rejections = %llu\n", m_id,
            m_gids_native_replay_admission_rejections);
    fprintf(fp, "gids_native_replay[%u]_return_callback_count = %llu\n", m_id,
            m_gids_native_replay_completed);
    fprintf(fp, "gids_native_replay[%u]_sector_transport_bytes = %llu\n", m_id,
            m_gids_native_replay_issued * SECTOR_SIZE);
    fprintf(fp, "gids_native_replay[%u]_parent_local_returns = %llu\n", m_id,
            m_gids_native_replay_parent_local_returns);
    if (gids_backend_t::native_child_path() !=
        gids_backend_t::NATIVE_CHILD_CLUSTER_ICNT) {
      fprintf(fp, "gids_native_replay[%u]_child_path = %s\n", m_id,
              gids_backend_t::native_child_path_name());
      fprintf(fp, "gids_native_replay[%u]_child_sm_submitted = %llu\n", m_id,
              m_gids_native_child_sm_submitted);
      fprintf(fp, "gids_native_replay[%u]_child_sm_rejections = %llu\n", m_id,
              m_gids_native_child_sm_rejections);
      fprintf(fp, "gids_native_replay[%u]_l1d_served = %llu\n", m_id,
              m_gids_native_replay_l1d_served);
    }
  }
  // Only a storage window covering the control region produces these, so
  // runs without that overlap print nothing new.
  if (m_gids_native_control_l2_window_writebacks)
    fprintf(fp, "gids_native_replay[%u]_control_l2_window_writebacks = %llu\n",
            m_id, m_gids_native_control_l2_window_writebacks);
  // Only l2_miss interception produces these (gids_l2_bypass).
  unsigned long long l2_bypass = 0;
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel; ++p)
    l2_bypass += m_sub_partition[p]->gids_l2_bypass_requests();
  if (l2_bypass)
    fprintf(fp, "gids_native_replay[%u]_storage_l2_bypass = %llu\n", m_id,
            l2_bypass);
}

bool memory_partition_unit::gids_backend_region(unsigned long long *base,
                                                unsigned long long *end) const {
  if (!m_gids_backend) return false;
  m_gids_backend->gids_modeled_hbm_region(base, end);
  return true;
}

void memory_partition_unit::visualize() const {
  if (m_gids_backend && !m_gids_backend->native_sidecar())
    m_gids_backend->visualize();
  else
    m_dram->visualize();
  if (m_gids_backend && m_gids_backend->native_sidecar())
    m_gids_backend->visualize();
}

// determine whether a given subpartition can issue to DRAM
bool memory_partition_unit::can_issue_to_dram(int inner_sub_partition_id) {
  int spid = inner_sub_partition_id;
  bool sub_partition_contention = m_sub_partition[spid]->dram_L2_queue_full();
  bool has_dram_resource = m_arbitration_metadata.has_credits(spid);

  MEMPART_DPRINTF(
      "sub partition %d sub_partition_contention=%c has_dram_resource=%c\n",
      spid, (sub_partition_contention) ? 'T' : 'F',
      (has_dram_resource) ? 'T' : 'F');

  return (has_dram_resource && !sub_partition_contention);
}

// A dirty line that native control children wrote through L2 (a slot lock, an
// SQ entry, a PRP list) leaves as an instruction-less L2_WRBK_ACC of its line
// address.  It is GPU memory even where a storage window covers it: under
// l2_miss interception the window would otherwise take it for a storage
// write-back.  (Under pre_l2_pseudo_op nothing at this boundary is storage.)
bool memory_partition_unit::gids_control_l2_writeback(const mem_fetch *mf) const {
  return mf->get_access_type() == L2_WRBK_ACC &&
         mf->get_addr() >= m_gids_native_control_l2_lo &&
         mf->get_addr() < m_gids_native_control_l2_hi;
}

// Under l2_miss interception a warp's storage-window access skips the L2, as
// in BaM.  There a storage read is a software-cache lookup (acquire_page);
// the SSD DMAs the page into a cache slot and nothing in the L2 waits on it.
// Allocating the storage alias line instead kept the line and its MSHR
// reserved for the whole backend service.  The BaM control words that the
// service needs (page states, queue locks, CQ entries) go through the same
// L2 slices under GIDS_CONTROL_HIERARCHY=native_l2_icnt.  They could find
// every way of their set reserved by the very requests waiting on them.
// The access goes to the L2-to-DRAM queue, where the sidecar hands it to the
// backend, and its reply leaves without an L2 fill.  Under pre_l2_pseudo_op
// storage accesses never reach the L2 and handles_request() is false here.
bool memory_partition_unit::gids_l2_bypass(const mem_fetch *mf) const {
  return m_gids_backend && m_gids_backend->native_sidecar() &&
         !mf->is_gids_native_replay() && m_gids_backend->handles_request(mf);
}

int memory_partition_unit::global_sub_partition_id_to_local_id(
    int global_sub_partition_id) const {
  return (global_sub_partition_id -
          m_id * m_config->m_n_sub_partition_per_memory_channel);
}

void memory_partition_unit::external_memory_backend_cycle() {
  mem_fetch *mf_return = m_gids_backend->return_queue_top();
  if (mf_return) {
    unsigned dest_global_spid = mf_return->get_sub_partition_id();
    int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
    assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
    if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
      if (mf_return->get_access_type() == L1_WRBK_ACC) {
        m_sub_partition[dest_spid]->set_done(mf_return);
        delete mf_return;
      } else {
        m_sub_partition[dest_spid]->dram_L2_queue_push(mf_return);
        mf_return->set_status(IN_PARTITION_DRAM_TO_L2_QUEUE,
                              m_gpu->global_cycle());
        m_arbitration_metadata.return_credit(dest_spid);
      }
      m_gids_backend->return_queue_pop();
    }
  } else {
    m_gids_backend->return_queue_pop();
  }

  m_gids_backend->cycle();

  int last_issued_partition = m_arbitration_metadata.last_borrower();
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       ++p) {
    int spid = (p + last_issued_partition + 1) %
               m_config->m_n_sub_partition_per_memory_channel;
    if (!m_sub_partition[spid]->L2_dram_queue_empty() &&
        can_issue_to_dram(spid)) {
      mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
      if (m_gids_backend->full(mf)) break;
      m_sub_partition[spid]->L2_dram_queue_pop();
      m_gids_backend->push(mf);
      mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE, m_gpu->global_cycle());
      m_arbitration_metadata.borrow_credit(spid);
      break;
    }
  }
}

bool memory_partition_unit::issue_gids_native_dram_access(
    gids_backend_t *backend, void *event, bool control_event,
    new_addr_type addr, unsigned bytes, bool is_write, unsigned tpc,
    gids_memory_origin origin, bool async_api) {
  if ((!backend && !async_api) || !event) return true;
  if (bytes == 0) bytes = SECTOR_SIZE;
  if (m_gids_native_dram_issue_budget == 0) {
    m_gids_native_dram_issue_rejections++;
    return false;
  }
  unsigned long long queue_capacity = 0;
  if (m_config->gpgpu_frfcfs_dram_sched_queue_size > 0 &&
      m_config->gpgpu_dram_return_queue_size > 0) {
    queue_capacity =
        static_cast<unsigned long long>(
            m_config->gpgpu_frfcfs_dram_sched_queue_size) +
        m_config->gpgpu_dram_return_queue_size;
    if (m_config->seperate_write_queue_enabled) {
      queue_capacity += m_config->gpgpu_frfcfs_dram_write_queue_size;
    }
  }
  if (queue_capacity > 0 &&
      (m_gids_native_dram_reqs.size() >= queue_capacity ||
       m_dram_latency_queue.size() >= queue_capacity)) {
    m_gids_native_dram_capacity_rejections++;
    return false;
  }
  if (m_dram->full(is_write)) return false;

  mem_access_type type = is_write ? GLOBAL_ACC_W : GLOBAL_ACC_R;
  mem_access_t access(type, addr, bytes, is_write, m_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, NULL, 0,
                                is_write ? WRITE_PACKET_SIZE
                                         : READ_PACKET_SIZE,
                                0, 0, tpc, m_config, m_gpu->global_cycle());
  // The caller selected this partition with the same TPC-aware decoder.
  assert(mf->get_tlx_addr().chip == m_id);
  mf->set_gids_memory_origin(origin);
  mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE, m_gpu->global_cycle());

  m_gids_native_dram_reqs[mf] =
      gids_native_dram_req_t(backend, event, control_event, bytes, async_api);
  if (async_api) m_gids_backend->account_async_dma(bytes, is_write, false);
  m_gids_native_dram_issue_budget--;
  m_gids_native_dram_queue_max =
      std::max<unsigned long long>(m_gids_native_dram_queue_max,
                                   m_gids_native_dram_reqs.size());
  dram_delay_t d;
  d.req = mf;
  d.ready_cycle = m_gpu->global_cycle() + m_config->dram_latency;
  m_dram_latency_queue.push_back(d);
  return true;
}

void memory_partition_unit::begin_gids_native_dram_cycle() {
  // Timed RMW-gate releases (GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo) before
  // any partition's backend cycle, for the same reason as the port reset.
  if (m_gids_backend) m_gids_backend->begin_gids_atomic_unit_cycle();
  if (!m_gids_backend || !m_gids_backend->native_sidecar()) {
    m_gids_native_dram_issue_budget = 0;
    return;
  }
  m_gids_native_dram_issue_budget =
      m_config->simple_dram_model
          ? std::max(1U, m_config->simple_dram_clock_multiplier)
          : 1U;
}

void memory_partition_unit::validate_gids_native_replay_configuration() const {
  // This is also called at backend construction, including direct_raw runs
  // that never create a replay child. Do not dereference clusters/subpartitions
  // here: those components need not have been constructed yet.
  if (!m_config || m_config->is_SST_mode() || m_config->n_chiplet != 1 ||
      m_config->m_L2_config.disabled() || m_config->m_L2_texure_only ||
      m_config->lrc_enabled ||
      m_config->m_L2_config.get_line_sz() != MAX_MEMORY_ACCESS_SIZE) {
    fprintf(stderr, "GIDS native_l2_icnt replay requires enabled data L2, "
                    "128-byte L2 lines, disabled LRC, and one native non-SST "
                    "chiplet\n");
    abort();
  }
}

bool memory_partition_unit::gids_native_table_refuses(
    unsigned long long refused_since, bool full) {
  // The table stands for the slice's request queues, which serve requests
  // in arrival order. Refuse-and-retry has no order: under a storm of short
  // retried reads (BaM page-state polls) one request can lose every retry
  // and never enter, as 11 IVF-PQ's page-state write did, livelocking the
  // run. A request refused for longer than any FIFO wait at this capacity
  // therefore claims the next free entry: while it keeps retrying, younger
  // requests are refused even when an entry is free.
  const unsigned long long limit = gids_backend_t::native_starvation_cycles();
  const unsigned long long now = m_gpu->global_cycle();
  const bool starving =
      limit && refused_since != ~0ULL && now >= refused_since + limit;
  // A starving request retries at its next scan; hold younger requests back
  // for that long.
  const unsigned long long hold_cycles = 16;
  if (full) {
    if (starving) m_gids_native_starving_refused_cycle = now;
    return true;
  }
  if (!starving && m_gids_native_starving_refused_cycle != ~0ULL &&
      now <= m_gids_native_starving_refused_cycle + hold_cycles) {
    ++m_gids_native_starvation_holds;
    return true;
  }
  if (starving) ++m_gids_native_starvation_admits;
  return false;
}

bool memory_partition_unit::issue_gids_native_cache_replay(
    gids_backend_t *backend, void *event, new_addr_type addr, unsigned bytes,
    bool is_write, const mem_fetch *parent, unsigned tpc,
    unsigned long long refused_since, new_addr_type child_va) {
  gids_native_replay_sector_t physical_sector;
  const bool sector_valid = gids_describe_native_replay_sector(
      addr, bytes, SECTOR_SIZE, MAX_MEMORY_ACCESS_SIZE, &physical_sector);
  // Capability checks are deliberately fatal: a requested native experiment
  // must not silently fall back to a fixed delay or raw-HBM sidecar access.
  validate_gids_native_replay_configuration();
  if (!backend || !event || !parent || !sector_valid ||
      tpc >= m_gpu->get_n_simt_core_clusters() || parent->get_tpc() != tpc) {
    fprintf(stderr, "GIDS native_l2_icnt replay requires a single-sector "
                    "request and a valid originating parent cluster\n");
    abort();
  }
  simt_core_cluster *cluster = m_gpu->get_simt_core_clusters()[tpc];
  const unsigned capacity = std::max(1U, m_config->m_L2_config.get_mshr_entries()) *
                            m_config->m_n_sub_partition_per_memory_channel;
  // A write replay child (M5, dirty coherence): the warp's storage store
  // lands in the DRAM-cache slot through the L2 slice, the sector the
  // software cache marks dirty. The parent store is acknowledged when the
  // child's write ack returns.
  const unsigned packet = is_write ? WRITE_PACKET_SIZE + SECTOR_SIZE : READ_PACKET_SIZE;
  const bool via_sm = gids_backend_t::native_child_path() !=
                      gids_backend_t::NATIVE_CHILD_CLUSTER_ICNT;
  if (gids_native_table_refuses(
          refused_since,
          m_gids_native_replay_reqs.size() >= capacity ||
              (!via_sm && cluster->icnt_injection_buffer_full(packet, is_write)))) {
    ++m_gids_native_replay_admission_rejections;
    return false;
  }
  if (via_sm && !m_gpu->gids_sm_child_accepting(parent->get_sid())) {
    ++m_gids_native_child_sm_rejections;
    return false;
  }
  const new_addr_type sector_addr = physical_sector.addr;
  const unsigned sector = physical_sector.index;
  mem_access_byte_mask_t byte_mask;
  for (unsigned b = sector * SECTOR_SIZE; b < (sector + 1) * SECTOR_SIZE; ++b)
    byte_mask.set(b);
  mem_access_sector_mask_t sector_mask;
  sector_mask.set(sector);
  mem_access_t access(is_write ? GLOBAL_ACC_W : GLOBAL_ACC_R, sector_addr,
                      SECTOR_SIZE, is_write, parent->get_access_warp_mask(),
                      byte_mask, sector_mask, m_config->gpgpu_ctx);
  // An empty instruction and no original_mf linkage prevent re-executing the
  // architectural load or accidentally returning its virtual storage alias.
  mem_fetch *mf = new mem_fetch(access, static_cast<const warp_inst_t *>(NULL),
                                parent->get_streamID(),
                                is_write ? WRITE_PACKET_SIZE : READ_PACKET_SIZE,
                                parent->get_wid(), parent->get_sid(), tpc,
                                m_config, m_gpu->global_cycle());
  assert(mf->get_tlx_addr().chip == m_id);
  mf->set_gids_memory_origin(GIDS_ORIGIN_GPU_REPLAY);
  mf->set_gids_native_replay_owner(this);
  // The sector's VA: translation keeps the offset within a page.
  if (child_va) mf->set_gids_child_va(child_va - (addr - sector_addr));
  m_gids_native_replay_reqs[mf] =
      gids_native_dram_req_t(backend, event, false, bytes);
  ++m_gids_native_replay_issued;
  if (is_write) ++m_gids_native_replay_writes;
  if (via_sm) {
    // The warp's SM takes it from here: its TLBs, and under sm_ldst its L1D
    // (a replay reads the cache slot like a bam_ptr dereference).
    ++m_gids_native_child_sm_submitted;
    m_gpu->gids_sm_child_submit(parent->get_sid(), mf);
  } else {
    cluster->icnt_inject_request_packet(mf);
  }
  return true;
}

void memory_partition_unit::complete_gids_native_cache_replay(mem_fetch *mf,
                                                              bool l1d_served) {
  std::unordered_map<mem_fetch *, gids_native_dram_req_t>::iterator found =
      m_gids_native_replay_reqs.find(mf);
  assert(found != m_gids_native_replay_reqs.end());
  assert(mf->get_gids_native_replay_owner() == this);
  assert(mf->get_original_mf() == NULL && !mf->is_gids_pre_l2_direct());
  const gids_native_dram_req_t request = found->second;
  m_gids_native_replay_reqs.erase(found);
  if (l1d_served) {
    // An sm_ldst replay the requesting SM's L1D answered (a read hit or MSHR
    // merge, or a write a write-back L1D absorbed): it never reached this
    // partition's L2 (no reply, no L2 outcome).
    assert(!request.control_event && mf->is_gids_child_sm() &&
           mf->gids_child_l1d());
    assert(mf->get_gids_memory_origin() == GIDS_ORIGIN_GPU_REPLAY);
    ++m_gids_native_replay_l1d_served;
    if (mf->get_is_write()) ++m_gids_native_replay_writes_completed;
    ++m_gids_native_replay_completed;
  } else if (request.control_event) {
    // GIDS_CONTROL_HIERARCHY=native_l2_icnt child (read reply or write ack).
    assert(mf->get_gids_memory_origin() == GIDS_ORIGIN_GPU_CONTROL);
    assert(mf->get_type() == READ_REPLY || mf->get_type() == WRITE_ACK);
    const unsigned status = mf->get_gids_native_replay_l2_status();
    if (status == 1) ++m_gids_native_control_l2_hits;
    else if (status == 2) ++m_gids_native_control_l2_misses;
    ++m_gids_native_control_l2_completed;
  } else {
    assert(mf->get_gids_memory_origin() == GIDS_ORIGIN_GPU_REPLAY);
    assert(mf->get_type() == READ_REPLY || mf->get_type() == WRITE_ACK);
    const unsigned status = mf->get_gids_native_replay_l2_status();
    if (mf->get_type() == READ_REPLY) assert(status == 1 || status == 2);
    if (status == 1) ++m_gids_native_replay_l2_hits;
    else if (status == 2) ++m_gids_native_replay_l2_misses;
    if (mf->get_type() == WRITE_ACK) ++m_gids_native_replay_writes_completed;
    ++m_gids_native_replay_completed;
  }
  request.backend->complete_native_dram_event(request.event, request.control_event,
                                               m_gpu->global_cycle(),
                                               request.requested_bytes);
  delete mf;
}

bool memory_partition_unit::issue_gids_native_control_l2(
    gids_backend_t *backend, void *event, new_addr_type addr, unsigned bytes,
    bool is_write, unsigned sid, unsigned wid, unsigned tpc,
    unsigned long long refused_since, bool *unsupported,
    new_addr_type child_va) {
  assert(backend && event && unsupported);
  *unsupported = false;
  gids_native_replay_sector_t physical_sector;
  const bool sector_valid = gids_describe_native_replay_sector(
      addr, bytes, SECTOR_SIZE, MAX_MEMORY_ACCESS_SIZE, &physical_sector);
  validate_gids_native_replay_configuration();
  if (!sector_valid) {
    ++m_gids_native_control_l2_unsupported_sector;
    *unsupported = true;
    return false;
  }
  if (tpc >= m_gpu->get_n_simt_core_clusters() ||
      sid >= m_gpu->getShaderCoreConfig()->num_shader() ||
      m_gpu->getShaderCoreConfig()->sid_to_cluster(sid) != tpc) {
    ++m_gids_native_control_l2_unsupported_cluster;
    *unsupported = true;
    return false;
  }
  simt_core_cluster *cluster = m_gpu->get_simt_core_clusters()[tpc];
  const unsigned capacity = std::max(1U, m_config->m_L2_config.get_mshr_entries()) *
                            m_config->m_n_sub_partition_per_memory_channel;
  const unsigned packet = is_write ? WRITE_PACKET_SIZE + SECTOR_SIZE : READ_PACKET_SIZE;
  const bool via_sm = gids_backend_t::native_child_path() !=
                      gids_backend_t::NATIVE_CHILD_CLUSTER_ICNT;
  if (gids_native_table_refuses(
          refused_since,
          m_gids_native_replay_reqs.size() >= capacity ||
              (!via_sm && cluster->icnt_injection_buffer_full(packet, is_write)))) {
    ++m_gids_native_control_l2_admission_rejections;
    return false;
  }
  if (via_sm && !m_gpu->gids_sm_child_accepting(sid)) {
    ++m_gids_native_child_sm_rejections;
    return false;
  }
  const new_addr_type sector_addr = physical_sector.addr;
  const unsigned sector = physical_sector.index;
  mem_access_byte_mask_t byte_mask;
  for (unsigned b = sector * SECTOR_SIZE; b < (sector + 1) * SECTOR_SIZE; ++b)
    byte_mask.set(b);
  mem_access_sector_mask_t sector_mask;
  sector_mask.set(sector);
  active_mask_t lane_mask;
  lane_mask.set(0);
  mem_access_t access(is_write ? GLOBAL_ACC_W : GLOBAL_ACC_R, sector_addr,
                      SECTOR_SIZE, is_write, lane_mask, byte_mask, sector_mask,
                      m_config->gpgpu_ctx);
  mem_fetch *mf = new mem_fetch(access, static_cast<const warp_inst_t *>(NULL),
                                0, is_write ? WRITE_PACKET_SIZE : READ_PACKET_SIZE,
                                wid, sid, tpc, m_config, m_gpu->global_cycle());
  assert(mf->get_tlx_addr().chip == m_id);
  mf->set_gids_memory_origin(GIDS_ORIGIN_GPU_CONTROL);
  mf->set_gids_native_replay_owner(this);
  // The sector's VA: translation keeps the offset within a page.
  if (child_va) mf->set_gids_child_va(child_va - (addr - sector_addr));
  m_gids_native_replay_reqs[mf] =
      gids_native_dram_req_t(backend, event, true, bytes);
  ++m_gids_native_control_l2_issued;
  if (is_write) {
    ++m_gids_native_control_l2_writes;
    // The child's line belongs to this partition (asserted above), so its
    // eventual L2 write-back reaches this partition's L2-to-DRAM boundary.
    const new_addr_type line = m_config->m_L2_config.block_addr(sector_addr);
    m_gids_native_control_l2_lo = std::min(m_gids_native_control_l2_lo, line);
    m_gids_native_control_l2_hi = std::max<new_addr_type>(
        m_gids_native_control_l2_hi, line + m_config->m_L2_config.get_line_sz());
  }
  if (via_sm) {
    ++m_gids_native_child_sm_submitted;
    m_gpu->gids_sm_child_submit(sid, mf);
  } else {
    cluster->icnt_inject_request_packet(mf);
  }
  return true;
}

bool memory_partition_unit::invalidate_gids_l2_line(new_addr_type addr,
                                                     unsigned tpc) {
  if (!m_config || m_config->m_n_sub_partition_per_memory_channel == 0) {
    return false;
  }
  addrdec_t raw_addr;
  m_config->m_address_mapping.addrdec_tlx(addr, &raw_addr, tpc);
  int local_spid = global_sub_partition_id_to_local_id(raw_addr.sub_partition);
  if (local_spid < 0 ||
      static_cast<unsigned>(local_spid) >=
          m_config->m_n_sub_partition_per_memory_channel) {
    return false;
  }
  return m_sub_partition[local_spid]->invalidate_l2_line(addr);
}

bool memory_partition_unit::gids_writeback_l2_line(
    new_addr_type addr, unsigned tpc, gids_backend_t *owner) {
  addrdec_t raw_addr;
  m_config->m_address_mapping.addrdec_tlx(addr, &raw_addr, tpc);
  const int local = global_sub_partition_id_to_local_id(raw_addr.sub_partition);
  assert(local >= 0 && static_cast<unsigned>(local) <
                           m_config->m_n_sub_partition_per_memory_channel);
  return m_sub_partition[local]->gids_writeback_l2_line(addr, tpc, owner);
}

bool memory_partition_unit::gids_l2_line_safe_to_invalidate(new_addr_type addr,
                                                           unsigned tpc) {
  addrdec_t raw_addr;
  m_config->m_address_mapping.addrdec_tlx(addr, &raw_addr, tpc);
  const int local_spid =
      global_sub_partition_id_to_local_id(raw_addr.sub_partition);
  if (local_spid < 0 || static_cast<unsigned>(local_spid) >=
                            m_config->m_n_sub_partition_per_memory_channel)
    return false;
  return m_sub_partition[local_spid]->gids_l2_line_safe_to_invalidate(addr);
}

bool memory_partition_unit::complete_gids_native_dram_access(mem_fetch *mf) {
  std::unordered_map<mem_fetch *, gids_native_dram_req_t>::iterator found =
      m_gids_native_dram_reqs.find(mf);
  if (found == m_gids_native_dram_reqs.end()) return false;

  gids_native_dram_req_t req = found->second;
  m_gids_native_dram_reqs.erase(found);
  if (req.async_api) {
    m_gids_backend->account_async_dma(req.requested_bytes, mf->get_is_write(), true);
    m_gpu->gids_async.dma_complete(req.event, req.requested_bytes);
  } else if (req.backend) {
    req.backend->complete_native_dram_event(req.event, req.control_event,
                                            m_gpu->global_cycle(),
                                            req.requested_bytes);
  }
  delete mf;
  return true;
}

bool memory_partition_unit::gids_pre_l2_handles_addr(
    new_addr_type addr) const {
  return m_gids_backend && m_gids_backend->native_sidecar() &&
         m_gids_backend->pre_l2_intercept_enabled() &&
         m_gids_backend->handles_addr(addr);
}

bool memory_partition_unit::gids_async_supported(unsigned qp, unsigned depth, unsigned bytes) const {
  return m_gids_backend && m_gids_backend->native_sidecar() &&
         m_gids_backend->async_raw_supported(qp, depth, bytes);
}

bool memory_partition_unit::gids_async_prepare_line(new_addr_type addr, unsigned tpc) {
  assert(m_gids_backend);
  return gids_writeback_l2_line(addr, tpc, m_gids_backend);
}

bool memory_partition_unit::gids_pre_l2_handles_access(
    new_addr_type addr, unsigned bytes) const {
  return m_gids_backend && m_gids_backend->native_sidecar() &&
         m_gids_backend->pre_l2_intercept_enabled() &&
         m_gids_backend->handles_access(addr, bytes);
}

bool memory_partition_unit::gids_pre_l2_storage_mapping(
    new_addr_type addr, unsigned bytes, unsigned long long *storage_page,
    unsigned long long *page_offset) const {
  return m_gids_backend && m_gids_backend->native_sidecar() &&
         m_gids_backend->pre_l2_intercept_enabled() &&
         m_gids_backend->storage_mapping_for_access(addr, bytes, storage_page,
                                                    page_offset);
}

bool memory_partition_unit::gids_pre_l2_full(const mem_fetch *mf) const {
  return !m_gids_backend || !m_gids_backend->native_sidecar() ||
         m_gids_backend->full(mf);
}

void memory_partition_unit::push_gids_pre_l2(mem_fetch *mf) {
  assert(m_gids_backend && m_gids_backend->native_sidecar());
  m_gids_backend->push(mf);
  mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE, m_gpu->global_cycle());
}

void memory_partition_unit::gids_pre_l2_storage_atomic_divert(
    const char *opcode, new_addr_type addr, unsigned sm_id, unsigned warp_id) {
  assert(m_gids_backend && m_gids_backend->native_sidecar());
  m_gids_backend->storage_atomic_divert(opcode, addr, sm_id, warp_id);
}

void memory_partition_unit::gids_notify_warp_exit(unsigned sm_id,
                                                  unsigned warp_id) {
  if (m_gids_backend) m_gids_backend->notify_warp_exit(sm_id, warp_id);
}

unsigned long long memory_partition_unit::gids_schedule_dirty_flush() {
  if (!m_gids_backend || m_id != 0) return 0;
  return m_gids_backend->schedule_gids_dirty_flush();
}

void memory_partition_unit::return_gids_native_replay_parent(mem_fetch *gids_return) {
  assert(gids_return->is_gids_native_replay_parent());
  assert(gids_return->is_gids_pre_l2_direct());
  // A store parent returns as its write ack (M5 dirty coherence).
  assert(gids_return->get_type() == READ_REPLY || gids_return->get_type() == WRITE_ACK);
  simt_core_cluster *cluster =
      m_gpu->get_simt_core_clusters()[gids_return->get_tpc()];
  if (!cluster->response_queue_full()) {
    // All physical child data has already crossed the return ICNT. The
    // proxy only releases the architectural dependency here; sending its
    // virtual alias through L2/ICNT again would double-charge data traffic.
    gids_return->set_status(IN_CLUSTER_TO_SHADER_QUEUE, m_gpu->global_cycle());
    gids_return->set_return_timestamp(m_gpu->global_cycle());
    cluster->push_response_fifo(gids_return);
    ++m_gids_native_replay_parent_local_returns;
    m_gids_backend->return_queue_pop();
  }
}

void memory_partition_unit::gids_native_sidecar_cycle() {
  mem_fetch *gids_return = m_gids_backend->return_queue_top();
  if (gids_return && gids_return->gids_async_token) {
    m_gpu->gids_async.storage_complete(m_gpu, gids_return);
    m_gids_backend->return_queue_pop();
    delete gids_return;
  } else if (gids_return && gids_return->is_gids_native_replay_parent()) {
    return_gids_native_replay_parent(gids_return);
  } else if (gids_return) {
    unsigned dest_global_spid = gids_return->get_sub_partition_id();
    int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
    assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
    if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
      if (gids_return->get_access_type() == L1_WRBK_ACC) {
        gids_credit_dropped(gids_return, 0);
        m_sub_partition[dest_spid]->set_done(gids_return);
        delete gids_return;
      } else {
        m_sub_partition[dest_spid]->dram_L2_queue_push(gids_return);
        gids_return->set_status(IN_PARTITION_DRAM_TO_L2_QUEUE,
                                m_gpu->global_cycle());
        // No backend reply returns a DRAM-issue credit: pre-L2 requests
        // never enter the L2-to-DRAM queue, and the L2-to-DRAM requests
        // below are handed to the backend without borrowing one.
      }
      m_gids_backend->return_queue_pop();
    }
  } else {
    m_gids_backend->return_queue_pop();
  }

  m_gids_backend->cycle();

  mem_fetch *mf_return = m_dram->return_queue_top();
  if (mf_return) {
    if (complete_gids_native_dram_access(mf_return)) {
      m_dram->return_queue_pop();
    } else {
      unsigned dest_global_spid = mf_return->get_sub_partition_id();
      int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
      assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
      if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
        if (mf_return->get_access_type() == L1_WRBK_ACC) {
          gids_credit_dropped(mf_return, 1);
          m_sub_partition[dest_spid]->set_done(mf_return);
          delete mf_return;
        } else {
          m_sub_partition[dest_spid]->dram_L2_queue_push(mf_return);
          mf_return->set_status(IN_PARTITION_DRAM_TO_L2_QUEUE,
                                m_gpu->global_cycle());
          m_arbitration_metadata.return_credit(dest_spid);
          gids_credit_returned(mf_return, dest_spid, 1);
        }
        m_dram->return_queue_pop();
      }
    }
  } else {
    m_dram->return_queue_pop();
  }

  m_dram->cycle();
  m_dram->dram_log(SAMPLELOG);

  int last_issued_partition = m_arbitration_metadata.last_borrower();
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       ++p) {
    int spid = (p + last_issued_partition + 1) %
               m_config->m_n_sub_partition_per_memory_channel;
    if (!m_sub_partition[spid]->L2_dram_queue_empty() &&
        can_issue_to_dram(spid)) {
      mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
      const bool storage =
          !mf->is_gids_native_replay() && m_gids_backend->handles_request(mf);
      const bool control_line = storage && gids_control_l2_writeback(mf);
      if (storage && !control_line) {
        if (m_gids_backend->full(mf)) break;
        m_sub_partition[spid]->L2_dram_queue_pop();
        m_gids_backend->push(mf);
        mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE, m_gpu->global_cycle());
        // No DRAM-issue credit: the request never occupies a DRAM queue.
        // Held for the whole storage service, the credits let storage
        // requests use up a partition's 257 (A100 configs).  After that none
        // of its L2 misses reached DRAM, not even the native control
        // children the storage requests were waiting on.  Under l2_miss
        // interception with GIDS_CONTROL_HIERARCHY=native_l2_icnt that
        // deadlocked a run within a few thousand cycles.
        m_arbitration_metadata.issue_without_credit(spid);
        ++m_gids_backend_pushes;
        break;
      }
      if (m_dram->full(mf->is_write())) break;
      m_sub_partition[spid]->L2_dram_queue_pop();
      dram_delay_t d;
      d.req = mf;
      d.ready_cycle = m_gpu->global_cycle() + m_config->dram_latency;
      m_dram_latency_queue.push_back(d);
      mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE, m_gpu->global_cycle());
      m_arbitration_metadata.borrow_credit(spid);
      gids_credit_borrowed(mf, spid, 1);
      if (control_line) ++m_gids_native_control_l2_window_writebacks;
      break;
    }
  }

  if (!m_dram_latency_queue.empty() &&
      m_gpu->global_cycle() >= m_dram_latency_queue.front().ready_cycle &&
      !m_dram->full(m_dram_latency_queue.front().req->is_write())) {
    mem_fetch *mf = m_dram_latency_queue.front().req;
    m_dram_latency_queue.pop_front();
    m_dram->push(mf);
  }
}

void memory_partition_unit::simple_dram_model_cycle() {
  if (m_gids_backend && !m_gids_backend->native_sidecar()) {
    external_memory_backend_cycle();
    return;
  }

  // SM90_H100/SM90_H200 use Accel-Sim 2.0's calibrated simple-HBM mode.
  // Drive the GIDS sidecar here as well as in dram_cycle(); otherwise control
  // events are enqueued but never issue a native HBM transaction.
  if (m_gids_backend && m_gids_backend->native_sidecar()) {
    mem_fetch *gids_return = m_gids_backend->return_queue_top();
    if (gids_return && gids_return->is_gids_native_replay_parent()) {
      return_gids_native_replay_parent(gids_return);
    } else if (gids_return) {
      unsigned dest_global_spid = gids_return->get_sub_partition_id();
      int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
      assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
      if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
        if (gids_return->get_access_type() == L1_WRBK_ACC) {
          m_sub_partition[dest_spid]->set_done(gids_return);
          delete gids_return;
        } else {
          m_sub_partition[dest_spid]->dram_L2_queue_push(gids_return);
          gids_return->set_status(IN_PARTITION_DRAM_TO_L2_QUEUE,
                                  m_gpu->global_cycle());
          // No credit to return (see gids_native_sidecar_cycle).
        }
        m_gids_backend->return_queue_pop();
      }
    } else {
      m_gids_backend->return_queue_pop();
    }
    m_gids_backend->cycle();
  }

  // pop completed memory request from dram and push it to dram-to-L2 queue
  // of the original sub partition

  unsigned dram_cycles = m_config->simple_dram_clock_multiplier;
  for (unsigned c = 0; c < dram_cycles; c++) {
    if (m_dram_latency_queue.empty()) break;
    if (((m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle) >=
         m_dram_latency_queue.front().ready_cycle)) {
      mem_fetch *mf_return = m_dram_latency_queue.front().req;
      if (complete_gids_native_dram_access(mf_return)) {
        m_dram_latency_queue.pop_front();
        continue;
      }
      if (mf_return->get_access_type() != L1_WRBK_ACC &&
          mf_return->get_access_type() != L2_WRBK_ACC) {
        mf_return->set_reply();
        unsigned dest_global_spid = mf_return->get_sub_partition_id();
        int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
        assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
        if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
          // Update stats for simple dram when request is actually dequeued
          m_stats->memlatstat_dram_access(mf_return);
          if (mf_return->get_access_type() == L1_WRBK_ACC) {
            m_sub_partition[dest_spid]->set_done(mf_return);
            delete mf_return;
          } else {
            m_sub_partition[dest_spid]->dram_L2_queue_push(mf_return);
            mf_return->set_status(
                IN_PARTITION_DRAM_TO_L2_QUEUE,
                m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
            m_arbitration_metadata.return_credit(dest_spid);
            MEMPART_DPRINTF(
                "mem_fetch request %p return from dram to sub partition %d\n",
                mf_return, dest_spid);
          }
          m_dram_latency_queue.pop_front();
        } else {
          break;
        }
      } else {
        // Update stats for simple dram when request is actually dequeued
        m_stats->memlatstat_dram_access(mf_return);
        this->set_done(mf_return);
        delete mf_return;
        m_dram_latency_queue.pop_front();
      }
    } else {
      // The front of the DRAM latency queue is not ready yet, so we cannot
      // process any more requests in this cycle
      break;
    }
  }

  // mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
  // if( !m_dram->full(mf->is_write()) ) {
  // L2->DRAM queue to DRAM latency queue
  // Arbitrate among multiple L2 subpartitions
  int last_issued_partition = m_arbitration_metadata.last_borrower();
  unsigned processed = 0;
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    int spid = (p + last_issued_partition + 1) %
               m_config->m_n_sub_partition_per_memory_channel;
    if (!m_sub_partition[spid]->L2_dram_queue_empty() &&
        can_issue_to_dram(spid)) {
      mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
      const bool storage = m_gids_backend && m_gids_backend->native_sidecar() &&
                           !mf->is_gids_native_replay() &&
                           m_gids_backend->handles_request(mf);
      const bool control_line = storage && gids_control_l2_writeback(mf);
      if (storage && !control_line) {
        if (m_gids_backend->full(mf)) continue;
        m_sub_partition[spid]->L2_dram_queue_pop();
        m_gids_backend->push(mf);
        mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE, m_gpu->global_cycle());
        // No DRAM-issue credit (see gids_native_sidecar_cycle).
        m_arbitration_metadata.issue_without_credit(spid);
        ++m_gids_backend_pushes;
        ++processed;
        if (processed >= dram_cycles) break;
        continue;
      }
      if (m_dram->full(mf->is_write())) {
        continue;
      }
      if (control_line) ++m_gids_native_control_l2_window_writebacks;

      m_sub_partition[spid]->L2_dram_queue_pop();
      MEMPART_DPRINTF(
          "Issue mem_fetch request %p from sub partition %d to dram\n", mf,
          spid);
      dram_delay_t d;
      d.req = mf;
      d.ready_cycle = m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                      m_config->dram_latency;
      m_dram_latency_queue.push_back(d);
      mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE,
                     m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_arbitration_metadata.borrow_credit(spid);
      processed++;
      if (processed >= dram_cycles) {
        break;  // the DRAM should only accept these request per cycle
      }
    }
  }
  //}
}

void memory_partition_unit::dram_cycle() {
  if (m_gids_backend && m_gids_backend->native_sidecar()) {
    gids_native_sidecar_cycle();
    return;
  }
  if (m_gids_backend) {
    external_memory_backend_cycle();
    return;
  }

  // pop completed memory request from dram and push it to dram-to-L2 queue
  // of the original sub partition
  mem_fetch *mf_return = m_dram->return_queue_top();
  if (mf_return) {
    unsigned dest_global_spid = mf_return->get_sub_partition_id();
    int dest_spid = global_sub_partition_id_to_local_id(dest_global_spid);
    assert(m_sub_partition[dest_spid]->get_id() == dest_global_spid);
    if (!m_sub_partition[dest_spid]->dram_L2_queue_full()) {
      if (mf_return->get_access_type() == L1_WRBK_ACC) {
        m_sub_partition[dest_spid]->set_done(mf_return);
        delete mf_return;
      } else {
        m_sub_partition[dest_spid]->dram_L2_queue_push(mf_return);
        mf_return->set_status(IN_PARTITION_DRAM_TO_L2_QUEUE,
                              m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        m_arbitration_metadata.return_credit(dest_spid);
        MEMPART_DPRINTF(
            "mem_fetch request %p return from dram to sub partition %d\n",
            mf_return, dest_spid);
      }
      m_dram->return_queue_pop();
    }
  } else {
    m_dram->return_queue_pop();
  }

  m_dram->cycle();
  m_dram->dram_log(SAMPLELOG);

  // mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
  // if( !m_dram->full(mf->is_write()) ) {
  // L2->DRAM queue to DRAM latency queue
  // Arbitrate among multiple L2 subpartitions
  int last_issued_partition = m_arbitration_metadata.last_borrower();
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    int spid = (p + last_issued_partition + 1) %
               m_config->m_n_sub_partition_per_memory_channel;
    if (!m_sub_partition[spid]->L2_dram_queue_empty() &&
        can_issue_to_dram(spid)) {
      mem_fetch *mf = m_sub_partition[spid]->L2_dram_queue_top();
      if (m_dram->full(mf->is_write())) break;

      m_sub_partition[spid]->L2_dram_queue_pop();
      MEMPART_DPRINTF(
          "Issue mem_fetch request %p from sub partition %d to dram\n", mf,
          spid);
      dram_delay_t d;
      d.req = mf;
      d.ready_cycle = m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                      m_config->dram_latency;
      m_dram_latency_queue.push_back(d);
      mf->set_status(IN_PARTITION_DRAM_LATENCY_QUEUE,
                     m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_arbitration_metadata.borrow_credit(spid);
      break;  // the DRAM should only accept one request per cycle
    }
  }
  //}

  // DRAM latency queue
  if (!m_dram_latency_queue.empty() &&
      ((m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle) >=
       m_dram_latency_queue.front().ready_cycle) &&
      !m_dram->full(m_dram_latency_queue.front().req->is_write())) {
    mem_fetch *mf = m_dram_latency_queue.front().req;
    m_dram_latency_queue.pop_front();
    m_dram->push(mf);
  }
}

void memory_partition_unit::set_done(mem_fetch *mf) {
  unsigned global_spid = mf->get_sub_partition_id();
  int spid = global_sub_partition_id_to_local_id(global_spid);
  assert(m_sub_partition[spid]->get_id() == global_spid);
  if (mf->get_access_type() == L1_WRBK_ACC ||
      mf->get_access_type() == L2_WRBK_ACC) {
    // A write-back the sidecar backend served borrowed no credit.
    if (!(mf->is_gids_backend_request() && m_gids_backend &&
          m_gids_backend->native_sidecar())) {
      m_arbitration_metadata.return_credit(spid);
      gids_credit_returned(mf, spid, 2);
    }
    MEMPART_DPRINTF(
        "mem_fetch request %p return from dram to sub partition %d\n", mf,
        spid);
  }
  m_sub_partition[spid]->set_done(mf);
}

void memory_partition_unit::set_dram_power_stats(
    unsigned &n_cmd, unsigned &n_activity, unsigned &n_nop, unsigned &n_act,
    unsigned &n_pre, unsigned &n_rd, unsigned &n_wr, unsigned &n_wr_WB,
    unsigned &n_req) const {
  if (m_gids_backend && !m_gids_backend->native_sidecar())
    m_gids_backend->set_dram_power_stats(n_cmd, n_activity, n_nop, n_act,
                                         n_pre, n_rd, n_wr, n_wr_WB, n_req);
  else
    m_dram->set_dram_power_stats(n_cmd, n_activity, n_nop, n_act, n_pre, n_rd,
                                 n_wr, n_wr_WB, n_req);
}

void memory_partition_unit::print(FILE *fp) const {
  fprintf(fp, "Memory Partition %u: \n", m_id);
  for (unsigned p = 0; p < m_config->m_n_sub_partition_per_memory_channel;
       p++) {
    m_sub_partition[p]->print(fp);
  }
  fprintf(fp, "In Dram Latency Queue (total = %zd): \n",
          m_dram_latency_queue.size());
  for (std::list<dram_delay_t>::const_iterator mf_dlq =
           m_dram_latency_queue.begin();
       mf_dlq != m_dram_latency_queue.end(); ++mf_dlq) {
    mem_fetch *mf = mf_dlq->req;
    fprintf(fp, "Ready @ %llu - ", mf_dlq->ready_cycle);
    if (mf)
      mf->print(fp);
    else
      fprintf(fp, " <NULL mem_fetch?>\n");
  }
  if (m_gids_backend && !m_gids_backend->native_sidecar())
    m_gids_backend->print(fp);
  else {
    m_dram->print(fp);
    if (m_gids_backend && m_gids_backend->native_sidecar()) {
      m_gids_backend->print(fp);
      fprintf(fp,
              "gids_native_hbm[%u]_queue_current = %zu\n"
              "gids_native_hbm[%u]_queue_max = %llu\n"
              "gids_native_hbm[%u]_issue_rejections = %llu\n"
              "gids_native_hbm[%u]_capacity_rejections = %llu\n",
              m_id, m_gids_native_dram_reqs.size(), m_id,
              m_gids_native_dram_queue_max, m_id,
              m_gids_native_dram_issue_rejections, m_id,
              m_gids_native_dram_capacity_rejections);
    }
  }
}

memory_sub_partition::memory_sub_partition(
    unsigned sub_partition_id, const memory_config *config,
    class memory_stats_t *stats, class gpgpu_sim *gpu,
    std::vector<LatencyQueue<mem_fetch *>> &request_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &request_1_to_0,
    std::vector<LatencyQueue<mem_fetch *>> &reply_0_to_1,
    std::vector<LatencyQueue<mem_fetch *>> &reply_1_to_0) {
  m_id = sub_partition_id;
  m_config = config;
  m_stats = stats;
  m_gpu = gpu;
  m_memcpy_cycle_offset = 0;
  m_L2cache = NULL;
  m_chiplet_id = sub_partition_id / config->m_n_sub_partition_per_chiplet;
  uint32_t local_sub_partition_id =
      sub_partition_id % config->m_n_sub_partition_per_chiplet;
  m_chiplet_icnt.init(m_chiplet_id, local_sub_partition_id, request_0_to_1,
                      request_1_to_0, reply_0_to_1, reply_1_to_0);

  if (gpu->getShaderCoreConfig()->n_chiplet == 1) {
    m_chiplet_disabled = true;
  } else {
    m_chiplet_disabled = false;
  }

  assert(m_id < m_config->m_n_mem_sub_partition);

  char L2c_name[32];
  snprintf(L2c_name, 32, "L2_bank_%03d", m_id);
  m_L2interface = new L2interface(this);
  m_chiplet_interface = new Chipletinterface(this);
  m_mf_allocator = new partition_mf_allocator(config);

  if (!m_config->m_L2_config.disabled())
    m_L2cache = new l2_cache(L2c_name, m_config->m_L2_config, -1, -1,
                             m_L2interface, m_chiplet_interface, m_mf_allocator,
                             IN_PARTITION_L2_MISS_QUEUE, gpu, L2_GPU_CACHE,
                             m_id, m_chiplet_id, stats);

  unsigned int icnt_L2;
  unsigned int L2_dram;
  unsigned int dram_L2;
  unsigned int L2_icnt;
  sscanf(m_config->gpgpu_L2_queue_config, "%u:%u:%u:%u", &icnt_L2, &L2_dram,
         &dram_L2, &L2_icnt);
  m_icnt_L2_queue = new fifo_pipeline<mem_fetch>("icnt-to-L2", 0, icnt_L2);
  m_L2_dram_queue = new fifo_pipeline<mem_fetch>("L2-to-dram", 0, L2_dram);
  m_dram_L2_queue = new fifo_pipeline<mem_fetch>("dram-to-L2", 0, dram_L2);
  m_L2_icnt_queue = new fifo_pipeline<mem_fetch>("L2-to-icnt", 0, L2_icnt);
  wb_addr = -1;

  if (m_config->l2_far_latency && m_config->l2_numa_copies)
    m_numa_copies.init(m_config->l2_numa_copy_lines
                           ? m_config->l2_numa_copy_lines * 2
                       : m_config->m_L2_config.disabled()
                           ? 4096
                           : m_config->m_L2_config.get_num_lines() *
                                 (m_config->m_L2_config.get_line_sz() / 64),
                       16);

  // Initialize the LRC if enabled
  if (m_config->lrc_enabled) {
    m_lrc = new L2RequestCoalescer(m_config->lrc_max_entries,
                                   m_config->lrc_max_merged);
  } else {
    m_lrc = nullptr;
  }
}

memory_sub_partition::~memory_sub_partition() {
  delete m_lrc;
  delete m_icnt_L2_queue;
  delete m_L2_dram_queue;
  delete m_dram_L2_queue;
  delete m_L2_icnt_queue;
  delete m_L2cache;
  delete m_L2interface;
}

void memory_sub_partition::force_l2_tag_update(
    new_addr_type addr, unsigned time, mem_access_sector_mask_t mask) {
  // A no-L2 experiment has no tags to warm.  Accel-Sim 2.0's H100 config
  // enables performance-mode memcpy by default, so this guard is required
  // when a GIDS experiment deliberately overrides dl2 to "none".
  if (m_config->m_L2_config.disabled() || m_L2cache == NULL) return;
  m_L2cache->force_tag_access(addr, m_memcpy_cycle_offset + time, mask);
  m_memcpy_cycle_offset += 1;
}

void memory_sub_partition::reply(mem_fetch *mf, unsigned long long cycle) {
  // an atomic, or a load of a line its atomic unit keeps (-gpgpu_atomic_*)
  if (mf->atomic_ready() > cycle) {
    m_atomic_held.push(held_atomic_t(mf->atomic_ready(), m_atomic_held_seq++, mf));
    return;
  }
  m_L2_icnt_queue->push(mf);
}

void memory_sub_partition::cache_cycle(unsigned cycle) {
  // atomic replies whose unit has performed them (-gpgpu_atomic_units)
  while (!m_atomic_held.empty() &&
         std::get<0>(m_atomic_held.top()) <= cycle && !m_L2_icnt_queue->full()) {
    m_L2_icnt_queue->push(std::get<2>(m_atomic_held.top()));
    m_atomic_held.pop();
    m_gpu->m_atomic_unit_released++;
  }
  // L2 fill responses
  if (!m_config->m_L2_config.disabled()) {
    if (m_L2cache->access_ready() && !m_L2_icnt_queue->full()) {
      mem_fetch *mf = m_L2cache->next_access();
      if (mf->get_access_type() !=
          L2_WR_ALLOC_R) {  // Don't pass write allocate read request back to
                            // upper level cache
        mf->set_reply();
        mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                       m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        reply(mf, cycle);
      } else {
        if (m_config->m_L2_config.m_write_alloc_policy == FETCH_ON_WRITE) {
          mem_fetch *original_wr_mf = mf->get_original_wr_mf();
          assert(original_wr_mf);
          original_wr_mf->set_reply();
          original_wr_mf->set_status(
              IN_PARTITION_L2_TO_ICNT_QUEUE,
              m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
          m_L2_icnt_queue->push(original_wr_mf);
        }
        m_request_tracker.erase(mf);
        delete mf;
      }
    }
  }

  // DRAM to L2 (texture) and icnt (not texture)
  if (!m_dram_L2_queue->empty()) {
    mem_fetch *mf = m_dram_L2_queue->top();
    bool gids_pre_l2_return =
        mf->is_gids_pre_l2_direct() ||
        (mf->get_original_mf() &&
         mf->get_original_mf()->is_gids_pre_l2_direct());
    if (!gids_pre_l2_return && !m_config->m_L2_config.disabled() &&
        m_L2cache->waiting_for_fill(mf)) {
      if (m_L2cache->fill_port_free()) {
        mf->set_status(IN_PARTITION_L2_FILL_QUEUE,
                       m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        m_L2cache->fill(mf, m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                                m_memcpy_cycle_offset);
        m_dram_L2_queue->pop();
      }
    } else if (!m_L2_icnt_queue->full()) {
      if (mf->is_write() && mf->get_type() == WRITE_ACK)
        mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                       m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_L2_icnt_queue->push(mf);
      m_dram_L2_queue->pop();
    }
  }

  // prior L2 misses inserted into m_L2_dram_queue here
  if (!m_config->m_L2_config.disabled()) m_L2cache->cycle();

  // new L2 texture accesses and/or non-texture accesses
  mem_fetch *mf = nullptr;

  // Alternate priority each call to balance latency
  bool prioritize_chiplet = (cycle % 2 == 0);
  bool from_icnt = false;

  if (prioritize_chiplet) {
    mf = get_chiplet_req();
    if (!mf && !m_icnt_L2_queue->empty()) {
      mf = m_icnt_L2_queue->top();
      from_icnt = true;
    }
  } else {
    if (!m_icnt_L2_queue->empty()) {
      mf = m_icnt_L2_queue->top();
      from_icnt = true;
    }
    if (!mf) mf = get_chiplet_req();
  }

  if (mf) {
    const bool gids_l2_bypass = mf->get_type() != WRITE_FORWARD &&
                                m_gids_partition &&
                                m_gids_partition->gids_l2_bypass(mf);
    if (mf->get_type() == WRITE_FORWARD) {
      // pseudo-coherence update from other chiplet, directly update L2 tag.
      assert(mf->is_write());
      assert(from_icnt == false);  // can only come from chiplet
      new_addr_type addr = mf->get_addr();
      mem_access_sector_mask_t sector_mask = mf->get_access_sector_mask();
      force_l2_tag_update(addr, cycle, sector_mask);
      m_chiplet_icnt.from_peer_request()->pop();
      delete mf;
    } else if (!gids_l2_bypass && !m_config->m_L2_config.disabled() &&
               ((m_config->m_L2_texure_only && mf->istexture()) ||
                (!m_config->m_L2_texure_only))) {
      // L2 is enabled and access is for L2
      bool output_full = m_L2_icnt_queue->full();
      bool port_free = m_L2cache->data_port_free();
      // -gpgpu_atomic_units: an SM's atomic waits at the queue head while its
      // unit has a full queue of work (back-pressure)
      if (m_config->atomic_units && mf->isatomic() && mf->get_inst_ptr() &&
          mf->get_gids_memory_origin() == GIDS_ORIGIN_NONE &&
          !m_gpu->atomic_unit_room(mf, cycle))
        port_free = false;
      // can only accept write if request queue has space for write forward
      bool interchip_free =
          !mf->is_write() || !m_chiplet_icnt.to_peer_request()->full();
      if (!interchip_free) {
        ++m_stats->chiplet_write_fail[m_id];
      }
      if (!output_full && port_free && interchip_free) {
        bool accepted = false;
        std::list<cache_event> events;
        enum cache_request_status status =
            m_L2cache->access(mf->get_addr(), mf,
                              m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle +
                                  m_memcpy_cycle_offset,
                              events);
        if (mf->is_gids_native_replay() && status != RESERVATION_FAIL)
          mf->record_gids_native_replay_l2_access(status == HIT);
        if (m_config->atomic_units && status != RESERVATION_FAIL &&
            mf->isatomic() && mf->get_inst_ptr() &&
            mf->get_gids_memory_origin() == GIDS_ORIGIN_NONE)
          mf->set_atomic_ready(
              std::max(mf->atomic_ready(), m_gpu->atomic_unit_done(mf, cycle)));
        else if (m_config->atomic_units && m_config->atomic_cost_load > 0 &&
                 status == HIT && !mf->isatomic() && !mf->is_write() &&
                 mf->get_access_type() == GLOBAL_ACC_R && mf->get_inst_ptr() &&
                 mf->get_gids_memory_origin() == GIDS_ORIGIN_NONE)
          mf->set_atomic_ready(
              std::max(mf->atomic_ready(), m_gpu->atomic_unit_load(mf, cycle)));
        if (mf->is_vm_pte() && status != RESERVATION_FAIL)
          mf->record_vm_pte_l2_access(status == HIT);
        bool write_sent = was_write_sent(events);
        bool read_sent = was_read_sent(events);
        MEM_SUBPART_DPRINTF("Probing L2 cache Address=%llx, status=%u\n",
                            mf->get_addr(), status);

        if (status == HIT) {
          if (!write_sent) {
            // L2 cache replies
            assert(!read_sent);
            if (mf->get_access_type() == L1_WRBK_ACC) {
              m_request_tracker.erase(mf);
              delete mf;
            } else {
              mf->set_reply();
              mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                             m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
              reply(mf, cycle);
            }
            accepted = true;
          } else {
            assert(write_sent);
            accepted = true;
          }
        } else if (status != RESERVATION_FAIL) {
          if (!m_chiplet_disabled && mf->is_write()) {
            forward_write_to_peer_chiplet(mf);
          }
          if (mf->is_write() &&
              (m_config->m_L2_config.m_write_alloc_policy == FETCH_ON_WRITE ||
               m_config->m_L2_config.m_write_alloc_policy ==
                   LAZY_FETCH_ON_READ) &&
              !was_writeallocate_sent(events)) {
            if (mf->get_access_type() == L1_WRBK_ACC) {
              m_request_tracker.erase(mf);
              delete mf;
            } else if (m_config->m_L2_config.get_write_policy() == WRITE_BACK) {
              mf->set_reply();
              mf->set_status(IN_PARTITION_L2_TO_ICNT_QUEUE,
                             m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
              m_L2_icnt_queue->push(mf);
            }
          }
          // L2 cache accepted request
          accepted = true;
        } else {
          assert(!write_sent);
          assert(!read_sent);
          // L2 cache lock-up: will try again next cycle
        }
        if (accepted) {
          if (from_icnt) {
            m_icnt_L2_queue->pop();
          } else {
            m_chiplet_icnt.from_peer_request()->pop();
          }
        }
      }
    } else if (!m_L2_dram_queue->full()) {
      // L2 is disabled, non-texture access to texture-only L2, or a GIDS
      // storage access under l2_miss (memory_partition_unit::gids_l2_bypass)
      mf->set_status(IN_PARTITION_L2_TO_DRAM_QUEUE,
                     m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
      m_L2_dram_queue->push(mf);
      if (gids_l2_bypass) ++m_gids_l2_bypass_requests;
      if (from_icnt) {
        m_icnt_L2_queue->pop();
      } else {
        m_chiplet_icnt.from_peer_request()->pop();
      }
    }
  }

  // ROP delay queue
  if (!m_rop.empty() && (cycle >= m_rop.front().ready_cycle) &&
      !m_icnt_L2_queue->full()) {
    mem_fetch *mf = m_rop.front().req;
    m_rop.pop();
    m_icnt_L2_queue->push(mf);
    mf->set_status(IN_PARTITION_ICNT_TO_L2_QUEUE,
                   m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
  }
}

bool memory_sub_partition::full() const { return m_icnt_L2_queue->full(); }

bool memory_sub_partition::lrc_full() const {
  return m_lrc != nullptr && m_lrc->full();
}

bool memory_sub_partition::full(unsigned size) const {
  return m_icnt_L2_queue->is_avilable_size(size);
}

bool memory_sub_partition::lrc_full(unsigned size) const {
  return m_lrc != nullptr && m_lrc->full(size);
}

bool memory_sub_partition::L2_dram_queue_empty() const {
  return m_L2_dram_queue->empty();
}

class mem_fetch *memory_sub_partition::L2_dram_queue_top() const {
  return m_L2_dram_queue->top();
}

void memory_sub_partition::L2_dram_queue_pop() { m_L2_dram_queue->pop(); }

bool memory_sub_partition::dram_L2_queue_full() const {
  return m_dram_L2_queue->full();
}

void memory_sub_partition::dram_L2_queue_push(class mem_fetch *mf) {
  m_dram_L2_queue->push(mf);
}

void memory_sub_partition::print_cache_stat(unsigned &accesses,
                                            unsigned &misses) const {
  FILE *fp = stdout;
  if (!m_config->m_L2_config.disabled()) m_L2cache->print(fp, accesses, misses);
}

void memory_sub_partition::print(FILE *fp) const {
  if (!m_request_tracker.empty()) {
    fprintf(fp, "Memory Sub Parition %u: pending memory requests:\n", m_id);
    for (auto r = m_request_tracker.begin(); r != m_request_tracker.end();
         ++r) {
      mem_fetch *mf = *r;
      if (mf)
        mf->print(fp);
      else
        fprintf(fp, " <NULL mem_fetch?>\n");
    }
  }
  if (!m_config->m_L2_config.disabled()) m_L2cache->display_state(fp);
}

void memory_stats_t::visualizer_print(gzFile visualizer_file) {
  gzprintf(visualizer_file, "Ltwowritemiss: %d\n", L2_write_miss);
  gzprintf(visualizer_file, "Ltwowritehit: %d\n", L2_write_hit);
  gzprintf(visualizer_file, "Ltworeadmiss: %d\n", L2_read_miss);
  gzprintf(visualizer_file, "Ltworeadhit: %d\n", L2_read_hit);
  clear_L2_stats_pw();

  if (num_mfs)
    gzprintf(visualizer_file, "averagemflatency: %lld\n",
             mf_total_lat / num_mfs);
}

void memory_stats_t::clear_L2_stats_pw() {
  L2_write_miss = 0;
  L2_write_hit = 0;
  L2_read_miss = 0;
  L2_read_hit = 0;
}

void gpgpu_sim::print_dram_stats(FILE *fout) const {
  unsigned cmd = 0;
  unsigned activity = 0;
  unsigned nop = 0;
  unsigned act = 0;
  unsigned pre = 0;
  unsigned rd = 0;
  unsigned wr = 0;
  unsigned wr_WB = 0;
  unsigned req = 0;
  unsigned tot_cmd = 0;
  unsigned tot_nop = 0;
  unsigned tot_act = 0;
  unsigned tot_pre = 0;
  unsigned tot_rd = 0;
  unsigned tot_wr = 0;
  unsigned tot_req = 0;

  for (unsigned i = 0; i < m_memory_config->m_n_mem; i++) {
    m_memory_partition_unit[i]->set_dram_power_stats(cmd, activity, nop, act,
                                                     pre, rd, wr, wr_WB, req);
    tot_cmd += cmd;
    tot_nop += nop;
    tot_act += act;
    tot_pre += pre;
    tot_rd += rd;
    tot_wr += wr + wr_WB;
    tot_req += req;
  }
  fprintf(fout, "gpgpu_n_dram_reads = %d\n", tot_rd);
  fprintf(fout, "gpgpu_n_dram_writes = %d\n", tot_wr);
  fprintf(fout, "gpgpu_n_dram_activate = %d\n", tot_act);
  fprintf(fout, "gpgpu_n_dram_commands = %d\n", tot_cmd);
  fprintf(fout, "gpgpu_n_dram_noops = %d\n", tot_nop);
  fprintf(fout, "gpgpu_n_dram_precharges = %d\n", tot_pre);
  fprintf(fout, "gpgpu_n_dram_requests = %d\n", tot_req);
}

unsigned memory_sub_partition::flushL2() {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->flush();
  }
  m_numa_copies.clear();
  m_numa_line_busy.clear();
  return 0;  // TODO: write the flushed data to the main memory
}

unsigned memory_sub_partition::invalidateL2() {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->invalidate();
  }
  m_numa_copies.clear();
  m_numa_line_busy.clear();
  return 0;
}

bool memory_sub_partition::invalidate_l2_line(new_addr_type addr) {
  if (m_config->m_L2_config.disabled()) return false;
  return m_L2cache->invalidate_addr(addr);
}

bool memory_sub_partition::gids_l2_line_safe_to_invalidate(new_addr_type addr) {
  if (m_config->m_L2_config.disabled()) return false;
  return m_L2cache->gids_addr_safe_to_invalidate(addr);
}

bool memory_sub_partition::busy() const {
  return !m_request_tracker.empty() || !m_gids_explicit_writebacks.empty();
}

std::vector<mem_fetch *>
memory_sub_partition::breakdown_request_to_sector_requests(mem_fetch *mf) {
  std::vector<mem_fetch *> result;
  mem_access_sector_mask_t sector_mask = mf->get_access_sector_mask();
  // Sector i of the request's 128-byte line starts at the line's base + 32 * i.
  // A request for part of a line carries the address of its first byte (the
  // coalescer moves an upper 64-byte half to line + 64), so adding 32 * i to
  // the request's own address would name the next line's sectors.
  const new_addr_type line =
      mf->get_addr() & ~static_cast<new_addr_type>(MAX_MEMORY_ACCESS_SIZE - 1);
  if (mf->get_data_size() == SECTOR_SIZE &&
      mf->get_access_sector_mask().count() == 1) {
    result.push_back(mf);
  } else if (mf->get_data_size() == MAX_MEMORY_ACCESS_SIZE) {
    // break down every sector
    mem_access_byte_mask_t mask;
    for (unsigned i = 0; i < SECTOR_CHUNCK_SIZE; i++) {
      for (unsigned k = i * SECTOR_SIZE; k < (i + 1) * SECTOR_SIZE; k++) {
        mask.set(k);
      }
      mem_fetch *n_mf = m_mf_allocator->alloc(
          line + SECTOR_SIZE * i, mf->get_access_type(),
          mf->get_access_warp_mask(), mf->get_access_byte_mask() & mask,
          std::bitset<SECTOR_CHUNCK_SIZE>().set(i), SECTOR_SIZE, mf->is_write(),
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, mf->get_wid(),
          mf->get_sid(), mf->get_tpc(), mf, mf->get_streamID());

      result.push_back(n_mf);
    }
    // This is for constant cache
  } else if (mf->get_data_size() == 64 &&
             (mf->get_access_sector_mask().all() ||
              mf->get_access_sector_mask().none())) {
    unsigned start;
    if (mf->get_addr() % MAX_MEMORY_ACCESS_SIZE == 0)
      start = 0;
    else
      start = 2;
    mem_access_byte_mask_t mask;
    for (unsigned i = start; i < start + 2; i++) {
      for (unsigned k = i * SECTOR_SIZE; k < (i + 1) * SECTOR_SIZE; k++) {
        mask.set(k);
      }
      mem_fetch *n_mf = m_mf_allocator->alloc(
          mf->get_addr(), mf->get_access_type(), mf->get_access_warp_mask(),
          mf->get_access_byte_mask() & mask,
          std::bitset<SECTOR_CHUNCK_SIZE>().set(i), SECTOR_SIZE, mf->is_write(),
          m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, mf->get_wid(),
          mf->get_sid(), mf->get_tpc(), mf, mf->get_streamID());

      result.push_back(n_mf);
    }
  } else {
    for (unsigned i = 0; i < SECTOR_CHUNCK_SIZE; i++) {
      if (sector_mask.test(i)) {
        mem_access_byte_mask_t mask;
        for (unsigned k = i * SECTOR_SIZE; k < (i + 1) * SECTOR_SIZE; k++) {
          mask.set(k);
        }
        mem_fetch *n_mf = m_mf_allocator->alloc(
            line + SECTOR_SIZE * i, mf->get_access_type(),
            mf->get_access_warp_mask(), mf->get_access_byte_mask() & mask,
            std::bitset<SECTOR_CHUNCK_SIZE>().set(i), SECTOR_SIZE,
            mf->is_write(), m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle,
            mf->get_wid(), mf->get_sid(), mf->get_tpc(), mf,
            mf->get_streamID());

        result.push_back(n_mf);
      }
    }
  }
  if (result.size() == 0) assert(0 && "no mf sent");
  return result;
}

void memory_sub_partition::push(mem_fetch *m_req, unsigned long long cycle) {
  if (m_req) {
    m_stats->memlatstat_icnt2mem_pop(m_req);
    std::vector<mem_fetch *> reqs;
    if (m_config->m_L2_config.m_cache_type == SECTOR)
      reqs = breakdown_request_to_sector_requests(m_req);
    else
      reqs.push_back(m_req);

    bool numa_turn = false;  // the request's copy turn, taken by one sector
    for (unsigned i = 0; i < reqs.size(); ++i) {
      mem_fetch *req = reqs[i];
      // Here we insert the read request into the LRC queue
      // And we only send request down if a new entry is allocated
      // For write request, it is not coalesced with LRC
      bool allocated = true;
      if (m_lrc && !(req->is_write()) && !req->is_vm_pte()) {
        // insert into LRC queue
        // if new entry is allocated, we need to send request down
        allocated = m_lrc->insert(req->get_addr(), req);
        // Increment LRC stats for ICNT to LRC
        m_stats->add_icnt_to_lrc_sectors(get_id(), req);
      }

      // Either a new entry is allocated in LRC or we disable it
      // either way, this mem_fetch needs to be sent down to L2
      if (allocated) {
        m_request_tracker.insert(req);
        if (req->istexture()) {
          m_icnt_L2_queue->push(req);
          req->set_status(IN_PARTITION_ICNT_TO_L2_QUEUE,
                          m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        } else {
          rop_delay_t r;
          r.req = req;
          r.ready_cycle = cycle + m_config->rop_latency + far_latency(req);
          if (m_config->l2_numa_copy_serialize && m_numa_event != NUMA_NONE)
            numa_copy_hold(req, cycle, r.ready_cycle, numa_turn);
          m_rop.push(r);
          req->set_status(IN_PARTITION_ROP_DELAY,
                          m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle);
        }

        // Increment LRC stats for LRC to L2 if LRC is enabled
        if (m_lrc && !(req->is_write()) && !req->is_vm_pte()) {
          // Increment LRC stats for LRC to L2
          m_stats->add_lrc_to_l2_sectors(get_id(), req);
          // Update the size of the LRC queue
          m_stats->update_lrc_queue_size(get_id(), m_lrc->size());
          // Update the maximum coalescing size for this sub-partition
          // m_stats->update_current_max_coalesced_count(
          //     get_id(), m_lrc->max_coalescing_count());
          // Update the average coalescing size for this sub-partition
          m_stats->update_current_avg_coalesced_count(
              get_id(), m_lrc->avg_coalescing_count());
        }
      }
    }
  }
}

// An SM's access to the L2 half away from it (-gpgpu_l2_far_sms,
// -gpgpu_l2_far_latency). Requests that do not come from an SM (page-table
// reads, the storage backend's own traffic) pay nothing. Without
// -gpgpu_l2_numa_copies every access to the other half's sub-partitions pays.
// With it, a line belongs to the half -gpgpu_l2_numa_home_stride names and the
// other half keeps copies, as an A100 does (DGNA, arXiv 2607.19922; NVIDIA
// patent US 10,915,445; gids/ubench/memory_order/numa_probe.cu on an A100
// 80GB PCIe):
//   weak and .nc loads: from the line's half near; from the other half served
//     by its copy, else across, the fill leaving a copy of the 64-byte half
//     line (L2 hit or DRAM fill alike).
//   strong loads (.cg, .cv, volatile, relaxed, acquire) and the storage
//     backend's control-word reads (BaM's polls): from the other half across,
//     dropping its copy.
//   atomics: across from the other half, or from the line's half when the
//     other half holds a copy; the copy is dropped.
//   stores: from the line's half, drop the other half's copy (across if there
//     was one); from the other half, across, keeping a copy there (updated)
//     but making none.
// Copies are dropped a whole 128-byte line at a time. Writes that come from no
// SM (DMA, CQEs) drop them too.
unsigned memory_sub_partition::far_latency(mem_fetch *mf) {
  m_numa_event = NUMA_NONE;
  if (!m_config->l2_far_latency || mf->is_vm_pte()) return 0;
  const unsigned sid = mf->get_sid();
  const bool from_sm = sid < m_gpu->getShaderCoreConfig()->num_shader();
  const unsigned sectors =
      std::max<unsigned>(1, mf->get_access_sector_mask().count());
  if (!m_config->l2_numa_copies) {
    if (!from_sm) return 0;
    m_numa_stats.sectors += sectors;
    const bool slice_b = m_id >= m_config->m_n_mem_sub_partition / 2;
    if (m_config->l2_side_b(sid) == slice_b) return 0;
    m_numa_stats.crossed += sectors;
    return m_config->l2_far_latency;
  }
  // The 32-byte sector a request names: a sector request may carry its line's
  // address and name the sector in its mask (breakdown_request_to_sector_requests).
  const mem_access_sector_mask_t mask = mf->get_access_sector_mask();
  new_addr_type sector = mf->get_addr() & ~static_cast<new_addr_type>(31);
  for (unsigned i = 0; i < mask.size(); i++)
    if (mask.test(i)) {
      sector = (mf->get_addr() & ~static_cast<new_addr_type>(127)) + 32 * i;
      break;
    }
  const new_addr_type half = sector & ~static_cast<new_addr_type>(63);
  const unsigned si = (sector >> 5) & 3;
  mem_access_sector_mask_t sector_mask, half_mask;
  sector_mask.set(si);
  half_mask.set(si & 2).set((si & 2) | 1);
  const bool atomic = mf->isatomic();
  const bool write = !atomic && mf->is_write();
  if (!from_sm) {
    if (write || atomic) numa_drop_copy(sector);
    return 0;
  }
  const warp_inst_t *inst = mf->get_inst_ptr();
  const bool strong =
      inst && !inst->empty()
          ? inst->cache_op == CACHE_GLOBAL ||
                inst->cache_op == CACHE_VOLATILE || inst->mem_order != MO_WEAK
          : mf->get_gids_memory_origin() == GIDS_ORIGIN_GPU_CONTROL;
  const bool remote = m_config->l2_side_b(sid) !=
                      m_config->l2_home_side_b(mf->get_addr(), m_id);
  // a strong load from the other half fetches its sector alone from DRAM
  mf->set_l2_fill_sector_only(remote && strong && !atomic && !mf->is_write());
  m_numa_stats.sectors += sectors;
  unsigned crossed = sectors;  // what goes over the fabric
  bool cross;
  if (atomic) {
    const bool dropped = numa_drop_copy(sector);
    if (dropped) m_numa_event = NUMA_DROP;
    cross = dropped || remote;
  } else if (write) {
    // a copy on the writer's side stays
    cross = remote || numa_drop_copy(sector);
    if (cross && !remote) m_numa_event = NUMA_DROP;
  } else if (!remote) {
    cross = false;
  } else if (strong) {
    if (numa_drop_copy(sector)) m_numa_event = NUMA_DROP;
    cross = true;
  } else if (m_config->l2_numa_copies == 2
                 ? numa_partner()->numa_copy_present(sector, sector_mask)
                 : m_numa_copies.find(half)) {
    m_numa_stats.copy_hits += sectors;
    m_numa_event = NUMA_COPY_HIT;
    cross = false;
  } else {
    bool evicted = false, made = true;
    if (m_config->l2_numa_copies == 2)
      made = numa_partner()->numa_copy_fill(half, half_mask, evicted);
    else
      evicted = m_numa_copies.insert(half);
    if (evicted) m_numa_stats.copy_evictions++;
    if (made) m_numa_stats.copies_made++;
    m_numa_event = made ? NUMA_FILL : NUMA_COPY_HIT;
    crossed = 2;  // the fill brings the 64-byte half line
    cross = true;
  }
  if (!cross) return 0;
  m_numa_stats.crossed += crossed;
  return m_config->l2_far_latency;
}

// -gpgpu_l2_numa_copy_serialize: a line's copy fills and drops take turns of
// that many cycles at its home, as an A100's far half that reads atomic lines
// with weak loads measures (docs/a100_far_l2_20261026.md). A request that makes
// or drops a copy takes one turn, however many of its sectors do; a weak load
// from the other half that makes a copy or reads one replies once the line's
// turns up to its own are done. A request that drops a copy (an atomic, a
// store, a strong load) pays its far latency only. -gpgpu_l2_numa_copy_turn_mode
// 1 lets the sector requests of one warp instruction share the turn its first
// one took on the line, if no other request took one since; 2 starts a turn
// when its request reaches the L2 (at the earliest), not when its reply would
// be ready.
void memory_sub_partition::numa_copy_hold(mem_fetch *mf,
                                          unsigned long long arrive,
                                          unsigned long long at,
                                          bool &took_turn) {
  const new_addr_type line = mf->get_addr() & ~static_cast<new_addr_type>(127);
  const unsigned mode = m_config->l2_numa_copy_turn_mode;
  const warp_inst_t *inst = mf->get_inst_ptr();
  const unsigned long long owner =
      (mode & 1) && inst && !inst->empty()
          ? (static_cast<unsigned long long>(mf->get_sid() + 1) << 32) |
                inst->get_uid()
          : 0;
  unsigned long long busy = 0;
  if ((m_numa_event == NUMA_FILL || m_numa_event == NUMA_DROP) && !took_turn) {
    numa_line_t &l = m_numa_line_busy[line];
    if (owner && l.owner == owner) {
      m_numa_stats.copy_shared++;  // its instruction's turn
    } else {
      l.busy = std::max(l.busy, (mode & 2) ? arrive : at) +
               m_config->l2_numa_copy_serialize;
      l.owner = owner;
      m_numa_stats.copy_turns++;
    }
    busy = l.busy;
    took_turn = true;
  } else {
    auto it = m_numa_line_busy.find(line);
    if (it != m_numa_line_busy.end()) busy = it->second.busy;
  }
  if (m_numa_event != NUMA_DROP && busy > at) {
    mf->set_atomic_ready(std::max(mf->atomic_ready(), busy));
    m_numa_stats.copy_holds++;
    m_numa_stats.copy_hold_cycles += busy - at;
  }
  if (m_numa_line_busy.size() > m_numa_prune_at) {  // forget finished lines
    for (auto it = m_numa_line_busy.begin(); it != m_numa_line_busy.end();)
      it = it->second.busy <= at ? m_numa_line_busy.erase(it) : std::next(it);
    m_numa_prune_at = std::max<size_t>(4096, 2 * m_numa_line_busy.size());
  }
}

bool memory_sub_partition::numa_drop_copy(new_addr_type addr) {
  const new_addr_type line = addr & ~static_cast<new_addr_type>(127);
  bool dropped;
  if (m_config->l2_numa_copies == 2) {
    dropped = numa_partner()->numa_copy_drop(line);
  } else {
    const bool a = m_numa_copies.erase(line), b = m_numa_copies.erase(line + 64);
    dropped = a || b;
  }
  if (dropped) m_numa_stats.copies_dropped++;
  return dropped;
}

memory_sub_partition *memory_sub_partition::numa_partner() const {
  const unsigned n = m_config->m_n_mem_sub_partition;
  return m_gpu->numa_sub_partition((m_id + n / 2) % n);
}

bool memory_sub_partition::numa_copy_present(new_addr_type addr,
                                             mem_access_sector_mask_t mask) {
  if (m_config->m_L2_config.disabled() || !m_L2cache) return false;
  return m_L2cache->numa_copy_present(addr, mask, m_gpu->global_cycle());
}

bool memory_sub_partition::numa_copy_fill(new_addr_type addr,
                                          mem_access_sector_mask_t mask,
                                          bool &evicted) {
  evicted = false;
  if (m_config->m_L2_config.disabled() || !m_L2cache) return false;
  return m_L2cache->numa_copy_fill(addr, mask, m_gpu->global_cycle(), evicted);
}

bool memory_sub_partition::numa_copy_drop(new_addr_type addr) {
  if (m_config->m_L2_config.disabled() || !m_L2cache) return false;
  return m_L2cache->numa_copy_drop(addr);
}

bool l2_cache::numa_copy_present(new_addr_type addr,
                                 mem_access_sector_mask_t mask,
                                 unsigned long long time) {
  unsigned idx;
  if (m_tag_array->probe(addr, idx, mask, false, true) != HIT) return false;
  m_tag_array->get_block(idx)->set_last_access_time(time, mask);
  return true;
}

bool l2_cache::numa_copy_fill(new_addr_type addr, mem_access_sector_mask_t mask,
                              unsigned long long time, bool &evicted) {
  // one sector at a time, as sector blocks are allocated and filled
  evicted = false;
  bool filled = false;
  for (unsigned i = 0; i < mask.size(); i++) {
    if (!mask.test(i)) continue;
    mem_access_sector_mask_t one;
    one.set(i);
    unsigned idx;
    const enum cache_request_status status =
        m_tag_array->probe(addr, idx, one, false, true);
    if (status == HIT) {
      filled = true;
      continue;
    }
    if (status == HIT_RESERVED || status == RESERVATION_FAIL) break;
    cache_block_t *line = m_tag_array->get_block(idx);
    if (status == MISS && line->is_valid_line()) {
      if (line->is_modified_line()) {
        // the dirty victim goes to its DRAM as any L2 eviction would
        if (!data_port_free() || miss_queue_full(0)) break;
        evicted_block_info dirty;
        dirty.set_info(line->m_block_addr, line->get_modified_size(),
                       line->get_dirty_byte_mask(),
                       line->get_dirty_sector_mask());
        mem_fetch *wb = m_memfetch_creator->alloc(
            dirty.m_block_addr, L2_WRBK_ACC, active_mask_t(), dirty.m_byte_mask,
            dirty.m_sector_mask, dirty.m_modified_size, true,
            m_gpu->global_cycle(), -1, 0, 0, NULL, 0);
        std::list<cache_event> events;
        send_write_request(wb, cache_event(WRITE_BACK_REQUEST_SENT, dirty),
                           time, events);
        m_bandwidth_management.use_data_port(wb, HIT, events);
      }
      evicted = true;
    }
    m_tag_array->fill(addr, time, one, mem_access_byte_mask_t(), false);
    filled = true;
  }
  return filled;
}

void memory_sub_partition::numa_copy_set::init(unsigned lines, unsigned assoc) {
  m_assoc = assoc;
  m_sets = std::max(1u, lines / assoc);
  m_sector.assign(static_cast<size_t>(m_sets) * m_assoc, 0);
  m_used.assign(static_cast<size_t>(m_sets) * m_assoc, 0);
  m_clock = 0;
}

unsigned memory_sub_partition::numa_copy_set::set_of(new_addr_type sector) const {
  const new_addr_type l = sector >> 6;
  return static_cast<unsigned>((l ^ (l >> 11) ^ (l >> 23)) % m_sets);
}

bool memory_sub_partition::numa_copy_set::find(new_addr_type sector) {
  if (!m_sets) return false;
  const size_t base = static_cast<size_t>(set_of(sector)) * m_assoc;
  for (unsigned w = 0; w < m_assoc; w++)
    if (m_used[base + w] && m_sector[base + w] == sector) {
      m_used[base + w] = ++m_clock;
      return true;
    }
  return false;
}

bool memory_sub_partition::numa_copy_set::insert(new_addr_type sector) {
  if (!m_sets) return false;
  const size_t base = static_cast<size_t>(set_of(sector)) * m_assoc;
  size_t victim = base;
  for (unsigned w = 0; w < m_assoc; w++) {
    if (!m_used[base + w]) {
      victim = base + w;
      break;
    }
    if (m_used[base + w] < m_used[victim]) victim = base + w;
  }
  const bool evicted = m_used[victim] != 0;
  m_sector[victim] = sector;
  m_used[victim] = ++m_clock;
  return evicted;
}

bool memory_sub_partition::numa_copy_set::erase(new_addr_type sector) {
  if (!m_sets) return false;
  const size_t base = static_cast<size_t>(set_of(sector)) * m_assoc;
  for (unsigned w = 0; w < m_assoc; w++)
    if (m_used[base + w] && m_sector[base + w] == sector) {
      m_used[base + w] = 0;
      return true;
    }
  return false;
}

void memory_sub_partition::numa_copy_set::clear() {
  std::fill(m_used.begin(), m_used.end(), 0);
}

void memory_sub_partition::push_direct(mem_fetch *m_req,
                                       unsigned long long cycle) {
  assert(m_req);
  assert(!m_icnt_L2_queue->full());
  if (m_config->m_L2_config.m_cache_type == SECTOR) {
    // for debug. remove this after verification
    assert(m_req->get_data_size() ==
           SECTOR_SIZE);  // should be broken down to sector access already
  }
  m_icnt_L2_queue->push(m_req);
  m_req->set_status(IN_PARTITION_ICNT_TO_L2_QUEUE, cycle);
}

mem_fetch *memory_sub_partition::pop() {
  mem_fetch *mf = m_L2_icnt_queue->pop();
  m_request_tracker.erase(mf);
  if (mf && mf->isatomic()) mf->do_atomic();
  if (mf && (mf->get_access_type() == L2_WRBK_ACC ||
             mf->get_access_type() == L1_WRBK_ACC)) {
    delete mf;
    mf = NULL;
  }
  return mf;
}

mem_fetch *memory_sub_partition::top() {
  mem_fetch *mf = m_L2_icnt_queue->top();
  if (mf && (mf->get_access_type() == L2_WRBK_ACC ||
             mf->get_access_type() == L1_WRBK_ACC)) {
    m_L2_icnt_queue->pop();
    m_request_tracker.erase(mf);
    delete mf;
    mf = NULL;
  }
  return mf;
}

void memory_sub_partition::set_done(mem_fetch *mf) {
  if (mf->get_access_type() == L2_WRBK_ACC) {
    const auto line = m_config->m_L2_config.block_addr(mf->get_addr());
    auto pending = m_gids_pending_l2_writeback_lines.find(line);
    assert(pending != m_gids_pending_l2_writeback_lines.end() && pending->second);
    if (--pending->second == 0) m_gids_pending_l2_writeback_lines.erase(pending);
  }
  auto flush = m_gids_explicit_writebacks.find(mf);
  if (flush != m_gids_explicit_writebacks.end()) {
    flush->second->account_native_l2_writeback(mf->get_data_size(), true);
    m_gids_explicit_writebacks.erase(flush);
  }
  m_request_tracker.erase(mf);
}

bool memory_sub_partition::gids_writeback_l2_line(
    new_addr_type addr, unsigned tpc, gids_backend_t *owner) {
  assert(owner && m_L2cache);
  const new_addr_type line = m_config->m_L2_config.block_addr(addr);
  // An earlier capacity eviction may have removed the tag but still be in
  // the native DRAM path. Tag absence alone must never authorize a DMA read.
  if (m_gids_pending_l2_writeback_lines.count(line)) return false;
  if (m_L2cache->gids_queued_writeback(addr)) return false;
  bool ready = false;
  mem_fetch *writeback = m_L2cache->gids_writeback_line(addr, tpc, ready);
  if (writeback) {
    writeback->set_partition(m_id);
    writeback->set_chip(m_id / m_config->m_n_sub_partition_per_memory_channel);
    m_gids_explicit_writebacks.emplace(writeback, owner);
    owner->account_native_l2_writeback(writeback->get_data_size(), false);
  }
  return ready;
}

void memory_sub_partition::accumulate_L2cache_stats(
    class cache_stats &l2_stats) const {
  if (!m_config->m_L2_config.disabled()) {
    l2_stats += m_L2cache->get_stats();
  }
}

void memory_sub_partition::get_L2cache_sub_stats(
    struct cache_sub_stats &css) const {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->get_sub_stats(css);
  }
}

void memory_sub_partition::get_L2cache_sub_stats_pw(
    struct cache_sub_stats_pw &css) const {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->get_sub_stats_pw(css);
  }
}

void memory_sub_partition::clear_L2cache_stats_pw() {
  if (!m_config->m_L2_config.disabled()) {
    m_L2cache->clear_pw();
  }
}

void memory_sub_partition::visualizer_print(gzFile visualizer_file) {
  // Support for L2 AerialVision stats
  // Per-sub-partition stats would be trivial to extend from this
  cache_sub_stats_pw temp_sub_stats;
  get_L2cache_sub_stats_pw(temp_sub_stats);

  m_stats->L2_read_miss += temp_sub_stats.read_misses;
  m_stats->L2_write_miss += temp_sub_stats.write_misses;
  m_stats->L2_read_hit += temp_sub_stats.read_hits;
  m_stats->L2_write_hit += temp_sub_stats.write_hits;

  clear_L2cache_stats_pw();
}

bool L2RequestCoalescer::insert(new_addr_type sector_addr, mem_fetch *mf) {
  // This assumes there are space left in the queue
  // First we search the queue for mergeable entries
  auto entries = m_lrc_queue.equal_range(sector_addr);
  // Then we iterate through existing entries to find mergeable entry
  for (auto it = entries.first; it != entries.second; ++it) {
    if (it->first == sector_addr && it->second.size() < m_max_merged) {
      // Found the sector address in the queue and the entry still have space
      // left to merge
      it->second.push_back(std::make_pair(mf, false));
      m_total_coalesced_count++;
      return false;
    }
  }

  // Now we allocate a new entry
  LRCEntry new_entry;
  new_entry.push_back(std::make_pair(mf, false));
  m_lrc_queue.insert(std::make_pair(sector_addr, new_entry));
  m_total_coalesced_count++;
  assert(m_lrc_queue.size() <= m_max_entries &&
         "LRC queue is full in insert()");
  return true;
}

LRCEntry &L2RequestCoalescer::get_entry(new_addr_type sector_addr,
                                        unsigned uid) {
  auto entries = m_lrc_queue.equal_range(sector_addr);
  for (auto it = entries.first; it != entries.second; ++it) {
    auto &entry = it->second;
    if (entry.front().first->get_request_uid() == uid) {
      return entry;
    }
  }
  assert(false && "No matched entry found");
}

void L2RequestCoalescer::remove_entry(new_addr_type sector_addr, unsigned uid) {
  auto entries = m_lrc_queue.equal_range(sector_addr);
  for (auto it = entries.first; it != entries.second; ++it) {
    if (it->second.front().first->get_request_uid() == uid) {
      m_total_coalesced_count -= it->second.size();
      m_lrc_queue.erase(it);
      return;
    }
  }
  assert(false && "No matched entry found");
}
void L2interface::push(mem_fetch *mf) {
  if (mf->get_access_type() == L2_WRBK_ACC)
    ++m_unit->m_gids_pending_l2_writeback_lines[
        m_unit->m_config->m_L2_config.block_addr(mf->get_addr())];
  mf->set_status(
      IN_PARTITION_L2_TO_DRAM_QUEUE,
      m_unit->m_gpu->gpu_sim_cycle + m_unit->m_gpu->gpu_tot_sim_cycle);
  m_unit->m_L2_dram_queue->push(mf);
}

void Chipletinterface::push(mem_fetch *mf) {
  // Reclassify for separate statistics
  if (mf->get_access_type() == GLOBAL_ACC_R) {
    mf->set_access_type(CHIPLET_ACC_R);
  }
  mf->set_status(
      IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE,
      m_unit->m_gpu->gpu_sim_cycle + m_unit->m_gpu->gpu_tot_sim_cycle);
  m_unit->m_chiplet_icnt.to_peer_request()->push(mf);
  ++m_unit->m_stats->interchip_read_requests;
}

// The l2 cache access function calls the base data_cache access
// implementation.  When the L2 needs to diverge from L1, L2 specific
// changes should be made here.
enum cache_request_status l2_cache::access(new_addr_type addr, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events) {
  return data_cache::access(addr, mf, time, events);
}

mem_fetch *l2_cache::gids_writeback_line(new_addr_type addr, unsigned tpc,
                                      bool &ready) {
  ready = false;
  if (gids_line_has_mshr(addr)) return NULL;
  evicted_block_info dirty;
  if (!m_tag_array->gids_writeback_info(addr, dirty)) return NULL;
  if (!dirty.m_modified_size) {
    m_tag_array->invalidate_addr(addr);
    ready = true;
    return NULL;
  }
  if (!data_port_free() || miss_queue_full(0)) return NULL;
  const unsigned long long cycle = m_gpu->global_cycle();
  mem_fetch *wb = m_memfetch_creator->alloc(
      dirty.m_block_addr, L2_WRBK_ACC, active_mask_t(), dirty.m_byte_mask,
      dirty.m_sector_mask, dirty.m_modified_size, true, cycle, -1, 0, tpc,
      NULL, 0);
  wb->set_gids_memory_origin(GIDS_ORIGIN_GPU_REPLAY);
  std::list<cache_event> events;
  send_write_request(wb, cache_event(WRITE_BACK_REQUEST_SENT, dirty), cycle, events);
  // Read actual modified sectors through the native L2 data port. Normal
  // lower queues, arbitration credits, DRAM timing and set_done retire it.
  m_bandwidth_management.use_data_port(wb, HIT, events);
  m_tag_array->invalidate_addr(addr);
  return wb;  // queued is not ready: wait until DRAM has completed the write
}

void l2_cache::cycle() {
  if (!m_miss_queue.empty()) {
    mem_fetch *mf = m_miss_queue.front();
    uint32_t chiplet_idx = mf->get_dest_chiplet();
    if (chiplet_idx == m_chiplet_id || mf->get_type() == WRITE_REQUEST) {
      // This request belongs to the same chiplet, send it to DRAM
      // for writes, a seperate WRITE_FORWARD is generated
      // always write to local
      if (!m_memport->full(mf->size(), mf->get_is_write())) {
        m_miss_queue.pop_front();
        m_memport->push(mf);
      } else {
        ++m_mem_stats->L2_dram_queue_full[m_sub_partition_id];
      }
    } else {
      // This request belongs to a different chiplet, send it to the chiplet
      // interface
      if (!m_chiplet_port->full(mf->size(), mf->get_is_write())) {
        m_miss_queue.pop_front();
        unsigned sub_partition_per_chiplet =
            m_gpu->getMemoryConfig()->m_n_sub_partition_per_chiplet;
        unsigned peer_l2 = m_sub_partition_id % sub_partition_per_chiplet +
                           (chiplet_idx * sub_partition_per_chiplet);
        mf->set_partition(peer_l2);
        mf->set_chip(
            peer_l2 /
            m_gpu->getMemoryConfig()->m_n_sub_partition_per_memory_channel);
        m_chiplet_port->push(mf);
      } else {
        ++m_mem_stats->chiplet_queue_full[m_sub_partition_id];
      }
    }
  }
  bool data_port_busy = !m_bandwidth_management.data_port_free();
  bool fill_port_busy = !m_bandwidth_management.fill_port_free();
  m_stats.sample_cache_port_utility(data_port_busy, fill_port_busy);
  m_bandwidth_management.replenish_port_bandwidth();
}
mem_fetch *memory_sub_partition::get_chiplet_req() const {
  if (!m_chiplet_icnt.from_peer_request()->front_ready()) {
    return nullptr;
  }

  mem_fetch *mf = m_chiplet_icnt.from_peer_request()->front().data;
  assert(mf->get_type() == READ_REQUEST || mf->get_type() == WRITE_FORWARD);
  assert(mf->get_dest_chiplet() == m_chiplet_id);
  return mf;
}
bool memory_sub_partition::push_chiplet_reply(mem_fetch *mf) {
  // note that here is still request queue
  // request is for sending, reply is for receiving
  if (m_chiplet_icnt.to_peer_reply()->full()) {
    return false;
  }
  m_chiplet_icnt.to_peer_reply()->push(mf);
  return true;
}
bool memory_sub_partition::handle_chiplet_reply() {
  if (!m_chiplet_icnt.from_peer_reply()->front_ready()) {
    return false;
  }
  if (m_dram_L2_queue->full()) {
    return false;
  }

  mem_fetch *mf = m_chiplet_icnt.from_peer_reply()->front().data;
  assert(mf->get_type() == READ_REPLY);
  assert(mf->get_src_chiplet() == m_chiplet_id);
  m_request_tracker.erase(mf);
  m_chiplet_icnt.from_peer_reply()->pop();
  m_dram_L2_queue->push(mf);
  return true;
}

void memory_sub_partition::forward_write_to_peer_chiplet(mem_fetch *mf) {
  uint64_t cycle = m_gpu->global_cycle();
  mem_fetch *new_mf = new mem_fetch(
      mf->get_mem_access(), NULL, mf->get_streamID(), mf->get_data_size(),
      mf->get_wid(), mf->get_sid(), mf->get_tpc(), m_config, cycle, mf);
  // Reclassify for separate statistics
  if (new_mf->get_access_type() == GLOBAL_ACC_W) {
    new_mf->set_access_type(CHIPLET_ACC_W);
  }

  // Assuming 2 chiplets, flip it
  assert(m_gpu->getShaderCoreConfig()->n_chiplet <= 2);
  uint32_t peer_chiplet_id = m_chiplet_id ^ 1;
  new_mf->set_write_interchip(peer_chiplet_id);
  new_mf->set_status(IN_PARTITION_L2_TO_CHIPLET_REQUEST_QUEUE, cycle);
  if (m_chiplet_icnt.to_peer_request()->full()) {
    delete new_mf;
    return;
  }
  m_chiplet_icnt.to_peer_request()->push(new_mf);
  ++m_stats->interchip_write_requests;
}


// ---- GIDS_STALL_DUMP_CYCLES diagnostics (gpgpu_sim::gids_stall_watch) ----
static bool gids_credit_tracking() {
  static const bool on = getenv("GIDS_STALL_DUMP_CYCLES") || getenv("GIDS_STALL_DUMP_AT");
  return on;
}

void memory_partition_unit::gids_credit_borrowed(const mem_fetch *mf, int spid, unsigned site) {
  if (!gids_credit_tracking()) return;
  ++m_gids_credit_borrows[site];
  gids_credit_rec_t rec;
  rec.site = site;
  rec.access = (int)mf->get_access_type();
  rec.type = (int)mf->get_type();
  rec.is_write = mf->get_is_write();
  rec.native = mf->is_gids_native_replay();
  rec.pre_l2 = mf->is_gids_pre_l2_direct();
  rec.addr = mf->get_addr();
  rec.cycle = m_gpu->global_cycle();
  rec.spid = (unsigned)spid;
  rec.tpc = mf->get_tpc();
  auto found = m_gids_credit_holders.find(mf);
  if (found != m_gids_credit_holders.end()) {
    // The previous holder at this address was freed without returning.
    ++m_gids_credit_overwrites;
    m_gids_credit_lost.push_back(found->second);
    if (m_gids_credit_lost.size() > 16) m_gids_credit_lost.pop_front();
    found->second = rec;
  } else {
    m_gids_credit_holders[mf] = rec;
  }
}

void memory_partition_unit::gids_credit_returned(const mem_fetch *mf, int spid, unsigned site) {
  if (!gids_credit_tracking()) return;
  (void)spid;
  ++m_gids_credit_returns[site];
  if (!m_gids_credit_holders.erase(mf)) ++m_gids_credit_unknown_returns[site];
}

void memory_partition_unit::gids_credit_dropped(const mem_fetch *mf, unsigned site) {
  if (!gids_credit_tracking()) return;
  (void)site;
  auto found = m_gids_credit_holders.find(mf);
  if (found == m_gids_credit_holders.end()) return;
  ++m_gids_credit_drops;
  m_gids_credit_lost.push_back(found->second);
  if (m_gids_credit_lost.size() > 16) m_gids_credit_lost.pop_front();
  m_gids_credit_holders.erase(found);
}

void memory_partition_unit::gids_credit_dump(FILE *fp, unsigned long long now) const {
  const unsigned subs = m_config->m_n_sub_partition_per_memory_channel;
  fprintf(fp, "GIDS_STALL partition %u credits private=[", m_id);
  for (unsigned s = 0; s < subs; ++s)
    fprintf(fp, "%s%d", s ? " " : "", m_arbitration_metadata.private_credit(s));
  fprintf(fp, "] shared=%d/%d can_issue=[", m_arbitration_metadata.shared_credit(),
          m_arbitration_metadata.shared_credit_limit());
  for (unsigned s = 0; s < subs; ++s)
    fprintf(fp, "%s%d", s ? " " : "",
            (int)(m_arbitration_metadata.has_credits(s) && !m_sub_partition[s]->dram_L2_queue_full()));
  fprintf(fp, "] borrows{backend=%llu dram=%llu} returns{backend=%llu dram=%llu setdone=%llu} "
              "unknown_returns{backend=%llu dram=%llu setdone=%llu} overwrites=%llu drops=%llu holders=%zu"
              " dram_pending=%u dram_returnq=%u backend_pushes=%llu control_l2_window_writebacks=%llu\n",
          m_gids_credit_borrows[0], m_gids_credit_borrows[1], m_gids_credit_returns[0],
          m_gids_credit_returns[1], m_gids_credit_returns[2], m_gids_credit_unknown_returns[0],
          m_gids_credit_unknown_returns[1], m_gids_credit_unknown_returns[2], m_gids_credit_overwrites,
          m_gids_credit_drops, m_gids_credit_holders.size(), m_dram->que_length(),
          m_dram->gids_stall_returnq_length(), m_gids_backend_pushes,
          m_gids_native_control_l2_window_writebacks);
  // Holders grouped by (site, access type, type, write, native, pre_l2).
  std::map<std::string, std::pair<unsigned, unsigned long long> > groups;
  std::vector<const gids_credit_rec_t *> recs;
  for (auto it = m_gids_credit_holders.begin(); it != m_gids_credit_holders.end(); ++it) {
    const gids_credit_rec_t &r = it->second;
    char key[96];
    snprintf(key, sizeof(key), "site%u/acc%d/type%d/w%d/n%d/p%d", r.site, r.access, r.type,
             (int)r.is_write, (int)r.native, (int)r.pre_l2);
    std::pair<unsigned, unsigned long long> &g = groups[key];
    g.first++;
    g.second = std::max(g.second, now - r.cycle);
    recs.push_back(&r);
  }
  fprintf(fp, "GIDS_STALL partition %u credit_holders", m_id);
  for (auto it = groups.begin(); it != groups.end(); ++it)
    fprintf(fp, " %s=%u(max_age=%llu)", it->first.c_str(), it->second.first, it->second.second);
  fprintf(fp, "\n");
  const size_t shown = std::min<size_t>(4, recs.size());
  std::partial_sort(recs.begin(), recs.begin() + shown, recs.end(),
                    [](const gids_credit_rec_t *a, const gids_credit_rec_t *b) { return a->cycle < b->cycle; });
  for (size_t i = 0; i < shown; ++i)
    fprintf(fp, "GIDS_STALL partition %u credit_oldest site=%u acc=%d type=%d w=%d n=%d p=%d addr=0x%llx spid=%u tpc=%u age=%llu\n",
            m_id, recs[i]->site, recs[i]->access, recs[i]->type, (int)recs[i]->is_write,
            (int)recs[i]->native, (int)recs[i]->pre_l2, recs[i]->addr, recs[i]->spid, recs[i]->tpc,
            now - recs[i]->cycle);
  for (size_t i = 0; i < m_gids_credit_lost.size(); ++i) {
    const gids_credit_rec_t &r = m_gids_credit_lost[i];
    fprintf(fp, "GIDS_STALL partition %u credit_lost site=%u acc=%d type=%d w=%d n=%d p=%d addr=0x%llx spid=%u tpc=%u borrowed_at=%llu\n",
            m_id, r.site, r.access, r.type, (int)r.is_write, (int)r.native, (int)r.pre_l2, r.addr,
            r.spid, r.tpc, r.cycle);
  }
}
void memory_partition_unit::gids_stall_totals(unsigned long long *done,
                                              unsigned long long *inflight) const {
  if (m_gids_backend) m_gids_backend->stall_totals(done, inflight);
}

void memory_partition_unit::dump_gids_stall(FILE *fp, unsigned long long now) {
  const unsigned capacity = std::max(1U, m_config->m_L2_config.get_mshr_entries()) *
                            m_config->m_n_sub_partition_per_memory_channel;
  std::map<std::string, std::pair<unsigned, unsigned long long> > hist;
  unsigned control = 0, replay = 0;
  for (auto it = m_gids_native_replay_reqs.begin(); it != m_gids_native_replay_reqs.end(); ++it) {
    const mem_fetch *mf = it->first;
    (it->second.control_event ? control : replay)++;
    std::string key = std::string(it->second.control_event ? "C:" : "R:") +
                      mem_fetch::status_name(mf->get_status());
    std::pair<unsigned, unsigned long long> &h = hist[key];
    h.first++;
    h.second = std::max(h.second, now - mf->get_status_change());
  }
  fprintf(fp, "GIDS_STALL partition %u native_table %zu/%u control %u replay %u admission_rejections %llu starvation{holds=%llu admits=%llu} |",
          m_id, m_gids_native_replay_reqs.size(), capacity, control, replay,
          m_gids_native_control_l2_admission_rejections,
          m_gids_native_starvation_holds, m_gids_native_starvation_admits);
  for (auto it = hist.begin(); it != hist.end(); ++it)
    fprintf(fp, " %s=%u(max_age=%llu)", it->first.c_str(), it->second.first, it->second.second);
  fprintf(fp, "\n");
  // The oldest table entries (by creation), with where they are now.
  std::vector<std::pair<unsigned long long, const mem_fetch *> > oldest;
  for (auto it = m_gids_native_replay_reqs.begin(); it != m_gids_native_replay_reqs.end(); ++it)
    oldest.push_back(std::make_pair((unsigned long long)it->first->get_timestamp(), it->first));
  const size_t shown = std::min<size_t>(6, oldest.size());
  std::partial_sort(oldest.begin(), oldest.begin() + shown, oldest.end());
  for (size_t i = 0; i < shown; ++i) {
    const mem_fetch *mf = oldest[i].second;
    fprintf(fp, "GIDS_STALL partition %u oldest %s status=%s status_age=%llu age=%llu addr=0x%llx "
                "spid=%u tpc=%u sid=%u wid=%u type=%d write=%d\n",
            m_id, mf->get_gids_memory_origin() == GIDS_ORIGIN_GPU_CONTROL ? "C" : "R",
            mem_fetch::status_name(mf->get_status()), now - mf->get_status_change(),
            now - oldest[i].first, (unsigned long long)mf->get_addr(), mf->get_sub_partition_id(),
            mf->get_tpc(), mf->get_sid(), mf->get_wid(), (int)mf->get_type(),
            (int)mf->get_is_write());
  }
  fprintf(fp, "GIDS_STALL partition %u dram latency_q=%zu native_dram=%zu full_r=%d full_w=%d returnq_full=%d",
          m_id, m_dram_latency_queue.size(), m_gids_native_dram_reqs.size(),
          (int)m_dram->full(false), (int)m_dram->full(true), (int)m_dram->returnq_full());
  const mem_fetch *dram_top = m_dram->return_queue_top();
  if (dram_top)
    fprintf(fp, " returnq_head{type=%d access=%d spid=%u tpc=%u native_dram=%d status=%s age=%llu}",
            (int)dram_top->get_type(), (int)dram_top->get_access_type(),
            dram_top->get_sub_partition_id(), dram_top->get_tpc(),
            (int)(m_gids_native_dram_reqs.count(const_cast<mem_fetch *>(dram_top)) != 0),
            mem_fetch::status_name(dram_top->get_status()), now - dram_top->get_status_change());
  fprintf(fp, "\n");
  gids_credit_dump(fp, now);
  for (unsigned s = 0; s < m_config->m_n_sub_partition_per_memory_channel; ++s) {
    if (!m_sub_partition[s]->L2_dram_queue_empty()) {
      const mem_fetch *head = m_sub_partition[s]->L2_dram_queue_top();
      fprintf(fp, "GIDS_STALL partition %u sub %u L2_dram_head backend_handles=%d is_write=%d dram_full=%d\n",
              m_id, s, (int)(m_gids_backend && !head->is_gids_native_replay() &&
                             m_gids_backend->handles_request(head) &&
                             !gids_control_l2_writeback(head)),
              (int)head->get_is_write(), (int)m_dram->full(head->get_is_write()));
    }
  }
  if (m_gids_backend) m_gids_backend->dump_gids_stall(fp, now, 8);
  for (unsigned s = 0; s < m_config->m_n_sub_partition_per_memory_channel; ++s)
    m_sub_partition[s]->dump_gids_stall(fp, m_id, s, now);
}

static void gids_stall_queue_head(FILE *fp, const char *name, const mem_fetch *mf,
                                  unsigned long long now) {
  if (!mf) return;
  const char *kind = mf->is_gids_native_replay()
                         ? (mf->get_gids_memory_origin() == GIDS_ORIGIN_GPU_CONTROL ? "ctl" : "rpl")
                         : mf->is_gids_native_replay_parent() ? "parent"
                         : mf->is_gids_pre_l2_direct() ? "pre_l2" : "plain";
  fprintf(fp, " %s_head{%s type=%d access=%d tpc=%u status=%s age=%llu addr=0x%llx}", name, kind,
          (int)mf->get_type(), (int)mf->get_access_type(), mf->get_tpc(),
          mem_fetch::status_name(mf->get_status()), now - mf->get_status_change(),
          (unsigned long long)mf->get_addr());
}

void memory_sub_partition::dump_gids_stall(FILE *fp, unsigned partition, unsigned sub,
                                           unsigned long long now) const {
  fprintf(fp, "GIDS_STALL partition %u sub %u icnt_L2 %u/%u L2_dram %u/%u dram_L2 %u/%u L2_icnt %u/%u",
          partition, sub, m_icnt_L2_queue->get_length(), m_icnt_L2_queue->get_max_len(),
          m_L2_dram_queue->get_length(), m_L2_dram_queue->get_max_len(),
          m_dram_L2_queue->get_length(), m_dram_L2_queue->get_max_len(),
          m_L2_icnt_queue->get_length(), m_L2_icnt_queue->get_max_len());
  fprintf(fp, " rop=%zu tracker=%zu", m_rop.size(), m_request_tracker.size());
  if (!m_config->m_L2_config.disabled())
    fprintf(fp, " mshr=%zu miss_q=%zu access_ready=%d", m_L2cache->gids_stall_mshr_entries(),
            m_L2cache->gids_stall_miss_queue(), (int)m_L2cache->access_ready());
  gids_stall_queue_head(fp, "icnt_L2", m_icnt_L2_queue->top(), now);
  gids_stall_queue_head(fp, "L2_dram", m_L2_dram_queue->top(), now);
  gids_stall_queue_head(fp, "dram_L2", m_dram_L2_queue->top(), now);
  gids_stall_queue_head(fp, "L2_icnt", m_L2_icnt_queue->top(), now);
  fprintf(fp, "\n");
}
