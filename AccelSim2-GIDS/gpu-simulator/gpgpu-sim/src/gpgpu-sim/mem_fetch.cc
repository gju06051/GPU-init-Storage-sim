// Copyright (c) 2009-2011, Tor M. Aamodt
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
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

#include "mem_fetch.h"
#include <cstdint>
#include "gpu-sim.h"
#include "mem_latency_stat.h"
#include "shader.h"
#include "uarch_trace.h"
#include "visualizer.h"

unsigned mem_fetch::sm_next_mf_request_uid = 1;
std::vector<void *> mem_fetch::s_free_list;

void *mem_fetch::operator new(size_t size) {
  if (!s_free_list.empty()) {
    void *ptr = s_free_list.back();
    s_free_list.pop_back();
    return ptr;
  }
  return ::operator new(size);
}

void mem_fetch::operator delete(void *ptr) noexcept {
  s_free_list.push_back(ptr);
}

mem_fetch::mem_fetch(const mem_access_t &access, const warp_inst_t *inst,
                     unsigned long long streamID, unsigned ctrl_size,
                     unsigned wid, unsigned sid, unsigned tpc,
                     const memory_config *config, unsigned long long cycle,
                     mem_fetch *m_original_mf, mem_fetch *m_original_wr_mf)
    : m_access(access)

{
  m_request_uid = sm_next_mf_request_uid++;
  m_access = access;
  if (inst) {
    m_inst = std::make_shared<warp_inst_t>(*inst);
    assert(wid == m_inst->warp_id());
  } else {
    m_inst = std::make_shared<warp_inst_t>();
  }
  m_streamID = streamID;
  m_data_size = access.get_size();
  m_ctrl_size = ctrl_size;
  m_sid = sid;
  m_tpc = tpc;
  m_wid = wid;

  if (!config->is_SST_mode()) {
    // In SST memory model, the SST memory hierarchy is
    // responsible to generate the correct address mapping
    config->m_address_mapping.addrdec_tlx(access.get_addr(), &m_raw_addr, tpc);
    m_partition_addr =
        config->m_address_mapping.partition_address(access.get_addr());
  }
  if (config->n_chiplet > 1) {
    m_dest_chiplet = config->get_dest_chiplet(access.get_addr());
    m_src_chiplet = config->get_src_chiplet(tpc);
  } else {
    m_dest_chiplet = 0;
    m_src_chiplet = 0;
  }
  m_type = m_access.is_write() ? WRITE_REQUEST : READ_REQUEST;
  m_timestamp = cycle;
  m_timestamp2 = 0;
  m_status = MEM_FETCH_INITIALIZED;
  m_status_change = cycle;
  m_mem_config = config;
  icnt_flit_size = config->icnt_flit_size;
  original_mf = m_original_mf;
  original_wr_mf = m_original_wr_mf;
  m_gids_pre_l2_direct = false;
  m_gids_memory_origin = GIDS_ORIGIN_NONE;
  m_gids_native_replay_owner = NULL;
  m_gids_native_replay_parent = false;
  m_gids_native_replay_l2_status = 0;
  m_gids_child_sm = false;
  m_gids_child_l1d = false;
  m_gids_child_via_ldst = false;
  m_gids_backend_request = false;
  m_gids_storage_page_valid = false;
  m_gids_storage_page = 0;
  m_gids_storage_page_offset_valid = false;
  m_gids_storage_page_offset = 0;
  m_gids_shader_resource_context_valid = false;
  m_gids_hw_cta_id = 0;
  m_gids_cta_registers = 0;
  m_gids_cta_shared_bytes = 0;
  m_gids_cache_slot_replay_valid = false;
  m_gids_cache_slot_replay_chunks = 0;
  m_gids_cache_slot_replay_bytes = 0;
  m_gids_cache_slot_replay_last_addr = 0;
  m_vm_state = VM_STATE_NONE;
  m_vm_bypass_l1 = false;
  m_vm_pte_l2_status = 0;
  m_vm_walker = 0;
  m_vm_va = 0;
  m_vm_issue_cycle = 0;
  if (m_original_mf) {
    m_raw_addr.chip = m_original_mf->get_tlx_addr().chip;
    m_raw_addr.sub_partition = m_original_mf->get_tlx_addr().sub_partition;
  }
  if (uarch_trace::g_requests || uarch_trace::g_warps)
    uarch_trace::on_create(this, cycle);
}

mem_fetch::mem_fetch(const mem_access_t &access,
                     std::shared_ptr<warp_inst_t> inst_ptr,
                     unsigned long long streamID, unsigned ctrl_size,
                     unsigned wid, unsigned sid, unsigned tpc,
                     const memory_config *config, unsigned long long cycle,
                     mem_fetch *m_original_mf, mem_fetch *m_original_wr_mf)
    : m_access(access),
      m_inst(inst_ptr ? inst_ptr : std::make_shared<warp_inst_t>()) {
  m_request_uid = sm_next_mf_request_uid++;
  m_access = access;
  if (inst_ptr) {
    assert(wid == m_inst->warp_id());
  }
  m_streamID = streamID;
  m_data_size = access.get_size();
  m_ctrl_size = ctrl_size;
  m_sid = sid;
  m_tpc = tpc;
  m_wid = wid;

  if (!config->is_SST_mode()) {
    config->m_address_mapping.addrdec_tlx(access.get_addr(), &m_raw_addr, tpc);
    m_partition_addr =
        config->m_address_mapping.partition_address(access.get_addr());
  }
  if (config->n_chiplet > 1) {
    m_dest_chiplet = config->get_dest_chiplet(access.get_addr());
    m_src_chiplet = config->get_src_chiplet(tpc);
  } else {
    m_dest_chiplet = 0;
    m_src_chiplet = 0;
  }
  m_type = m_access.is_write() ? WRITE_REQUEST : READ_REQUEST;
  m_timestamp = cycle;
  m_timestamp2 = 0;
  m_status = MEM_FETCH_INITIALIZED;
  m_status_change = cycle;
  m_mem_config = config;
  icnt_flit_size = config->icnt_flit_size;
  original_mf = m_original_mf;
  original_wr_mf = m_original_wr_mf;
  m_gids_pre_l2_direct = false;
  m_gids_memory_origin = GIDS_ORIGIN_NONE;
  m_gids_native_replay_owner = NULL;
  m_gids_native_replay_parent = false;
  m_gids_native_replay_l2_status = 0;
  m_gids_child_sm = false;
  m_gids_child_l1d = false;
  m_gids_child_via_ldst = false;
  m_gids_backend_request = false;
  m_gids_storage_page_valid = false;
  m_gids_storage_page = 0;
  m_gids_storage_page_offset_valid = false;
  m_gids_storage_page_offset = 0;
  m_gids_shader_resource_context_valid = false;
  m_gids_hw_cta_id = 0;
  m_gids_cta_registers = 0;
  m_gids_cta_shared_bytes = 0;
  m_gids_cache_slot_replay_valid = false;
  m_gids_cache_slot_replay_chunks = 0;
  m_gids_cache_slot_replay_bytes = 0;
  m_gids_cache_slot_replay_last_addr = 0;
  m_vm_state = VM_STATE_NONE;
  m_vm_bypass_l1 = false;
  m_vm_pte_l2_status = 0;
  m_vm_walker = 0;
  m_vm_va = 0;
  m_vm_issue_cycle = 0;
  if (m_original_mf) {
    m_raw_addr.chip = m_original_mf->get_tlx_addr().chip;
    m_raw_addr.sub_partition = m_original_mf->get_tlx_addr().sub_partition;
  }
  if (uarch_trace::g_requests || uarch_trace::g_warps)
    uarch_trace::on_create(this, cycle);
}

mem_fetch::~mem_fetch() {
  if (ut_tracked || ut_live) uarch_trace::on_delete(this);
  m_status = MEM_FETCH_DELETED;
}

#define MF_TUP_BEGIN(X) static const char *Status_str[] = {
#define MF_TUP(X) #X
#define MF_TUP_END(X) \
  }                   \
  ;
#include "mem_fetch_status.tup"
const char *mem_fetch::status_name(unsigned status) {
  return status < sizeof(Status_str) / sizeof(Status_str[0]) ? Status_str[status] : "?";
}
#undef MF_TUP_BEGIN
#undef MF_TUP
#undef MF_TUP_END

void mem_fetch::print(FILE *fp, bool print_inst) const {
  // if (this == NULL) { // doenst make sense!
  //   fprintf(fp, " <NULL mem_fetch pointer>\n");
  //   return;
  // }
  fprintf(fp, "  mf: uid=%6u, sid%02u:w%02u, part=%u, ", m_request_uid, m_sid,
          m_wid, m_raw_addr.chip);
  m_access.print(fp);
  if ((unsigned)m_status < NUM_MEM_REQ_STAT)
    fprintf(fp, " status = %s (%llu), ", Status_str[m_status], m_status_change);
  else
    fprintf(fp, " status = %u??? (%llu), ", m_status, m_status_change);
  if (m_inst && !m_inst->empty() && print_inst)
    m_inst->print(fp);
  else
    fprintf(fp, "\n");
}

void mem_fetch::set_status(enum mem_fetch_status status,
                           unsigned long long cycle) {
  if (ut_tracked) uarch_trace::on_status(this, m_status, m_status_change, cycle);
  m_status = status;
  m_status_change = cycle;
}

bool mem_fetch::isatomic() const {
  if (!m_inst || m_inst->empty()) return false;
  return m_inst->isatomic();
}

void mem_fetch::do_atomic() { m_inst->do_atomic(m_access.get_warp_mask()); }

bool mem_fetch::istexture() const {
  if (!m_inst || m_inst->empty()) return false;
  return m_inst->space.get_type() == tex_space;
}

bool mem_fetch::isconst() const {
  if (!m_inst || m_inst->empty()) return false;
  return (m_inst->space.get_type() == const_space) ||
         (m_inst->space.get_type() == param_space_kernel);
}

/// Returns number of flits traversing interconnect. simt_to_mem specifies the
/// direction
unsigned mem_fetch::get_num_flits(bool simt_to_mem) {
  unsigned sz = 0;
  // If atomic, write going to memory, or read coming back from memory, size =
  // ctrl + data. Else, only ctrl
  if (isatomic() || (simt_to_mem && get_is_write()) ||
      !(simt_to_mem || get_is_write()))
    sz = size();
  else
    sz = get_ctrl_size();

  return (sz / icnt_flit_size) + ((sz % icnt_flit_size) ? 1 : 0);
}
void mem_fetch::vm_retarget(new_addr_type pa) {
  // Only LDST-created requests are translated; sector children created later
  // by the L2 inherit the already-physical address of their parent.
  assert(original_mf == NULL && original_wr_mf == NULL);
  m_access.set_addr(pa);
  if (!m_mem_config->is_SST_mode()) {
    m_mem_config->m_address_mapping.addrdec_tlx(pa, &m_raw_addr, m_tpc);
    m_partition_addr = m_mem_config->m_address_mapping.partition_address(pa);
  }
  if (m_mem_config->n_chiplet > 1)
    m_dest_chiplet = m_mem_config->get_dest_chiplet(pa);
  m_vm_state = VM_STATE_TRANSLATED;
}

void mem_fetch::set_write_interchip(uint32_t dest_chiplet) {
  // for now we only have 2 chiplets, so just flip the dest chiplet id
  unsigned n_sub_part_per_chiplet = m_mem_config->m_n_sub_partition_per_chiplet;
  unsigned local_sub_partition =
      m_raw_addr.sub_partition % n_sub_part_per_chiplet;

  m_dest_chiplet = dest_chiplet;
  m_raw_addr.sub_partition =
      dest_chiplet * n_sub_part_per_chiplet + local_sub_partition;
  m_raw_addr.chip = m_raw_addr.sub_partition /
                    m_mem_config->m_n_sub_partition_per_memory_channel;
  m_type = WRITE_FORWARD;
}
