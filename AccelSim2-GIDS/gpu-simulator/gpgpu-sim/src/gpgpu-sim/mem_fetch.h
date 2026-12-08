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

#ifndef MEM_FETCH_H
#define MEM_FETCH_H

#include <bitset>
#include <memory>
#include <vector>
#include "../abstract_hardware_model.h"
#include "addrdec.h"

enum mf_type {
  READ_REQUEST = 0,
  WRITE_REQUEST,
  READ_REPLY,  // send to shader
  WRITE_ACK,
  WRITE_FORWARD,  // write request sent to other chiplet
};

#define MF_TUP_BEGIN(X) enum X {
#define MF_TUP(X) X
#define MF_TUP_END(X) \
  }                   \
  ;
#include "mem_fetch_status.tup"
#undef MF_TUP_BEGIN
#undef MF_TUP
#undef MF_TUP_END

class memory_config;
class memory_partition_unit;
enum gids_memory_origin {
  GIDS_ORIGIN_NONE = 0,
  GIDS_ORIGIN_GPU_CONTROL,
  GIDS_ORIGIN_GPU_REPLAY,
  GIDS_ORIGIN_SSD_DMA,
  GIDS_ORIGIN_DEVICE_CONTROL
};
class mem_fetch {
 public:
  mem_fetch(const mem_access_t &access, const warp_inst_t *inst,
            unsigned long long streamID, unsigned ctrl_size, unsigned wid,
            unsigned sid, unsigned tpc, const memory_config *config,
            unsigned long long cycle, mem_fetch *original_mf = NULL,
            mem_fetch *original_wr_mf = NULL);
  mem_fetch(const mem_access_t &access, std::shared_ptr<warp_inst_t> inst_ptr,
            unsigned long long streamID, unsigned ctrl_size, unsigned wid,
            unsigned sid, unsigned tpc, const memory_config *config,
            unsigned long long cycle, mem_fetch *original_mf = NULL,
            mem_fetch *original_wr_mf = NULL);
  ~mem_fetch();
  // a request is one object (uarch_trace keeps a per-request stage array)
  mem_fetch(const mem_fetch &) = delete;
  mem_fetch &operator=(const mem_fetch &) = delete;

  void set_status(enum mem_fetch_status status, unsigned long long cycle);
  void set_reply() {
    assert(m_access.get_type() != L1_WRBK_ACC &&
           m_access.get_type() != L2_WRBK_ACC);
    if (m_type == READ_REQUEST) {
      assert(!get_is_write());
      m_type = READ_REPLY;
    } else if (m_type == WRITE_REQUEST) {
      assert(get_is_write());
      m_type = WRITE_ACK;
    }
  }
  bool is_read_reply() const { return m_type == READ_REPLY; }
  bool is_write_ack() const { return m_type == WRITE_ACK; }
  bool is_reply() const { return is_read_reply() || is_write_ack(); }
  void do_atomic();

  void print(FILE *fp, bool print_inst = true) const;

  void set_write_interchip(uint32_t dest_chiplet);

  const addrdec_t &get_tlx_addr() const { return m_raw_addr; }
  void set_chip(unsigned chip_id) { m_raw_addr.chip = chip_id; }
  void set_partition(unsigned sub_partition_id) {
    m_raw_addr.sub_partition = sub_partition_id;
  }
  unsigned get_data_size() const { return m_data_size; }
  void set_data_size(unsigned size) { m_data_size = size; }
  unsigned get_ctrl_size() const { return m_ctrl_size; }
  unsigned size() const { return m_data_size + m_ctrl_size; }
  bool is_write() { return m_access.is_write(); }
  void set_addr(new_addr_type addr) { m_access.set_addr(addr); }
  new_addr_type get_addr() const { return m_access.get_addr(); }
  unsigned get_access_size() const { return m_access.get_size(); }
  new_addr_type get_partition_addr() const { return m_partition_addr; }
  unsigned get_sub_partition_id() const { return m_raw_addr.sub_partition; }
  unsigned get_dest_chiplet() const { return m_dest_chiplet; }
  unsigned get_src_chiplet() const { return m_src_chiplet; }
  bool get_is_write() const { return m_access.is_write(); }
  unsigned get_request_uid() const { return m_request_uid; }
  unsigned get_sid() const { return m_sid; }
  unsigned get_tpc() const { return m_tpc; }
  unsigned get_wid() const { return m_wid; }
  bool istexture() const;
  bool isconst() const;
  enum mf_type get_type() const { return m_type; }
  bool isatomic() const;

  void set_return_timestamp(unsigned t) { m_timestamp2 = t; }
  void set_icnt_receive_time(unsigned t) { m_icnt_receive_time = t; }
  unsigned get_timestamp() const { return m_timestamp; }
  unsigned get_return_timestamp() const { return m_timestamp2; }
  unsigned get_icnt_receive_time() const { return m_icnt_receive_time; }
  unsigned long long get_streamID() const { return m_streamID; }

  enum mem_access_type get_access_type() const { return m_access.get_type(); }
  void set_access_type(enum mem_access_type type) { m_access.set_type(type); }
  const active_mask_t &get_access_warp_mask() const {
    return m_access.get_warp_mask();
  }
  mem_access_byte_mask_t get_access_byte_mask() const {
    return m_access.get_byte_mask();
  }
  mem_access_sector_mask_t get_access_sector_mask() const {
    return m_access.get_sector_mask();
  }
  const mem_access_t &get_mem_access() const { return m_access; }

  address_type get_pc() const {
    return (!m_inst || m_inst->empty()) ? -1 : m_inst->pc;
  }
  const warp_inst_t &get_inst() { return *m_inst; }
  // The dynamic uid of the warp instruction this request belongs to; 0 when
  // there is none (L2 write-backs carry an empty instruction).
  unsigned get_inst_uid() const {
    return (!m_inst || m_inst->empty()) ? 0 : m_inst->get_uid();
  }
  const warp_inst_t *get_inst_ptr() const { return m_inst.get(); }
  enum mem_fetch_status get_status() const { return m_status; }
  unsigned long long get_status_change() const { return m_status_change; }
  static const char *status_name(unsigned status);  // GIDS_STALL_DUMP_CYCLES

  const memory_config *get_mem_config() { return m_mem_config; }

  unsigned get_num_flits(bool simt_to_mem);

  mem_fetch *get_original_mf() { return original_mf; }
  mem_fetch *get_original_wr_mf() { return original_wr_mf; }

  // GIDS requests leave the normal cache path before L2 and later return as
  // cache-slot replay traffic.  Keep the storage mapping and replay
  // annotations on the original mem_fetch so Accel-Sim 2.0's chiplet/LRC
  // routing cannot detach the completion from its shader request.
  bool is_gids_pre_l2_direct() const { return m_gids_pre_l2_direct; }
  uint64_t gids_async_token = 0;
  unsigned gids_async_qp = 0;
  gids_memory_origin get_gids_memory_origin() const {
    return m_gids_memory_origin;
  }
  void set_gids_memory_origin(gids_memory_origin origin) {
    m_gids_memory_origin = origin;
  }
  // A replay is a child of the sidecar event, not of the architectural load.
  // It traverses ICNT/L2, but must never release that load's scoreboard entry.
  bool is_gids_native_replay() const {
    return m_gids_native_replay_owner != NULL;
  }
  bool is_gids_native_replay_parent() const {
    return m_gids_native_replay_parent;
  }
  void set_gids_native_replay_parent(bool value) {
    m_gids_native_replay_parent = value;
  }
  memory_partition_unit *get_gids_native_replay_owner() const {
    return m_gids_native_replay_owner;
  }
  void set_gids_native_replay_owner(memory_partition_unit *owner) {
    m_gids_native_replay_owner = owner;
  }
  void record_gids_native_replay_l2_access(bool hit) {
    assert(is_gids_native_replay());
    assert(m_gids_native_replay_l2_status == 0);
    m_gids_native_replay_l2_status = hit ? 1 : 2;
  }
  unsigned get_gids_native_replay_l2_status() const {
    return m_gids_native_replay_l2_status;
  }
  // GIDS_NATIVE_CHILD_PATH: a native replay/control child handed to its
  // requesting SM (sm_tlb or sm_ldst) instead of the cluster's ICNT port.
  // l1d: it takes the L1D path (sm_ldst cache-slot replays); via_ldst: its
  // reply returns through the LDST unit (sm_ldst) rather than being consumed
  // at cluster ejection.
  void set_gids_child_route(bool l1d, bool via_ldst) {
    m_gids_child_sm = true;
    m_gids_child_l1d = l1d;
    m_gids_child_via_ldst = via_ldst;
  }
  bool is_gids_child_sm() const { return m_gids_child_sm; }
  // GIDS_REGION_PLACEMENT=heap: the child's device virtual address (0 when
  // the region is not heap-allocated).  The child is built with its physical
  // address; an SM path looks this VA up in its TLBs like a warp's access.
  void set_gids_child_va(new_addr_type va) { m_gids_child_va = va; }
  new_addr_type gids_child_va() const { return m_gids_child_va; }
  bool gids_child_l1d() const { return m_gids_child_l1d; }
  bool gids_child_via_ldst() const { return m_gids_child_via_ldst; }
  void set_gids_pre_l2_direct(bool value) { m_gids_pre_l2_direct = value; }
  bool is_gids_backend_request() const { return m_gids_backend_request; }
  void set_gids_backend_request(bool value) {
    m_gids_backend_request = value;
  }
  bool has_gids_storage_page() const { return m_gids_storage_page_valid; }
  unsigned long long get_gids_storage_page() const {
    return m_gids_storage_page;
  }
  void set_gids_storage_page(unsigned long long storage_page) {
    m_gids_storage_page = storage_page;
    m_gids_storage_page_valid = true;
  }
  bool has_gids_storage_page_offset() const {
    return m_gids_storage_page_offset_valid;
  }
  unsigned long long get_gids_storage_page_offset() const {
    return m_gids_storage_page_offset;
  }
  void set_gids_storage_page_offset(unsigned long long page_offset) {
    m_gids_storage_page_offset = page_offset;
    m_gids_storage_page_offset_valid = true;
  }
  void set_gids_storage_mapping(unsigned long long storage_page,
                                unsigned long long page_offset) {
    set_gids_storage_page(storage_page);
    set_gids_storage_page_offset(page_offset);
  }
  void clear_gids_storage_page() {
    m_gids_storage_page = 0;
    m_gids_storage_page_valid = false;
    m_gids_storage_page_offset = 0;
    m_gids_storage_page_offset_valid = false;
  }
  void set_gids_shader_resource_context(unsigned hw_cta_id,
                                        unsigned cta_registers,
                                        unsigned cta_shared_bytes) {
    m_gids_shader_resource_context_valid = true;
    m_gids_hw_cta_id = hw_cta_id;
    m_gids_cta_registers = cta_registers;
    m_gids_cta_shared_bytes = cta_shared_bytes;
  }
  bool has_gids_shader_resource_context() const {
    return m_gids_shader_resource_context_valid;
  }
  unsigned get_gids_hw_cta_id() const { return m_gids_hw_cta_id; }
  unsigned get_gids_cta_registers() const { return m_gids_cta_registers; }
  unsigned get_gids_cta_shared_bytes() const {
    return m_gids_cta_shared_bytes;
  }
  void add_gids_cache_slot_replay(unsigned long long cache_slot_addr,
                                  unsigned long long bytes) {
    m_gids_cache_slot_replay_valid = true;
    m_gids_cache_slot_replay_chunks++;
    m_gids_cache_slot_replay_bytes += bytes;
    m_gids_cache_slot_replay_last_addr = cache_slot_addr;
  }
  bool has_gids_cache_slot_replay() const {
    return m_gids_cache_slot_replay_valid;
  }
  unsigned long long get_gids_cache_slot_replay_chunks() const {
    return m_gids_cache_slot_replay_chunks;
  }
  unsigned long long get_gids_cache_slot_replay_bytes() const {
    return m_gids_cache_slot_replay_bytes;
  }
  unsigned long long get_gids_cache_slot_replay_last_addr() const {
    return m_gids_cache_slot_replay_last_addr;
  }
  void clear_gids_cache_slot_replay() {
    m_gids_cache_slot_replay_valid = false;
    m_gids_cache_slot_replay_chunks = 0;
    m_gids_cache_slot_replay_bytes = 0;
    m_gids_cache_slot_replay_last_addr = 0;
  }

  // ---- gpu_vm (address translation) annotations ----
  // A data request that went through translation carries its physical address
  // in m_access (routing re-decoded by vm_retarget) and keeps the virtual key
  // it was translated with in m_vm_va.  A page-walk PTE read is created by
  // the GMMU with a physical address and is never translated itself.
  void vm_set_virtual(new_addr_type va, bool bypass_l1,
                      unsigned long long cycle) {
    m_vm_state = VM_STATE_PENDING;
    m_vm_va = va;
    m_vm_bypass_l1 = bypass_l1;
    m_vm_issue_cycle = cycle;
  }
  // Replace the request address by its physical address and recompute every
  // address-derived routing field (DRAM chip/bank/row, sub-partition,
  // partition address, destination chiplet).
  void vm_retarget(new_addr_type pa);
  bool is_vm_pending() const { return m_vm_state == VM_STATE_PENDING; }
  bool is_vm_translated() const { return m_vm_state == VM_STATE_TRANSLATED; }
  bool is_vm_pte() const { return m_vm_state == VM_STATE_PTE; }
  bool vm_physical() const {
    return m_vm_state == VM_STATE_TRANSLATED || m_vm_state == VM_STATE_PTE;
  }
  new_addr_type get_vm_va() const { return m_vm_va; }
  bool vm_bypass_l1() const { return m_vm_bypass_l1; }
  unsigned long long get_vm_issue_cycle() const { return m_vm_issue_cycle; }
  void set_vm_pte(unsigned walker) {
    m_vm_state = VM_STATE_PTE;
    m_vm_walker = walker;
  }
  unsigned get_vm_walker() const { return m_vm_walker; }
  // 1 = L2 hit, 2 = L2 miss (any non-hit accepted status), 0 = not recorded.
  void record_vm_pte_l2_access(bool hit) {
    if (m_vm_pte_l2_status == 0) m_vm_pte_l2_status = hit ? 1 : 2;
  }
  unsigned get_vm_pte_l2_status() const { return m_vm_pte_l2_status; }
  // An L2 read miss for this request fetches its sector alone, not the
  // 64-byte half line (-gpgpu_l2_dram_fill_bytes): a strong load from the
  // other L2 half (an A100: 1.5 DRAM sectors per .cg sector, 2.0 per weak one,
  // dram_fill.cu).
  // -gpgpu_atomic_units: the L2 cycle the atomic's unit has performed it by
  void set_atomic_ready(unsigned long long c) { m_atomic_ready = c; }
  unsigned long long atomic_ready() const { return m_atomic_ready; }
  void set_l2_fill_sector_only(bool v) { m_l2_fill_sector_only = v; }
  bool l2_fill_sector_only() const { return m_l2_fill_sector_only; }

  // -gpgpu_uarch_trace (uarch_trace.h): the 64-bit creation cycle, the cycles
  // its translation became ready and entered the L1 or the interconnect
  // (0: none), its request class (0xff: not classified yet), its cycles per
  // stage so far (pooled; null unless counted) and whether it is counted /
  // listed among its warp's live requests. Read only by uarch_trace.
  unsigned long long ut_born = 0, ut_ready = 0, ut_inject = 0;
  unsigned long long ut_merge = 0;  // joined an L1 MSHR entry (secondary miss)
  unsigned long long ut_last = 0;   // its last status change, on uarch_trace's clock
  unsigned *ut_stage = nullptr;
  unsigned char ut_class = 0xff;
  bool ut_tracked = false, ut_live = false;

  static void *operator new(size_t size);
  static void operator delete(void *ptr) noexcept;

 private:
  static std::vector<void *> s_free_list;
  // request source information
  unsigned m_request_uid;
  unsigned m_sid;
  unsigned m_tpc;
  unsigned m_wid;

  // where is this request now?
  enum mem_fetch_status m_status;
  unsigned long long m_status_change;

  // request type, address, size, mask
  mem_access_t m_access;
  unsigned m_data_size;  // how much data is being written
  unsigned
      m_ctrl_size;  // how big would all this meta data be in hardware (does not
                    // necessarily match actual size of mem_fetch)
  new_addr_type
      m_partition_addr;  // linear physical address *within* dram partition
                         // (partition bank select bits squeezed out)
  addrdec_t m_raw_addr;  // raw physical address (i.e., decoded DRAM
                         // chip-row-bank-column address)
  unsigned m_dest_chiplet;
  unsigned m_src_chiplet;
  enum mf_type m_type;

  // statistics
  unsigned
      m_timestamp;  // set to gpu_sim_cycle+gpu_tot_sim_cycle at struct creation
  unsigned m_timestamp2;  // set to gpu_sim_cycle+gpu_tot_sim_cycle when pushed
                          // onto icnt to shader; only used for reads
  unsigned m_icnt_receive_time;  // set to gpu_sim_cycle + interconnect_latency
                                 // when fixed icnt latency mode is enabled

  // requesting instruction (shared to avoid deep-copying per mem_fetch)
  std::shared_ptr<warp_inst_t> m_inst;

  unsigned long long m_streamID;

  static unsigned sm_next_mf_request_uid;

  const memory_config *m_mem_config;
  unsigned icnt_flit_size;

  mem_fetch
      *original_mf;  // this pointer is set up when a request is divided into
                     // sector requests at L2 cache (if the req size > L2 sector
                     // size), so the pointer refers to the original request
  mem_fetch *original_wr_mf;  // this pointer refers to the original write req,
                              // when fetch-on-write policy is used
  bool m_gids_pre_l2_direct;
  gids_memory_origin m_gids_memory_origin;
  memory_partition_unit *m_gids_native_replay_owner;
  bool m_gids_native_replay_parent;
  unsigned m_gids_native_replay_l2_status;
  bool m_gids_child_sm;
  bool m_gids_child_l1d;
  bool m_gids_child_via_ldst;
  new_addr_type m_gids_child_va = 0;
  bool m_gids_backend_request;
  bool m_gids_storage_page_valid;
  unsigned long long m_gids_storage_page;
  bool m_gids_storage_page_offset_valid;
  unsigned long long m_gids_storage_page_offset;
  bool m_gids_shader_resource_context_valid;
  unsigned m_gids_hw_cta_id;
  unsigned m_gids_cta_registers;
  unsigned m_gids_cta_shared_bytes;
  bool m_gids_cache_slot_replay_valid;
  unsigned long long m_gids_cache_slot_replay_chunks;
  unsigned long long m_gids_cache_slot_replay_bytes;
  unsigned long long m_gids_cache_slot_replay_last_addr;

  enum vm_state_t : unsigned char {
    VM_STATE_NONE = 0,
    VM_STATE_PENDING,     // waiting for its translation
    VM_STATE_TRANSLATED,  // m_access holds the physical address
    VM_STATE_PTE          // page-walk PTE read (physical)
  };
  vm_state_t m_vm_state;
  bool m_l2_fill_sector_only = false;  // set_l2_fill_sector_only
  unsigned long long m_atomic_ready = 0;  // set_atomic_ready
  bool m_vm_bypass_l1;
  unsigned char m_vm_pte_l2_status;
  unsigned m_vm_walker;
  new_addr_type m_vm_va;
  unsigned long long m_vm_issue_cycle;
};

#endif
