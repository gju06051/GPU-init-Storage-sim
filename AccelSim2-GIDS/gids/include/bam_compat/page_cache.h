#ifndef __PAGE_CACHE_H__
#define __PAGE_CACHE_H__

// GIDS bam_compat shim of BaM include/page_cache.h.
//
// Source-compatible array_t/array_d_t, range_t/range_d_t, page_cache_t and
// bam_ptr implemented on the GIDS typed storage API. What changes relative to
// BaM, and why:
//
//  * There is no software page cache in these headers. BaM's acquire_page /
//    find_slot / read_data protocol (page states, slot eviction, NVMe queue
//    protocol) is replaced by a plain typed load through
//    gids::storage_view<T>::read(); the simulator routes that load through the
//    registered storage window and owns cache hits/misses, queueing and SSD
//    timing. page_cache_t therefore VALIDATES (ps, np) against the resolved
//    GIDS_CACHE_PAGE_SIZE / GIDS_CACHE_CAPACITY_BYTES|GIDS_CACHE_PAGES and
//    fails loudly on a mismatch; it configures nothing.
//  * range_t allocates a gids::storage_array<T> at storage byte offset
//    page_start * page_size (BaM's on-SSD placement) and initialises it from
//    the covering GIDS_BAM_SSD_IMAGE segment (functional setup, not modeled
//    I/O). BaM's `count` argument is an exclusive END INDEX, not an element
//    count: find_range() selects the range with index_start <= i < count
//    (page_cache.h:1318-1329 in BaM), and the shim replicates that exactly.
//  * Reads: array_d_t::seq_read / operator[] / bam_ptr reads are typed loads
//    through storage_view<T>::read(). Writes (seq_write, operator(), bam_ref
//    assignment, compound assignment) are typed stores through
//    storage_span<T>::write(): the simulator's software cache takes the dirty
//    line and writes it back (GIDS_WRITE_ALLOCATE); mark_page_dirty is a
//    no-op. AtomicAdd compiles but traps: storage atomics stay governed by
//    the simulator's GIDS_STORAGE_ATOMIC_POLICY and no artifact benchmark
//    calls it.
//  * Raw cache-page access (acquire_page/get_raw/get_cache_page_addr and the
//    raw-queue read_data/write_data family) has no counterpart: those entry
//    points compile and trap when executed. release_page/release_raw are
//    no-ops (nothing is ever acquired). bam_ptr::memref() returns nullptr
//    (cc impl_type 25 compiles; its preload kernel discards the pointer).
//  * Statistics: per-range hit/miss/IO counters are simulator-owned.
//    GIDS_BAM_COMPAT_COUNT_ACCESSES=1 enables a device atomic access counter
//    per range (this changes modeled timing, so it is OFF by default and
//    print_reset_stats() then says where the numbers live).

#include <cuda_runtime.h>

#include <gids/storage.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "buffer.h"
#include "ctrl.h"
#include "gids_bam_compat.h"
#include "host_util.h"
#include "nvm_cmd.h"
#include "nvm_parallel_queue.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include "queue.h"
#include "util.h"

#define FREE 2

enum data_dist_t { REPLICATE = 0, STRIPE = 1 };

#define ALL_CTRLS 0xffffffffffffffff

#define VALID_DIRTY (1ULL << 31)
#define USE_DIRTY (VALID_DIRTY | USE)
#define INVALID 0x00000000U
#define VALID 0x80000000U
#define BUSY 0x40000000U
#define DIRTY 0x20000000U
#define CNT_SHIFT (29ULL)
#define CNT_MASK 0x1fffffffU
#define VALID_MASK 0x7
#define BUSY_MASK 0xb
#define DISABLE_BUSY_ENABLE_VALID 0xc0000000U
#define DISABLE_BUSY_MASK 0xbfffffffU
#define NV_NB 0x00U
#define NV_B 0x01U
#define V_NB 0x02U
#define V_B 0x03U

// The work window for page_cache_t::flush_cache (see there): an empty kernel
// launch under nvcc; the CPU-only header unit test has no launch syntax and
// no simulator, so it only synchronises.
#if defined(__CUDACC__)
__global__ void gids_bam_compat_flush_kernel() {}
inline void gids_bam_compat_flush_work_window() {
  gids_bam_compat_flush_kernel<<<1, 1>>>();
  cuda_err_chk(cudaGetLastError());
  cuda_err_chk(cudaDeviceSynchronize());
}
#else
inline void gids_bam_compat_flush_work_window() { cuda_err_chk(cudaDeviceSynchronize()); }
#endif

struct page_cache_t;
#include <gids/async.hpp>
struct page_cache_d_t;
template <typename T> struct range_t;
template <typename T> struct array_d_t;
template <typename T> struct range_d_t;

typedef struct __align__(32) {
  simt::atomic<uint32_t, simt::thread_scope_device> state;
  uint32_t offset;
} __attribute__((aligned(32))) data_page_t;

typedef data_page_t *pages_t;

template <typename T>
struct returned_cache_page_t {
  T *addr;
  uint32_t size;
  uint32_t offset;

  T operator[](size_t i) const {
    if (i < size) return addr[i];
    return 0;
  }
  T &operator[](size_t i) {
    if (i < size) return addr[i];
    return addr[0];
  }
};

#define THREAD_ 0
#define SHARED_ 1
#define GLOBAL_ 2

#ifdef __CUDACC__
#define TID ((threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)))
#define BLKSIZE ((blockDim.x * blockDim.y * blockDim.z))
#define SYNC (loc != THREAD_ ? __syncthreads() : (void)0)
#else
#define TID 0
#define BLKSIZE 1
#define SYNC (void)0
#endif

#define INVALID_ 0x00000000
#define VALID_ 0x80000000
#define BUSY_ 0x40000000
#define CNT_MASK_ 0x3fffffff
#define INVALID_MASK_ 0x7fffffff
#define DISABLE_BUSY_MASK_ 0xbfffffff

typedef struct __align__(32) {
  simt::atomic<uint32_t, simt::thread_scope_device> page_take_lock;
  uint64_t page_translation;
  uint8_t pad[32 - 8];
} __attribute__((aligned(32))) cache_page_t;

// Device-visible page cache record. Only the geometry fields and d_ctrls are
// meaningful; the cache-state pointers stay nullptr (no cache model here) and
// base_addr points at a one-page dummy allocation so BaM code that prints or
// offsets it keeps a valid device pointer.
struct page_cache_d_t {
  uint8_t *base_addr;
  uint64_t page_size;
  uint64_t page_size_minus_1;
  uint64_t page_size_log;
  uint64_t n_pages;
  uint64_t n_pages_minus_1;
  cache_page_t *cache_pages;
  padded_struct_pc *page_ticket;
  uint64_t *prp1;
  uint64_t *prp2;
  uint64_t ctrl_page_size;
  uint64_t range_cap;
  pages_t *ranges;
  pages_t *h_ranges;
  uint64_t n_ranges;
  uint64_t n_ranges_bits;
  uint64_t n_ranges_mask;
  uint64_t n_cachelines_for_states;
  uint64_t *ranges_page_starts;
  data_dist_t *ranges_dists;
  simt::atomic<uint64_t, simt::thread_scope_device> *ctrl_counter;
  simt::atomic<uint64_t, simt::thread_scope_device> *q_head;
  simt::atomic<uint64_t, simt::thread_scope_device> *q_tail;
  simt::atomic<uint64_t, simt::thread_scope_device> *q_lock;
  simt::atomic<uint64_t, simt::thread_scope_device> *extra_reads;
  Controller **d_ctrls;
  uint64_t n_ctrls;
  bool prps;
  uint64_t n_blocks_per_page;

  __forceinline__ __device__ cache_page_t *get_cache_page(const uint32_t page) const {
    (void)page;
    GIDS_BAM_COMPAT_TRAP("page_cache_d_t::get_cache_page: no cache-page model in GIDS bam_compat");
    return nullptr;
  }

  __forceinline__ __device__ uint32_t find_slot(uint64_t address, uint64_t range_id,
                                                const uint32_t queue_) {
    (void)address;
    (void)range_id;
    (void)queue_;
    GIDS_BAM_COMPAT_TRAP("page_cache_d_t::find_slot: slot allocation is simulator-owned in GIDS");
    return 0;
  }
};

// ---------------------------------------------------------------------------
// Raw-queue entry points (M5): BaM's read_data / write_data / access_data
// family on the simulator's direct-IO mode. One command per call: block `lba`
// of the raw device window (gids_bam_compat::raw_device, one storage_span)
// is accessed once, the simulator turns that access into a raw command of
// GIDS_DIRECT_IO_REQUEST_BYTES (= the benchmark's req_size) on the queue its
// direct-IO policy selects, and models doorbell, SSD service, PCIe DMA and
// the CQ poll. What lands in the page-cache slot follows GIDS_BAM_RAW_PAYLOAD:
//   first_word (default): the 8 bytes the command access read (the store into
//              the slot is the wait for the command, as BaM's cq_poll is);
//   none:      nothing is written, a register move is the wait;
//   copy:      the whole record, one 8-byte access per word -- functionally
//              exact (readwrite's verify_kernel), but every extra access is
//              another direct command in the simulator's accounting, so this
//              mode is for functional runs, not for IOPS rows.
// The asynchronous pair uses request-owned CID/generation tokens by default;
// poll consumes only that request after native DMA and the CQ release chain.
// sq_pos carries the short generation, not a physical SQ position. Queue-full
// is explicit failure in this void-returning shim: use gids::try_submit_raw
// for nonblocking retry. GIDS_BAM_ALLOW_ASYNC_PROXY=1 explicitly selects the
// legacy TRAFFIC-ONLY approximation. In that mode access_data_async issues
// the command access without a consumer, so the thread's `n` commands are in
// flight together; poll_async has nothing to wait on (the kernel completes
// when the last command has returned) and the payload is not materialised.
// Request-level async honors the QueuePair's configured global queue index;
// synchronous and legacy-proxy calls still use GIDS_DIRECT_IO_QUEUE_POLICY.
// ---------------------------------------------------------------------------
namespace gids_bam_compat {

__forceinline__ __device__ bool raw_command_bounds(const QueuePair *qp, const uint64_t lba,
                                                   const uint64_t n_blocks) {
  if (qp->gids_raw_bytes == 0) {
    GIDS_BAM_COMPAT_TRAP("raw-queue access without a raw device window (set GIDS_BAM_RAW_DEVICE_BYTES; "
                         "the launcher does so for block / iodepth-block / readwrite)");
    return false;
  }
  // Validate in blocks without overflow in either addition or left shift.
  if (qp->block_size_log >= 64 || n_blocks == 0 ||
      lba > (qp->gids_raw_bytes >> qp->block_size_log) ||
      n_blocks > (qp->gids_raw_bytes >> qp->block_size_log) - lba) {
    GIDS_BAM_COMPAT_TRAP("raw-queue access beyond GIDS_BAM_RAW_DEVICE_BYTES");
    return false;
  }
  return true;
}

__forceinline__ __device__ uint64_t raw_word_index(const QueuePair *qp, const uint64_t lba) {
  return (lba << qp->block_size_log) / sizeof(uint64_t);
}

// A register move that reads the command's value: the warp waits for the
// command here (scoreboard), and the instruction stays (volatile asm).
__forceinline__ __device__ void raw_consume(uint64_t value) {
#if defined(__CUDA_ARCH__)
  uint64_t sink;
  asm volatile("mov.u64 %0, %1;" : "=l"(sink) : "l"(value));
  (void)sink;
#else
  (void)value;
#endif
}

__forceinline__ __device__ uint64_t *raw_slot_words(page_cache_d_t *pc,
                                                    const unsigned long long pc_entry) {
  return reinterpret_cast<uint64_t *>(pc->base_addr + pc_entry * pc->page_size);
}

}  // namespace gids_bam_compat

inline __device__ void read_data(page_cache_d_t *pc, QueuePair *qp, const uint64_t starting_lba,
                                 const uint64_t n_blocks, const unsigned long long pc_entry) {
  if (!gids_bam_compat::raw_command_bounds(qp, starting_lba, n_blocks)) return;
  const uint64_t word = gids_bam_compat::raw_word_index(qp, starting_lba);
  gids_bam_compat::compiler_barrier();
  const uint64_t value = qp->gids_raw_span.read(word);  // the command
  if (qp->gids_raw_payload == 0) {
    gids_bam_compat::raw_consume(value);
    return;
  }
  uint64_t *slot = gids_bam_compat::raw_slot_words(pc, pc_entry);
  slot[0] = value;  // the wait for the command's completion
  if (qp->gids_raw_payload == 2) {
    const uint64_t words = (n_blocks << qp->block_size_log) / sizeof(uint64_t);
    for (uint64_t k = 1; k < words; ++k) slot[k] = qp->gids_raw_span.read(word + k);
  }
}

inline __device__ void write_data(page_cache_d_t *pc, QueuePair *qp, const uint64_t starting_lba,
                                  const uint64_t n_blocks, const unsigned long long pc_entry) {
  if (!gids_bam_compat::raw_command_bounds(qp, starting_lba, n_blocks)) return;
  const uint64_t word = gids_bam_compat::raw_word_index(qp, starting_lba);
  const uint64_t *slot = gids_bam_compat::raw_slot_words(pc, pc_entry);
  gids_bam_compat::compiler_barrier();
  qp->gids_raw_span.write(word, qp->gids_raw_payload == 0 ? uint64_t(0) : slot[0]);  // the command
  if (qp->gids_raw_payload == 2) {
    const uint64_t words = (n_blocks << qp->block_size_log) / sizeof(uint64_t);
    for (uint64_t k = 1; k < words; ++k) qp->gids_raw_span.write(word + k, slot[k]);
  }
}

inline __device__ void access_data(page_cache_d_t *pc, QueuePair *qp, const uint64_t starting_lba,
                                   const uint64_t n_blocks, const unsigned long long pc_entry,
                                   const uint8_t opcode) {
  if (opcode == NVM_IO_WRITE) write_data(pc, qp, starting_lba, n_blocks, pc_entry);
  else read_data(pc, qp, starting_lba, n_blocks, pc_entry);
}

inline __device__ void access_data_async(page_cache_d_t *pc, QueuePair *qp,
                                         const uint64_t starting_lba, const uint64_t n_blocks,
                                         const unsigned long long pc_entry, const uint8_t opcode,
                                         uint16_t *cid, uint16_t *sq_pos) {
  if (!gids_bam_compat::raw_command_bounds(qp, starting_lba, n_blocks)) return;
  if (!qp->gids_async_proxy) {
#if defined(__CUDACC__)
    if (pc_entry >= pc->n_pages || (n_blocks << qp->block_size_log) > pc->page_size ||
        (opcode != NVM_IO_READ && opcode != NVM_IO_WRITE)) {
      GIDS_BAM_COMPAT_TRAP("access_data_async: invalid buffer slot or opcode");
      return;
    }
    gids::async_token token{0};
    do {
      token = gids::try_submit_raw(qp->gids_async_queue, qp->queue_depth,
        qp->gids_raw_span.async_address(gids_bam_compat::raw_word_index(qp, starting_lba)),
        gids_bam_compat::raw_slot_words(pc, pc_entry), n_blocks << qp->block_size_log,
        opcode == NVM_IO_WRITE, true);
      if (!token.value) __nanosleep(32);
    } while (!token.value);
    if (token.value == ~0ULL) {
      GIDS_BAM_COMPAT_TRAP("access_data_async: exhausted generation, invalid buffer, or unsupported configuration");
      return;
    }
    *cid = token.value & 65535;
    *sq_pos = token.value >> 16;  // compatibility field carries generation, NOT physical SQ position
    return;
#else
    GIDS_BAM_COMPAT_TRAP("access_data_async: request-level async is unsupported; GIDS_BAM_ALLOW_ASYNC_PROXY=1 enables traffic-only legacy behavior");
    return;
#endif
  }
  const uint64_t word = gids_bam_compat::raw_word_index(qp, starting_lba);
  gids_bam_compat::compiler_barrier();
  if (opcode == NVM_IO_WRITE) {
    const uint64_t *slot = gids_bam_compat::raw_slot_words(pc, pc_entry);
    qp->gids_raw_span.write(word, qp->gids_raw_payload == 0 ? uint64_t(0) : slot[0]);
  } else {
    const uint64_t value = qp->gids_raw_span.read(word);
    gids_bam_compat::keep_load(value);  // issued, not consumed: stays in flight
  }
  *cid = static_cast<uint16_t>(pc_entry);
  *sq_pos = static_cast<uint16_t>(starting_lba);
}

inline __device__ void poll_async(QueuePair *qp, uint16_t cid, uint16_t sq_pos) {
  if (!qp->gids_async_proxy) {
#if defined(__CUDACC__)
    gids::wait_raw(qp->gids_async_queue, {static_cast<unsigned long long>(sq_pos) << 16 | cid});
#else
    GIDS_BAM_COMPAT_TRAP("poll_async: request-level async completion is unsupported");
#endif
    return;
  }
  (void)qp; (void)cid; (void)sq_pos;  // nothing to wait on: see the header comment
}

inline __device__ void enqueue_second(page_cache_d_t *pc, QueuePair *qp, const uint64_t starting_lba,
                                      nvm_cmd_t *cmd, const uint16_t cid, const uint64_t pc_pos,
                                      const uint64_t pc_prev_head) {
  (void)pc; (void)qp; (void)starting_lba; (void)cmd; (void)cid; (void)pc_pos; (void)pc_prev_head;
  GIDS_BAM_COMPAT_TRAP("enqueue_second: BaM's two-stage raw enqueue has no counterpart in the direct-IO model");
}

__forceinline__ __device__ uint64_t get_backing_page_(const uint64_t page_start,
                                                      const size_t page_offset,
                                                      const uint64_t n_ctrls,
                                                      const data_dist_t dist) {
  uint64_t page = page_start;
  if (dist == STRIPE) page += page_offset / n_ctrls;
  else if (dist == REPLICATE) page += page_offset;
  return page;
}

__forceinline__ __device__ uint64_t get_backing_ctrl_(const size_t page_offset,
                                                      const uint64_t n_ctrls,
                                                      const data_dist_t dist) {
  uint64_t ctrl = ALL_CTRLS;
  if (dist == STRIPE) ctrl = page_offset % n_ctrls;
  return ctrl;
}

// ---------------------------------------------------------------------------
// page_cache_t
// ---------------------------------------------------------------------------
struct page_cache_t {
  page_cache_d_t pdt;
  pages_t *h_ranges;
  uint64_t *h_ranges_page_starts;
  data_dist_t *h_ranges_dists;
  page_cache_d_t *d_pc_ptr;

  DmaPtr pages_dma;
  DmaPtr prp_list_dma;
  BufferPtr prp1_buf;
  BufferPtr prp2_buf;
  BufferPtr cache_pages_buf;
  BufferPtr ranges_buf;
  BufferPtr pc_buff;
  BufferPtr d_ctrls_buff;
  BufferPtr ranges_page_starts_buf;
  BufferPtr ranges_dists_buf;
  BufferPtr page_ticket_buf;
  BufferPtr ctrl_counter_buf;
  BufferPtr q_head_buf;
  BufferPtr q_tail_buf;
  BufferPtr q_lock_buf;
  BufferPtr extra_reads_buf;
  BufferPtr base_addr_buf;  // shim: one-page dummy behind pdt.base_addr
  bool flush_warned;
  unsigned long long flush_count = 0;  // shim: flush_cache calls
  unsigned long long flush_pages = 0;  // shim: dirty pages scheduled by them

  page_cache_t(const page_cache_t &) = delete;
  page_cache_t &operator=(const page_cache_t &) = delete;

  void print_reset_stats(void) {
    std::cout << "Cache Extra Reads: simulator-owned (GIDS bam_compat; see the GIDS summary)"
              << std::endl;
    if (flush_count)
      std::cout << "GIDS bam_compat: flush_cache calls " << flush_count << ", dirty pages written back "
                << flush_pages << std::endl;
  }

  // BaM's flush_cache launches a kernel that writes every dirty page back
  // through the raw queues. Here the simulator owns the dirty pages:
  // gids::storage_flush schedules their write-backs (gidsSimStorageFlush)
  // and the empty kernel below gives the simulator the work window in which
  // they run, so the write-backs are complete -- and counted -- when this
  // returns, as they are after BaM's flush. An older runtime without the
  // entry point warns once and returns (results of write kernels then keep
  // their functional effect in the storage window but no write-back is
  // simulated).
  void flush_cache() {
    std::size_t scheduled = 0;
    cudaError_t status = gids::storage_flush(&scheduled);
    if (status == cudaErrorNotSupported) {
      if (flush_warned) return;
      flush_warned = true;
      gids_bam_compat::info(
          "page_cache_t::flush_cache: this runtime has no gidsSimStorageFlush; dirty pages are "
          "not written back (rebuild the simulator for the flush model)");
      return;
    }
    if (status != cudaSuccess)
      throw error("GIDS bam_compat: page_cache_t::flush_cache failed: " +
                  gids_bam_compat::cuda_error_text(status));
    flush_count++;
    flush_pages += scheduled;
    if (scheduled == 0) return;
    gids_bam_compat_flush_work_window();
  }

  template <typename T>
  void add_range(range_t<T> *range) {
    if (pdt.n_ranges >= pdt.range_cap)
      throw error("GIDS bam_compat: page_cache_t max_range " + std::to_string(pdt.range_cap) +
                  " exceeded by add_range");
    range->rdt.range_id = pdt.n_ranges++;
    h_ranges[range->rdt.range_id] = range->rdt.pages;
    h_ranges_page_starts[range->rdt.range_id] = range->rdt.page_start;
    h_ranges_dists[range->rdt.range_id] = range->rdt.dist;
    cuda_err_chk(cudaMemcpy(pdt.ranges_page_starts, h_ranges_page_starts,
                            pdt.n_ranges * sizeof(uint64_t), cudaMemcpyHostToDevice));
    cuda_err_chk(cudaMemcpy(pdt.ranges, h_ranges, pdt.n_ranges * sizeof(pages_t),
                            cudaMemcpyHostToDevice));
    cuda_err_chk(cudaMemcpy(pdt.ranges_dists, h_ranges_dists, pdt.n_ranges * sizeof(data_dist_t),
                            cudaMemcpyHostToDevice));
    cuda_err_chk(cudaMemcpy(d_pc_ptr, &pdt, sizeof(page_cache_d_t), cudaMemcpyHostToDevice));
  }

  page_cache_t(const uint64_t ps, const uint64_t np, const uint32_t cudaDevice,
               const Controller &ctrl, const uint64_t max_range,
               const std::vector<Controller *> &ctrls)
      : pdt(), h_ranges(nullptr), h_ranges_page_starts(nullptr), h_ranges_dists(nullptr),
        d_pc_ptr(nullptr), flush_warned(false) {
    if (np == 0 || ps == 0)
      throw error("page_cache_t: Can't have such page size or number of pages");
    if (max_range == 0) throw error("GIDS bam_compat: page_cache_t max_range must be at least 1");
    if (ctrls.empty()) throw error("GIDS bam_compat: page_cache_t needs at least one Controller");
    for (const Controller *c : ctrls)
      if (!c) throw error("GIDS bam_compat: page_cache_t received a null Controller");

    // Validation, not configuration: the simulator's cache geometry is fixed
    // by the environment before any BaM object exists.
    const uint64_t configured_ps = gids_bam_compat::configured_page_size();
    if (ps != configured_ps)
      gids_bam_compat::fail_validation(
          "page_cache_t page size " + std::to_string(ps) + " does not match GIDS_CACHE_PAGE_SIZE=" +
          std::to_string(configured_ps) + " (set the environment, not the BaM -p/-P flag)");
    const uint64_t configured_np = gids_bam_compat::configured_cache_pages(configured_ps);
    if (np != configured_np) {
      bool pages_set = false;
      gids_bam_compat::env_u64("GIDS_CACHE_PAGES", 0, &pages_set);
      gids_bam_compat::fail_validation(
          "page_cache_t requests " + std::to_string(np) + " pages x " + std::to_string(ps) +
          " B = " + std::to_string(np * ps) + " B but the simulator cache is " +
          std::to_string(configured_np) + " pages x " + std::to_string(configured_ps) + " B = " +
          std::to_string(configured_np * configured_ps) + " B (" +
          (pages_set ? "GIDS_CACHE_PAGES" : "GIDS_CACHE_CAPACITY_BYTES") + ")");
    }
    bool queues_set = false;
    const uint64_t configured_queues = gids_bam_compat::env_u64("GIDS_NUM_QUEUES", 0, &queues_set);
    if (queues_set) {
      uint64_t total_qps = 0;
      for (const Controller *c : ctrls) total_qps += c->n_qps;
      if (total_qps != configured_queues)
        gids_bam_compat::fail_validation(
            "BaM controllers expose " + std::to_string(total_qps) + " queue pairs in total (" +
            std::to_string(ctrls.size()) + " controllers) but GIDS_NUM_QUEUES=" +
            std::to_string(configured_queues));
    }

    pdt.page_size = ps;
    pdt.page_size_minus_1 = ps - 1;
    pdt.page_size_log = gids_bam_compat::floor_log2(ps);
    pdt.n_pages = np;
    pdt.n_pages_minus_1 = np - 1;
    pdt.ctrl_page_size = ctrl.ctrl->page_size;
    pdt.n_ctrls = ctrls.size();
    pdt.n_blocks_per_page = ctrl.blk_size ? ps / ctrl.blk_size : 0;
    pdt.n_cachelines_for_states = np / STATES_PER_CACHELINE;
    pdt.range_cap = max_range;
    pdt.n_ranges = 0;
    pdt.n_ranges_bits = (max_range == 1) ? 1 : gids_bam_compat::floor_log2(max_range);
    pdt.n_ranges_mask = max_range - 1;
    pdt.prps = false;
    // No cache model: state arrays, PRP lists and queue counters stay null.
    pdt.cache_pages = nullptr;
    pdt.page_ticket = nullptr;
    pdt.prp1 = nullptr;
    pdt.prp2 = nullptr;
    pdt.q_head = nullptr;
    pdt.q_tail = nullptr;
    pdt.q_lock = nullptr;
    pdt.extra_reads = nullptr;

    d_ctrls_buff = createBuffer(pdt.n_ctrls * sizeof(Controller *), cudaDevice);
    pdt.d_ctrls = (Controller **)d_ctrls_buff.get();
    for (size_t k = 0; k < pdt.n_ctrls; k++)
      cuda_err_chk(cudaMemcpy(pdt.d_ctrls + k, &(ctrls[k]->d_ctrl_ptr), sizeof(Controller *),
                              cudaMemcpyHostToDevice));

    ranges_buf = createBuffer(max_range * sizeof(pages_t), cudaDevice);
    pdt.ranges = (pages_t *)ranges_buf.get();
    ranges_page_starts_buf = createBuffer(max_range * sizeof(uint64_t), cudaDevice);
    pdt.ranges_page_starts = (uint64_t *)ranges_page_starts_buf.get();
    ranges_dists_buf = createBuffer(max_range * sizeof(data_dist_t), cudaDevice);
    pdt.ranges_dists = (data_dist_t *)ranges_dists_buf.get();
    h_ranges = new pages_t[max_range]();
    h_ranges_page_starts = new uint64_t[max_range]();
    h_ranges_dists = new data_dist_t[max_range]();
    pdt.h_ranges = h_ranges;

    // One page of dummy backing so pdt.base_addr is a valid device pointer.
    // It is NOT the page cache; the simulator's cache is not host-visible.
    // Under the raw-queue model (GIDS_BAM_RAW_DEVICE_BYTES) the slots are
    // real: read_data lands its payload in slot pc_entry and readwrite copies
    // the slots back to the host, so the whole n_pages x page_size buffer
    // exists (block: 262,144 x 512 B).
    const gids_bam_compat::raw_device_t &raw = gids_bam_compat::raw_device();
    base_addr_buf = createBuffer(raw.bytes ? ps * np : ps, cudaDevice);
    pdt.base_addr = (uint8_t *)base_addr_buf.get();
    // BaM's ctrl_counter: the block bench's kernels pick the controller with
    // ctrl_counter->fetch_add(1) % n_ctrls (device atomic).
    ctrl_counter_buf = createBuffer(sizeof(simt::atomic<uint64_t, simt::thread_scope_device>), cudaDevice);
    pdt.ctrl_counter = (simt::atomic<uint64_t, simt::thread_scope_device> *)ctrl_counter_buf.get();
    cuda_err_chk(cudaMemset(pdt.ctrl_counter, 0, sizeof(simt::atomic<uint64_t, simt::thread_scope_device>)));

    pc_buff = createBuffer(sizeof(page_cache_d_t), cudaDevice);
    d_pc_ptr = (page_cache_d_t *)pc_buff.get();
    cuda_err_chk(cudaMemcpy(d_pc_ptr, &pdt, sizeof(page_cache_d_t), cudaMemcpyHostToDevice));
    std::cout << "Finish Making Page Cache (GIDS bam_compat: geometry validated, cache is "
                 "simulator-owned)" << std::endl;
  }

  ~page_cache_t() {
    delete[] h_ranges;
    delete[] h_ranges_page_starts;
    delete[] h_ranges_dists;
  }
};

// ---------------------------------------------------------------------------
// range_d_t / range_t
// ---------------------------------------------------------------------------
template <typename T>
struct range_d_t {
  uint64_t index_start;
  uint64_t count;  // exclusive end index (BaM semantics), not an element count
  uint64_t range_id;
  uint64_t page_start_offset;
  uint64_t page_size;
  uint64_t page_start;
  uint64_t page_count;
  size_t n_elems_per_page;
  data_dist_t dist;
  uint8_t *src;

  // Shim counters (plain integers; incremented only with
  // GIDS_BAM_COMPAT_COUNT_ACCESSES=1). miss/hit/read_io stay 0: the simulator
  // owns them.
  unsigned long long access_cnt;
  unsigned long long miss_cnt;
  unsigned long long hit_cnt;
  unsigned long long read_io_cnt;

  pages_t pages;  // always nullptr: no per-page state array
  gids::storage_view<T> view;  // typed view over elements [index_start, count)
  gids::storage_span<T> span;  // the same window, writable (seq_write / bam_ref assignment)
  page_cache_d_t cache;

  __forceinline__ __device__ uint64_t get_backing_page(const size_t page_offset) const {
    return get_backing_page_(page_start, page_offset, cache.n_ctrls, dist);
  }
  __forceinline__ __device__ uint64_t get_backing_ctrl(const size_t page_offset) const {
    return get_backing_ctrl_(page_offset, cache.n_ctrls, dist);
  }
  __forceinline__ __device__ uint64_t get_sector_size() const { return page_size; }
  __forceinline__ __device__ uint64_t get_page(const size_t i) const {
    return ((i - index_start) * sizeof(T) + page_start_offset) >> (cache.page_size_log);
  }
  __forceinline__ __device__ uint64_t get_subindex(const size_t i) const {
    return ((i - index_start) * sizeof(T) + page_start_offset) & (cache.page_size_minus_1);
  }
  __forceinline__ __device__ uint64_t get_global_address(const size_t page) const {
    return ((page << cache.n_ranges_bits) | range_id);
  }
  // Nothing is ever acquired, so releasing is a no-op.
  __forceinline__ __device__ void release_page(const size_t pg) const { (void)pg; }
  __forceinline__ __device__ void release_page(const size_t pg, const uint32_t cnt) const {
    (void)pg; (void)cnt;
  }
  __forceinline__ __device__ uint64_t acquire_page(const size_t pg, const uint32_t cnt,
                                                   const bool write, const uint32_t ctrl,
                                                   const uint32_t queue) {
    (void)pg; (void)cnt; (void)write; (void)ctrl; (void)queue;
    GIDS_BAM_COMPAT_TRAP("range_d_t::acquire_page: raw cache pages are not exposed by GIDS");
    return 0;
  }
  __forceinline__ __device__ void write_done(const size_t pg, const uint32_t cnt) const {
    (void)pg; (void)cnt;
  }
  __forceinline__ __device__ T read(const size_t i) const { return view.read(i - index_start); }
  __forceinline__ __device__ T operator[](const size_t i) { return read(i); }
  // A storage write: the simulator's software cache takes the dirty line and
  // writes it back (BaM: the pinned page is marked dirty and written back on
  // eviction). No page is pinned here, so nothing to mark.
  __forceinline__ __device__ void write(const size_t i, const T val) const {
    span.write(i - index_start, val);
  }
  __forceinline__ __device__ void operator()(const size_t i, const T val) { write(i, val); }
  __forceinline__ __device__ cache_page_t *get_cache_page(const size_t pg) const {
    (void)pg;
    GIDS_BAM_COMPAT_TRAP("range_d_t::get_cache_page: no cache-page model in GIDS bam_compat");
    return nullptr;
  }
  __forceinline__ __device__ uint64_t get_cache_page_addr(const uint32_t page_trans) const {
    (void)page_trans;
    GIDS_BAM_COMPAT_TRAP("range_d_t::get_cache_page_addr: no cache-page model in GIDS bam_compat");
    return 0;
  }
  // Dirtiness is tracked per line by the simulator's software cache at the
  // write itself; BaM's explicit mark is a no-op here.
  __forceinline__ __device__ void mark_page_dirty(const size_t index) const { (void)index; }
};

template <typename T>
struct range_t {
  range_d_t<T> rdt;
  range_d_t<T> *d_range_ptr;
  page_cache_d_t *cache;
  BufferPtr pages_buff;  // unused: no per-page state array
  BufferPtr range_buff;

  // Shim: the typed storage allocation behind this range.
  gids::storage_array<T> storage;
  uint64_t storage_byte_offset;  // page_start * page_size (+ page_start_offset, which must be 0)
  uint64_t storage_bytes;        // (count - index_start) * sizeof(T)
  uint64_t uploaded_bytes;       // bytes initialised from GIDS_BAM_SSD_IMAGE

  range_t(uint64_t is, uint64_t count, uint64_t ps, uint64_t pc, uint64_t pso, uint64_t p_size,
          page_cache_t *c_h, uint32_t cudaDevice, data_dist_t dist = REPLICATE);
  range_t(const range_t &) = delete;
  range_t &operator=(const range_t &) = delete;
  ~range_t();
};

template <typename T>
range_t<T>::range_t(uint64_t is, uint64_t count, uint64_t ps, uint64_t pc, uint64_t pso,
                    uint64_t p_size, page_cache_t *c_h, uint32_t cudaDevice, data_dist_t dist)
    : rdt(), d_range_ptr(nullptr), cache(nullptr), storage(), storage_byte_offset(0),
      storage_bytes(0), uploaded_bytes(0) {
  static_assert(std::is_trivially_copyable<range_d_t<T> >::value,
                "range_d_t is copied to the device with cudaMemcpy");
  if (!c_h) throw error("GIDS bam_compat: range_t needs a page_cache_t");
  if (pso != 0)
    throw error("GIDS bam_compat: range_t page_start_offset must be 0 (got " +
                std::to_string(pso) + "); storage windows start on a page boundary");
  if (count <= is)
    throw error("GIDS bam_compat: range_t count " + std::to_string(count) +
                " must exceed index_start " + std::to_string(is) +
                " (BaM's count is an exclusive end index: index_start <= i < count)");
  const uint64_t page_size = c_h->pdt.page_size;
  if (p_size != page_size)
    gids_bam_compat::info("range_t page size argument " + std::to_string(p_size) +
                          " differs from the page cache page size " + std::to_string(page_size) +
                          "; BaM ignores the argument and so does the shim");
  if (dist != REPLICATE)
    gids_bam_compat::info("range_t STRIPE distribution is a BaM placement hint; the GIDS "
                          "simulator maps storage pages to controllers itself");
  const uint64_t n_elems = count - is;
  if (n_elems > UINT64_MAX / sizeof(T))
    throw error("GIDS bam_compat: range_t element count overflows the byte size");
  storage_bytes = n_elems * sizeof(T);
  if (page_size && ps > UINT64_MAX / page_size)
    throw error("GIDS bam_compat: range_t page_start " + std::to_string(ps) +
                " overflows the storage offset");
  storage_byte_offset = ps * page_size;
  const uint64_t n_elems_per_page = page_size / sizeof(T);
  if (pc * n_elems_per_page < n_elems)
    gids_bam_compat::info("range_t page_count " + std::to_string(pc) + " covers fewer elements (" +
                          std::to_string(pc * n_elems_per_page) + ") than count - index_start (" +
                          std::to_string(n_elems) + "); BaM would index past its page states");

  cudaError_t status = storage.allocate(n_elems, storage_byte_offset);
  if (status != cudaSuccess)
    throw error("GIDS bam_compat: range_t storage allocation of " + std::to_string(n_elems) +
                " elements (" + std::to_string(storage_bytes) + " B) at storage offset " +
                std::to_string(storage_byte_offset) + " (page_start " + std::to_string(ps) +
                " x " + std::to_string(page_size) + ") failed: " +
                gids_bam_compat::cuda_error_text(status) +
                " [requires GIDS_STORAGE_API_MODE=explicit with the GIDS libcudart, "
                "GIDS_CACHE_PAGE_SIZE matching the simulator, and non-overlapping, "
                "page-aligned range offsets]");

  try {
    const std::vector<gids_bam_compat::image_segment> &segments = gids_bam_compat::image_segments();
    uploaded_bytes = gids_bam_compat::upload_from_image(storage, segments, storage_byte_offset,
                                                        storage_bytes, static_cast<const T *>(nullptr));
    if (uploaded_bytes == 0)
      gids_bam_compat::info("range_t at storage offset " + std::to_string(storage_byte_offset) +
                            " (" + std::to_string(storage_bytes) +
                            " B): no GIDS_BAM_SSD_IMAGE segment covers it; contents are not "
                            "initialised (contents-agnostic benchmarks only)");
    else if (uploaded_bytes < storage_bytes)
      gids_bam_compat::info("range_t at storage offset " + std::to_string(storage_byte_offset) +
                            ": GIDS_BAM_SSD_IMAGE supplies " + std::to_string(uploaded_bytes) +
                            " of " + std::to_string(storage_bytes) +
                            " bytes; the rest keeps the backing allocation's contents");

    rdt.index_start = is;
    rdt.count = count;
    rdt.range_id = 0;
    rdt.page_start = ps;
    rdt.page_count = pc;
    rdt.page_size = page_size;
    rdt.page_start_offset = pso;
    rdt.dist = dist;
    rdt.n_elems_per_page = n_elems_per_page;
    rdt.src = nullptr;
    rdt.access_cnt = rdt.miss_cnt = rdt.hit_cnt = rdt.read_io_cnt = 0;
    rdt.pages = nullptr;
    rdt.view = storage.view();
    rdt.span = storage.span();
    cache = c_h->d_pc_ptr;

    range_buff = createBuffer(sizeof(range_d_t<T>), cudaDevice);
    d_range_ptr = (range_d_t<T> *)range_buff.get();
    cuda_err_chk(cudaMemcpy(d_range_ptr, &rdt, sizeof(range_d_t<T>), cudaMemcpyHostToDevice));
    c_h->add_range(this);
    rdt.cache = c_h->pdt;
    cuda_err_chk(cudaMemcpy(d_range_ptr, &rdt, sizeof(range_d_t<T>), cudaMemcpyHostToDevice));
  } catch (...) {
    cudaError_t cleanup = storage.release();
    if (cleanup != cudaSuccess)
      std::fprintf(stderr, "GIDS bam_compat: range_t cleanup release failed: %s\n",
                   gids_bam_compat::cuda_error_text(cleanup).c_str());
    throw;
  }
}

template <typename T>
range_t<T>::~range_t() {
  // release() synchronises, unregisters and frees. Errors are logged, never
  // thrown: BaM benchmarks destroy ranges during normal unwinding.
  cudaError_t status = storage.release();
  if (status != cudaSuccess)
    std::fprintf(stderr,
                 "GIDS bam_compat: range_t release at storage offset %llu failed: %s "
                 "(the storage window stays registered)\n",
                 static_cast<unsigned long long>(storage_byte_offset),
                 gids_bam_compat::cuda_error_text(status).c_str());
}

// ---------------------------------------------------------------------------
// array_d_t / array_t
// ---------------------------------------------------------------------------
template <typename T>
struct array_d_t {
  uint64_t n_elems;
  uint64_t start_offset;
  uint64_t n_ranges;
  uint8_t *src;
  range_d_t<T> *d_ranges;
  uint32_t count_accesses;  // shim: GIDS_BAM_COMPAT_COUNT_ACCESSES=1

  // BaM semantics: the first range with index_start <= i < count.
  __forceinline__ __device__ int64_t find_range(const size_t i) const {
    int64_t range = -1;
    for (uint64_t k = 0; k < n_ranges; k++) {
      if ((d_ranges[k].index_start <= i) && (d_ranges[k].count > i)) {
        range = static_cast<int64_t>(k);
        break;
      }
    }
    return range;
  }

  __forceinline__ __device__ void get_page_gid(const uint64_t i, range_d_t<T> *&r_, size_t &pg,
                                               size_t &gid) const {
    int64_t r = find_range(i);
    if (r != -1) {
      r_ = d_ranges + r;
      pg = r_->get_page(i);
      gid = r_->get_global_address(pg);
    } else {
      r_ = nullptr;
      GIDS_BAM_COMPAT_TRAP("array_d_t::get_page_gid: index outside every range");
    }
  }

  // The typed read. Coalescing across lanes is done by the hardware model on
  // the simulator side, not by software here.
  __forceinline__ __device__ T seq_read(const size_t i) const {
    int64_t r = find_range(i);
    if (r == -1) {
      GIDS_BAM_COMPAT_TRAP("array_d_t::seq_read: index outside every range");
      return T();
    }
    const range_d_t<T> *r_ = d_ranges + r;
    if (count_accesses) gids_bam_compat::count_increment(&d_ranges[r].access_cnt);
    gids_bam_compat::compiler_barrier();  // BaM's acquire_page is a side effect
    const T value = r_->read(i);
    gids_bam_compat::keep_load(value);     // never let the storage load be dead code
    return value;
  }

  __forceinline__ __device__ T operator[](size_t i) const { return seq_read(i); }

  // The typed write (BaM: acquire the page for writing, store into it, mark
  // it dirty, release). Here the store itself is the intercepted storage
  // write; the simulator owns the dirty line and its write-back
  // (GIDS_WRITE_ALLOCATE, docs/bam_compat_plan.md M5).
  __forceinline__ __device__ void seq_write(const size_t i, const T val) const {
    int64_t r = find_range(i);
    if (r == -1) {
      GIDS_BAM_COMPAT_TRAP("array_d_t::seq_write: index outside every range");
      return;
    }
    if (count_accesses) gids_bam_compat::count_increment(&d_ranges[r].access_cnt);
    gids_bam_compat::compiler_barrier();  // BaM's acquire_page(write) is a side effect
    d_ranges[r].write(i, val);
  }
  __forceinline__ __device__ void operator()(size_t i, T val) const { seq_write(i, val); }

  // BaM performs atomicAdd on the pinned cache page. A storage atomic is
  // governed by GIDS_STORAGE_ATOMIC_POLICY on the simulator side; no artifact
  // benchmark calls AtomicAdd, so the shim keeps refusing it explicitly
  // rather than emitting a non-atomic read-modify-write.
  __forceinline__ __device__ T AtomicAdd(const size_t i, const T val) const {
    (void)i; (void)val;
    GIDS_BAM_COMPAT_TRAP("array_d_t::AtomicAdd: storage atomics are not part of the bam_compat shim");
    return T();
  }

  // Element-wise copy through typed reads (BaM copies 512 B of the page that
  // holds i; no caller in the benchmarks depends on that).
  __forceinline__ __device__ void memcpy(const uint64_t i, const uint64_t cnt, T *dest) {
    for (uint64_t k = 0; k < cnt; k++) dest[k] = seq_read(i + k);
  }

  __forceinline__ __device__ void coalesce_page(const uint32_t lane, const uint32_t mask,
                                                const int64_t r, const uint64_t page,
                                                const uint64_t gaddr, const bool write,
                                                uint32_t &eq_mask, int &master, uint32_t &cnt,
                                                uint64_t &base_master) const {
    (void)lane; (void)mask; (void)r; (void)page; (void)gaddr; (void)write;
    eq_mask = 0; master = 0; cnt = 0; base_master = 0;
    GIDS_BAM_COMPAT_TRAP("array_d_t::coalesce_page: raw cache pages are not exposed by GIDS");
  }

  __forceinline__ __device__ returned_cache_page_t<T> get_raw(const size_t i) const {
    (void)i;
    returned_cache_page_t<T> ret;
    ret.addr = nullptr; ret.size = 0; ret.offset = 0;
    GIDS_BAM_COMPAT_TRAP("array_d_t::get_raw: raw cache pages are not exposed by GIDS");
    return ret;
  }
  __forceinline__ __device__ void release_raw(const size_t i) const { (void)i; }

  __forceinline__ __device__ void *acquire_page_(const size_t i, data_page_t *&page_, size_t &start,
                                                 size_t &end, range_d_t<T> *r_,
                                                 const size_t page) const {
    (void)i; (void)r_; (void)page;
    page_ = nullptr; start = 0; end = 0;
    GIDS_BAM_COMPAT_TRAP("array_d_t::acquire_page_: raw cache pages are not exposed by GIDS");
    return nullptr;
  }
  __forceinline__ __device__ void *acquire_page(const size_t i, data_page_t *&page_, size_t &start,
                                                size_t &end, int64_t &r) const {
    (void)i;
    page_ = nullptr; start = 0; end = 0; r = -1;
    GIDS_BAM_COMPAT_TRAP("array_d_t::acquire_page: raw cache pages are not exposed by GIDS");
    return nullptr;
  }
  __forceinline__ __device__ void release_page(data_page_t *page_, const int64_t r,
                                               const size_t i) const {
    (void)page_; (void)r; (void)i;
  }
};

template <typename T>
struct array_t {
  array_d_t<T> adt;
  array_d_t<T> *d_array_ptr;
  BufferPtr d_array_buff;
  BufferPtr d_ranges_buff;
  BufferPtr d_d_ranges_buff;
  std::vector<range_t<T> *> h_ranges;  // shim: host handles (not owned)

  array_t(const array_t &) = delete;
  array_t &operator=(const array_t &) = delete;

  void print_reset_stats(void) {
    if (!adt.count_accesses) {
      std::cout << "#READ IOs / #Accesses / #Misses / #Hits: simulator-owned (GIDS bam_compat; "
                   "hit/miss are simulator-owned; see the GIDS summary). Set "
                   "GIDS_BAM_COMPAT_COUNT_ACCESSES=1 for shim access counters (changes timing)."
                << std::endl;
      return;
    }
    if (adt.n_ranges == 0) return;
    std::vector<range_d_t<T> > rdt(adt.n_ranges);
    cuda_err_chk(cudaMemcpy(rdt.data(), adt.d_ranges, adt.n_ranges * sizeof(range_d_t<T>),
                            cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < adt.n_ranges; i++) {
      std::cout << std::dec << "#READ IOs: simulator-owned"
                << "\t#Accesses:" << rdt[i].access_cnt
                << "\t#Misses: simulator-owned\t#Hits: simulator-owned"
                << "\tCLSize:" << rdt[i].page_size << std::endl;
      std::cout << "*********************************" << std::endl;
      rdt[i].read_io_cnt = 0;
      rdt[i].access_cnt = 0;
      rdt[i].miss_cnt = 0;
      rdt[i].hit_cnt = 0;
    }
    cuda_err_chk(cudaMemcpy(adt.d_ranges, rdt.data(), adt.n_ranges * sizeof(range_d_t<T>),
                            cudaMemcpyHostToDevice));
  }

  array_t(const uint64_t num_elems, const uint64_t disk_start_offset,
          const std::vector<range_t<T> *> &ranges, uint32_t cudaDevice)
      : adt(), d_array_ptr(nullptr), h_ranges(ranges) {
    static_assert(std::is_trivially_copyable<array_d_t<T> >::value,
                  "array_d_t is copied to the device with cudaMemcpy");
    for (const range_t<T> *range : ranges)
      if (!range) throw error("GIDS bam_compat: array_t received a null range_t");
    adt.n_elems = num_elems;
    adt.start_offset = disk_start_offset;
    adt.n_ranges = ranges.size();
    adt.src = nullptr;
    adt.count_accesses = gids_bam_compat::count_accesses_enabled() ? 1U : 0U;
    d_array_buff = createBuffer(sizeof(array_d_t<T>), cudaDevice);
    d_array_ptr = (array_d_t<T> *)d_array_buff.get();
    d_d_ranges_buff = createBuffer(adt.n_ranges * sizeof(range_d_t<T>), cudaDevice);
    adt.d_ranges = (range_d_t<T> *)d_d_ranges_buff.get();
    for (size_t k = 0; k < adt.n_ranges; k++)
      cuda_err_chk(cudaMemcpy(adt.d_ranges + k, &(ranges[k]->rdt), sizeof(range_d_t<T>),
                              cudaMemcpyHostToDevice));
    cuda_err_chk(cudaMemcpy(d_array_ptr, &adt, sizeof(array_d_t<T>), cudaMemcpyHostToDevice));
  }
};

// ---------------------------------------------------------------------------
// bam_ptr and the element proxy
//
// BaM's `T& operator[]` hands out a reference into a pinned cache page; its
// const overload does not compile in BaM itself, so every benchmark read goes
// through the non-const overload. The shim returns a small proxy instead:
// reading converts through seq_read(); assigning writes through seq_write().
// Verified expression shapes (all benchmarks): `EdgeT next = ptr[i]`,
// `val += ptr[i]`, `shared[k] = ptr[i]`, `Cptr[i] = Aptr[i] + Bptr[i]`,
// `Cptr[i] = val`, `ptr.memref(i)`.
// ---------------------------------------------------------------------------
template <typename T>
struct bam_ref {
  const array_d_t<T> *array;
  size_t index;

  __host__ __device__ bam_ref(const array_d_t<T> *a, size_t i) : array(a), index(i) {}
  bam_ref(const bam_ref &) = default;

  __forceinline__ __device__ operator T() const { return array->seq_read(index); }

  // Assignment is BaM's `T&` store into the pinned page: here the typed
  // storage write. Compound forms are a read followed by a write, as the
  // plain memory operations on BaM's page are (not atomic).
  __forceinline__ __device__ bam_ref &operator=(const T &value) {
    array->seq_write(index, value);
    return *this;
  }
  __forceinline__ __device__ bam_ref &operator=(const bam_ref &other) {
    array->seq_write(index, static_cast<T>(other));
    return *this;
  }
  __forceinline__ __device__ bam_ref &operator+=(const T &value) {
    array->seq_write(index, static_cast<T>(array->seq_read(index) + value));
    return *this;
  }
  __forceinline__ __device__ bam_ref &operator-=(const T &value) {
    array->seq_write(index, static_cast<T>(array->seq_read(index) - value));
    return *this;
  }
  __forceinline__ __device__ bam_ref &operator++() { return *this += T(1); }
  __forceinline__ __device__ bam_ref &operator--() { return *this -= T(1); }
};

template <typename T>
struct bam_ptr {
  data_page_t *page = nullptr;
  array_d_t<T> *array = nullptr;
  size_t start = 0;
  size_t end = 0;
  int64_t range_id = -1;
  T *addr = nullptr;

  __forceinline__ __host__ __device__ bam_ptr(array_d_t<T> *a) { init(a); }
  __forceinline__ __host__ __device__ ~bam_ptr() { fini(); }
  __forceinline__ __host__ __device__ void init(array_d_t<T> *a) { array = a; }
  // Nothing is pinned, so there is nothing to release.
  __forceinline__ __host__ __device__ void fini(void) { page = nullptr; }

  __forceinline__ __device__ T *update_page(const size_t i) {
    (void)i;
    GIDS_BAM_COMPAT_TRAP("bam_ptr::update_page: raw cache pages are not exposed by GIDS");
    return nullptr;
  }

  __forceinline__ __device__ T operator[](const size_t i) const { return array->seq_read(i); }
  __forceinline__ __device__ bam_ref<T> operator[](const size_t i) { return bam_ref<T>(array, i); }

  // BaM returns the cache-page address of element i. There is no host-visible
  // cache page in GIDS; the pointer is nullptr (cc's preload kernel calls this
  // and discards the result).
  __forceinline__ __host__ __device__ T *memref(size_t i) {
    (void)i;
    return nullptr;
  }
};

// ---------------------------------------------------------------------------
// tlb / bam_ptr_tlb: minimal read-through wrappers (no software TLB; the
// simulator owns translation). acquire() traps, release() is a no-op.
// ---------------------------------------------------------------------------
template <simt::thread_scope _scope = simt::thread_scope_device>
struct tlb_entry {
  uint64_t global_id;
  simt::atomic<uint32_t, _scope> state;
  data_page_t *page = nullptr;

  __forceinline__ __host__ __device__ tlb_entry() : global_id(0), state(), page(nullptr) {}
  __forceinline__ __host__ __device__ void init() { global_id = 0; page = nullptr; }
  __forceinline__ __device__ void release(const uint32_t cnt) { (void)cnt; }
  __forceinline__ __device__ void release() {}
};

template <typename T, size_t n = 32, simt::thread_scope _scope = simt::thread_scope_device,
          size_t loc = GLOBAL_>
struct tlb {
  tlb_entry<_scope> entries[n];
  array_d_t<T> *array = nullptr;

  __forceinline__ __host__ __device__ tlb() {}
  __forceinline__ __device__ void init(array_d_t<T> *a) { array = a; }
  __forceinline__ __device__ void fini() {}
  __forceinline__ __device__ T *acquire(const size_t i, const size_t gid, size_t &start, size_t &end,
                                        range_d_t<T> *range, const size_t page_) {
    (void)i; (void)gid; (void)range; (void)page_;
    start = 0; end = 0;
    GIDS_BAM_COMPAT_TRAP("tlb::acquire: raw cache pages are not exposed by GIDS");
    return nullptr;
  }
  __forceinline__ __device__ void release(const size_t gid) { (void)gid; }
};

template <typename T, size_t n = 32, simt::thread_scope _scope = simt::thread_scope_device,
          size_t loc = GLOBAL_>
struct bam_ptr_tlb {
  tlb<T, n, _scope, loc> *tlb_ = nullptr;
  array_d_t<T> *array = nullptr;
  range_d_t<T> *range = nullptr;
  size_t page = 0;
  size_t start = 0;
  size_t end = 0;
  size_t gid = 0;
  T *addr = nullptr;

  __forceinline__ __host__ __device__ bam_ptr_tlb(array_d_t<T> *a, tlb<T, n, _scope, loc> *t) {
    init(a, t);
  }
  __forceinline__ __device__ ~bam_ptr_tlb() { fini(); }
  __forceinline__ __host__ __device__ void init(array_d_t<T> *a, tlb<T, n, _scope, loc> *t) {
    array = a;
    tlb_ = t;
  }
  __forceinline__ __device__ void fini(void) { addr = nullptr; }
  __forceinline__ __device__ void update_page(const size_t i) {
    (void)i;
    GIDS_BAM_COMPAT_TRAP("bam_ptr_tlb::update_page: raw cache pages are not exposed by GIDS");
  }
  __forceinline__ __device__ T operator[](const size_t i) const { return array->seq_read(i); }
  __forceinline__ __device__ bam_ref<T> operator[](const size_t i) { return bam_ref<T>(array, i); }
};

#endif  // __PAGE_CACHE_H__
