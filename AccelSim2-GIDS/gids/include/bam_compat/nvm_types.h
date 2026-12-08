#ifndef __NVM_TYPES_H__
#define __NVM_TYPES_H__

// GIDS bam_compat shim of BaM include/nvm_types.h.
//
// Plain records with the field names the benchmarks and the other shim headers
// reference. There is no libnvm, no `<simt/atomic>` and no NVMe controller
// behind them; the simulator owns queueing and cache state.

#include <stddef.h>
#include <stdint.h>

#include "gids_bam_compat.h"

// ---------------------------------------------------------------------------
// Minimal `simt` namespace (BaM uses libcu++'s cuda::std::atomic lineage).
//
// This is a host-side shell: the operations are plain, NON-ATOMIC loads and
// stores intended for constructors and host-side statistics. No in-scope
// benchmark performs a simt::atomic operation in device code through CUDA
// atomics (M5: the raw-queue benchmarks' ctrl_counter / queue_counter
// fetch_adds); the host side stays a plain shell for constructors and
// statistics.
// ---------------------------------------------------------------------------
// Device atomic helpers behind simt::atomic (M5): CUDA's atomics for the
// widths BaM uses (32/64-bit unsigned, 32-bit signed).
namespace gids_bam_compat {
#if defined(__CUDA_ARCH__)
// Dispatch on width so uint64_t (unsigned long on Linux) and unsigned long
// long share the 64-bit CUDA atomics; 32-bit types use the unsigned forms
// (two's complement makes add/or/and/xor/cas identical for int).
template <typename T> __device__ inline T atomic_add(T *p, T v) {
  if constexpr (sizeof(T) == 8) return static_cast<T>(atomicAdd(reinterpret_cast<unsigned long long *>(p), static_cast<unsigned long long>(v)));
  else return static_cast<T>(atomicAdd(reinterpret_cast<unsigned int *>(p), static_cast<unsigned int>(v)));
}
template <typename T> __device__ inline T atomic_or(T *p, T v) {
  if constexpr (sizeof(T) == 8) return static_cast<T>(atomicOr(reinterpret_cast<unsigned long long *>(p), static_cast<unsigned long long>(v)));
  else return static_cast<T>(atomicOr(reinterpret_cast<unsigned int *>(p), static_cast<unsigned int>(v)));
}
template <typename T> __device__ inline T atomic_and(T *p, T v) {
  if constexpr (sizeof(T) == 8) return static_cast<T>(atomicAnd(reinterpret_cast<unsigned long long *>(p), static_cast<unsigned long long>(v)));
  else return static_cast<T>(atomicAnd(reinterpret_cast<unsigned int *>(p), static_cast<unsigned int>(v)));
}
template <typename T> __device__ inline T atomic_xor(T *p, T v) {
  if constexpr (sizeof(T) == 8) return static_cast<T>(atomicXor(reinterpret_cast<unsigned long long *>(p), static_cast<unsigned long long>(v)));
  else return static_cast<T>(atomicXor(reinterpret_cast<unsigned int *>(p), static_cast<unsigned int>(v)));
}
template <typename T> __device__ inline T atomic_exchange(T *p, T v) {
  if constexpr (sizeof(T) == 8) return static_cast<T>(atomicExch(reinterpret_cast<unsigned long long *>(p), static_cast<unsigned long long>(v)));
  else return static_cast<T>(atomicExch(reinterpret_cast<unsigned int *>(p), static_cast<unsigned int>(v)));
}
template <typename T> __device__ inline T atomic_cas(T *p, T c, T v) {
  if constexpr (sizeof(T) == 8) return static_cast<T>(atomicCAS(reinterpret_cast<unsigned long long *>(p), static_cast<unsigned long long>(c), static_cast<unsigned long long>(v)));
  else return static_cast<T>(atomicCAS(reinterpret_cast<unsigned int *>(p), static_cast<unsigned int>(c), static_cast<unsigned int>(v)));
}
#endif
}  // namespace gids_bam_compat

namespace simt {

enum memory_order {
  memory_order_relaxed,
  memory_order_consume,
  memory_order_acquire,
  memory_order_release,
  memory_order_acq_rel,
  memory_order_seq_cst
};

enum thread_scope {
  thread_scope_system,
  thread_scope_device,
  thread_scope_block,
  thread_scope_thread
};

template <typename T, thread_scope Scope = thread_scope_system>
struct atomic {
  T value;

  atomic() = default;  // trivially default constructible, like pre-C++20 std::atomic
  __host__ __device__ atomic(T initial) : value(initial) {}
#if defined(__CUDA_ARCH__)
  // Device side (M5, raw-queue benchmarks): CUDA atomics on the same word.
  // simt's memory orders collapse to the hardware's relaxed atomics plus
  // __threadfence() for acquire/release/seq_cst, which is what libcu++ emits
  // for device-scope atomics on sm_70+.
  __device__ static void fence(memory_order order) {
    if (order != memory_order_relaxed) __threadfence();
  }
  __device__ T load(memory_order order = memory_order_seq_cst) const {
    T current = *reinterpret_cast<const volatile T *>(&value);
    fence(order);
    return current;
  }
  __device__ void store(T desired, memory_order order = memory_order_seq_cst) {
    fence(order);
    *reinterpret_cast<volatile T *>(&value) = desired;
  }
  __device__ T exchange(T desired, memory_order order = memory_order_seq_cst) {
    fence(order);
    T old = ::gids_bam_compat::atomic_exchange(&value, desired);
    fence(order);
    return old;
  }
  __device__ T fetch_add(T operand, memory_order order = memory_order_seq_cst) {
    fence(order);
    T old = ::gids_bam_compat::atomic_add(&value, operand);
    fence(order);
    return old;
  }
  __device__ T fetch_sub(T operand, memory_order order = memory_order_seq_cst) {
    return fetch_add(static_cast<T>(T(0) - operand), order);
  }
  __device__ T fetch_or(T operand, memory_order order = memory_order_seq_cst) {
    fence(order);
    T old = ::gids_bam_compat::atomic_or(&value, operand);
    fence(order);
    return old;
  }
  __device__ T fetch_and(T operand, memory_order order = memory_order_seq_cst) {
    fence(order);
    T old = ::gids_bam_compat::atomic_and(&value, operand);
    fence(order);
    return old;
  }
  __device__ T fetch_xor(T operand, memory_order order = memory_order_seq_cst) {
    fence(order);
    T old = ::gids_bam_compat::atomic_xor(&value, operand);
    fence(order);
    return old;
  }
  __device__ bool compare_exchange_weak(T &expected, T desired,
                                        memory_order success = memory_order_seq_cst,
                                        memory_order failure = memory_order_seq_cst) {
    fence(success);
    T old = ::gids_bam_compat::atomic_cas(&value, expected, desired);
    fence(old == expected ? success : failure);
    if (old == expected) return true;
    expected = old;
    return false;
  }
  __device__ bool compare_exchange_strong(T &expected, T desired,
                                          memory_order success = memory_order_seq_cst,
                                          memory_order failure = memory_order_seq_cst) {
    return compare_exchange_weak(expected, desired, success, failure);
  }
  __device__ operator T() const { return load(); }
  __device__ atomic &operator=(T desired) { store(desired); return *this; }
#else
  __host__ T load(memory_order = memory_order_seq_cst) const { return value; }
  __host__ void store(T desired, memory_order = memory_order_seq_cst) { value = desired; }
  __host__ T exchange(T desired, memory_order = memory_order_seq_cst) {
    T old = value; value = desired; return old;
  }
  __host__ T fetch_add(T operand, memory_order = memory_order_seq_cst) {
    T old = value; value = static_cast<T>(value + operand); return old;
  }
  __host__ T fetch_sub(T operand, memory_order = memory_order_seq_cst) {
    T old = value; value = static_cast<T>(value - operand); return old;
  }
  __host__ T fetch_or(T operand, memory_order = memory_order_seq_cst) {
    T old = value; value = static_cast<T>(value | operand); return old;
  }
  __host__ T fetch_and(T operand, memory_order = memory_order_seq_cst) {
    T old = value; value = static_cast<T>(value & operand); return old;
  }
  __host__ T fetch_xor(T operand, memory_order = memory_order_seq_cst) {
    T old = value; value = static_cast<T>(value ^ operand); return old;
  }
  __host__ bool compare_exchange_weak(T &expected, T desired,
                                      memory_order = memory_order_seq_cst,
                                      memory_order = memory_order_seq_cst) {
    if (value == expected) { value = desired; return true; }
    expected = value;
    return false;
  }
  __host__ bool compare_exchange_strong(T &expected, T desired,
                                        memory_order success = memory_order_seq_cst,
                                        memory_order failure = memory_order_seq_cst) {
    return compare_exchange_weak(expected, desired, success, failure);
  }
  __host__ operator T() const { return value; }
  __host__ atomic &operator=(T desired) { value = desired; return *this; }
#endif
};

}  // namespace simt

// NVM controller handle (BaM: filled by libnvm from BAR0; here: a record).
typedef struct {
  size_t page_size;       // Memory page size used by the controller (MPS)
  uint8_t dstrd;          // Doorbell stride (encoded)
  uint64_t timeout;       // Controller timeout in milliseconds
  uint32_t max_qs;        // Maximum queue entries supported
  size_t mm_size;         // Size of memory-mapped region (0: no BAR model)
  volatile void *mm_ptr;  // BAR0 pointer (always nullptr in the shim)
} nvm_ctrl_t;

struct nvm_admin_reference;
typedef struct nvm_admin_reference *nvm_aq_ref;

// DMA mapping descriptor. `ioaddrs` is a pointer rather than BaM's flexible
// array member so the record stays standard C++; nothing in the shim performs
// DMA, the addresses are synthetic.
typedef struct {
  void *vaddr;
  int8_t local;
  int8_t contiguous;
  size_t page_size;
  size_t n_ioaddrs;
  uint64_t *ioaddrs;
} nvm_dma_t;

typedef simt::atomic<uint32_t, simt::thread_scope_device> padded_struct_pc;

#define CACHELINE_SIZE (128)
#define STATES_PER_CACHELINE (CACHELINE_SIZE / sizeof(padded_struct_pc))

typedef struct __align__(32) {
  simt::atomic<uint32_t, simt::thread_scope_device> val;
} __attribute__((aligned(32))) padded_struct;

// NVM queue descriptor (layout-compatible field names; never driven).
typedef struct {
  simt::atomic<uint32_t, simt::thread_scope_device> head_lock;
  uint8_t pad0[28];
  simt::atomic<uint32_t, simt::thread_scope_device> tail_lock;
  uint8_t pad1[28];
  simt::atomic<uint32_t, simt::thread_scope_device> head;
  uint8_t pad2[28];
  simt::atomic<uint32_t, simt::thread_scope_device> tail;
  uint8_t pad3[28];
  simt::atomic<uint32_t, simt::thread_scope_system> tail_copy;
  uint8_t pad4[28];
  simt::atomic<uint32_t, simt::thread_scope_system> head_copy;
  uint8_t pad5[28];
  simt::atomic<uint32_t, simt::thread_scope_device> in_ticket;
  uint8_t pad6[28];
  simt::atomic<uint32_t, simt::thread_scope_device> cid_ticket;
  padded_struct *tickets;
  padded_struct *head_mark;
  padded_struct *tail_mark;
  padded_struct *cid;
  padded_struct *pos_locks;
  uint16_t *clean_cid;
  uint32_t qs_minus_1;
  uint32_t qs_log2;
  uint16_t no;
  uint16_t es;
  uint32_t qs;
  int8_t phase;
  int8_t local;
  uint32_t last;
  volatile uint32_t *db;
  volatile void *vaddr;
  uint64_t ioaddr;
} nvm_queue_t;

typedef struct __align__(32) {
  volatile void *vaddr;
  int16_t local;
  size_t page_size;
  uint64_t ioaddr;
} __attribute__((aligned(32))) nvm_prp_list_t;

typedef struct __align__(16) {
  volatile uint32_t dword[4];
} __attribute__((aligned(16))) nvm_cpl_t;

typedef struct __align__(64) {
  uint32_t dword[16];
} __attribute__((aligned(64))) nvm_cmd_t;

struct nvm_ctrl_info {
  uint32_t nvme_version;
  size_t page_size;
  size_t db_stride;
  uint64_t timeout;
  int contiguous;
  uint16_t max_entries;
  uint8_t pci_vendor[4];
  char serial_no[20];
  char model_no[40];
  char firmware[8];
  size_t max_data_size;
  size_t max_data_pages;
  size_t cq_entry_size;
  size_t sq_entry_size;
  size_t max_out_cmds;
  size_t max_n_ns;
};

struct nvm_ns_info {
  uint32_t ns_id;
  size_t size;
  size_t capacity;
  size_t utilization;
  size_t lba_data_size;
  size_t metadata_size;
};

#endif /* __NVM_TYPES_H__ */
