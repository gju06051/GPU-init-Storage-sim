// Regression driver linked to the actual simulator runtime (no GPU needed).
#include "gpu_vm.h"

#include <cassert>
#include <cstring>
#include <limits>
#include <string>

int main(int argc, char **argv) {
  assert(argc == 2);
  const std::string test = argv[1];
  gpu_vm::config cfg;
  option_parser_t options = option_parser_create();
  cfg.reg_options(options);
  cfg.mode_opt = const_cast<char *>("full");
  cfg.phys_mem_size = 2ULL << 20;
  cfg.page_size = 65536;
  if (test == "empty-mode") cfg.mode_opt = const_cast<char *>("");
  if (test == "negative-tpcs") cfg.gpc_tpcs_opt = const_cast<char *>("-1");
  if (test == "overflow-tpcs") cfg.gpc_tpcs_opt = const_cast<char *>("4294967296");
  if (test == "huge-tpcs") cfg.gpc_tpcs_opt = const_cast<char *>("18446744073709551616");
  if (test == "numeric-mode") cfg.mode_opt = const_cast<char *>("3");
  if (test == "exhaust-chunk") cfg.policy_opt = const_cast<char *>("chunk_shuffle");
  if (test == "exhaust-page") cfg.policy_opt = const_cast<char *>("page_shuffle");
  if (test == "identity-pa-overflow") cfg.page_size = 2097152;
  if (test == "topology-clipping") {
    cfg.gpc_entries = 8;
    cfg.gpc_tpcs_opt = const_cast<char *>("1,4294967295");
  }
  if (test == "large-sm-group") {
    cfg.sms_per_tpc = std::numeric_limits<unsigned>::max();
    cfg.gpc_entries = 8;
  }
  if (test == "ideal-queue") {
    cfg.mode_opt = const_cast<char *>("ideal_l2tlb");
    cfg.l2_queue_entries = 1;
  }
  if (test == "wide-pte" || test == "wide-identity" || test == "wide-64k") {
    cfg.pt_format_opt = const_cast<char *>("nvidia_v3");
    cfg.page_size = test == "wide-64k" ? 65536 : 4096;
    if (test == "wide-identity") cfg.policy_opt = const_cast<char *>("identity");
  }
  cfg.finalize();
  if (test == "selftest") return gpu_vm::self_test(cfg, stdout) ? 1 : 0;
  if (test == "topology-clipping") {
    gpu_vm::gmmu mmu(cfg, nullptr, nullptr, {0, 0}, 1);
    assert(mmu.num_gpcs() == 2);
  }
  if (test == "large-sm-group") {
    gpu_vm::gmmu mmu(cfg, nullptr, nullptr, {0, 0}, 1);
    assert(mmu.num_gpcs() == 1);
    assert(mmu.l1(0) && mmu.l1(1));
  }
  if (test == "ideal-queue") {
    gpu_vm::gmmu mmu(cfg, nullptr, nullptr, {0, 0}, 1);
    assert(mmu.accepting_l1_miss());
    mmu.l1_miss(0, 0, 0);
    assert(!mmu.accepting_l1_miss());
  }
  if (test == "same-cycle-lru") {
    gpu_vm::tlb_array tlb;
    tlb.init(2, 0);
    tlb.fill(0, 100, 7);
    tlb.fill(1, 101, 7);
    assert(tlb.lookup(0, nullptr, 7));
    tlb.fill(2, 102, 7);
    assert(tlb.probe(0) && !tlb.probe(1) && tlb.probe(2));
    // probe() must not refresh recency.
    assert(tlb.probe(0));
    tlb.fill(3, 103, 7);
    assert(!tlb.probe(0) && tlb.probe(2) && tlb.probe(3));
  }
  if (test == "untouched-owner") {
    for (unsigned policy = 0; policy < 4; ++policy) {
      gpu_vm::config c = cfg;
      c.policy = policy;
      gpu_vm::stats a, b;
      gpu_vm::page_table untouched(c, &a), reference(c, &b);
      const new_addr_type va = GLOBAL_HEAP_START + (8ULL << 20);
      untouched.map_range(va, 3 * c.page_size);
      for (unsigned i = 0; i < 3; ++i) {
        const new_addr_type vpn = (va >> c.page_shift) + i;
        new_addr_type owner = 0;
        assert(untouched.frame_owner(reference.pfn(vpn), &owner));
        assert(owner == vpn);
      }
      assert(a.pages_touched == 0);
    }
  }
  gpu_vm::stats stats;
  gpu_vm::page_table pt(cfg, &stats);
  const new_addr_type heap = GLOBAL_HEAP_START;
  const new_addr_type max = std::numeric_limits<new_addr_type>::max();
  if (test == "wide-pte") {
    pt.pte_addr((1ULL << 56) >> cfg.page_shift, cfg.walk_steps - 1);
  } else if (test == "wide-identity") {
    pt.translate(1ULL << 56);
  } else if (test == "wide-64k") {
    for (unsigned step = 0; step < cfg.walk_steps; ++step)
      assert(pt.pte_addr(0, step) != pt.pte_addr((1ULL << 56) >> 16, step));
  } else if (test == "outside-va-format") {
    pt.translate(1ULL << 48);
  } else if (test == "raw-namespace-overlap") {
    pt.map_identity(heap, 1ULL << 48, 65536);
  } else if (test == "exhaust" || test == "exhaust-chunk" || test == "exhaust-page") {
    for (unsigned i = 0; i <= 32; ++i) pt.pfn((heap >> cfg.page_shift) + i);
  } else if (test == "range-overflow") {
    pt.map_range(max - 10, 20);
  } else if (test == "rounding-overflow") {
    pt.map_range(max - 65536, 65536);
  } else if (test == "identity-overflow") {
    pt.map_identity(max - 10, max - 10, 20);
  } else if (test == "identity-pa-overflow") {
    pt.map_identity(heap, max - cfg.page_size + 1, 2ULL * cfg.page_size);
  } else if (test == "identity-retarget") {
    pt.pfn(heap >> 16);
    pt.map_identity(heap, 0, 65536);
  } else if (test == "identity-alias") {
    pt.map_identity(heap, 0, 65536);
    pt.map_identity(heap + 65536, 0, 65536);
    pt.pfn(heap >> 16);
    pt.pfn((heap >> 16) + 1);
  } else if (test == "last-free") {
    const new_addr_type vpn = heap >> 16;
    for (unsigned i = 0; i < 31; ++i) assert(pt.pfn(vpn + i) == i);
    assert(pt.pfn(vpn + 32) == 31);
    assert(stats.map_collisions == 31);
  } else if (test == "numeric-mode") {
    assert(cfg.mode == gpu_vm::VM_MODE_FULL);
  } else if (test == "ranges") {
    pt.map_range(heap + 65536 + 1, 65536);
    pt.map_range(heap, 65536);
    pt.map_range(heap + 3 * 65536, 1);
    for (unsigned i = 0; i < 4; ++i) assert(pt.is_mapped((heap >> 16) + i));
    assert(!pt.is_mapped((heap >> 16) + 4));
    pt.map_range(max, 0);
    assert(stats.eager_ranges == 3);
  } else if (test == "collision") {
    const new_addr_type vpn = heap >> 16;
    assert(pt.pfn(vpn) == 0);
    assert(pt.pfn(vpn + 32) == 1);
    assert(pt.pfn(vpn + 32) == 1);
    new_addr_type owner = 0;
    assert(pt.frame_owner(1, &owner) && owner == vpn + 32);
    assert(stats.map_collisions == 1 && stats.pages_touched == 2);
  }
  option_parser_destroy(options);
  return 0;
}
