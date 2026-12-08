// Single-GPU virtual-memory (address-translation) timing model for GIDS.
// See gpu_vm.h for the design lineage and the Zoon17/gpgpu-sim-mcm-vm
// (BSD 3-Clause, Copyright (c) 2023-2026 Junhyeok Park) attribution.

#include "gpu_vm.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "gpu-sim.h"
#include "mem_fetch.h"
#include "uarch_trace.h"

namespace gpu_vm {

static const char *const k_mode_names[] = {"off", "ideal", "ideal_l2tlb",
                                           "full"};
static const char *const k_policy_names[] = {"contiguous", "chunk_shuffle",
                                             "page_shuffle", "identity"};
static const char *const k_pt_format_names[] = {"x86_4level", "nvidia_v2",
                                                "nvidia_v3"};
static const char *const k_index_names[] = {"modulo", "xor"};

const char *mode_name(unsigned mode) {
  return mode < 4 ? k_mode_names[mode] : "invalid";
}
const char *policy_name(unsigned policy) {
  return policy < 4 ? k_policy_names[policy] : "invalid";
}

static void vm_fatal(const char *msg) {
  fprintf(stderr, "GPU VM configuration error: %s\n", msg);
  fflush(stderr);
  abort();
}

// strtoul accepts empty strings, signs and values wider than unsigned.
// Keep the numeric spelling shared by enum options and GPC topology strict.
static bool parse_unsigned(const char *text, unsigned *value) {
  if (!text || !*text) return false;
  for (const char *p = text; *p; ++p)
    if (*p < '0' || *p > '9') return false;
  errno = 0;
  char *end = nullptr;
  const unsigned long parsed = strtoul(text, &end, 10);
  if (errno == ERANGE || *end ||
      parsed > std::numeric_limits<unsigned>::max()) return false;
  *value = static_cast<unsigned>(parsed);
  return true;
}

static unsigned parse_choice(const char *opt, const char *const *names,
                             unsigned n, const char *what) {
  if (!opt) vm_fatal(what);
  for (unsigned i = 0; i < n; ++i) {
    if (!strcmp(opt, names[i])) return i;
  }
  unsigned v = 0;
  if (parse_unsigned(opt, &v) && v < n) return v;
  fprintf(stderr, "GPU VM configuration error: unknown %s '%s'\n", what, opt);
  abort();
}

static unsigned log2_exact(unsigned long long v) {
  unsigned s = 0;
  while ((1ULL << s) < v) ++s;
  return s;
}

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------
config::config() {
  mode_opt = nullptr;
  policy_opt = nullptr;
  pt_format_opt = nullptr;
  gpc_tpcs_opt = nullptr;
  gpc_index_opt = nullptr;
  l2_index_opt = nullptr;
  mode = VM_MODE_OFF;
  policy = MAP_CONTIGUOUS;
  page_size = 65536;
  page_shift = 16;
  map_seed = 1;
  phys_mem_size = 80ULL << 30;
  pa_namespace_bit = 48;
  l1_entries = l1_assoc = l1_latency = l1_ports = 0;
  l1_mshr_entries = l1_mshr_merge = 0;
  sms_per_tpc = 1;
  gpc_entries = gpc_assoc = gpc_latency = gpc_ports = 0;
  gpc_mshr_entries = gpc_mshr_merge = 0;
  gpc_sub_entries = 1;
  gpc_index = TLB_INDEX_MODULO;
  l2_entries = l2_assoc = l2_latency = l2_ports = 0;
  l2_far_latency = 0;
  l2_mshr_entries = l2_mshr_merge = l2_queue_entries = 0;
  l2_sub_entries = 1;
  l2_index = TLB_INDEX_MODULO;
  l2_slices = 1;
  l2_victim_entries = 0;
  walk_fill_range = false;
  num_walkers = walk_queue_entries = 0;
  pwc_entries = pwc_assoc = pwc_latency = pwc_ports = 0;
  pte_inject_per_cluster = 1;
  translated_scan = 8;
  gids_va_base = 1ULL << 45;
  flush_at_kernel_launch = false;
  self_test = false;
  progress_interval = 0;
  pt_format = PT_X86_4LEVEL;
  walk_steps = 0;
  for (unsigned s = 0; s < MAX_WALK_STEPS; ++s) {
    step_low_bit[s] = 0;
    step_index_bits[s] = 0;
    step_entry_bytes[s] = PTE_BYTES;
  }
}

void config::reg_options(option_parser_t opp) {
  // Defaults: SoftWalker (MICRO'25) Table 3 research baseline where it gives a
  // value, Zoon17 tested config (ports, PWC latency) otherwise.  These are
  // RTX 3070-class simulation parameters, NOT measured H100 hardware values;
  // see docs/address_translation/design.md, "Default parameters".
  option_parser_register(opp, "-vm_mode", OPT_CSTR, &mode_opt,
                         "GPU address translation: off | ideal | ideal_l2tlb "
                         "| full (docs/address_translation/design.md)",
                         "off");
  option_parser_register(opp, "-vm_page_size", OPT_UINT32, &page_size,
                         "translation page size in bytes (4096, 65536 or "
                         "2097152; one size per run)",
                         "65536");
  option_parser_register(opp, "-vm_mapping_policy", OPT_CSTR, &policy_opt,
                         "VA->PA placement: contiguous | chunk_shuffle | "
                         "page_shuffle | identity",
                         "contiguous");
  option_parser_register(opp, "-vm_mapping_seed", OPT_UINT64, &map_seed,
                         "seed of the shuffle placement policies", "1");
  option_parser_register(opp, "-vm_phys_mem_size", OPT_UINT64, &phys_mem_size,
                         "bytes of physical data frames (multiple of 2 MiB)",
                         "85899345920");
  option_parser_register(opp, "-vm_pa_namespace_bit", OPT_UINT32,
                         &pa_namespace_bit,
                         "address bit that tags translated physical addresses",
                         "48");
  option_parser_register(opp, "-vm_l1_tlb_entries", OPT_UINT32, &l1_entries,
                         "per-SM L1 TLB entries", "32");
  option_parser_register(opp, "-vm_l1_tlb_assoc", OPT_UINT32, &l1_assoc,
                         "per-SM L1 TLB associativity (0 = fully assoc.)",
                         "0");
  option_parser_register(opp, "-vm_l1_tlb_latency", OPT_UINT32, &l1_latency,
                         "L1 TLB lookup latency (core cycles)", "10");
  option_parser_register(opp, "-vm_l1_tlb_ports", OPT_UINT32, &l1_ports,
                         "L1 TLB lookups per SM per core cycle", "4");
  option_parser_register(opp, "-vm_l1_tlb_mshr_entries", OPT_UINT32,
                         &l1_mshr_entries, "L1 TLB MSHR entries (pages)",
                         "32");
  option_parser_register(opp, "-vm_l1_tlb_mshr_merge", OPT_UINT32,
                         &l1_mshr_merge,
                         "max requests per L1 TLB MSHR entry", "192");
  // Published-hardware structures (docs/address_translation/hw_profile.md).
  // Their defaults keep the paper-profile model unchanged.
  option_parser_register(opp, "-vm_pt_format", OPT_CSTR, &pt_format_opt,
                         "page-table format: x86_4level | nvidia_v2 (49-bit, "
                         "PD3..PD0+PT) | nvidia_v3 (57-bit, PD4..PD0+PT)",
                         "x86_4level");
  option_parser_register(opp, "-vm_sms_per_tpc", OPT_UINT32, &sms_per_tpc,
                         "SMs sharing one L1 TLB array (a TPC)", "1");
  option_parser_register(opp, "-vm_gpc_tpcs", OPT_CSTR, &gpc_tpcs_opt,
                         "TPCs of each GPC in SM order, comma separated "
                         "(empty = one GPC)",
                         "");
  option_parser_register(opp, "-vm_gpc_tlb_entries", OPT_UINT32, &gpc_entries,
                         "per-GPC TLB entries between the L1 TLBs and the "
                         "shared TLB (0 disables the level)",
                         "0");
  option_parser_register(opp, "-vm_gpc_tlb_assoc", OPT_UINT32, &gpc_assoc,
                         "per-GPC TLB associativity (0 = fully assoc.)", "8");
  option_parser_register(opp, "-vm_gpc_tlb_latency", OPT_UINT32, &gpc_latency,
                         "L1-miss to GPC TLB lookup latency (core cycles)",
                         "9");
  option_parser_register(opp, "-vm_gpc_tlb_ports", OPT_UINT32, &gpc_ports,
                         "GPC TLB lookups per GPC per core cycle", "4");
  option_parser_register(opp, "-vm_gpc_tlb_mshr_entries", OPT_UINT32,
                         &gpc_mshr_entries, "GPC TLB MSHR entries (pages)",
                         "128");
  option_parser_register(opp, "-vm_gpc_tlb_mshr_merge", OPT_UINT32,
                         &gpc_mshr_merge,
                         "max L1 misses per GPC TLB MSHR entry (0 = SMs of "
                         "the GPC)",
                         "0");
  option_parser_register(opp, "-vm_gpc_tlb_sub_entries", OPT_UINT32,
                         &gpc_sub_entries,
                         "translations per GPC TLB entry (pages of one "
                         "aligned range; power of 2, <= 16)",
                         "1");
  option_parser_register(opp, "-vm_gpc_tlb_index", OPT_CSTR, &gpc_index_opt,
                         "GPC TLB set index: modulo | xor", "modulo");
  option_parser_register(opp, "-vm_l2_tlb_sub_entries", OPT_UINT32,
                         &l2_sub_entries,
                         "translations per shared TLB entry (power of 2, "
                         "<= 16)",
                         "1");
  option_parser_register(opp, "-vm_l2_tlb_index", OPT_CSTR, &l2_index_opt,
                         "shared TLB set index: modulo | xor", "modulo");
  option_parser_register(opp, "-vm_l2_tlb_slices", OPT_UINT32, &l2_slices,
                         "shared TLB slices (1 or 2; slice = XOR of VA[46:25])",
                         "1");
  option_parser_register(opp, "-vm_l2_tlb_victim_entries", OPT_UINT32,
                         &l2_victim_entries,
                         "victim-buffer entries per shared TLB slice (holds "
                         "the evictions of one set at a time)",
                         "0");
  option_parser_register(opp, "-vm_walk_fill_range", OPT_BOOL, &walk_fill_range,
                         "a walk reads the leaf entries of its whole shared-TLB "
                         "sub-entry range and installs every mapped page of "
                         "the range; a GPC TLB fill copies the shared entry",
                         "0");
  option_parser_register(opp, "-vm_l2_tlb_entries", OPT_UINT32, &l2_entries,
                         "shared L2 TLB entries", "1024");
  option_parser_register(opp, "-vm_l2_tlb_assoc", OPT_UINT32, &l2_assoc,
                         "shared L2 TLB associativity (0 = fully assoc.)",
                         "16");
  option_parser_register(opp, "-vm_l2_tlb_latency", OPT_UINT32, &l2_latency,
                         "L1-miss to L2 TLB lookup latency (core cycles)",
                         "80");
  option_parser_register(opp, "-vm_l2_tlb_far_latency", OPT_UINT32,
                         &l2_far_latency,
                         "extra shared-TLB latency for the SMs on the L2's "
                         "side B (-gpgpu_l2_far_sms); default 0",
                         "0");
  option_parser_register(opp, "-vm_l2_tlb_ports", OPT_UINT32, &l2_ports,
                         "L2 TLB lookups per core cycle", "8");
  option_parser_register(opp, "-vm_l2_tlb_mshr_entries", OPT_UINT32,
                         &l2_mshr_entries, "L2 TLB MSHR entries (pages)",
                         "128");
  option_parser_register(opp, "-vm_l2_tlb_mshr_merge", OPT_UINT32,
                         &l2_mshr_merge,
                         "max L1 misses per L2 TLB MSHR entry (0 = number of "
                         "SMs: one waiter bit per requesting L1 TLB)",
                         "0");
  option_parser_register(opp, "-vm_l2_tlb_queue_entries", OPT_UINT32,
                         &l2_queue_entries,
                         "L2 TLB input queue capacity (0 = bounded only by "
                         "the L1 MSHRs)",
                         "0");
  option_parser_register(opp, "-vm_page_walkers", OPT_UINT32, &num_walkers,
                         "hardware page-table walkers", "32");
  option_parser_register(opp, "-vm_page_walk_queue_entries", OPT_UINT32,
                         &walk_queue_entries,
                         "page-walk queue (PWB) entries waiting for a walker",
                         "128");
  option_parser_register(opp, "-vm_pwc_entries", OPT_UINT32, &pwc_entries,
                         "page-walk cache entries (0 disables the PWC)",
                         "32");
  option_parser_register(opp, "-vm_pwc_assoc", OPT_UINT32, &pwc_assoc,
                         "page-walk cache associativity (0 = fully assoc.)",
                         "0");
  option_parser_register(opp, "-vm_pwc_latency", OPT_UINT32, &pwc_latency,
                         "page-walk cache lookup latency (core cycles)",
                         "10");
  option_parser_register(opp, "-vm_pwc_ports", OPT_UINT32, &pwc_ports,
                         "page-walk cache lookups per core cycle", "4");
  option_parser_register(opp, "-vm_pte_inject_per_cluster", OPT_UINT32,
                         &pte_inject_per_cluster,
                         "PTE reads one cluster may inject per core cycle",
                         "1");
  option_parser_register(opp, "-vm_translated_scan", OPT_UINT32,
                         &translated_scan,
                         "translated requests the LDST unit examines per "
                         "cycle when re-injecting",
                         "8");
  option_parser_register(opp, "-vm_gids_va_base", OPT_UINT64, &gids_va_base,
                         "VA of the GIDS backend's modeled HBM region when its "
                         "native children go through the SMs "
                         "(GIDS_NATIVE_CHILD_PATH); 2 MiB aligned, far from "
                         "the heap",
                         "35184372088832");
  option_parser_register(opp, "-vm_flush_at_kernel_launch", OPT_BOOL,
                         &flush_at_kernel_launch,
                         "invalidate every TLB and the PWC at kernel launch",
                         "0");
  option_parser_register(opp, "-vm_progress_interval", OPT_UINT64,
                         &progress_interval,
                         "print a gpu_vm_progress line every N core cycles "
                         "(0 = never)",
                         "0");
  option_parser_register(opp, "-vm_selftest", OPT_BOOL, &self_test,
                         "run the translation-model unit checks at startup "
                         "and abort on failure",
                         "0");
}

void config::finalize() {
  mode = parse_choice(mode_opt, k_mode_names, 4, "-vm_mode");
  policy = parse_choice(policy_opt, k_policy_names, 4, "-vm_mapping_policy");
  if (page_size != 4096 && page_size != 65536 && page_size != 2097152)
    vm_fatal("-vm_page_size must be 4096, 65536 or 2097152");
  page_shift = log2_exact(page_size);
  pt_format = parse_choice(pt_format_opt, k_pt_format_names, 3, "-vm_pt_format");
  gpc_index = parse_choice(gpc_index_opt, k_index_names, 2, "-vm_gpc_tlb_index");
  l2_index = parse_choice(l2_index_opt, k_index_names, 2, "-vm_l2_tlb_index");
  gpc_tpcs.clear();
  if (gpc_tpcs_opt && *gpc_tpcs_opt) {
    std::string list(gpc_tpcs_opt);
    size_t pos = 0;
    while (pos <= list.size()) {
      const size_t comma = list.find(',', pos);
      const std::string item =
          list.substr(pos, comma == std::string::npos ? std::string::npos
                                                      : comma - pos);
      unsigned v = 0;
      if (!parse_unsigned(item.c_str(), &v) || v == 0)
        vm_fatal("-vm_gpc_tpcs must be a comma-separated list of positive "
                 "TPC counts");
      gpc_tpcs.push_back(v);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  if (!enabled()) return;
  if (phys_mem_size == 0 || phys_mem_size % (1ULL << CHUNK_SHIFT))
    vm_fatal("-vm_phys_mem_size must be a non-zero multiple of 2 MiB");
  if (pa_namespace_bit < VA_BITS || pa_namespace_bit > 60)
    vm_fatal("-vm_pa_namespace_bit must be in [48, 60]");
  if (phys_mem_size >= (1ULL << 47))
    vm_fatal("-vm_phys_mem_size must stay below 2^47 (page tables live above)");
  auto check_array = [](unsigned entries, unsigned assoc, const char *name) {
    if (entries == 0) {
      fprintf(stderr, "GPU VM configuration error: %s entries must be > 0\n",
              name);
      abort();
    }
    if (assoc != 0 && assoc < entries && entries % assoc != 0) {
      fprintf(stderr,
              "GPU VM configuration error: %s entries must be a multiple of "
              "the associativity\n",
              name);
      abort();
    }
  };
  check_array(l1_entries, l1_assoc, "L1 TLB");
  check_array(l2_entries, l2_assoc, "L2 TLB");
  auto pow2 = [](unsigned v) { return v != 0 && (v & (v - 1)) == 0; };
  if (!pow2(gpc_sub_entries) || gpc_sub_entries > MAX_TLB_SUB_ENTRIES ||
      !pow2(l2_sub_entries) || l2_sub_entries > MAX_TLB_SUB_ENTRIES)
    vm_fatal("TLB sub-entries must be a power of 2 no larger than 16");
  if (sms_per_tpc == 0) vm_fatal("-vm_sms_per_tpc must be > 0");
  if (l2_slices != 1 && l2_slices != 2)
    vm_fatal("-vm_l2_tlb_slices must be 1 or 2");
  {
    const unsigned ways =
        (l2_assoc == 0 || l2_assoc >= l2_entries) ? l2_entries : l2_assoc;
    const unsigned sets = l2_entries / ways;
    if (sets % l2_slices)
      vm_fatal("shared TLB sets must divide evenly among the slices");
    if (l2_index == TLB_INDEX_XOR && !pow2(sets / l2_slices))
      vm_fatal("an XOR-indexed shared TLB needs a power-of-2 number of sets "
               "per slice");
  }
  if (gpc_enabled()) {
    check_array(gpc_entries, gpc_assoc, "GPC TLB");
    if (gpc_ports == 0 || gpc_mshr_entries == 0)
      vm_fatal("GPC TLB ports and MSHR entries must be > 0");
    const unsigned ways =
        (gpc_assoc == 0 || gpc_assoc >= gpc_entries) ? gpc_entries : gpc_assoc;
    if (gpc_index == TLB_INDEX_XOR && !pow2(gpc_entries / ways))
      vm_fatal("an XOR-indexed GPC TLB needs a power-of-2 number of sets");
  }
  if (pwc_entries) check_array(pwc_entries, pwc_assoc, "page-walk cache");
  if (l1_ports == 0 || l2_ports == 0 || l1_mshr_entries == 0 ||
      l1_mshr_merge == 0 || l2_mshr_entries == 0)
    vm_fatal("TLB ports and MSHR entries/merge limits must be > 0");
  if (num_walkers == 0) vm_fatal("-vm_page_walkers must be > 0");
  if (pwc_entries && pwc_ports == 0)
    vm_fatal("-vm_pwc_ports must be > 0 when the PWC is enabled");
  if (pte_inject_per_cluster == 0 || translated_scan == 0)
    vm_fatal("-vm_pte_inject_per_cluster and -vm_translated_scan must be > 0");
  if (gids_va_base % (1ULL << CHUNK_SHIFT) || gids_va_base < (1ULL << 40) ||
      gids_va_base >= (1ULL << 47))
    vm_fatal("-vm_gids_va_base must be 2 MiB aligned in [2^40, 2^47)");

  derive_walk_geometry();
  if (walk_fill_range &&
      (1U << step_index_bits[walk_steps - 1]) < l2_sub_entries)
    vm_fatal("-vm_walk_fill_range needs a leaf table of at least "
             "-vm_l2_tlb_sub_entries entries");
}

void config::derive_walk_geometry() {
  for (unsigned s = 0; s < MAX_WALK_STEPS; ++s) {
    step_low_bit[s] = 0;
    step_index_bits[s] = 0;
    step_entry_bytes[s] = PTE_BYTES;
  }
  const unsigned leaf_low = page_size == 65536 ? 16U : 12U;
  const unsigned leaf_bits = page_size == 65536 ? 5U : 9U;  // 32 / 512 PTEs
  if (pt_format == PT_X86_4LEVEL) {
    // Zoon17 geometry: 48-bit VA, 9 index bits per level.
    if (page_size == 2097152) {
      walk_steps = 3;
      const unsigned low[3] = {39, 30, 21};
      for (unsigned s = 0; s < 3; ++s) {
        step_low_bit[s] = low[s];
        step_index_bits[s] = 9;
      }
    } else {
      walk_steps = 4;
      const unsigned low[4] = {39, 30, 21, leaf_low};
      for (unsigned s = 0; s < 4; ++s) {
        step_low_bit[s] = low[s];
        step_index_bits[s] = 9;
      }
      if (page_size == 65536) step_index_bits[3] = 5;  // 32-entry leaf table
    }
    return;
  }
  // NVIDIA formats (open-gpu-doc gp100-mmu-format; open-gpu-kernel-modules
  // kern_gmmu_fmt_ga10x.c / kern_gmmu_fmt_gh10x.c): 8-byte entries except the
  // dual PD0 entry (16 bytes), where 2 MiB pages end.
  struct level {
    unsigned low, bits, bytes;
  };
  std::vector<level> lv;
  if (pt_format == PT_NVIDIA_V3) {
    lv.push_back({56, 1, 8});  // PD4: VA[56]
    lv.push_back({47, 9, 8});  // PD3: VA[55:47]
  } else {
    lv.push_back({47, 2, 8});  // PD3: VA[48:47]
  }
  lv.push_back({38, 9, 8});   // PD2: VA[46:38]
  lv.push_back({29, 9, 8});   // PD1: VA[37:29]
  lv.push_back({21, 8, 16});  // PD0: VA[28:21], dual 16-byte entries
  if (page_size != 2097152) lv.push_back({leaf_low, leaf_bits, 8});  // PT
  walk_steps = static_cast<unsigned>(lv.size());
  for (unsigned s = 0; s < walk_steps; ++s) {
    step_low_bit[s] = lv[s].low;
    step_index_bits[s] = lv[s].bits;
    step_entry_bytes[s] = lv[s].bytes;
  }
}

bool config::hw_features() const {
  return pt_format != PT_X86_4LEVEL || sms_per_tpc != 1 || gpc_enabled() ||
         l2_sub_entries != 1 || l2_index != TLB_INDEX_MODULO ||
         l2_slices != 1 || l2_victim_entries != 0 || walk_fill_range;
}

void config::print(FILE *fp) const {
  fprintf(fp,
          "GPU VM config: mode=%s page_size=%u mapping=%s seed=%llu "
          "phys_mem=%llu pa_namespace_bit=%u walk_steps=%u\n",
          mode_name(mode), page_size, policy_name(policy), map_seed,
          phys_mem_size, pa_namespace_bit, walk_steps);
  if (!enabled()) return;
  fprintf(fp,
          "GPU VM config: l1_tlb_entries=%u l1_tlb_assoc=%u l1_tlb_latency=%u "
          "l1_tlb_ports=%u l1_mshr_entries=%u l1_mshr_merge=%u "
          "l2_tlb_entries=%u l2_tlb_assoc=%u l2_tlb_latency=%u l2_tlb_ports=%u "
          "l2_mshr_entries=%u l2_mshr_merge=%u l2_queue_entries=%u\n",
          l1_entries, l1_assoc, l1_latency, l1_ports, l1_mshr_entries,
          l1_mshr_merge, l2_entries, l2_assoc, l2_latency, l2_ports,
          l2_mshr_entries, l2_mshr_merge, l2_queue_entries);
  fprintf(fp,
          "GPU VM config: walkers=%u walk_queue=%u pwc_entries=%u pwc_assoc=%u "
          "pwc_latency=%u pwc_ports=%u pte_inject_per_cluster=%u "
          "translated_scan=%u flush_at_kernel_launch=%d\n",
          num_walkers, walk_queue_entries, pwc_entries, pwc_assoc, pwc_latency,
          pwc_ports, pte_inject_per_cluster, translated_scan,
          flush_at_kernel_launch ? 1 : 0);
  if (!hw_features()) return;
  std::string tpcs;
  for (unsigned t : gpc_tpcs) tpcs += (tpcs.empty() ? "" : ",") + std::to_string(t);
  fprintf(fp,
          "GPU VM config: pt_format=%s sms_per_tpc=%u gpc_tpcs=%s "
          "gpc_tlb_entries=%u gpc_tlb_assoc=%u gpc_tlb_latency=%u "
          "gpc_tlb_ports=%u gpc_mshr_entries=%u gpc_mshr_merge=%u "
          "gpc_tlb_sub_entries=%u gpc_tlb_index=%s l2_tlb_sub_entries=%u "
          "l2_tlb_index=%s l2_tlb_slices=%u l2_tlb_victim_entries=%u "
          "walk_fill_range=%d walk_leaf_reads=%u\n",
          k_pt_format_names[pt_format], sms_per_tpc,
          tpcs.empty() ? "-" : tpcs.c_str(), gpc_entries, gpc_assoc,
          gpc_latency, gpc_ports, gpc_mshr_entries, gpc_mshr_merge,
          gpc_sub_entries, k_index_names[gpc_index], l2_sub_entries,
          k_index_names[l2_index], l2_slices, l2_victim_entries,
          walk_fill_range ? 1 : 0, leaf_reads());
}

void stats::reset() { memset(this, 0, sizeof(*this)); }

// ---------------------------------------------------------------------------
// tlb_array
// ---------------------------------------------------------------------------
void tlb_array::init(unsigned entries, unsigned assoc,
                     const tlb_geometry &geom) {
  if (assoc == 0 || assoc >= entries) {
    m_sets = 1;
    m_ways = entries;
  } else {
    m_ways = assoc;
    m_sets = entries / assoc;
  }
  m_geom = geom;
  if (m_geom.sub_entries == 0) m_geom.sub_entries = 1;
  if (m_geom.slices == 0) m_geom.slices = 1;
  m_sub_shift = log2_exact(m_geom.sub_entries);
  m_entries.assign(static_cast<size_t>(m_sets) * m_ways, entry());
  m_victims.assign(m_geom.victim_entries ? m_geom.slices : 0, victim_buffer());
  m_ctr = counters();
  m_recency = 0;
}

// Slice selection of the sliced shared TLB: XOR of VA[46:25] (TunneLs
// Fig. 8), the same for every page size.
unsigned tlb_array::slice_of_tag(new_addr_type tag) const {
  if (m_geom.slices == 1) return 0;
  const unsigned low = m_geom.page_shift + m_sub_shift;  // VA bit of tag bit 0
  const new_addr_type va = tag << low;
  const new_addr_type bits = (va >> 25) & ((1ULL << 22) - 1);  // VA[46:25]
  return static_cast<unsigned>(__builtin_popcountll(bits) & 1);
}

// Global set index (slice-major).  XOR indexing folds VA bits [low, 46] onto
// log2(sets per slice) lines: bit low+j feeds line j mod lines (TunneLs
// Fig. 6-7, the XOR-n functions starting at bit 20 or 25).
unsigned tlb_array::set_of(new_addr_type tag) const {
  const unsigned per_slice = m_sets / m_geom.slices;
  unsigned set = 0;
  if (per_slice > 1) {
    if (m_geom.index == TLB_INDEX_XOR) {
      const unsigned lines = log2_exact(per_slice);
      const unsigned low = m_geom.page_shift + m_sub_shift;
      for (unsigned j = 0; low + j <= 46; ++j)
        if ((tag >> j) & 1ULL) set ^= 1U << (j % lines);
    } else {
      set = static_cast<unsigned>(tag % per_slice);
    }
  }
  return slice_of_tag(tag) * per_slice + set;
}

unsigned tlb_array::slice_of(new_addr_type key) const {
  return slice_of_tag(tag_of(key));
}

unsigned tlb_array::set_in_slice(new_addr_type key) const {
  return set_of(tag_of(key)) % (m_sets / m_geom.slices);
}

tlb_array::entry *tlb_array::find_in_set(unsigned set, new_addr_type tag) {
  entry *base = &m_entries[static_cast<size_t>(set) * m_ways];
  for (unsigned w = 0; w < m_ways; ++w)
    if (base[w].valid && base[w].key == tag) return &base[w];
  return nullptr;
}

// Installs e in set, evicting the least recently used way when the set is
// full.  With a victim buffer the evicted entry moves there; the buffer only
// ever holds evictions of one set and is emptied when another set evicts
// (TunneLs §4.3).
void tlb_array::place(unsigned set, const entry &e, unsigned long long now) {
  (void)now;  // replacement order must distinguish same-cycle operations
  entry *base = &m_entries[static_cast<size_t>(set) * m_ways];
  unsigned victim = 0;
  bool found_invalid = false;
  for (unsigned w = 0; w < m_ways; ++w) {
    if (!base[w].valid) {
      victim = w;
      found_invalid = true;
      break;
    }
  }
  if (!found_invalid) {
    for (unsigned w = 1; w < m_ways; ++w)
      if (base[w].lru < base[victim].lru) victim = w;
    if (!m_victims.empty()) {
      victim_buffer &vb = m_victims[set / (m_sets / m_geom.slices)];
      if (vb.set != static_cast<int>(set) && !vb.entries.empty()) {
        vb.entries.clear();
        ++m_ctr.victim_flush;
      }
      vb.set = static_cast<int>(set);
      if (vb.entries.size() >= m_geom.victim_entries) {
        size_t oldest = 0;
        for (size_t i = 1; i < vb.entries.size(); ++i)
          if (vb.entries[i].lru < vb.entries[oldest].lru) oldest = i;
        vb.entries.erase(vb.entries.begin() + static_cast<long>(oldest));
      }
      vb.entries.push_back(base[victim]);
      ++m_ctr.victim_insert;
    }
  }
  base[victim] = e;
  base[victim].valid = true;
  base[victim].lru = ++m_recency;
}

bool tlb_array::lookup(new_addr_type key, new_addr_type *value,
                       unsigned long long now) {
  const new_addr_type tag = tag_of(key);
  const unsigned sub = sub_of(key);
  const unsigned set = set_of(tag);
  if (entry *e = find_in_set(set, tag)) {
    if (!((e->sub_valid >> sub) & 1U)) {
      ++m_ctr.sector_miss;
      return false;
    }
    e->lru = ++m_recency;
    if (value) *value = e->value[sub];
    return true;
  }
  if (m_victims.empty()) return false;
  victim_buffer &vb = m_victims[set / (m_sets / m_geom.slices)];
  if (vb.set != static_cast<int>(set)) return false;
  for (size_t i = 0; i < vb.entries.size(); ++i) {
    if (vb.entries[i].key != tag || !((vb.entries[i].sub_valid >> sub) & 1U))
      continue;
    // A victim-buffer hit moves the entry back into its set.
    const entry hit = vb.entries[i];
    vb.entries.erase(vb.entries.begin() + static_cast<long>(i));
    if (vb.entries.empty()) vb.set = -1;
    ++m_ctr.victim_hit;
    place(set, hit, now);
    if (value) *value = hit.value[sub];
    return true;
  }
  return false;
}

bool tlb_array::probe(new_addr_type key, new_addr_type *value) const {
  const new_addr_type tag = tag_of(key);
  const unsigned sub = sub_of(key);
  const unsigned set = set_of(tag);
  const entry *base = &m_entries[static_cast<size_t>(set) * m_ways];
  for (unsigned w = 0; w < m_ways; ++w) {
    if (!base[w].valid || base[w].key != tag) continue;
    if (!((base[w].sub_valid >> sub) & 1U)) return false;
    if (value) *value = base[w].value[sub];
    return true;
  }
  if (m_victims.empty()) return false;
  const victim_buffer &vb = m_victims[set / (m_sets / m_geom.slices)];
  if (vb.set != static_cast<int>(set)) return false;
  for (const entry &e : vb.entries) {
    if (e.key != tag || !((e.sub_valid >> sub) & 1U)) continue;
    if (value) *value = e.value[sub];
    return true;
  }
  return false;
}

void tlb_array::fill(new_addr_type key, new_addr_type value,
                     unsigned long long now) {
  const new_addr_type tag = tag_of(key);
  const unsigned sub = sub_of(key);
  const unsigned set = set_of(tag);
  if (entry *e = find_in_set(set, tag)) {  // refresh or add a sub-entry
    if (m_geom.sub_entries > 1 && !((e->sub_valid >> sub) & 1U)) ++m_ctr.sub_fill;
    e->sub_valid |= 1U << sub;
    e->value[sub] = value;
    e->lru = ++m_recency;
    return;
  }
  entry fresh;
  if (!m_victims.empty()) {  // the range may sit in the victim buffer
    victim_buffer &vb = m_victims[set / (m_sets / m_geom.slices)];
    if (vb.set == static_cast<int>(set)) {
      for (size_t i = 0; i < vb.entries.size(); ++i) {
        if (vb.entries[i].key != tag) continue;
        fresh = vb.entries[i];
        vb.entries.erase(vb.entries.begin() + static_cast<long>(i));
        if (vb.entries.empty()) vb.set = -1;
        if (!((fresh.sub_valid >> sub) & 1U)) ++m_ctr.sub_fill;
        fresh.sub_valid |= 1U << sub;
        fresh.value[sub] = value;
        place(set, fresh, now);
        return;
      }
    }
  }
  fresh.key = tag;
  fresh.sub_valid = 1U << sub;
  fresh.value[sub] = value;
  ++m_ctr.entry_alloc;
  place(set, fresh, now);
}

unsigned tlb_array::invalidate_all() {
  unsigned n = 0;
  for (entry &e : m_entries) {
    if (e.valid) ++n;
    e.valid = false;
    e.sub_valid = 0;
  }
  for (victim_buffer &vb : m_victims) {
    n += static_cast<unsigned>(vb.entries.size());
    vb.entries.clear();
    vb.set = -1;
  }
  return n;
}

unsigned tlb_array::valid_entries() const {
  unsigned n = 0;
  for (const entry &e : m_entries)
    if (e.valid) ++n;
  for (const victim_buffer &vb : m_victims)
    n += static_cast<unsigned>(vb.entries.size());
  return n;
}

unsigned tlb_array::valid_translations() const {
  unsigned n = 0;
  for (const entry &e : m_entries)
    if (e.valid) n += static_cast<unsigned>(__builtin_popcount(e.sub_valid));
  for (const victim_buffer &vb : m_victims)
    for (const entry &e : vb.entries)
      n += static_cast<unsigned>(__builtin_popcount(e.sub_valid));
  return n;
}

// ---------------------------------------------------------------------------
// permutation (keyed bijection)
// ---------------------------------------------------------------------------
static unsigned long long mix64(unsigned long long x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

void permutation::init(unsigned long long n, unsigned long long seed) {
  assert(n > 0);
  m_n = n;
  unsigned bits = 2;
  while ((1ULL << bits) < n) ++bits;
  if (bits & 1) ++bits;  // balanced halves
  m_half = bits / 2;
  m_mask = (1ULL << m_half) - 1;
  unsigned long long s = seed;
  for (unsigned i = 0; i < 4; ++i) {
    s = mix64(s + i + 1);
    m_keys[i] = s;
  }
}

unsigned long long permutation::round_once(unsigned long long x) const {
  unsigned long long l = x >> m_half, r = x & m_mask;
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned long long t = l ^ (mix64(r ^ m_keys[i]) & m_mask);
    l = r;
    r = t;
  }
  return (l << m_half) | r;
}

unsigned long long permutation::unround_once(unsigned long long x) const {
  unsigned long long l = x >> m_half, r = x & m_mask;
  for (int i = 3; i >= 0; --i) {
    const unsigned long long t = r ^ (mix64(l ^ m_keys[i]) & m_mask);
    r = l;
    l = t;
  }
  return (l << m_half) | r;
}

unsigned long long permutation::forward(unsigned long long x) const {
  assert(x < m_n);
  do {
    x = round_once(x);
  } while (x >= m_n);  // cycle walking stays inside [0, n)
  return x;
}

unsigned long long permutation::inverse(unsigned long long x) const {
  assert(x < m_n);
  do {
    x = unround_once(x);
  } while (x >= m_n);
  return x;
}

// ---------------------------------------------------------------------------
// page_table
// ---------------------------------------------------------------------------
page_table::page_table(const config &cfg, stats *st)
    : m_cfg(cfg), m_stats(st) {
  m_total_chunks = cfg.phys_mem_size >> CHUNK_SHIFT;
  m_total_frames = cfg.phys_mem_size >> cfg.page_shift;
  m_base_frame = GLOBAL_HEAP_START >> cfg.page_shift;
  m_chunk_perm.init(m_total_chunks, cfg.map_seed);
  m_frame_perm.init(m_total_frames, cfg.map_seed ^ 0x5A5A5A5A5A5A5A5AULL);
  // Page tables live in [2^47, 2^48) of the translated namespace: above every
  // data frame (phys_mem_size < 2^47) and every identity-mapped VA (< 2^47).
  m_pt_base = 1ULL << 47;
}

// (a - b) mod n for unsigned operands, without relying on 2^64 wrap-around.
static new_addr_type mod_sub(new_addr_type a, new_addr_type b, new_addr_type n) {
  return (a % n + n - b % n) % n;
}

const page_table::identity_region *page_table::identity_of(
    new_addr_type vpn) const {
  for (const identity_region &r : m_identity)
    if (vpn >= r.vpn && vpn < r.end_vpn) return &r;
  return nullptr;
}

bool page_table::in_identity(new_addr_type va) const {
  return identity_of(va >> m_cfg.page_shift) != nullptr;
}

// Exclusive page-aligned end shared by ordinary and identity mappings.
// Reject wraparound before either addition, including the final rounding.
static new_addr_type page_range_end(new_addr_type va, unsigned long long bytes,
                                    unsigned page_shift) {
  const new_addr_type max = std::numeric_limits<new_addr_type>::max();
  const new_addr_type mask = (1ULL << page_shift) - 1;
  if (bytes > max - va || va + bytes > max - mask)
    vm_fatal("mapped range exceeds the representable page-aligned address range");
  return (va + bytes + mask) & ~mask;
}

void page_table::map_identity(new_addr_type va, new_addr_type pa,
                              unsigned long long bytes) {
  const new_addr_type mask = (1ULL << m_cfg.page_shift) - 1;
  if ((va & mask) != (pa & mask))
    vm_fatal("identity region: VA and PA must be congruent modulo the page "
             "size");
  if (bytes == 0) return;
  const new_addr_type vpn = va >> m_cfg.page_shift;
  const new_addr_type end =
      page_range_end(va, bytes, m_cfg.page_shift) >> m_cfg.page_shift;
  for (const identity_region &r : m_identity)
    if (vpn < r.end_vpn && r.vpn < end)
      vm_fatal("identity regions must not overlap");
  if (page_range_end(pa, bytes, m_cfg.page_shift) > m_pt_base)
    vm_fatal("identity region: raw physical range must stay below 2^47");
  const new_addr_type frame = pa >> m_cfg.page_shift;
  if (frame >= IDENTITY_FRAME || end - vpn > IDENTITY_FRAME - frame)
    vm_fatal("identity region: physical address out of range");
  for (const identity_region &r : m_identity)
    if (frame < r.frame + (r.end_vpn - r.vpn) && r.frame < frame + (end - vpn))
      vm_fatal("identity regions must not alias physical frames");
  for (const auto &page : m_page_map)
    if (page.first >= vpn && page.first < end)
      vm_fatal("identity region overlaps an already translated virtual page");
  m_identity.push_back({vpn, end, frame});
  map_range(va, bytes);
}

void page_table::check_vpn(new_addr_type vpn) const {
  const unsigned va_bits = m_cfg.step_low_bit[0] + m_cfg.step_index_bits[0];
  if (vpn >= (1ULL << (va_bits - m_cfg.page_shift)))
    vm_fatal("virtual page is outside the configured page-table address range");
  if (m_cfg.policy == MAP_IDENTITY && !identity_of(vpn) &&
      vpn >= (m_pt_base >> m_cfg.page_shift))
    vm_fatal("identity placement requires virtual addresses below 2^47");
}

new_addr_type page_table::compute_pfn(new_addr_type vpn) const {
  const unsigned shift = m_cfg.page_shift;
  if (const identity_region *r = identity_of(vpn))
    return IDENTITY_FRAME | (r->frame + (vpn - r->vpn));
  switch (m_cfg.policy) {
    case MAP_IDENTITY:
      return vpn;
    case MAP_CONTIGUOUS:
      // Frame offset relative to the device heap, taken modulo the physical
      // frame count.  Heap allocations are therefore physically contiguous in
      // allocation (= VA) order, like a fresh linear allocator; the heap base
      // and the frame count are 2 MiB aligned, so offsets inside a 2 MiB
      // chunk are preserved for every VA.
      return mod_sub(vpn, m_base_frame, m_total_frames);
    case MAP_CHUNK_SHUFFLE: {
      const unsigned pcs = CHUNK_SHIFT - shift;  // log2(pages per chunk)
      const new_addr_type rel =
          mod_sub(vpn >> pcs, m_base_frame >> pcs, m_total_chunks);
      return (m_chunk_perm.forward(rel) << pcs) | (vpn & ((1ULL << pcs) - 1));
    }
    case MAP_PAGE_SHUFFLE:
      return m_frame_perm.forward(mod_sub(vpn, m_base_frame, m_total_frames));
    default:
      abort();
  }
}

new_addr_type page_table::pfn(new_addr_type vpn) {
  check_vpn(vpn);
  auto it = m_page_map.find(vpn);
  if (it != m_page_map.end()) return it->second;
  new_addr_type frame = compute_pfn(vpn);
  // A collision is only possible when two VAs are congruent modulo the
  // physical memory size; resolve deterministically and count it (the
  // validation gates require zero collisions).
  const new_addr_type capacity = m_cfg.policy == MAP_IDENTITY
                                     ? (1ULL << (47 - m_cfg.page_shift))
                                     : m_total_frames;
  new_addr_type probes = 0;
  auto owner = m_frame_owner.find(frame);
  while (owner != m_frame_owner.end() && owner->second != vpn) {
    ++m_stats->map_collisions;
    // Identity frames are an explicit raw mapping and cannot be relocated.
    if (frame & IDENTITY_FRAME)
      vm_fatal("identity regions must not alias physical frames");
    if (++probes >= capacity)
      vm_fatal("physical frame capacity exhausted while resolving a mapping collision");
    frame = (frame + 1) % capacity;
    owner = m_frame_owner.find(frame);
  }
  m_page_map.emplace(vpn, frame);
  m_frame_owner.emplace(frame, vpn);
  ++m_stats->pages_touched;
  return frame;
}

bool page_table::is_mapped(new_addr_type vpn) const {
  if (m_page_map.count(vpn)) return true;
  const new_addr_type va = vpn << m_cfg.page_shift;
  auto it = m_ranges.upper_bound(va);
  if (it == m_ranges.begin()) return false;
  --it;
  return va >= it->first && va < it->second;
}

bool page_table::frame_owner(new_addr_type frame, new_addr_type *vpn) const {
  auto it = m_frame_owner.find(frame);
  if (it != m_frame_owner.end()) {
    if (vpn) *vpn = it->second;
    return true;
  }
  if (frame & IDENTITY_FRAME) {
    const new_addr_type raw = frame & ~IDENTITY_FRAME;
    for (const identity_region &r : m_identity) {
      if (raw < r.frame || raw >= r.frame + (r.end_vpn - r.vpn)) continue;
      if (vpn) *vpn = r.vpn + (raw - r.frame);
      return true;
    }
    return false;
  }
  // Frames of allocated-but-untouched pages: invert the placement function.
  new_addr_type v = 0;
  switch (m_cfg.policy) {
    case MAP_IDENTITY:
      v = frame;
      break;
    case MAP_CONTIGUOUS:
      if (frame >= m_total_frames) return false;
      v = (frame + m_base_frame) % m_total_frames;
      break;
    case MAP_CHUNK_SHUFFLE: {
      if (frame >= m_total_frames) return false;
      const unsigned pcs = CHUNK_SHIFT - m_cfg.page_shift;
      const new_addr_type rel = m_chunk_perm.inverse(frame >> pcs);
      v = (((rel + (m_base_frame >> pcs)) % m_total_chunks) << pcs) |
          (frame & ((1ULL << pcs) - 1));
      break;
    }
    case MAP_PAGE_SHUFFLE:
      if (frame >= m_total_frames) return false;
      v = (m_frame_perm.inverse(frame) + m_base_frame) % m_total_frames;
      break;
    default:
      return false;
  }
  if (m_cfg.policy == MAP_IDENTITY) {
    if (!is_mapped(v) || compute_pfn(v) != frame) return false;
    if (vpn) *vpn = v;
    return true;
  }
  // The inverse above is a residue modulo physical capacity, not a VA.
  // Lift it into each allocated interval (including heaps above capacity).
  // Identity ranges may cover a candidate; skip them without touching pages.
  for (const auto &range : m_ranges) {
    const new_addr_type begin = range.first >> m_cfg.page_shift;
    const new_addr_type end = range.second >> m_cfg.page_shift;
    new_addr_type candidate = begin + mod_sub(v, begin, m_total_frames);
    while (candidate < end) {
      const identity_region *identity = identity_of(candidate);
      if (!identity) {
        if (vpn) *vpn = candidate;
        return true;
      }
      const new_addr_type next = identity->end_vpn;
      candidate = next + mod_sub(v, next, m_total_frames);
    }
  }
  return false;
}

void page_table::map_range(new_addr_type va, unsigned long long bytes) {
  if (bytes == 0) return;
  const new_addr_type page_mask = (1ULL << m_cfg.page_shift) - 1;
  const new_addr_type start = va & ~page_mask;
  const new_addr_type end = page_range_end(va, bytes, m_cfg.page_shift);
  check_vpn(start >> m_cfg.page_shift);
  check_vpn((end - 1) >> m_cfg.page_shift);
  // Merge with overlapping or adjacent ranges.
  new_addr_type s = start, e = end;
  auto it = m_ranges.upper_bound(s);
  if (it != m_ranges.begin()) {
    auto prev = std::prev(it);
    if (prev->second >= s) {
      s = prev->first;
      e = std::max(e, prev->second);
      it = m_ranges.erase(prev);
    }
  }
  while (it != m_ranges.end() && it->first <= e) {
    e = std::max(e, it->second);
    it = m_ranges.erase(it);
  }
  m_ranges[s] = e;
  ++m_stats->eager_ranges;
  m_stats->eager_bytes += bytes;
}

new_addr_type page_table::make_pa(new_addr_type frame, new_addr_type va) const {
  const new_addr_type offset = va & ((1ULL << m_cfg.page_shift) - 1);
  if (frame & IDENTITY_FRAME)  // raw physical address, no namespace tag
    return ((frame & ~IDENTITY_FRAME) << m_cfg.page_shift) | offset;
  return (1ULL << m_cfg.pa_namespace_bit) | (frame << m_cfg.page_shift) |
         offset;
}

bool page_table::is_page_table_pa(new_addr_type addr) const {
  return is_translated_pa(addr) && ((addr >> 47) & 1ULL);
}

new_addr_type page_table::pte_addr(new_addr_type vpn, unsigned step) {
  assert(step < m_cfg.walk_steps);
  check_vpn(vpn);
  const new_addr_type va = vpn << m_cfg.page_shift;
  const unsigned low = m_cfg.step_low_bit[step];
  const unsigned bits = m_cfg.step_index_bits[step];
  const new_addr_type index = (va >> low) & ((1ULL << bits) - 1);
  // Linear per-level layout: the table at step s serving VA prefix p sits at
  // level_base(s) + p * table_bytes(s).  Leaf tables of consecutive 2 MiB
  // regions are physically adjacent, which matches a sequentially allocated
  // page-table pool (Zoon17 packs PT pages into a dedicated 2 MiB block).
  const new_addr_type prefix = va >> (low + bits);
  const new_addr_type entry_bytes = m_cfg.step_entry_bytes[step];
  const new_addr_type table_bytes = (1ULL << bits) * entry_bytes;
  const new_addr_type level_base = static_cast<new_addr_type>(step) << 40;
  const new_addr_type table = level_base + prefix * table_bytes;
  // A wide 57-bit VA with 4 KiB leaves can exceed the fixed PT namespace.
  // OR-ing bit 47 would silently alias an earlier table in that case.
  if (table + index * entry_bytes >= m_pt_base)
    vm_fatal("page-table layout exceeds the reserved physical address range");
  const new_addr_type node_key = (prefix << 3) | step;
  if (!m_tables_touched.count(node_key)) {
    m_tables_touched[node_key] = true;
    ++m_stats->pt_tables_touched;
  }
  return (1ULL << m_cfg.pa_namespace_bit) | m_pt_base |
         (table + index * entry_bytes);
}

new_addr_type page_table::pwc_key(new_addr_type vpn, unsigned step) const {
  const new_addr_type va = vpn << m_cfg.page_shift;
  return ((va >> m_cfg.step_low_bit[step]) << 3) | step;
}

// ---------------------------------------------------------------------------
// l1_tlb
// ---------------------------------------------------------------------------
l1_tlb::l1_tlb(unsigned sid, const config &cfg, gmmu *owner, stats *st,
               tlb_array *tlb)
    : m_sid(sid),
      m_cfg(cfg),
      m_gmmu(owner),
      m_stats(st),
      m_tlb(tlb),
      m_ports_used(0) {}

size_t l1_tlb::mshr_waiters() const {
  size_t n = 0;
  for (const auto &kv : m_mshr) n += kv.second.waiters.size();
  return n;
}

void l1_tlb::make_ready(mem_fetch *mf, new_addr_type frame,
                        unsigned long long now) {
  const new_addr_type va = mf->get_vm_va();
  mf->vm_retarget(m_gmmu->pt().make_pa(frame, va));
  const unsigned long long ready = now + m_cfg.l1_latency;
  assert(m_ready.empty() || m_ready.back().ready <= ready);
  m_ready.push_back({ready, mf});
  mf->ut_ready = ready;  // -gpgpu_uarch_trace
  const unsigned long long lat = ready - mf->get_vm_issue_cycle();
  ++m_stats->xlat_count;
  m_stats->xlat_cycles += lat;
  if (lat > m_stats->xlat_max) m_stats->xlat_max = lat;
  ++m_stats->xlat_hist[hist_bin(lat)];
}

l1_tlb::result l1_tlb::access(mem_fetch *mf, unsigned long long now) {
  if (m_ports_used >= m_cfg.l1_ports) {
    ++m_stats->l1_fail_port;
    return STALL_PORT;
  }
  ++m_ports_used;
  ++m_stats->l1_lookups;
  const new_addr_type vpn = mf->get_vm_va() >> m_cfg.page_shift;
  new_addr_type frame = 0;
  if (m_tlb->lookup(vpn, &frame, now)) {
    ++m_stats->l1_access;
    ++m_stats->l1_hit;
    make_ready(mf, frame, now);
    return ACCEPT_HIT;
  }
  auto it = m_mshr.find(vpn);
  if (it != m_mshr.end()) {
    if (it->second.waiters.size() >= m_cfg.l1_mshr_merge) {
      ++m_stats->l1_fail_mshr_merge;
      return STALL_MSHR_MERGE;
    }
    it->second.waiters.push_back(mf);
    ++m_stats->l1_access;
    ++m_stats->l1_miss_merge;
    return ACCEPT_MERGE;
  }
  if (m_mshr.size() >= m_cfg.l1_mshr_entries) {
    ++m_stats->l1_fail_mshr_entry;
    return STALL_MSHR_ENTRY;
  }
  if (!m_gmmu->accepting_l1_miss()) {
    ++m_stats->l1_fail_l2_backpressure;
    return STALL_L2;
  }
  mshr_entry &entry = m_mshr[vpn];
  entry.waiters.push_back(mf);
  entry.alloc_cycle = now;
  if (m_mshr.size() > m_stats->l1_mshr_max) m_stats->l1_mshr_max = m_mshr.size();
  ++m_stats->l1_access;
  ++m_stats->l1_miss_new;
  m_gmmu->l1_miss(m_sid, vpn, now);
  return ACCEPT_MISS;
}

void l1_tlb::fill(new_addr_type vpn, new_addr_type frame,
                  unsigned long long now) {
  m_tlb->fill(vpn, frame, now);
  auto it = m_mshr.find(vpn);
  // Every L2 response answers exactly one outstanding L1 miss (one request is
  // sent per new MSHR entry), so the entry must exist.
  assert(it != m_mshr.end());
  const unsigned long long lat = now - it->second.alloc_cycle;
  ++m_stats->l1_miss_count;
  m_stats->l1_miss_cycles += lat;
  if (lat > m_stats->l1_miss_max) m_stats->l1_miss_max = lat;
  ++m_stats->l1_fill;
  m_stats->l1_fill_waiters += it->second.waiters.size();
  for (mem_fetch *mf : it->second.waiters) make_ready(mf, frame, now);
  m_mshr.erase(it);
}

// ---------------------------------------------------------------------------
// gmmu
// ---------------------------------------------------------------------------
gmmu::gmmu(const config &cfg, const memory_config *mem_cfg, gpgpu_context *ctx,
           const std::vector<unsigned> &sm_tpc, unsigned n_clusters)
    : m_cfg(cfg),
      m_mem_cfg(mem_cfg),
      m_ctx(ctx),
      m_pt(cfg, &m_stats),
      m_sm_tpc(sm_tpc),
      m_l2_merge_limit(0),
      m_backpressure(false),
      m_pwc_ports_used(0) {
  const unsigned n_sms = static_cast<unsigned>(sm_tpc.size());
  const unsigned per_tpc = cfg.sms_per_tpc ? cfg.sms_per_tpc : 1;
  const unsigned n_tpcs = n_sms / per_tpc + (n_sms % per_tpc != 0);
  // L1 TLB arrays: one per TPC; with -vm_sms_per_tpc 1 one per SM.
  m_l1_arrays.resize(n_tpcs);
  for (tlb_array &a : m_l1_arrays) a.init(cfg.l1_entries, cfg.l1_assoc);
  for (unsigned sid = 0; sid < n_sms; ++sid)
    m_l1.push_back(
        new l1_tlb(sid, cfg, this, &m_stats, &m_l1_arrays[sid / per_tpc]));
  // GPC TLBs: TPCs are assigned to GPCs in SM order (-vm_gpc_tpcs).
  if (cfg.gpc_enabled()) {
    std::vector<unsigned> tpcs = cfg.gpc_tpcs;
    if (tpcs.empty()) tpcs.push_back(n_tpcs);
    tlb_geometry g;
    g.sub_entries = cfg.gpc_sub_entries;
    g.index = cfg.gpc_index;
    g.page_shift = cfg.page_shift;
    m_sm_gpc.assign(n_sms, 0);
    unsigned next_tpc = 0;
    for (unsigned gi = 0; gi < tpcs.size() && next_tpc < n_tpcs; ++gi) {
      gpc_unit u;
      u.tlb.init(cfg.gpc_entries, cfg.gpc_assoc, g);
      const unsigned last = next_tpc + std::min(n_tpcs - next_tpc, tpcs[gi]);
      for (unsigned sid = next_tpc * per_tpc; sid < std::min(n_sms, last * per_tpc);
           ++sid) {
        m_sm_gpc[sid] = static_cast<unsigned>(m_gpcs.size());
        ++u.sms;
      }
      u.merge_limit = cfg.gpc_mshr_merge ? cfg.gpc_mshr_merge : u.sms;
      m_gpcs.push_back(u);
      next_tpc = last;
    }
    if (next_tpc < n_tpcs)
      vm_fatal("-vm_gpc_tpcs lists fewer TPCs than the GPU has");
  }
  m_l2_merge_limit = cfg.l2_mshr_merge
                         ? cfg.l2_mshr_merge
                         : (cfg.gpc_enabled() ? num_gpcs() : n_sms);
  {
    tlb_geometry g;
    g.sub_entries = cfg.l2_sub_entries;
    g.index = cfg.l2_index;
    g.slices = cfg.l2_slices;
    g.victim_entries = cfg.l2_victim_entries;
    g.page_shift = cfg.page_shift;
    m_l2.init(cfg.l2_entries, cfg.l2_assoc, g);
  }
  if (cfg.pwc_entries) m_pwc.init(cfg.pwc_entries, cfg.pwc_assoc);
  m_walkers.resize(cfg.num_walkers);
  m_pte_out.resize(n_clusters);
  if (cfg.self_test) {
    const unsigned failures = self_test(cfg, stdout);
    fprintf(stdout, "gpu_vm_selftest = %s (%u failed checks)\n",
            failures ? "FAIL" : "PASS", failures);
    fflush(stdout);
    if (failures) abort();
  }
}

gmmu::~gmmu() {
  for (l1_tlb *l1 : m_l1) delete l1;
}

void gmmu::notify_malloc(new_addr_type va, unsigned long long bytes) {
  m_pt.map_range(va, bytes);
}

bool gmmu::accepting_l1_miss() const {
  // With the GPC level, L1 misses always enter their GPC queue (bounded by
  // the L1 MSHRs); the GPC TLB itself waits when the shared TLB cannot accept.
  if (m_cfg.gpc_enabled()) return true;
  return l2_accepting();
}

bool gmmu::l2_accepting() const {
  if (m_cfg.l2_queue_entries && m_l2_queue.size() >= m_cfg.l2_queue_entries)
    return false;
  return !m_backpressure;
}

void gmmu::l1_miss(unsigned sid, new_addr_type vpn, unsigned long long now) {
  if (m_cfg.gpc_enabled()) {
    gpc_unit &u = m_gpcs[m_sm_gpc[sid]];
    u.queue.push_back({now + m_cfg.gpc_latency, sid, vpn});
    if (u.queue.size() > m_stats.gpc_queue_max)
      m_stats.gpc_queue_max = u.queue.size();
    return;
  }
  m_l2_queue.push_back({now + l2_latency(sid), sid, sid, vpn});
  if (m_l2_queue.size() > m_stats.l2_queue_max)
    m_stats.l2_queue_max = m_l2_queue.size();
}

// The shared TLB sits on the L2's side A: an SM on side B (-gpgpu_l2_far_sms)
// pays -vm_l2_tlb_far_latency more.
unsigned gmmu::l2_latency(unsigned sid) const {
  return m_cfg.l2_latency +
         (m_cfg.l2_far_latency && m_mem_cfg && m_mem_cfg->l2_side_b(sid)
              ? m_cfg.l2_far_latency
              : 0);
}

bool gmmu::process_gpc_request(unsigned gpc, const gpc_request &req,
                               unsigned long long now) {
  gpc_unit &u = m_gpcs[gpc];
  ++m_stats.gpc_lookups;
  new_addr_type frame = 0;
  if (u.tlb.lookup(req.vpn, &frame, now)) {
    ++m_stats.gpc_access;
    ++m_stats.gpc_hit;
    m_l1[req.sid]->fill(req.vpn, frame, now);  // GPC hit reinserted into L1
    return true;
  }
  auto it = u.mshr.find(req.vpn);
  if (it != u.mshr.end()) {
    if (it->second.waiters.size() >= u.merge_limit) {
      ++m_stats.gpc_mshr_merge_full_stall;
      return false;
    }
    it->second.waiters.push_back(req.sid);
    ++m_stats.gpc_access;
    ++m_stats.gpc_miss_merge;
    return true;
  }
  if (u.mshr.size() >= m_cfg.gpc_mshr_entries) {
    ++m_stats.gpc_mshr_entry_full_stall;
    return false;
  }
  if (!l2_accepting()) {
    ++m_stats.gpc_l2_backpressure_stall;
    return false;
  }
  gpc_mshr_entry &entry = u.mshr[req.vpn];
  entry.waiters.push_back(req.sid);
  entry.alloc_cycle = now;
  if (u.mshr.size() > m_stats.gpc_mshr_max) m_stats.gpc_mshr_max = u.mshr.size();
  ++m_stats.gpc_access;
  ++m_stats.gpc_miss_new;
  m_l2_queue.push_back({now + l2_latency(req.sid), req.sid, gpc, req.vpn});
  if (m_l2_queue.size() > m_stats.l2_queue_max)
    m_stats.l2_queue_max = m_l2_queue.size();
  return true;
}

void gmmu::gpc_fill(unsigned gpc, new_addr_type vpn, new_addr_type frame,
                    unsigned long long now) {
  gpc_unit &u = m_gpcs[gpc];
  u.tlb.fill(vpn, frame, now);  // shared-TLB answer reinserted into the GPC
  if (m_cfg.walk_fill_range)
    m_stats.gpc_range_fill +=
        fill_range_from_shared(u.tlb, m_cfg.gpc_sub_entries, vpn, now);
  auto it = u.mshr.find(vpn);
  // Every shared-TLB answer to a GPC answers exactly one GPC MSHR entry.
  assert(it != u.mshr.end());
  const unsigned long long lat = now - it->second.alloc_cycle;
  ++m_stats.gpc_miss_count;
  m_stats.gpc_miss_cycles += lat;
  if (lat > m_stats.gpc_miss_max) m_stats.gpc_miss_max = lat;
  ++m_stats.gpc_fill;
  m_stats.gpc_fill_waiters += it->second.waiters.size();
  for (unsigned sid : it->second.waiters) m_l1[sid]->fill(vpn, frame, now);
  u.mshr.erase(it);
}

unsigned gmmu::fill_range_from_walk(new_addr_type vpn,
                                   unsigned long long now) {
  // The walk read the leaf entries of the whole range (advance_walker); every
  // mapped page among them becomes a sub-entry. pfn() resolves them as a walk
  // would, so a range-filled page counts in gpu_vm_pages_touched.
  const unsigned n_sub = m_cfg.l2_sub_entries;
  if (n_sub < 2) return 0;
  const new_addr_type first = vpn & ~static_cast<new_addr_type>(n_sub - 1);
  unsigned n = 0;
  for (new_addr_type v = first; v < first + n_sub; ++v) {
    if (v == vpn || !m_pt.is_mapped(v)) continue;
    m_l2.fill(v, m_pt.pfn(v), now);
    ++n;
  }
  return n;
}

unsigned gmmu::fill_range_from_shared(tlb_array &tlb, unsigned sub_entries,
                                      new_addr_type vpn,
                                      unsigned long long now) {
  // Reinsertion copies what the shared TLB holds for the range (TunneLs 4.5:
  // a shared-TLB hit refills the GPC TLB); a probe does not touch its LRU.
  if (sub_entries < 2) return 0;
  const new_addr_type first = vpn & ~static_cast<new_addr_type>(sub_entries - 1);
  unsigned n = 0;
  for (new_addr_type v = first; v < first + sub_entries; ++v) {
    new_addr_type frame = 0;
    if (v == vpn || !m_l2.probe(v, &frame)) continue;
    tlb.fill(v, frame, now);
    ++n;
  }
  return n;
}

void gmmu::deliver(unsigned requester, new_addr_type vpn, new_addr_type frame,
                   unsigned long long now) {
  if (m_cfg.gpc_enabled())
    gpc_fill(requester, vpn, frame, now);
  else
    m_l1[requester]->fill(vpn, frame, now);
}

unsigned gmmu::idle_walkers() const {
  unsigned n = 0;
  for (const walker &w : m_walkers)
    if (w.state == W_IDLE) ++n;
  return n;
}

bool gmmu::walk_can_accept() const {
  // A new walk starts immediately when a walker is idle, otherwise it needs a
  // free page-walk-queue entry (Zoon17 PageWalkQueue::enqueue semantics).
  return m_walk_queue.size() < idle_walkers() + m_cfg.walk_queue_entries;
}

bool gmmu::process_l2_request(const l2_request &req, unsigned long long now) {
  ++m_stats.l2_lookups;
  new_addr_type frame = 0;
  if (m_cfg.mode == VM_MODE_IDEAL_L2TLB) {
    frame = m_pt.pfn(req.vpn);
    ++m_stats.l2_access;
    ++m_stats.l2_hit;
    deliver(req.requester, req.vpn, frame, now);
    return true;
  }
  if (m_l2.lookup(req.vpn, &frame, now)) {
    ++m_stats.l2_access;
    ++m_stats.l2_hit;
    deliver(req.requester, req.vpn, frame, now);
    return true;
  }
  auto it = m_l2_mshr.find(req.vpn);
  if (it != m_l2_mshr.end()) {
    if (it->second.waiters.size() >= m_l2_merge_limit) {
      ++m_stats.l2_mshr_merge_full_stall;
      return false;
    }
    it->second.waiters.push_back(req.requester);
    ++m_stats.l2_access;
    ++m_stats.l2_miss_merge;
    return true;
  }
  if (m_l2_mshr.size() >= m_cfg.l2_mshr_entries) {
    ++m_stats.l2_mshr_entry_full_stall;
    return false;
  }
  if (!walk_can_accept()) {
    ++m_stats.l2_walk_queue_full_stall;
    m_backpressure = true;  // Zoon17: L2 TLB stall flag blocks new L1 misses
    return false;
  }
  l2_mshr_entry &entry = m_l2_mshr[req.vpn];
  entry.waiters.push_back(req.requester);
  entry.alloc_cycle = now;
  if (m_l2_mshr.size() > m_stats.l2_mshr_max)
    m_stats.l2_mshr_max = m_l2_mshr.size();
  m_walk_queue.push_back({req.vpn, req.sid, now});
  if (m_walk_queue.size() > m_stats.walk_queue_max)
    m_stats.walk_queue_max = m_walk_queue.size();
  ++m_stats.l2_access;
  ++m_stats.l2_miss_new;
  ++m_stats.walks_enqueued;
  return true;
}

void gmmu::respond(new_addr_type vpn, new_addr_type frame,
                   unsigned long long now) {
  auto it = m_l2_mshr.find(vpn);
  assert(it != m_l2_mshr.end());
  for (unsigned requester : it->second.waiters)
    deliver(requester, vpn, frame, now);
  m_l2_mshr.erase(it);
}

mem_fetch *gmmu::make_pte_read(unsigned walker_idx, new_addr_type pte_pa,
                               unsigned long long now) {
  const walker &w = m_walkers[walker_idx];
  const new_addr_type sector_addr = pte_pa & ~static_cast<new_addr_type>(
                                                 PTE_READ_BYTES - 1);
  const unsigned sector = (sector_addr % MAX_MEMORY_ACCESS_SIZE) / SECTOR_SIZE;
  mem_access_byte_mask_t byte_mask;
  for (unsigned b = sector * SECTOR_SIZE; b < (sector + 1) * SECTOR_SIZE; ++b)
    byte_mask.set(b);
  mem_access_sector_mask_t sector_mask;
  sector_mask.set(sector);
  active_mask_t lane_mask;
  lane_mask.set(0);
  mem_access_t access(GLOBAL_ACC_R, sector_addr, PTE_READ_BYTES, false,
                      lane_mask, byte_mask, sector_mask, m_ctx);
  const unsigned tpc = m_sm_tpc[w.sid];
  mem_fetch *mf = new mem_fetch(access, static_cast<const warp_inst_t *>(NULL),
                                0, READ_PACKET_SIZE, 0, w.sid, tpc, m_mem_cfg,
                                now);
  mf->set_vm_pte(walker_idx);
  return mf;
}

void gmmu::advance_walker(unsigned idx, unsigned long long now) {
  walker &w = m_walkers[idx];
  switch (w.state) {
    case W_PWC_WAIT: {
      if (m_pwc_ports_used >= m_cfg.pwc_ports) {
        ++m_stats.pwc_port_wait_cycles;
        break;
      }
      ++m_pwc_ports_used;
      ++m_stats.pwc_lookup;
      // Longest-prefix lookup of every non-leaf level in one PWC access: a
      // hit on the entry read at step s supplies the base of table s + 1.
      unsigned start = 0;
      for (int s = static_cast<int>(m_cfg.walk_steps) - 2; s >= 0; --s) {
        if (m_pwc.lookup(m_pt.pwc_key(w.vpn, s), nullptr, now)) {
          start = static_cast<unsigned>(s) + 1;
          ++m_stats.pwc_hit_step[s];
          break;
        }
      }
      if (start) {
        ++m_stats.pwc_hit;
      } else {
        ++m_stats.pwc_miss;
      }
      w.step = start;
      w.wake = now + m_cfg.pwc_latency;
      w.pwc_cycles = m_cfg.pwc_latency;
      w.state = W_PWC_LOOKUP;
      break;
    }
    case W_PWC_LOOKUP:
      if (now >= w.wake) w.state = W_ISSUE;
      break;
    case W_RETURN:
      if (now < w.wake) break;
      if (w.step + 1 < m_cfg.walk_steps) {
        if (m_cfg.pwc_entries) {
          m_pwc.fill(m_pt.pwc_key(w.vpn, w.step), 0, now);
          ++m_stats.pwc_fill;
        }
        ++w.step;
        w.state = W_ISSUE;
      } else {
        complete_walk(idx, now);
      }
      break;
    default:
      break;
  }
  if (w.state == W_ISSUE) {
    // One sector read per step. The leaf step of a range-filling walk reads
    // the entries of the whole sub-entry range instead: its sectors are
    // issued together, as the L2 would split a line request into sectors,
    // and the step ends when the last one returns. The range is aligned to
    // its size inside one leaf table (config::finalize), so the sectors are
    // consecutive.
    const bool block = m_cfg.walk_fill_range &&
                       w.step + 1 == m_cfg.walk_steps &&
                       m_cfg.l2_sub_entries > 1;
    new_addr_type pte_pa = m_pt.pte_addr(w.vpn, w.step);
    unsigned reads = 1;
    if (block) {
      const new_addr_type first =
          w.vpn & ~static_cast<new_addr_type>(m_cfg.l2_sub_entries - 1);
      pte_pa = m_pt.pte_addr(first, w.step);
      reads = m_cfg.leaf_reads();
      m_stats.pte_range_reads += reads - 1;
    }
    for (unsigned i = 0; i < reads; ++i) {
      mem_fetch *mf = make_pte_read(idx, pte_pa + PTE_READ_BYTES * i, now);
      m_pte_out[m_sm_tpc[w.sid]].push_back({now, mf});
    }
    w.pending = reads;
    w.mem_issue = now;
    ++w.mem_reads;
    w.state = W_MEM;
    m_stats.pte_reads_issued += reads;
    m_stats.pte_reads_by_step[w.step] += reads;
  }
}

void gmmu::complete_walk(unsigned idx, unsigned long long now) {
  walker &w = m_walkers[idx];
  const new_addr_type frame = m_pt.pfn(w.vpn);
  m_l2.fill(w.vpn, frame, now);
  if (m_cfg.walk_fill_range)
    m_stats.walk_range_fill += fill_range_from_walk(w.vpn, now);
  const unsigned long long queue_lat = w.start_cycle - w.enqueue_cycle;
  const unsigned long long service = now - w.start_cycle;
  ++m_stats.walks_completed;
  m_stats.walk_queue_cycles += queue_lat;
  m_stats.walk_queue_cycles_max =
      std::max(m_stats.walk_queue_cycles_max, queue_lat);
  m_stats.walk_service_cycles += service;
  m_stats.walk_service_cycles_max =
      std::max(m_stats.walk_service_cycles_max, service);
  m_stats.walk_pwc_cycles += w.pwc_cycles;
  m_stats.walk_mem_cycles += w.mem_cycles;
  ++m_stats.walk_hist[hist_bin(queue_lat + service)];
  ++m_stats.walk_mem_reads_hist[std::min(w.mem_reads, MAX_WALK_STEPS)];
  respond(w.vpn, frame, now);
  w = walker();
}

void gmmu::pte_reply(mem_fetch *mf, unsigned long long now) {
  assert(mf->is_vm_pte());
  const unsigned idx = mf->get_vm_walker();
  assert(idx < m_walkers.size());
  walker &w = m_walkers[idx];
  assert(w.state == W_MEM && w.pending > 0);
  const unsigned long long lat = now - w.mem_issue;
  m_stats.pte_mem_cycles += lat;
  m_stats.pte_mem_max = std::max(m_stats.pte_mem_max, lat);
  ++m_stats.pte_reads_returned;
  m_stats.pte_bytes += PTE_READ_BYTES;
  const unsigned l2 = mf->get_vm_pte_l2_status();
  if (l2 == 1) ++m_stats.pte_l2_hit;
  else if (l2 == 2) ++m_stats.pte_l2_miss;
  delete mf;
  if (--w.pending == 0) {  // the step's last sector
    w.mem_cycles += lat;
    w.state = W_RETURN;
    w.wake = now;
  }
}

void gmmu::cycle(unsigned long long now) {
  m_pwc_ports_used = 0;
  // 1. Walkers consume returned PTEs, finish walks and look up the PWC.
  for (unsigned i = 0; i < m_walkers.size(); ++i) advance_walker(i, now);

  // 2a. GPC TLBs: in-order service of up to gpc_ports arrived requests per
  //     GPC; a request that cannot allocate blocks its GPC queue.
  for (unsigned g = 0; g < m_gpcs.size(); ++g) {
    gpc_unit &u = m_gpcs[g];
    unsigned gports = 0;
    while (!u.queue.empty() && gports < m_cfg.gpc_ports &&
           u.queue.front().arrive <= now) {
      if (!process_gpc_request(g, u.queue.front(), now)) break;
      u.queue.pop_front();
      ++gports;
    }
    m_stats.gpc_queue_integral += u.queue.size();
    m_stats.gpc_mshr_integral += u.mshr.size();
  }

  // 2. L2 TLB: in-order service of up to l2_ports arrived requests.  A
  //    request that cannot allocate (MSHR or walk queue full) blocks the head
  //    and is retried next cycle, as in Zoon17's per-chiplet request queue.
  unsigned ports = 0;
  while (!m_l2_queue.empty() && ports < m_cfg.l2_ports &&
         m_l2_queue.front().arrive <= now) {
    if (!process_l2_request(m_l2_queue.front(), now)) break;
    m_l2_queue.pop_front();
    ++ports;
  }

  // 3. Idle walkers take queued walks in FIFO order.
  for (unsigned i = 0; i < m_walkers.size() && !m_walk_queue.empty(); ++i) {
    walker &w = m_walkers[i];
    if (w.state != W_IDLE) continue;
    const walk_request req = m_walk_queue.front();
    m_walk_queue.pop_front();
    w = walker();
    w.vpn = req.vpn;
    w.sid = req.sid;
    w.enqueue_cycle = req.enqueue_cycle;
    w.start_cycle = now;
    w.state = m_cfg.pwc_entries ? W_PWC_WAIT : W_ISSUE;
    ++m_stats.walks_started;
    if (!m_cfg.pwc_entries) w.step = 0;
    advance_walker(i, now);  // PWC lookup or first PTE read this cycle
  }
  if (m_backpressure && walk_can_accept()) m_backpressure = false;

  // 4. Occupancy integrals (sampled once per core cycle).
  unsigned active = 0;
  for (const walker &w : m_walkers)
    if (w.state != W_IDLE) ++active;
  m_stats.active_walker_integral += active;
  if (active > m_stats.active_walker_max) m_stats.active_walker_max = active;
  m_stats.walk_queue_integral += m_walk_queue.size();
  m_stats.l2_queue_integral += m_l2_queue.size();
  m_stats.l2_mshr_integral += m_l2_mshr.size();
  if (m_backpressure) ++m_stats.backpressure_cycles;
  for (const auto &q : m_pte_out)
    for (const pte_pending &p : q)
      if (p.ready <= now) ++m_stats.pte_inject_wait_cycles;

  if (m_cfg.progress_interval && now % m_cfg.progress_interval == 0) {
    size_t l1_mshr = 0, l1_ready = 0;
    for (l1_tlb *l1 : m_l1) {
      l1_mshr += l1->mshr_entries();
      l1_ready += l1->ready_queue().size();
    }
    printf("gpu_vm_progress: cycle=%llu l1_access=%llu xlat=%llu "
           "walks_done=%llu pte_returned=%llu l1_mshr=%zu l1_ready=%zu "
           "l2_queue=%zu l2_mshr=%zu walk_queue=%zu active_walkers=%u\n",
           now, m_stats.l1_access, m_stats.xlat_count, m_stats.walks_completed,
           m_stats.pte_reads_returned, l1_mshr, l1_ready, m_l2_queue.size(),
           m_l2_mshr.size(), m_walk_queue.size(), active);
    if (m_cfg.gpc_enabled()) {
      size_t gq = 0, gm = 0;
      for (const gpc_unit &u : m_gpcs) {
        gq += u.queue.size();
        gm += u.mshr.size();
      }
      printf("gpu_vm_progress_gpc: cycle=%llu gpc_queue=%zu gpc_mshr=%zu\n",
             now, gq, gm);
    }
    fflush(stdout);
  }
}

void gmmu::flush_all(unsigned long long now) {
  (void)now;
  unsigned n = m_l2.invalidate_all();
  if (m_cfg.pwc_entries) n += m_pwc.invalidate_all();
  for (tlb_array &a : m_l1_arrays) n += a.invalidate_all();
  for (gpc_unit &u : m_gpcs) n += u.tlb.invalidate_all();
  ++m_stats.flushes;
  m_stats.flushed_entries += n;
}

void gmmu::map_gids_region(new_addr_type pa_base, new_addr_type pa_end) {
  // 2 MiB granules: every page size divides them, so the VA and PA stay
  // congruent modulo the page size.
  const new_addr_type align = 1ULL << CHUNK_SHIFT;
  const new_addr_type start = pa_base & ~(align - 1);
  const new_addr_type end = (pa_end + align - 1) & ~(align - 1);
  if (gids_region_mapped() || end <= start)
    vm_fatal("GIDS region: mapped twice or empty");
  m_pt.map_identity(m_cfg.gids_va_base, start, end - start);
  m_gids_pa_base = start;
  m_gids_region_bytes = end - start;
  printf("GPU VM GIDS region: pa=[0x%llx, 0x%llx) va=0x%llx\n", start, end,
         m_cfg.gids_va_base);
}

void gmmu::adopt_gids_heap_region(new_addr_type va_base, new_addr_type va_end) {
  if (gids_region_mapped() || va_end <= va_base)
    vm_fatal("GIDS region: mapped twice or empty");
  // The backend allocated the block through gpu_malloc while the memory
  // partitions were built, before this model existed; record the mapping the
  // allocation would have reported.
  notify_malloc(va_base, va_end - va_base);
  m_gids_heap_va = va_base;
  m_gids_pa_base = functional_pa(va_base);
  m_gids_region_bytes = va_end - va_base;
  printf("GPU VM GIDS region: heap va=[0x%llx, 0x%llx) first pa=0x%llx\n",
         va_base, va_end, m_gids_pa_base);
}

new_addr_type gmmu::gids_va(new_addr_type pa) const {
  if (m_gids_heap_va)
    vm_fatal("GIDS region: a heap-placed child must carry its VA");
  if (pa < m_gids_pa_base || pa - m_gids_pa_base >= m_gids_region_bytes) {
    fprintf(stderr, "GPU VM: GIDS child address 0x%llx outside the mapped "
                    "region\n", pa);
    abort();
  }
  return m_cfg.gids_va_base + (pa - m_gids_pa_base);
}

bool gmmu::busy() const {
  if (!m_l2_queue.empty() || !m_l2_mshr.empty() || !m_walk_queue.empty())
    return true;
  for (const walker &w : m_walkers)
    if (w.state != W_IDLE) return true;
  for (const auto &q : m_pte_out)
    if (!q.empty()) return true;
  for (const l1_tlb *l1 : m_l1)
    if (l1->busy()) return true;
  for (const gpc_unit &u : m_gpcs)
    if (!u.queue.empty() || !u.mshr.empty()) return true;
  return false;
}

bool gmmu::report_leftovers(FILE *fp) const {
  size_t l1_mshr = 0, l1_ready = 0, pte_out = 0;
  unsigned active = 0;
  for (const l1_tlb *l1 : m_l1) {
    l1_mshr += l1->mshr_entries();
    l1_ready += const_cast<l1_tlb *>(l1)->ready_queue().size();
  }
  for (const auto &q : m_pte_out) pte_out += q.size();
  for (const walker &w : m_walkers)
    if (w.state != W_IDLE) ++active;
  size_t gpc_queue = 0, gpc_mshr = 0;
  for (const gpc_unit &u : m_gpcs) {
    gpc_queue += u.queue.size();
    gpc_mshr += u.mshr.size();
  }
  const bool leftover = l1_mshr || l1_ready || pte_out || active ||
                        !m_l2_queue.empty() || !m_l2_mshr.empty() ||
                        !m_walk_queue.empty() || gpc_queue || gpc_mshr;
  fprintf(fp,
          "gpu_vm_drain: clean=%d l1_mshr_entries=%zu l1_ready=%zu "
          "l2_queue=%zu l2_mshr=%zu walk_queue=%zu active_walkers=%u "
          "pte_outbound=%zu pte_issued=%llu pte_returned=%llu\n",
          leftover ? 0 : 1, l1_mshr, l1_ready, m_l2_queue.size(),
          m_l2_mshr.size(), m_walk_queue.size(), active, pte_out,
          m_stats.pte_reads_issued, m_stats.pte_reads_returned);
  if (m_cfg.gpc_enabled())
    fprintf(fp, "gpu_vm_drain_gpc: clean=%d gpc_queue=%zu gpc_mshr=%zu\n",
            (gpc_queue || gpc_mshr) ? 0 : 1, gpc_queue, gpc_mshr);
  return leftover;
}

// A pending request waits on its L1 TLB's MSHR entry for vpn; the miss is in
// the furthest structure that holds vpn (walk > walk queue > L2 TLB > GPC TLB).
unsigned gmmu::sample_phase(unsigned sid, const mem_fetch *mf) const {
  const new_addr_type vpn = mf->get_vm_va() >> m_cfg.page_shift;
  for (const walker &w : m_walkers)
    if (w.state != W_IDLE && w.vpn == vpn) return uarch_trace::ST_XLAT_WALK;
  for (const walk_request &r : m_walk_queue)
    if (r.vpn == vpn) return uarch_trace::ST_XLAT_WALK_QUEUE;
  if (m_l2_mshr.count(vpn)) return uarch_trace::ST_XLAT_L2;
  for (const l2_request &r : m_l2_queue)
    if (r.vpn == vpn) return uarch_trace::ST_XLAT_L2;
  if (m_cfg.gpc_enabled() && sid < m_sm_gpc.size()) {
    const gpc_unit &u = m_gpcs[m_sm_gpc[sid]];
    if (u.mshr.count(vpn)) return uarch_trace::ST_XLAT_GPC;
    for (const gpc_request &r : u.queue)
      if (r.vpn == vpn) return uarch_trace::ST_XLAT_GPC;
  }
  return uarch_trace::ST_XLAT_L1_MISS;
}

void gmmu::print_stats(FILE *fp) const {
  const stats &s = m_stats;
  auto avg = [](unsigned long long sum, unsigned long long n) {
    return n ? static_cast<double>(sum) / static_cast<double>(n) : 0.0;
  };
  fprintf(fp, "gpu_vm_mode = %s\n", mode_name(m_cfg.mode));
  fprintf(fp, "gpu_vm_l2_mshr_merge_limit = %u\n", m_l2_merge_limit);
  fprintf(fp, "gpu_vm_page_size = %u\n", m_cfg.page_size);
  fprintf(fp, "gpu_vm_mapping_policy = %s\n", policy_name(m_cfg.policy));
  fprintf(fp, "gpu_vm_pages_touched = %llu\n", s.pages_touched);
  fprintf(fp, "gpu_vm_map_collisions = %llu\n", s.map_collisions);
  fprintf(fp, "gpu_vm_eager_ranges = %llu\n", s.eager_ranges);
  fprintf(fp, "gpu_vm_pt_tables_touched = %llu\n", s.pt_tables_touched);
  fprintf(fp, "gpu_vm_ideal_translations = %llu\n", s.ideal_translations);
  fprintf(fp, "gpu_vm_l1_lookups = %llu\n", s.l1_lookups);
  fprintf(fp, "gpu_vm_l1_access = %llu\n", s.l1_access);
  fprintf(fp, "gpu_vm_l1_hit = %llu\n", s.l1_hit);
  fprintf(fp, "gpu_vm_l1_miss = %llu\n", s.l1_miss_new);
  fprintf(fp, "gpu_vm_l1_mshr_merge = %llu\n", s.l1_miss_merge);
  fprintf(fp, "gpu_vm_l1_hit_rate = %.6f\n", avg(s.l1_hit, s.l1_access));
  fprintf(fp, "gpu_vm_l1_fail_port = %llu\n", s.l1_fail_port);
  fprintf(fp, "gpu_vm_l1_fail_mshr_entry = %llu\n", s.l1_fail_mshr_entry);
  fprintf(fp, "gpu_vm_l1_fail_mshr_merge = %llu\n", s.l1_fail_mshr_merge);
  fprintf(fp, "gpu_vm_l1_fail_l2_backpressure = %llu\n",
          s.l1_fail_l2_backpressure);
  fprintf(fp, "gpu_vm_l1_mshr_max = %llu\n", s.l1_mshr_max);
  fprintf(fp, "gpu_vm_l1_fill = %llu\n", s.l1_fill);
  fprintf(fp, "gpu_vm_l1_fill_waiters = %llu\n", s.l1_fill_waiters);
  fprintf(fp, "gpu_vm_l1_miss_latency_avg = %.3f\n",
          avg(s.l1_miss_cycles, s.l1_miss_count));
  fprintf(fp, "gpu_vm_l1_miss_latency_max = %llu\n", s.l1_miss_max);
  fprintf(fp, "gpu_vm_xlat_requests = %llu\n", s.xlat_count);
  fprintf(fp, "gpu_vm_xlat_latency_avg = %.3f\n",
          avg(s.xlat_cycles, s.xlat_count));
  fprintf(fp, "gpu_vm_xlat_latency_max = %llu\n", s.xlat_max);
  fprintf(fp, "gpu_vm_xlat_latency_hist_log2 =");
  for (unsigned b = 0; b < 32; ++b) fprintf(fp, "%s%llu", b ? "," : " ", s.xlat_hist[b]);
  fprintf(fp, "\n");
  fprintf(fp, "gpu_vm_translated_inject_l1 = %llu\n", s.translated_inject_l1);
  fprintf(fp, "gpu_vm_translated_inject_icnt = %llu\n",
          s.translated_inject_icnt);
  fprintf(fp, "gpu_vm_translated_bank_conflicts = %llu\n",
          s.translated_bank_conflicts);
  fprintf(fp, "gpu_vm_translated_icnt_full = %llu\n", s.translated_icnt_full);
  fprintf(fp, "gpu_vm_translated_wait_cycles = %llu\n",
          s.translated_wait_cycles);
  fprintf(fp, "gpu_vm_ldst_tlb_stall_cycles = %llu\n",
          s.ldst_tlb_stall_cycles);
  fprintf(fp, "gpu_vm_l2_lookups = %llu\n", s.l2_lookups);
  fprintf(fp, "gpu_vm_l2_access = %llu\n", s.l2_access);
  fprintf(fp, "gpu_vm_l2_hit = %llu\n", s.l2_hit);
  fprintf(fp, "gpu_vm_l2_miss = %llu\n", s.l2_miss_new);
  fprintf(fp, "gpu_vm_l2_mshr_merge = %llu\n", s.l2_miss_merge);
  fprintf(fp, "gpu_vm_l2_hit_rate = %.6f\n", avg(s.l2_hit, s.l2_access));
  fprintf(fp, "gpu_vm_l2_mshr_entry_full_stall = %llu\n",
          s.l2_mshr_entry_full_stall);
  fprintf(fp, "gpu_vm_l2_mshr_merge_full_stall = %llu\n",
          s.l2_mshr_merge_full_stall);
  fprintf(fp, "gpu_vm_l2_walk_queue_full_stall = %llu\n",
          s.l2_walk_queue_full_stall);
  fprintf(fp, "gpu_vm_l2_backpressure_cycles = %llu\n", s.backpressure_cycles);
  fprintf(fp, "gpu_vm_l2_queue_max = %llu\n", s.l2_queue_max);
  fprintf(fp, "gpu_vm_l2_queue_integral = %llu\n", s.l2_queue_integral);
  fprintf(fp, "gpu_vm_l2_mshr_max = %llu\n", s.l2_mshr_max);
  fprintf(fp, "gpu_vm_l2_mshr_integral = %llu\n", s.l2_mshr_integral);
  fprintf(fp, "gpu_vm_walks_enqueued = %llu\n", s.walks_enqueued);
  fprintf(fp, "gpu_vm_walks_started = %llu\n", s.walks_started);
  fprintf(fp, "gpu_vm_walks_completed = %llu\n", s.walks_completed);
  fprintf(fp, "gpu_vm_walk_queue_max = %llu\n", s.walk_queue_max);
  fprintf(fp, "gpu_vm_walk_queue_integral = %llu\n", s.walk_queue_integral);
  fprintf(fp, "gpu_vm_active_walkers_max = %llu\n", s.active_walker_max);
  fprintf(fp, "gpu_vm_active_walkers_integral = %llu\n",
          s.active_walker_integral);
  fprintf(fp, "gpu_vm_walk_queue_latency_avg = %.3f\n",
          avg(s.walk_queue_cycles, s.walks_completed));
  fprintf(fp, "gpu_vm_walk_queue_latency_max = %llu\n",
          s.walk_queue_cycles_max);
  fprintf(fp, "gpu_vm_walk_service_latency_avg = %.3f\n",
          avg(s.walk_service_cycles, s.walks_completed));
  fprintf(fp, "gpu_vm_walk_service_latency_max = %llu\n",
          s.walk_service_cycles_max);
  fprintf(fp, "gpu_vm_walk_pwc_cycles = %llu\n", s.walk_pwc_cycles);
  fprintf(fp, "gpu_vm_walk_mem_cycles = %llu\n", s.walk_mem_cycles);
  fprintf(fp, "gpu_vm_walk_latency_hist_log2 =");
  for (unsigned b = 0; b < 32; ++b) fprintf(fp, "%s%llu", b ? "," : " ", s.walk_hist[b]);
  fprintf(fp, "\n");
  const unsigned steps = m_cfg.print_steps();
  fprintf(fp, "gpu_vm_walk_mem_reads_hist =");
  for (unsigned b = 0; b <= steps; ++b)
    fprintf(fp, "%s%llu", b ? "," : " ", s.walk_mem_reads_hist[b]);
  fprintf(fp, "\n");
  fprintf(fp, "gpu_vm_pwc_lookup = %llu\n", s.pwc_lookup);
  fprintf(fp, "gpu_vm_pwc_hit = %llu\n", s.pwc_hit);
  fprintf(fp, "gpu_vm_pwc_miss = %llu\n", s.pwc_miss);
  fprintf(fp, "gpu_vm_pwc_hit_by_step =");
  for (unsigned b = 0; b < steps; ++b)
    fprintf(fp, "%s%llu", b ? "," : " ", s.pwc_hit_step[b]);
  fprintf(fp, "\n");
  fprintf(fp, "gpu_vm_pwc_fill = %llu\n", s.pwc_fill);
  fprintf(fp, "gpu_vm_pwc_port_wait_cycles = %llu\n", s.pwc_port_wait_cycles);
  fprintf(fp, "gpu_vm_pte_reads_issued = %llu\n", s.pte_reads_issued);
  fprintf(fp, "gpu_vm_pte_reads_returned = %llu\n", s.pte_reads_returned);
  fprintf(fp, "gpu_vm_pte_reads_by_step =");
  for (unsigned b = 0; b < steps; ++b)
    fprintf(fp, "%s%llu", b ? "," : " ", s.pte_reads_by_step[b]);
  fprintf(fp, "\n");
  fprintf(fp, "gpu_vm_pte_bytes = %llu\n", s.pte_bytes);
  fprintf(fp, "gpu_vm_pte_l2_hit = %llu\n", s.pte_l2_hit);
  fprintf(fp, "gpu_vm_pte_l2_miss = %llu\n", s.pte_l2_miss);
  fprintf(fp, "gpu_vm_pte_mem_latency_avg = %.3f\n",
          avg(s.pte_mem_cycles, s.pte_reads_returned));
  fprintf(fp, "gpu_vm_pte_mem_latency_max = %llu\n", s.pte_mem_max);
  fprintf(fp, "gpu_vm_pte_inject_wait_cycles = %llu\n",
          s.pte_inject_wait_cycles);
  fprintf(fp, "gpu_vm_flushes = %llu\n", s.flushes);
  fprintf(fp, "gpu_vm_flushed_entries = %llu\n", s.flushed_entries);
  if (gids_region_mapped()) {
    // GIDS_NATIVE_CHILD_PATH=sm_tlb|sm_ldst only, so other runs keep their
    // output.
    fprintf(fp, "gpu_vm_gids_region_va = 0x%llx\n",
            m_gids_heap_va ? m_gids_heap_va : m_cfg.gids_va_base);
    fprintf(fp, "gpu_vm_gids_region_pa = 0x%llx\n", m_gids_pa_base);
    fprintf(fp, "gpu_vm_gids_region_bytes = %llu\n", m_gids_region_bytes);
    fprintf(fp, "gpu_vm_gids_xlat = %llu\n", s.gids_xlat);
    fprintf(fp, "gpu_vm_gids_inject_l1 = %llu\n", s.gids_inject_l1);
    fprintf(fp, "gpu_vm_gids_inject_icnt = %llu\n", s.gids_inject_icnt);
  }
  if (!m_cfg.hw_features()) return;
  // Published-hardware structures (hw_profile.md): printed only when used so
  // that the paper profile keeps its output.
  fprintf(fp, "gpu_vm_l1_arrays = %zu\n", m_l1_arrays.size());
  fprintf(fp, "gpu_vm_walk_range_fill = %llu\n", s.walk_range_fill);
  fprintf(fp, "gpu_vm_gpc_range_fill = %llu\n", s.gpc_range_fill);
  fprintf(fp, "gpu_vm_pte_range_reads = %llu\n", s.pte_range_reads);
  auto print_array = [&](const char *name, const tlb_array::counters &c) {
    fprintf(fp, "gpu_vm_%s_entry_alloc = %llu\n", name, c.entry_alloc);
    fprintf(fp, "gpu_vm_%s_sub_fill = %llu\n", name, c.sub_fill);
    fprintf(fp, "gpu_vm_%s_sector_miss = %llu\n", name, c.sector_miss);
    fprintf(fp, "gpu_vm_%s_victim_hit = %llu\n", name, c.victim_hit);
    fprintf(fp, "gpu_vm_%s_victim_insert = %llu\n", name, c.victim_insert);
    fprintf(fp, "gpu_vm_%s_victim_flush = %llu\n", name, c.victim_flush);
  };
  print_array("l2", m_l2.ctr());
  if (m_cfg.gpc_enabled()) {
    tlb_array::counters sum = {};
    for (const gpc_unit &u : m_gpcs) {
      const tlb_array::counters &c = u.tlb.ctr();
      sum.entry_alloc += c.entry_alloc;
      sum.sub_fill += c.sub_fill;
      sum.sector_miss += c.sector_miss;
      sum.victim_hit += c.victim_hit;
      sum.victim_insert += c.victim_insert;
      sum.victim_flush += c.victim_flush;
    }
    fprintf(fp, "gpu_vm_gpcs = %u\n", num_gpcs());
    fprintf(fp, "gpu_vm_gpc_lookups = %llu\n", s.gpc_lookups);
    fprintf(fp, "gpu_vm_gpc_access = %llu\n", s.gpc_access);
    fprintf(fp, "gpu_vm_gpc_hit = %llu\n", s.gpc_hit);
    fprintf(fp, "gpu_vm_gpc_miss = %llu\n", s.gpc_miss_new);
    fprintf(fp, "gpu_vm_gpc_mshr_merge = %llu\n", s.gpc_miss_merge);
    fprintf(fp, "gpu_vm_gpc_hit_rate = %.6f\n", avg(s.gpc_hit, s.gpc_access));
    fprintf(fp, "gpu_vm_gpc_fill = %llu\n", s.gpc_fill);
    fprintf(fp, "gpu_vm_gpc_fill_waiters = %llu\n", s.gpc_fill_waiters);
    fprintf(fp, "gpu_vm_gpc_mshr_entry_full_stall = %llu\n",
            s.gpc_mshr_entry_full_stall);
    fprintf(fp, "gpu_vm_gpc_mshr_merge_full_stall = %llu\n",
            s.gpc_mshr_merge_full_stall);
    fprintf(fp, "gpu_vm_gpc_l2_backpressure_stall = %llu\n",
            s.gpc_l2_backpressure_stall);
    fprintf(fp, "gpu_vm_gpc_mshr_max = %llu\n", s.gpc_mshr_max);
    fprintf(fp, "gpu_vm_gpc_mshr_integral = %llu\n", s.gpc_mshr_integral);
    fprintf(fp, "gpu_vm_gpc_queue_max = %llu\n", s.gpc_queue_max);
    fprintf(fp, "gpu_vm_gpc_queue_integral = %llu\n", s.gpc_queue_integral);
    fprintf(fp, "gpu_vm_gpc_miss_latency_avg = %.3f\n",
            avg(s.gpc_miss_cycles, s.gpc_miss_count));
    fprintf(fp, "gpu_vm_gpc_miss_latency_max = %llu\n", s.gpc_miss_max);
    print_array("gpc", sum);
  }
}

// ---------------------------------------------------------------------------
// self test
// ---------------------------------------------------------------------------
unsigned self_test(const config &base, FILE *fp) {
  unsigned failures = 0;
  auto check = [&](bool ok, const char *what) {
    if (!ok) {
      ++failures;
      fprintf(fp, "gpu_vm_selftest_fail: %s\n", what);
    }
  };

  // 1. The keyed permutation is a bijection (exhaustive on several sizes,
  //    including non-powers of two and odd bit widths) and inverse() undoes
  //    forward().
  {
    const unsigned long long sizes[] = {1, 2, 3, 7, 64, 100, 1000, 4096, 40960};
    for (unsigned long long n : sizes) {
      permutation p;
      p.init(n, 12345 + n);
      std::vector<bool> seen(n, false);
      bool ok = true;
      for (unsigned long long x = 0; x < n; ++x) {
        const unsigned long long y = p.forward(x);
        if (y >= n || seen[y] || p.inverse(y) != x) ok = false;
        if (y < n) seen[y] = true;
      }
      check(ok, "permutation is a bijection with a correct inverse");
    }
  }

  // 2. Placement: every policy maps distinct pages of a heap allocation to
  //    distinct frames, keeps the page offset, preserves 2 MiB contiguity
  //    where it promises to, and frame_owner() inverts the mapping.
  const unsigned policies[] = {MAP_CONTIGUOUS, MAP_CHUNK_SHUFFLE,
                               MAP_PAGE_SHUFFLE, MAP_IDENTITY};
  const unsigned page_sizes[] = {4096, 65536, 2097152};
  for (unsigned ps : page_sizes) {
    for (unsigned pol : policies) {
      config c = base;
      c.page_size = ps;
      c.policy = pol;
      c.mode = VM_MODE_FULL;
      c.phys_mem_size = 1ULL << 32;  // 4 GiB keeps the checks fast
      c.page_shift = 0;
      while ((1U << c.page_shift) < ps) ++c.page_shift;
      c.derive_walk_geometry();  // for the run's -vm_pt_format
      stats st;
      page_table pt(c, &st);
      const new_addr_type base_va = GLOBAL_HEAP_START;
      const unsigned long long span = 64ULL << 20;  // 64 MiB of heap
      pt.map_range(base_va, span);
      std::unordered_map<new_addr_type, new_addr_type> frames;
      bool distinct = true, offset_ok = true, owner_ok = true, contig = true;
      for (new_addr_type va = base_va; va < base_va + span; va += ps) {
        const new_addr_type vpn = va >> c.page_shift;
        const new_addr_type f = pt.pfn(vpn);
        if (frames.count(f)) distinct = false;
        frames[f] = vpn;
        const new_addr_type pa = pt.make_pa(f, va + 123);
        if ((pa & (ps - 1)) != 123 % ps || !pt.is_translated_pa(pa))
          offset_ok = false;
        new_addr_type owner = 0;
        if (!pt.frame_owner(f, &owner) || owner != vpn) owner_ok = false;
        if (pol != MAP_PAGE_SHUFFLE && ps < 2097152) {
          // offset within a 2 MiB chunk is preserved
          const new_addr_type pa0 = pt.make_pa(f, va);
          if ((pa0 & ((1ULL << CHUNK_SHIFT) - 1)) !=
              (va & ((1ULL << CHUNK_SHIFT) - 1)))
            contig = false;
        }
      }
      check(distinct, "placement maps distinct pages to distinct frames");
      check(offset_ok, "placement keeps the page offset and tags the PA");
      check(owner_ok, "frame_owner inverts placement");
      check(contig, "chunk-preserving policies keep 2 MiB offsets");
      check(st.map_collisions == 0, "no placement collisions inside the heap");
      if (pol == MAP_CONTIGUOUS) {
        const new_addr_type f0 = pt.pfn(base_va >> c.page_shift);
        const new_addr_type f1 = pt.pfn((base_va + span - ps) >> c.page_shift);
        check(f1 - f0 == span / ps - 1, "contiguous policy keeps V2P offset");
      }
      // an unmapped, untouched frame far outside the heap has no owner
      new_addr_type owner = 0;
      if (pol != MAP_IDENTITY)
        check(!pt.frame_owner(((1ULL << 32) >> c.page_shift) - 1, &owner) ||
                  pt.is_mapped(owner),
              "frame_owner only reports mapped pages");

      // 3. Radix layout: PTE addresses are 8-byte aligned, inside the
      //    page-table region, the leaf PTEs of consecutive pages are
      //    consecutive entries, and different tables never overlap.
      bool aligned = true, region = true, leaf_seq = true;
      std::unordered_map<new_addr_type, new_addr_type> pte_owner;
      bool no_overlap = true;
      for (new_addr_type va = base_va; va < base_va + (8ULL << 20); va += ps) {
        const new_addr_type vpn = va >> c.page_shift;
        for (unsigned s = 0; s < c.walk_steps; ++s) {
          const new_addr_type a = pt.pte_addr(vpn, s);
          if (a % PTE_BYTES) aligned = false;
          if (!pt.is_page_table_pa(a)) region = false;
          // the entry at step s is shared by all VAs with the same prefix
          const new_addr_type key =
              ((va >> c.step_low_bit[s]) << 3) | s;  // prefix incl. index
          auto it = pte_owner.find(a);
          if (it != pte_owner.end() && it->second != key) no_overlap = false;
          pte_owner[a] = key;
        }
        if (va + ps < base_va + (8ULL << 20) &&
            ((va + ps) >> CHUNK_SHIFT) == (va >> CHUNK_SHIFT)) {
          const unsigned leaf = c.walk_steps - 1;
          if (pt.pte_addr(vpn + 1, leaf) !=
              pt.pte_addr(vpn, leaf) + c.step_entry_bytes[leaf])
            leaf_seq = false;
        }
      }
      check(aligned, "PTE addresses are 8-byte aligned");
      check(region, "PTE addresses lie in the page-table region");
      check(leaf_seq, "leaf PTEs of consecutive pages are consecutive");
      check(no_overlap, "distinct radix entries never share an address");
    }
  }

  // 4. LRU array: fill/lookup, least-recently-used victim, set isolation.
  {
    tlb_array fa;
    fa.init(4, 0);
    for (unsigned k = 0; k < 4; ++k) fa.fill(k, 100 + k, k);
    new_addr_type v = 0;
    check(fa.lookup(0, &v, 10) && v == 100, "fully associative hit");
    fa.fill(9, 109, 11);  // evicts key 1 (oldest untouched)
    check(!fa.probe(1) && fa.probe(0) && fa.probe(9), "LRU victim");
    check(fa.valid_entries() == 4, "capacity respected");
    check(fa.invalidate_all() == 4 && fa.valid_entries() == 0, "flush");
    tlb_array sa;
    sa.init(8, 2);  // 4 sets x 2 ways
    for (unsigned k = 0; k < 3; ++k) sa.fill(k * 4, k, k);  // same set 0
    check(!sa.probe(0) && sa.probe(4) && sa.probe(8), "set-local eviction");
    sa.fill(1, 1, 5);
    check(sa.probe(1) && sa.probe(4), "other sets unaffected");
  }

  // 5. Published-hardware structures (hw_profile.md).
  {
    // XOR set index: the concrete A10 functions of the public NDSS'26
    // artifact (0x5ec1ab/vgpu-tlb-exploit, prime_probe.cu) for 64 KiB pages:
    // a 128-set L2 TLB (XOR-7 from bit 20) and a 256-set L3 TLB (XOR-8).
    auto bit = [](new_addr_type va, unsigned b) {
      return static_cast<unsigned>((va >> b) & 1ULL);
    };
    auto ref_l2 = [&](new_addr_type va) {
      unsigned r = 0;
      r |= (bit(va, 20) ^ bit(va, 27) ^ bit(va, 34) ^ bit(va, 41)) << 0;
      r |= (bit(va, 21) ^ bit(va, 28) ^ bit(va, 35) ^ bit(va, 42)) << 1;
      r |= (bit(va, 22) ^ bit(va, 29) ^ bit(va, 36) ^ bit(va, 43)) << 2;
      r |= (bit(va, 23) ^ bit(va, 30) ^ bit(va, 37) ^ bit(va, 44)) << 3;
      r |= (bit(va, 24) ^ bit(va, 31) ^ bit(va, 38) ^ bit(va, 45)) << 4;
      r |= (bit(va, 25) ^ bit(va, 32) ^ bit(va, 39) ^ bit(va, 46)) << 5;
      r |= (bit(va, 26) ^ bit(va, 33) ^ bit(va, 40)) << 6;
      return r;
    };
    auto ref_l3 = [&](new_addr_type va) {
      unsigned r = 0;
      r |= (bit(va, 20) ^ bit(va, 28) ^ bit(va, 36) ^ bit(va, 44)) << 0;
      r |= (bit(va, 21) ^ bit(va, 29) ^ bit(va, 37) ^ bit(va, 45)) << 1;
      r |= (bit(va, 22) ^ bit(va, 30) ^ bit(va, 38) ^ bit(va, 46)) << 2;
      r |= (bit(va, 23) ^ bit(va, 31) ^ bit(va, 39)) << 3;
      r |= (bit(va, 24) ^ bit(va, 32) ^ bit(va, 40)) << 4;
      r |= (bit(va, 25) ^ bit(va, 33) ^ bit(va, 41)) << 5;
      r |= (bit(va, 26) ^ bit(va, 34) ^ bit(va, 42)) << 6;
      r |= (bit(va, 27) ^ bit(va, 35) ^ bit(va, 43)) << 7;
      return r;
    };
    // XOR-8 from bit 25 (2 MiB pages, TunneLs Fig. 7) and the slice function
    // XOR-1 over bits 25..46 (TunneLs Fig. 8), written bit by bit.
    auto ref_xor8_25 = [&](new_addr_type va) {
      unsigned r = 0;
      for (unsigned b = 25; b <= 46; ++b) r ^= bit(va, b) << ((b - 25) % 8);
      return r;
    };
    auto ref_slice = [&](new_addr_type va) {
      unsigned r = 0;
      for (unsigned b = 25; b <= 46; ++b) r ^= bit(va, b);
      return r;
    };
    tlb_geometry g64;
    g64.sub_entries = 16;
    g64.index = TLB_INDEX_XOR;
    g64.page_shift = 16;
    tlb_array l2_128, l3_256;
    l2_128.init(1024, 8, g64);
    l3_256.init(2048, 8, g64);
    tlb_geometry g2m = g64;
    g2m.page_shift = 21;
    g2m.slices = 2;
    g2m.victim_entries = 8;
    tlb_array a100_l3;
    a100_l3.init(4096, 8, g2m);
    bool l2_ok = true, l3_ok = true, xor25_ok = true, slice_ok = true;
    unsigned long long x = 0x9E3779B97F4A7C15ULL;
    for (unsigned i = 0; i < 20000; ++i) {
      x = x * 6364136223846793005ULL + 1442695040888963407ULL;
      const new_addr_type va = (x >> 11) & ((1ULL << 47) - 1);
      if (l2_128.set_in_slice(va >> 16) != ref_l2(va)) l2_ok = false;
      if (l3_256.set_in_slice(va >> 16) != ref_l3(va)) l3_ok = false;
      if (a100_l3.set_in_slice(va >> 21) != ref_xor8_25(va)) xor25_ok = false;
      if (a100_l3.slice_of(va >> 21) != ref_slice(va)) slice_ok = false;
    }
    check(l2_ok, "XOR-7 set index matches the published A10 L2 function");
    check(l3_ok, "XOR-8 set index matches the published A10 L3 function");
    check(xor25_ok, "2 MiB pages index from bit 25");
    check(slice_ok, "slice select is XOR of VA[46:25]");
    check(a100_l3.sets_per_slice() == 256, "A100 shared TLB: 256 sets per slice");

    // Sub-entries: 16 pages of one aligned range share an entry; evicting the
    // entry drops all of them.
    tlb_geometry gs;
    gs.sub_entries = 16;
    tlb_array sub;
    sub.init(2, 0, gs);
    for (unsigned k = 0; k < 16; ++k) sub.fill(k, 100 + k, k);
    new_addr_type v = 0;
    check(sub.valid_entries() == 1 && sub.valid_translations() == 16,
          "16 pages of one range occupy one entry");
    check(sub.lookup(5, &v, 20) && v == 105, "sub-entry hit returns its frame");
    check(!sub.lookup(16, nullptr, 21) && sub.ctr().sector_miss == 0,
          "another range misses");
    sub.fill(16, 116, 22);
    sub.fill(40, 140, 23);  // third range: evicts the older entry (keys 0-15)
    check(!sub.probe(3) && !sub.probe(15) && sub.probe(16) && sub.probe(40),
          "evicting an entry drops all of its sub-entries");
    const unsigned long long joined = sub.ctr().sub_fill;
    sub.fill(41, 141, 24);
    check(sub.ctr().sub_fill == joined + 1 && sub.probe(41),
          "a fill joins its range");
    check(sub.probe(41, &v) && v == 141 && !sub.probe(42, &v),
          "a probe returns the sub-entry's frame");
    check(!sub.lookup(42, nullptr, 25) && sub.ctr().sector_miss == 1,
          "an absent sub-entry of a present range is a sector miss");

    // Victim buffer: holds the evictions of one set; a hit moves the entry
    // back; an eviction from another set flushes the buffer (TunneLs §4.3).
    tlb_geometry gv;
    gv.victim_entries = 2;
    tlb_array vb;
    vb.init(8, 2, gv);  // 4 sets x 2 ways; keys 0, 4, 8, ... share set 0
    vb.fill(0, 10, 1);
    vb.fill(4, 14, 2);
    vb.fill(8, 18, 3);   // evicts 0 into the buffer
    vb.fill(12, 22, 4);  // evicts 4 into the buffer
    check(vb.probe(0) && vb.probe(4) && vb.valid_entries() == 4,
          "evicted entries stay in the victim buffer");
    check(vb.lookup(0, &v, 5) && v == 10 && vb.ctr().victim_hit == 1,
          "a victim-buffer hit returns the translation");
    check(vb.probe(0) && vb.probe(8) && vb.probe(4) && vb.probe(12),
          "the hit entry moves back; the set's LRU entry moves out");
    vb.fill(1, 11, 6);
    vb.fill(5, 15, 7);
    vb.fill(9, 19, 8);  // set 1 evicts: the buffer drops set 0's entries
    check(vb.ctr().victim_flush == 1 && vb.probe(1) && !vb.probe(4) &&
              !vb.probe(8),
          "an eviction from another set flushes the buffer");

    // NVIDIA page-table formats: level counts, 16-byte PD0 entries and
    // 256-byte 64 KiB page tables.
    config n = base;
    n.pt_format = PT_NVIDIA_V2;
    n.page_size = 65536;
    n.page_shift = 16;
    n.derive_walk_geometry();
    check(n.walk_steps == 5 && n.step_entry_bytes[3] == 16 &&
              n.step_low_bit[3] == 21 && n.step_index_bits[4] == 5,
          "nvidia_v2 64 KiB: PD3..PD0 + 32-entry PT");
    n.page_size = 2097152;
    n.page_shift = 21;
    n.derive_walk_geometry();
    check(n.walk_steps == 4 && n.step_entry_bytes[3] == 16,
          "nvidia_v2 2 MiB: the walk ends at PD0");
    n.pt_format = PT_NVIDIA_V3;
    n.derive_walk_geometry();
    check(n.walk_steps == 5 && n.step_low_bit[0] == 56 &&
              n.step_index_bits[1] == 9,
          "nvidia_v3 2 MiB: PD4..PD0");
    n.page_size = 65536;
    n.page_shift = 16;
    n.derive_walk_geometry();
    check(n.walk_steps == 6, "nvidia_v3 64 KiB: six levels");
    {
      n.pt_format = PT_NVIDIA_V2;
      n.derive_walk_geometry();
      n.mode = VM_MODE_FULL;
      n.phys_mem_size = 1ULL << 32;
      stats st;
      page_table pt(n, &st);
      const new_addr_type vpn = GLOBAL_HEAP_START >> 16;
      check(pt.pte_addr(vpn + 32, 3) == pt.pte_addr(vpn, 3) + 16,
            "PD0 entries of adjacent 2 MiB ranges are 16 bytes apart");
      check(pt.pte_addr(vpn + 1, 4) == pt.pte_addr(vpn, 4) + 8 &&
                pt.pte_addr(vpn + 32, 4) == pt.pte_addr(vpn, 4) + 256,
            "64 KiB page tables are 256 bytes");
      // -vm_walk_fill_range: the leaf entries of a 16-page range are one
      // aligned block of 4 sectors (64 KiB) or 8 sectors (2 MiB, PD0).
      n.l2_sub_entries = 16;
      n.walk_fill_range = false;  // base carries the run's own options
      check(n.leaf_reads() == 1, "no range fill: one leaf sector");
      n.walk_fill_range = true;
      check(n.leaf_reads() == 4 && pt.pte_addr(vpn + 16, 4) % 128 == 0 &&
                pt.pte_addr(vpn + 16, 4) == pt.pte_addr(vpn, 4) + 128,
            "64 KiB range fill: 4 aligned sectors per leaf block");
    }
    {
      config m = n;
      m.page_size = 2097152;
      m.page_shift = 21;
      m.derive_walk_geometry();
      stats st;
      page_table pt(m, &st);
      const new_addr_type vpn = GLOBAL_HEAP_START >> 21;
      const new_addr_type first = vpn & ~static_cast<new_addr_type>(15);
      check(m.leaf_reads() == 8 && pt.pte_addr(first, 3) % 256 == 0 &&
                pt.pte_addr(first + 16, 3) == pt.pte_addr(first, 3) + 256,
            "2 MiB range fill: 8 aligned sectors of PD0 per block");
    }
    {
      // Identity regions (the GIDS backend's modeled HBM): a VA range that
      // translates to a raw physical range, outside the translated namespace
      // and the placed frames.
      config m = base;
      m.mode = VM_MODE_FULL;
      m.page_size = 65536;
      m.page_shift = 16;
      m.phys_mem_size = 1ULL << 32;
      stats st;
      page_table pt(m, &st);
      const new_addr_type va = 1ULL << 45, pa = 3ULL << 20;
      pt.map_identity(va + (pa & 0xFFFF), pa, 5ULL << 16);
      const new_addr_type vpn = (va + 0x12345) >> 16;
      const new_addr_type f = pt.pfn(vpn);
      new_addr_type owner = 0;
      check((f & IDENTITY_FRAME) && pt.make_pa(f, va + 0x12345) == pa + 0x12345 &&
                !pt.is_translated_pa(pt.make_pa(f, va + 0x12345)),
            "identity region: a VA translates to its raw physical address");
      check(pt.frame_owner(f, &owner) && owner == vpn && pt.is_mapped(vpn) &&
                pt.in_identity(va) && !pt.in_identity(va + (6ULL << 16)),
            "identity region: mapped, invertible, bounded");
      const new_addr_type heap = GLOBAL_HEAP_START >> 16;
      check(!(pt.pfn(heap) & IDENTITY_FRAME) && st.map_collisions == 0,
            "identity region: placed frames stay untagged, no collision");
    }
  }

  fprintf(fp, "gpu_vm_selftest_checks_failed = %u\n", failures);
  return failures;
}

}  // namespace gpu_vm
