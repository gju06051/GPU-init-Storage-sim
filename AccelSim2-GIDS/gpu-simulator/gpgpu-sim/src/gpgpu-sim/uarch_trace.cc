// Copyright (c) 2026 GIDS-sim contributors. See LICENSE.md.
// -gpgpu_uarch_trace (uarch_trace.h).
#include "uarch_trace.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>

#include "../abstract_hardware_model.h"
#include "gpu-sim.h"
#include "gpu_vm.h"
#include "mem_fetch.h"

namespace uarch_trace {

bool g_requests = false;
bool g_warps = false;

namespace {

gpgpu_sim *g_gpu = nullptr;

const unsigned kHistBins = 40;   // log2 bins of cycles
const unsigned kShareBins = 11;  // translation share of the lifetime, tenths

struct class_stats {
  unsigned long long count = 0, life = 0, xlat = 0, xlat_count = 0, overstaged = 0;
  unsigned long long stage[ST_N] = {};
  unsigned long long life_hist[kHistBins] = {};
  unsigned long long xlat_hist[kHistBins] = {};
  unsigned long long share_hist[kShareBins] = {};
};
class_stats g_cls[RC_N];

// warp (sid << 32 | wid) -> its live requests, in creation order
std::unordered_map<unsigned long long, std::vector<mem_fetch *> > g_live;

// Per-request stage arrays, reused: a request's stage cycles are added to its
// class at its deletion, together with its lifetime, so each dump's stage sums
// equal its lifetimes exactly.
std::vector<unsigned *> g_stage_pool;

unsigned *take_stage_array() {
  unsigned *a;
  if (g_stage_pool.empty()) {
    a = new unsigned[ST_N];
  } else {
    a = g_stage_pool.back();
    g_stage_pool.pop_back();
  }
  std::fill(a, a + ST_N, 0u);
  return a;
}

unsigned long long warp_key(unsigned sid, unsigned wid) {
  return ((unsigned long long)sid << 32) | wid;
}

unsigned hist_bin(unsigned long long v) {
  unsigned b = 0;
  while (v > 1 && b + 1 < kHistBins) {
    v >>= 1;
    ++b;
  }
  return b;
}

bool translated(const mem_fetch *mf) { return mf->is_vm_translated(); }

unsigned classify(mem_fetch *mf) {
  if (mf->ut_class != 0xff) return mf->ut_class;
  unsigned c;
  if (mf->get_original_mf() || mf->get_original_wr_mf()) {
    c = RC_DERIVED;
  } else if (mf->is_vm_pte()) {
    c = RC_PTE;
  } else if (mf->get_gids_memory_origin() != GIDS_ORIGIN_NONE ||
             mf->is_gids_backend_request() || mf->is_gids_child_sm() ||
             mf->is_gids_native_replay()) {
    c = RC_STORAGE;
  } else {
    switch (mf->get_access_type()) {
      case GLOBAL_ACC_R:
      case GLOBAL_ACC_W:
        c = mf->isatomic() ? RC_ATOMIC
                           : (mf->get_access_type() == GLOBAL_ACC_R ? RC_LOAD
                                                                    : RC_STORE);
        break;
      case LOCAL_ACC_R:
      case LOCAL_ACC_W:
        c = RC_LOCAL;
        break;
      case CONST_ACC_R:
      case TEXTURE_ACC_R:
        c = RC_CONST_TEX;
        break;
      case INST_ACC_R:
        c = RC_INST;
        break;
      case L1_WRBK_ACC:
        c = RC_L1_WRBK;
        break;
      case L2_WRBK_ACC:
        c = RC_L2_WRBK;
        break;
      default:
        c = RC_OTHER;
    }
  }
  mf->ut_class = (unsigned char)c;
  return c;
}

// Split [t0, t1), spent as MEM_FETCH_INITIALIZED, around the translation and
// an L1 MSHR merge.
void account_initial(const mem_fetch *mf, unsigned *stage, unsigned long long t0,
                     unsigned long long t1) {
  auto clamp = [](unsigned long long v, unsigned long long lo,
                  unsigned long long hi) { return std::min(std::max(v, lo), hi); };
  unsigned long long s = t0;  // start of the SM-local part
  if (translated(mf)) {
    const unsigned long long a = clamp(mf->get_vm_issue_cycle(), t0, t1);
    const unsigned long long r = clamp(mf->ut_ready ? mf->ut_ready : t1, a, t1);
    s = clamp(mf->ut_inject ? mf->ut_inject : t1, r, t1);
    stage[ST_PRE_XLAT] += (unsigned)(a - t0);
    stage[ST_XLAT] += (unsigned)(r - a);
    stage[ST_XLAT_READY] += (unsigned)(s - r);
  }
  const unsigned long long m = mf->ut_merge ? clamp(mf->ut_merge, s, t1) : t1;
  stage[ST_SM_LOCAL] += (unsigned)(m - s);
  stage[ST_L1_MSHR] += (unsigned)(t1 - m);
}

unsigned stage_of(const mem_fetch *mf, unsigned sid) {
  if (mf->is_vm_pending()) {
    gpu_vm::gmmu *vm = g_gpu ? g_gpu->vm() : nullptr;
    return vm ? vm->sample_phase(sid, mf) : (unsigned)ST_XLAT;
  }
  const unsigned st = mf->get_status();
  if (st != MEM_FETCH_INITIALIZED) return st;
  if (translated(mf) && !mf->ut_inject) return ST_XLAT_READY;
  if (mf->ut_merge) return ST_L1_MSHR;
  if (!translated(mf) && !mf->vm_physical() && g_gpu && g_gpu->vm())
    return ST_PRE_XLAT;
  return ST_SM_LOCAL;
}

const char *const kClassNames[RC_N] = {
    "load",     "store",    "atomic", "local",  "const_tex", "inst",
    "l1_wrbk",  "l2_wrbk",  "pte",    "storage", "derived",  "other"};

}  // namespace

const char *class_name(unsigned cls) {
  return cls < RC_N ? kClassNames[cls] : "?";
}

const char *stage_name(unsigned stage) {
  switch (stage) {
    case ST_PRE_XLAT:
      return "pre_xlat";
    case ST_XLAT:
      return "xlat";
    case ST_XLAT_L1_MISS:
      return "xlat_l1_miss";
    case ST_XLAT_GPC:
      return "xlat_gpc_tlb";
    case ST_XLAT_L2:
      return "xlat_l2_tlb";
    case ST_XLAT_WALK_QUEUE:
      return "xlat_walk_queue";
    case ST_XLAT_WALK:
      return "xlat_walk";
    case ST_XLAT_READY:
      return "xlat_ready";
    case ST_SM_LOCAL:
      return "sm_local";
    case ST_L1_MSHR:
      return "l1_mshr_merged";
    case ST_UNACCOUNTED:
      return "unaccounted";
    case ST_NONE:
      return "no_request";
    case ST_NA:
      return "-";
    default:
      return stage < 32 ? mem_fetch::status_name(stage) : "?";
  }
}

void init(gpgpu_sim *gpu, bool requests, bool warps) {
  g_gpu = gpu;
  g_requests = requests;
  g_warps = warps;
}

// All times here are the core-clock global cycle at the hook, not the cycle a
// caller passes: the L2 dates some status changes by its own cycle, which runs
// ahead by the simulated copies' offset, and would make stages overlap.
void on_create(mem_fetch *mf, unsigned long long cycle) {
  mf->ut_born = g_gpu ? g_gpu->global_cycle() : cycle;
  mf->ut_last = mf->ut_born;
  mf->ut_tracked = g_requests;
  if (g_requests) mf->ut_stage = take_stage_array();
  const warp_inst_t *inst = mf->get_inst_ptr();
  if (g_warps && inst && !inst->empty() && !mf->get_original_mf() &&
      !mf->get_original_wr_mf()) {
    g_live[warp_key(mf->get_sid(), mf->get_wid())].push_back(mf);
    mf->ut_live = true;
  }
}

void on_mshr_merge(mem_fetch *mf) {
  // only the SM's L1 sees requests still MEM_FETCH_INITIALIZED
  if (g_gpu && !mf->ut_merge && mf->get_status() == MEM_FETCH_INITIALIZED)
    mf->ut_merge = g_gpu->global_cycle();
}

void on_status(mem_fetch *mf, unsigned old_status, unsigned long long,
               unsigned long long) {
  if (!mf->ut_tracked || !mf->ut_stage || !g_gpu) return;
  const unsigned long long now = g_gpu->global_cycle();
  if (now < mf->ut_last) return;  // the clock never runs back; kept as a guard
  if (old_status == MEM_FETCH_INITIALIZED)
    account_initial(mf, mf->ut_stage, mf->ut_last, now);
  else if (old_status < ST_N)
    mf->ut_stage[old_status] += (unsigned)(now - mf->ut_last);
  mf->ut_last = now;
}

void on_delete(mem_fetch *mf) {
  if (mf->ut_live) {
    auto it = g_live.find(warp_key(mf->get_sid(), mf->get_wid()));
    if (it != g_live.end()) {
      std::vector<mem_fetch *> &v = it->second;
      auto p = std::find(v.begin(), v.end(), mf);
      if (p != v.end()) v.erase(p);
      if (v.empty()) g_live.erase(it);
    }
    mf->ut_live = false;
  }
  if (!mf->ut_tracked || !mf->ut_stage || !g_gpu) return;
  mf->ut_tracked = false;
  const unsigned long long now = g_gpu->global_cycle();
  class_stats &c = g_cls[classify(mf)];
  unsigned *stage = mf->ut_stage;
  mf->ut_stage = nullptr;
  const unsigned long long since = mf->ut_last;
  if (now >= since) {
    const unsigned st = mf->get_status();
    if (st == MEM_FETCH_INITIALIZED)
      account_initial(mf, stage, since, now);
    else if (st < ST_N)
      stage[st] += (unsigned)(now - since);
  }
  // the stages cover the life only from its creation; a request created
  // before tracing started has no stage array (not counted)
  unsigned long long staged = 0;
  for (unsigned s = 0; s < ST_N; ++s) {
    c.stage[s] += stage[s];
    staged += stage[s];
  }
  g_stage_pool.push_back(stage);
  const unsigned long long life = now >= mf->ut_born ? now - mf->ut_born : 0;
  // every interval from creation to deletion is staged once, so these stay 0;
  // they show any status change dated before the previous one
  if (life > staged) c.stage[ST_UNACCOUNTED] += life - staged;
  if (staged > life) c.overstaged += staged - life;
  ++c.count;
  c.life += life;
  ++c.life_hist[hist_bin(life)];
  if (translated(mf)) {
    const unsigned long long end =
        mf->ut_inject ? mf->ut_inject : (mf->ut_ready ? mf->ut_ready : now);
    const unsigned long long x =
        end > mf->get_vm_issue_cycle() ? end - mf->get_vm_issue_cycle() : 0;
    c.xlat += x;
    ++c.xlat_count;
    ++c.xlat_hist[hist_bin(x)];
    ++c.share_hist[life ? std::min<unsigned long long>(10, x * 10 / life) : 0];
  }
}

unsigned blocking_stage(unsigned sid, unsigned wid,
                        const std::vector<unsigned> &regs) {
  if (!g_warps) return ST_NA;
  auto it = g_live.find(warp_key(sid, wid));
  if (it == g_live.end()) return ST_NONE;
  const mem_fetch *best = nullptr;
  for (const mem_fetch *mf : it->second) {
    if (!regs.empty()) {
      const warp_inst_t *inst = mf->get_inst_ptr();
      bool writes = false;
      for (unsigned k = 0; k < inst->outcount && !writes; ++k)
        writes = std::find(regs.begin(), regs.end(), inst->out[k]) != regs.end();
      if (!writes) continue;
    }
    if (!best || mf->ut_born < best->ut_born) best = mf;
  }
  return best ? stage_of(best, sid) : (unsigned)ST_NONE;
}

void dump(const char *path, const std::vector<unsigned> &uids,
          const std::vector<std::string> &names) {
  static bool started = false;
  FILE *f = fopen(path, started ? "a" : "w");
  if (!f) {
    fprintf(stderr, "GPGPU-Sim: cannot write %s\n", path);
    return;
  }
  if (!started) {
    fprintf(f,
            "# -gpgpu_uarch_trace: per request class, stage cycles sum to "
            "life_cycles; histograms are log2 bins of cycles\n");
    fprintf(f, "kernel_uids\tkernels\tclass\tfield\tkey\tvalue\n");
    started = true;
  }
  std::string u, n;
  for (size_t i = 0; i < uids.size(); ++i) {
    u += (i ? "," : "") + std::to_string(uids[i]);
    n += (i ? "," : "") + (i < names.size() ? names[i] : std::string("?"));
  }
  if (u.empty()) u = n = "-";
  for (unsigned cls = 0; cls < RC_N; ++cls) {
    class_stats &c = g_cls[cls];
    if (!c.count) continue;
    const char *cn = class_name(cls);
    auto row = [&](const char *field, const std::string &key,
                   unsigned long long v) {
      fprintf(f, "%s\t%s\t%s\t%s\t%s\t%llu\n", u.c_str(), n.c_str(), cn, field,
              key.c_str(), v);
    };
    row("count", "-", c.count);
    row("life_cycles", "-", c.life);
    row("xlat_requests", "-", c.xlat_count);
    row("xlat_cycles", "-", c.xlat);
    if (c.overstaged) row("overstaged_cycles", "-", c.overstaged);
    for (unsigned s = 0; s < ST_N; ++s)
      if (c.stage[s]) row("stage_cycles", stage_name(s), c.stage[s]);
    for (unsigned b = 0; b < kHistBins; ++b)
      if (c.life_hist[b]) row("life_hist_log2", std::to_string(b), c.life_hist[b]);
    for (unsigned b = 0; b < kHistBins; ++b)
      if (c.xlat_hist[b]) row("xlat_hist_log2", std::to_string(b), c.xlat_hist[b]);
    for (unsigned b = 0; b < kShareBins; ++b)
      if (c.share_hist[b])
        row("xlat_share_tenths", std::to_string(b), c.share_hist[b]);
    c = class_stats();
  }
  fclose(f);
}

}  // namespace uarch_trace
