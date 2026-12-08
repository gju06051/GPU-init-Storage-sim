// Independent thread scheduling (Volta and later) for GPGPU-Sim's PTX cores:
// its_simt_stack replaces the post-dominator stack under -gpgpu_simt_its.
// The model and the A100 measurements behind it:
// docs/independent_thread_scheduling_20261011.md and gids/ubench/its.
//
// A warp is a list of groups (threads at one PC, in round-robin order) and a
// set of convergence barriers. A divergent branch opens a barrier at the
// branch's immediate post-dominator (ptxas's BSSY/BSYNC), with the group's
// threads as members, and splits the group by target; the fall-through path
// runs first (an A100 runs the if-side of a divergent if/else first). A group
// that reaches the PC of its innermost barrier waits there; the barrier
// releases when every member has arrived or left it, and the groups waiting
// at it merge into one. The warp issues from one group until that group
// yields, waits, sleeps or exits, then moves to the next runnable group.
// A yield (inst_t::its_yield: the back edge of a loop that can spin, as ptxas
// places YIELD, or nanosleep) takes the yielding threads out of every barrier
// they belong to: threads already waiting there go on without them, as on the
// A100 (BaM's queue locks, the probe's `release` and `chains` tests). A
// warp-synchronous instruction (inst_t::its_sync) waits until every thread of
// its member mask has reached it; when nothing else can run, a waiting group
// is let through (as the post-dominator stack would run it). Groups that merge
// there (or at a barrier's release) keep the barriers they share; their
// threads leave the others (cut_bars).
#include "abstract_hardware_model.h"

#include <algorithm>

#include "../libcuda/gpgpu_context.h"
#include "cuda-sim/cuda-sim.h"
#include "cuda-sim/ptx_ir.h"
#include "cuda-sim/ptx_sim.h"
#include "gpgpu-sim/gpu-sim.h"

its_simt_stack::stats_t its_simt_stack::g_stats;

its_simt_stack::its_simt_stack(unsigned wid, unsigned warp_size,
                               gpgpu_sim *gpu, core_t *core, bool taken_first,
                               bool yield_after_load, bool loop_joins)
    : simt_stack(wid, warp_size, gpu),
      m_core(core),
      m_taken_first(taken_first),
      m_yield_after_load(yield_after_load),
      m_loop_joins(loop_joins),
      m_cur_id(0),
      m_next_group_id(1),
      m_next_bar_id(1),
      m_pending_wake(0) {}

void its_simt_stack::reset() {
  m_groups.clear();
  m_bars.clear();
  m_cur_id = 0;
  m_alive.reset();
  m_pending_wake = 0;
}

void its_simt_stack::launch(address_type start_pc,
                            const simt_mask_t &active_mask) {
  reset();
  group_t g;
  g.id = m_next_group_id++;
  g.pc = start_pc;
  g.mask = active_mask;
  g.state = RUNNABLE;
  g.wake = 0;
  g.forced_pc = (address_type)-1;
  g.yield_pending = false;
  m_groups.push_back(g);
  m_cur_id = g.id;
  m_alive = active_mask;
}

unsigned long long its_simt_stack::now() const {
  return m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
}

int its_simt_stack::index_of(unsigned id) const {
  for (unsigned i = 0; i < m_groups.size(); i++)
    if (m_groups[i].id == id) return (int)i;
  return -1;
}

its_simt_stack::group_t *its_simt_stack::current() {
  const int i = index_of(m_cur_id);
  return i < 0 ? NULL : &m_groups[i];
}

const its_simt_stack::group_t *its_simt_stack::current() const {
  const int i = index_of(m_cur_id);
  return i < 0 ? NULL : &m_groups[i];
}

const simt_mask_t &its_simt_stack::get_active_mask() const {
  const group_t *g = current();
  return g ? g->mask : m_empty_mask;
}

void its_simt_stack::get_pdom_stack_top_info(unsigned *pc,
                                             unsigned *rpc) const {
  const group_t *g = current();
  if (!g) {
    *pc = (unsigned)-1;
    *rpc = (unsigned)-1;
    return;
  }
  *pc = g->pc;
  *rpc = get_rp();
}

unsigned its_simt_stack::get_rp() const {
  const group_t *g = current();
  if (!g || g->bars.empty()) return (unsigned)-1;
  std::map<unsigned, barrier_t>::const_iterator b = m_bars.find(g->bars.back());
  return b == m_bars.end() ? (unsigned)-1 : (unsigned)b->second.pc;
}

unsigned long long its_simt_stack::idle_until() const {
  const group_t *g = current();
  if (!g || g->state != SLEEPING) return 0;
  return g->wake > now() ? g->wake : 0;
}

// Threads that yield or exit leave every barrier; the ones that were only
// waiting for them are released.
void its_simt_stack::leave_barriers(simt_mask_t threads) {
  std::vector<unsigned> touched;
  for (std::map<unsigned, barrier_t>::iterator b = m_bars.begin();
       b != m_bars.end(); ++b) {
    if ((b->second.members & threads).none()) continue;
    b->second.members &= ~threads;
    b->second.arrived &= ~threads;
    touched.push_back(b->first);
  }
  for (unsigned i = 0; i < m_groups.size(); i++) {
    if ((m_groups[i].mask & threads).none()) continue;
    m_groups[i].bars.clear();
  }
  for (unsigned i = 0; i < touched.size(); i++) check_release(touched[i]);
}

// Groups that merge (at a warp-synchronous instruction, or released by one
// barrier) keep only the barriers they have in common (the outermost ones). A
// thread whose own list went past that leaves the barriers it no longer
// lists: it will not arrive at them, so the other threads must not wait for
// it there. Without this a group that went on (to a shfl.sync after a loop)
// stayed a member of the loop's barrier, the threads arriving at that barrier
// waited for it while it waited at the shfl.sync for them, and forced progress
// ran the shfl.sync without them (wrong sums, a warp's lanes a vertex apart).
// The caller releases the touched barriers once its groups are consistent.
void its_simt_stack::cut_bars(const simt_mask_t &threads,
                              const std::vector<unsigned> &bars, size_t keep,
                              std::vector<unsigned> &touched) {
  for (size_t k = keep; k < bars.size(); k++) {
    std::map<unsigned, barrier_t>::iterator b = m_bars.find(bars[k]);
    if (b == m_bars.end() || (b->second.members & threads).none()) continue;
    b->second.members &= ~threads;
    b->second.arrived &= ~threads;
    touched.push_back(bars[k]);
    g_stats.cuts++;
  }
}

void its_simt_stack::check_release(unsigned bar_id) {
  std::map<unsigned, barrier_t>::iterator b = m_bars.find(bar_id);
  if (b == m_bars.end()) return;
  if ((b->second.members & ~b->second.arrived).any()) return;
  const address_type pc = b->second.pc;
  m_bars.erase(b);
  int first = -1;
  simt_mask_t mask;
  std::vector<unsigned> outer;
  bool has_cur = false;
  unsigned long long wake = 0;  // a fence one of them waits for (hold)
  // each merged group's threads and outer barriers (cut_bars below)
  std::vector<std::pair<simt_mask_t, std::vector<unsigned> > > parts;
  for (unsigned i = 0; i < m_groups.size();) {
    group_t &g = m_groups[i];
    if (g.state == WAIT_BARRIER && !g.bars.empty() && g.bars.back() == bar_id) {
      std::vector<unsigned> o(g.bars.begin(), g.bars.end() - 1);
      parts.push_back(std::make_pair(g.mask, o));
      wake = std::max(wake, g.wake);
      if (first < 0) {
        first = (int)i;
        outer = o;
        mask = g.mask;
        has_cur = g.id == m_cur_id;
        i++;
      } else {
        // the common outer barriers (groups that yielded left all of theirs)
        unsigned n = 0;
        while (n < outer.size() && n < o.size() && outer[n] == o[n]) n++;
        outer.resize(n);
        mask |= g.mask;
        has_cur = has_cur || g.id == m_cur_id;
        m_groups.erase(m_groups.begin() + i);
      }
    } else {
      i++;
    }
  }
  if (first < 0) return;  // released before anyone arrived
  g_stats.releases++;
  std::vector<unsigned> touched;
  for (unsigned k = 0; k < parts.size(); k++)
    cut_bars(parts[k].first, parts[k].second, outer.size(), touched);
  group_t &r = m_groups[first];
  r.pc = pc;
  r.mask = mask;
  r.bars = outer;
  r.state = RUNNABLE;
  r.forced_pc = (address_type)-1;
  if (has_cur) m_cur_id = r.id;
  arrive(r.id);  // an outer barrier at the same PC
  hold(mask, wake);
  for (unsigned k = 0; k < touched.size(); k++) check_release(touched[k]);
}

void its_simt_stack::arrive(unsigned id) {
  const int i = index_of(id);
  if (i < 0) return;
  group_t &g = m_groups[i];
  if (g.state != RUNNABLE) return;
  while (!g.bars.empty()) {
    std::map<unsigned, barrier_t>::iterator b = m_bars.find(g.bars.back());
    if (b == m_bars.end()) {
      g.bars.pop_back();
      continue;
    }
    if (b->second.pc != g.pc) return;
    b->second.arrived |= g.mask;
    g.state = WAIT_BARRIER;
    check_release(b->first);  // may merge g away: g is not used after this
    return;
  }
}

// -gpgpu_its_group_fence: threads whose fence found nothing of the warp's in
// flight (shader.cc) wait until it is done. Their group sleeps; one waiting at
// a convergence barrier keeps the wake for the group its release makes.
// Called after arrive(), so a sleeping group has met its barriers.
void its_simt_stack::hold(simt_mask_t threads, unsigned long long wake) {
  if (wake <= now()) return;
  for (unsigned i = 0; i < m_groups.size(); i++) {
    group_t &g = m_groups[i];
    if ((g.mask & threads).none()) continue;
    if (g.state == RUNNABLE) {
      g.state = SLEEPING;
      g.wake = wake;
    } else if (g.state == WAIT_BARRIER) {
      g.wake = std::max(g.wake, wake);
    }
  }
}

// A lane's member mask at a warp-synchronous instruction (the last operand;
// every thread of the warp for a CTA barrier), with itself, among the live.
simt_mask_t its_simt_stack::lane_members(address_type pc, unsigned lane,
                                         int kind) const {
  if (kind == 2) return m_alive;
  simt_mask_t m;
  m.set(lane);
  const ptx_instruction *pI = static_cast<const ptx_instruction *>(
      m_gpu->gpgpu_ctx->ptx_fetch_inst(pc));
  ptx_thread_info *t =
      m_core->get_thread_info()[m_warp_id * m_warp_size + lane];
  if (!pI || !t || pI->get_num_operands() == 0) return m;
  const unsigned v =
      t->read_u32_operand(pI->operand_lookup(pI->get_num_operands() - 1));
  for (unsigned l = 0; l < m_warp_size && l < 32; l++)
    if ((v >> l) & 1u) m.set(l);
  return m & m_alive;
}

// True when group id, or threads waiting at the same warp-synchronous
// instruction, may issue now; the group to issue becomes current. Every lane
// names its own member mask (BaM's page groups share one shfl.sync with
// different masks): the lanes at this PC whose members are all there issue
// together, the rest keep waiting.
bool its_simt_stack::check_sync(unsigned id) {
  const int i = index_of(id);
  if (i < 0) return false;
  const address_type pc = m_groups[i].pc;
  if (m_groups[i].forced_pc == pc) {
    m_cur_id = id;
    return true;
  }
  const warp_inst_t *ni = m_gpu->gpgpu_ctx->ptx_fetch_inst(pc);
  if (!ni || !ni->its_sync) {
    m_cur_id = id;
    return true;
  }
  const int kind = ni->its_sync;
  simt_mask_t present;
  for (unsigned k = 0; k < m_groups.size(); k++) {
    const group_t &o = m_groups[k];
    if (o.pc == pc && (o.id == id || o.state == WAIT_SYNC)) present |= o.mask;
  }
  std::vector<simt_mask_t> need(m_warp_size);
  for (unsigned l = 0; l < m_warp_size; l++)
    if (present.test(l)) need[l] = lane_members(pc, l, kind);
  simt_mask_t ready = present;
  for (bool changed = true; changed;) {
    changed = false;
    for (unsigned l = 0; l < m_warp_size; l++)
      if (ready.test(l) && (need[l] & ~ready).any()) {
        ready.reset(l);
        changed = true;
      }
  }
  if (ready.none()) {
    group_t &g = m_groups[i];
    if (g.state != WAIT_SYNC) g_stats.sync_waits++;
    g.state = WAIT_SYNC;
    return false;
  }
  // the ready lanes leave their groups and issue as one
  std::vector<unsigned> from;
  for (unsigned k = 0; k < m_groups.size(); k++) {
    const group_t &o = m_groups[k];
    if (o.pc == pc && (o.id == id || o.state == WAIT_SYNC) &&
        (o.mask & ready).any())
      from.push_back(k);
  }
  if (from.size() == 1 && (m_groups[from[0]].mask & ~ready).none()) {
    m_groups[from[0]].state = RUNNABLE;
    m_cur_id = m_groups[from[0]].id;
    return true;
  }
  group_t r = m_groups[from[0]];
  r.mask.reset();
  for (unsigned k = 0; k < from.size(); k++) {
    const group_t &o = m_groups[from[k]];
    unsigned n = 0;
    while (n < r.bars.size() && n < o.bars.size() && r.bars[n] == o.bars[n]) n++;
    r.bars.resize(n);
    r.mask |= o.mask & ready;
  }
  // the ready threads keep only the common barriers (cut_bars)
  std::vector<unsigned> touched;
  for (unsigned k = 0; k < from.size(); k++) {
    const group_t &o = m_groups[from[k]];
    cut_bars(o.mask & ready, o.bars, r.bars.size(), touched);
  }
  r.id = m_next_group_id++;
  r.state = RUNNABLE;
  r.forced_pc = (address_type)-1;
  unsigned at = from[0];
  for (int k = (int)from.size() - 1; k >= 0; k--) {
    group_t &o = m_groups[from[k]];
    o.mask &= ~ready;
    if (o.mask.none()) {
      m_groups.erase(m_groups.begin() + from[k]);
      if (from[k] < at) at--;
    } else {
      o.state = WAIT_SYNC;
    }
  }
  m_groups.insert(m_groups.begin() + std::min<size_t>(at, m_groups.size()), r);
  m_cur_id = r.id;
  // r runs (not at a barrier), so releasing these merges only others
  for (unsigned k = 0; k < touched.size(); k++) check_release(touched[k]);
  m_cur_id = r.id;
  return true;
}

void its_simt_stack::merge_runnable() {
  for (unsigned i = 0; i < m_groups.size(); i++) {
    for (unsigned k = i + 1; k < m_groups.size();) {
      group_t &a = m_groups[i];
      group_t &b = m_groups[k];
      if (a.state == RUNNABLE && b.state == RUNNABLE && a.pc == b.pc &&
          a.bars == b.bars) {
        a.mask |= b.mask;
        if (b.id == m_cur_id) m_cur_id = a.id;
        m_groups.erase(m_groups.begin() + k);
      } else {
        k++;
      }
    }
  }
}

void its_simt_stack::select(bool keep_current) {
  if (keep_current && m_groups.size() == 1 && m_groups[0].id == m_cur_id &&
      m_groups[0].state == RUNNABLE) {
    check_sync(m_cur_id);  // one group: let a sync wait through below
    if (m_groups.size() == 1 && m_groups[0].state == RUNNABLE) return;
  }
  const unsigned long long t = now();
  for (unsigned i = 0; i < m_groups.size(); i++)
    if (m_groups[i].state == SLEEPING && m_groups[i].wake <= t)
      m_groups[i].state = RUNNABLE;
  merge_runnable();
  const unsigned prev = m_cur_id;
  for (unsigned guard = 0; guard < 4 * m_warp_size + 8; guard++) {
    if (m_groups.empty()) {
      m_cur_id = 0;
      return;
    }
    int ci = index_of(m_cur_id);
    if (keep_current && ci >= 0 && m_groups[ci].state == RUNNABLE &&
        check_sync(m_cur_id))
      return;
    keep_current = false;
    ci = index_of(m_cur_id);
    const unsigned n = m_groups.size();
    const unsigned start = ci >= 0 ? (unsigned)ci + 1 : 0;
    bool picked = false;
    for (unsigned k = 0; k < n && !picked; k++) {
      const unsigned i = (start + k) % n;
      if (i >= m_groups.size()) break;
      // a group waiting at a warp-synchronous instruction is checked again:
      // its missing members may have exited
      if (m_groups[i].state != RUNNABLE && m_groups[i].state != WAIT_SYNC)
        continue;
      const unsigned gid = m_groups[i].id;
      if (check_sync(gid)) picked = true;  // check_sync made it current
    }
    if (picked) {
      if (m_cur_id != prev) g_stats.switches++;
      return;
    }
    // nothing can issue: wait for the first sleeper
    int s = -1;
    for (unsigned i = 0; i < m_groups.size(); i++)
      if (m_groups[i].state == SLEEPING &&
          (s < 0 || m_groups[i].wake < m_groups[s].wake))
        s = (int)i;
    if (s >= 0) {
      m_cur_id = m_groups[s].id;
      return;
    }
    // every group waits for another: let the first waiting group go on
    // (the post-dominator stack's order), counted as forced
    g_stats.forced++;
    if (g_stats.forced <= 20) {  // the first few, for diagnosis
      printf("its_simt_stack: forced progress (warp %u, cycle %llu):\n",
             m_warp_id, now());
      print(stdout);
    }
    const unsigned i = ci >= 0 ? (unsigned)ci % m_groups.size() : 0;
    group_t &g = m_groups[i];
    if (g.state == WAIT_BARRIER && !g.bars.empty()) {
      std::map<unsigned, barrier_t>::iterator b = m_bars.find(g.bars.back());
      if (b != m_bars.end()) {
        b->second.members = b->second.arrived;
        check_release(b->first);
      } else {
        g.bars.pop_back();
        g.state = RUNNABLE;
      }
    } else {
      g.state = RUNNABLE;
      g.forced_pc = g.pc;
      m_cur_id = g.id;
      return;
    }
  }
  abort();  // unreachable: the guard bounds the barrier nesting
}

void its_simt_stack::update(simt_mask_t &thread_done, addr_vector_t &next_pc,
                            address_type recvg_pc, op_type next_inst_op,
                            unsigned next_inst_size,
                            address_type next_inst_pc,
                            const warp_inst_t *inst) {
  const int ci = index_of(m_cur_id);
  assert(ci >= 0);
  assert(m_groups[ci].pc == next_inst_pc);
  const bool sleep = next_inst_op == NANOSLEEP_OP;
  const bool yield_branch = inst && inst->its_yield && !sleep;
  // a fence that holds only its group (shader.cc, -gpgpu_its_group_fence)
  const unsigned long long fence_wake = sleep ? 0 : m_pending_wake;
  if (fence_wake > now()) g_stats.fence_holds++;

  // The common case: no thread done, one next PC, no yield or sleep.
  {
    group_t &c = m_groups[ci];
    if (!sleep && !(c.mask & thread_done).any() &&
        !(c.yield_pending &&
          (next_inst_op == LOAD_OP || next_inst_op == BRANCH_OP))) {
      address_type npc = (address_type)-1;
      bool one = true;
      for (unsigned l = 0; l < m_warp_size; l++) {
        if (!c.mask.test(l)) continue;
        if (npc == (address_type)-1)
          npc = next_pc[l];
        else if (next_pc[l] != npc) {
          one = false;
          break;
        }
      }
      if (one && !(yield_branch && npc < next_inst_pc)) {
        c.pc = npc;
        c.state = RUNNABLE;
        m_pending_wake = 0;
        const simt_mask_t threads = c.mask;  // c may move below
        if (!c.bars.empty()) {
          const unsigned id = c.id;
          leave_loops(id);
          arrive(id);
        }
        hold(threads, fence_wake);
        select(true);
        return;
      }
    }
  }

  group_t g = m_groups[ci];
  const simt_mask_t done = g.mask & thread_done;
  const simt_mask_t alive = g.mask & ~thread_done;
  m_alive &= ~done;

  std::map<address_type, simt_mask_t> paths;
  for (unsigned l = 0; l < m_warp_size; l++)
    if (alive.test(l)) paths[next_pc[l]].set(l);

  m_groups.erase(m_groups.begin() + ci);
  std::vector<group_t> made;
  if (paths.size() == 1) {
    group_t x = g;
    x.pc = paths.begin()->first;
    x.mask = paths.begin()->second;
    x.state = RUNNABLE;
    made.push_back(x);
  } else if (paths.size() > 1) {
    unsigned bid = 0, outer = 0;
    const bool loop_join = m_loop_joins && inst && inst->its_rpc != (address_type)-1;
    const address_type rpc = loop_join ? inst->its_rpc : recvg_pc;
    if (loop_join && recvg_pc != (address_type)-1) {
      // a loop join's threads also meet at the post-dominator after the loop
      // (ptxas wraps the loop in BSSY/BSYNC; breaking threads wait there):
      // one such barrier per loop, kept across the iterations
      bool have = false;
      for (unsigned k = 0; k < g.bars.size() && !have; k++) {
        std::map<unsigned, barrier_t>::const_iterator o = m_bars.find(g.bars[k]);
        have = o != m_bars.end() && o->second.pc == recvg_pc &&
               o->second.loop_lo == (address_type)-1;
      }
      if (!have) {
        outer = m_next_bar_id++;
        barrier_t b;
        b.pc = recvg_pc;
        b.members = alive;
        b.loop_lo = b.loop_hi = (address_type)-1;
        m_bars[outer] = b;
      }
    }
    if (rpc != (address_type)-1) {
      bid = m_next_bar_id++;
      barrier_t b;
      b.pc = rpc;
      b.members = alive;
      b.loop_lo = loop_join ? inst->its_loop_lo : (address_type)-1;
      b.loop_hi = loop_join ? inst->its_loop_hi : (address_type)-1;
      m_bars[bid] = b;
    }
    std::vector<std::pair<address_type, simt_mask_t> > order(paths.begin(),
                                                            paths.end());
    const address_type fall = next_inst_pc + next_inst_size;
    std::stable_sort(order.begin(), order.end(),
                     [&](const std::pair<address_type, simt_mask_t> &a,
                         const std::pair<address_type, simt_mask_t> &b) {
                       const bool fa = a.first == fall, fb = b.first == fall;
                       return m_taken_first ? (!fa && fb) : (fa && !fb);
                     });
    for (unsigned k = 0; k < order.size(); k++) {
      group_t x = g;
      if (k) x.id = m_next_group_id++;
      x.pc = order[k].first;
      x.mask = order[k].second;
      x.state = RUNNABLE;
      x.forced_pc = (address_type)-1;
      if (outer) x.bars.push_back(outer);
      if (bid) x.bars.push_back(bid);
      made.push_back(x);
    }
  }
  m_groups.insert(m_groups.begin() + ci, made.begin(), made.end());

  if (done.any()) leave_barriers(done);
  // ptxas puts YIELD near the top of the loop body, after the loads it can
  // hoist: with -gpgpu_its_yield_after_load a group that took a yielding back
  // edge yields after its next load (the load in flight while others run) or
  // at its next branch, whichever comes first.
  const bool due = g.yield_pending &&
                   (next_inst_op == LOAD_OP || next_inst_op == BRANCH_OP);
  bool yielded = false;
  for (unsigned k = 0; k < made.size(); k++) {
    const bool back = yield_branch && made[k].pc < next_inst_pc;
    // -gpgpu_its_yield_load: a loop whose first memory access is a load
    // yields right after it (ptxas's YIELD), others at the back edge
    const bool after_load =
        m_yield_after_load || (inst && inst->its_yield_load &&
                               m_gpu->get_config().its_yield_load());
    if (back && after_load && !sleep) {
      const int i = index_of(made[k].id);
      if (i >= 0) m_groups[i].yield_pending = true;
      continue;
    }
    const bool y = sleep || back || due;
    if (!y) continue;
    {
      const int i = index_of(made[k].id);
      if (i >= 0) m_groups[i].yield_pending = false;
    }
    yielded = true;
    g_stats.yields++;
    leave_barriers(made[k].mask);
    const int i = index_of(made[k].id);
    if (sleep && i >= 0) {
      m_groups[i].state = m_pending_wake > now() ? SLEEPING : RUNNABLE;
      m_groups[i].wake = m_pending_wake;
    }
  }
  m_pending_wake = 0;
  for (unsigned k = 0; k < made.size(); k++) {
    leave_loops(made[k].id);
    arrive(made[k].id);
  }
  hold(alive, fence_wake);
  select(!yielded);
}

// Threads whose PC left a loop leave the barriers of that loop's joins
// (ptxas's BREAK out of a BSSY region).
void its_simt_stack::leave_loops(unsigned id) {
  const int i = index_of(id);
  if (i < 0 || m_groups[i].bars.empty()) return;
  std::vector<unsigned> drop;
  simt_mask_t mask;
  {
    group_t &g = m_groups[i];
    for (unsigned k = 0; k < g.bars.size(); k++) {
      std::map<unsigned, barrier_t>::const_iterator b = m_bars.find(g.bars[k]);
      if (b == m_bars.end() || b->second.loop_lo == (address_type)-1) continue;
      if (g.pc >= b->second.loop_lo && g.pc <= b->second.loop_hi) continue;
      drop.push_back(g.bars[k]);
    }
    if (drop.empty()) return;
    for (unsigned k = 0; k < drop.size(); k++)
      g.bars.erase(std::find(g.bars.begin(), g.bars.end(), drop[k]));
    mask = g.mask;
  }
  for (unsigned k = 0; k < drop.size(); k++) {
    std::map<unsigned, barrier_t>::iterator b = m_bars.find(drop[k]);
    if (b == m_bars.end()) continue;
    b->second.members &= ~mask;
    check_release(drop[k]);
  }
}

void its_simt_stack::print(FILE *fp) const {
  static const char *names[] = {"run", "barrier", "sync", "sleep"};
  for (unsigned i = 0; i < m_groups.size(); i++) {
    const group_t &g = m_groups[i];
    fprintf(fp, "%s w%02u g%u ", g.id == m_cur_id ? "*" : " ", m_warp_id, g.id);
    for (unsigned l = 0; l < m_warp_size; l++)
      fprintf(fp, "%c", g.mask.test(l) ? '1' : '0');
    fprintf(fp, " pc: 0x%03llx %s bars:", (unsigned long long)g.pc,
            names[g.state]);
    for (unsigned k = 0; k < g.bars.size(); k++) {
      std::map<unsigned, barrier_t>::const_iterator b = m_bars.find(g.bars[k]);
      fprintf(fp, " %u@0x%llx", g.bars[k],
              b == m_bars.end() ? 0ull : (unsigned long long)b->second.pc);
    }
    fprintf(fp, " ");
    m_gpu->gpgpu_ctx->func_sim->ptx_print_insn(g.pc, fp);
    fprintf(fp, "\n");
  }
}

void its_simt_stack::resume(char *fname) {
  fprintf(stderr,
          "GPGPU-Sim: checkpoint resume is not supported with "
          "-gpgpu_simt_its\n");
  abort();
}

void its_simt_stack::print_checkpoint(FILE *fout) const {
  fprintf(stderr,
          "GPGPU-Sim: checkpoints are not supported with -gpgpu_simt_its\n");
  abort();
}
