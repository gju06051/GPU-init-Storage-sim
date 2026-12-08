// Copyright (c) 2009-2011, Tor M. Aamodt, Inderpreet Singh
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

#include "scoreboard.h"
#include "../cuda-sim/ptx_sim.h"
#include "shader.h"
#include "bam_warp_trace.h"
#include "shader_trace.h"

// Constructor
Scoreboard::Scoreboard(unsigned sid, unsigned n_warps, class gpgpu_t* gpu)
    : longopregs() {
  m_sid = sid;
  // Initialize size of table
  reg_table.resize(n_warps);
  longopregs.resize(n_warps);
  timed_regs.resize(n_warps);

  m_gpu = gpu;
}

// Print scoreboard contents
void Scoreboard::printContents() const {
  printf("scoreboard contents (sid=%d): \n", m_sid);
  for (unsigned i = 0; i < reg_table.size(); i++) {
    if (reg_table[i].size() == 0) continue;
    printf("  wid = %2d: ", i);
    for (auto it = reg_table[i].begin(); it != reg_table[i].end(); it++)
      printf("%u ", *it);
    printf("\n");
  }
}

void Scoreboard::reserveRegister(unsigned wid, unsigned regnum) {
  if (!(reg_table[wid].find(regnum) == reg_table[wid].end())) {
    printf(
        "Error: trying to reserve an already reserved register (sid=%d, "
        "wid=%d, regnum=%d).",
        m_sid, wid, regnum);
    abort();
  }
  SHADER_DPRINTF(SCOREBOARD, "Reserved Register - warp:%d, reg: %d\n", wid,
                 regnum);
  reg_table[wid].insert(regnum);
}

// Unmark register as write-pending
void Scoreboard::releaseRegister(unsigned wid, unsigned regnum) {
  if (!(reg_table[wid].find(regnum) != reg_table[wid].end())) return;
  SHADER_DPRINTF(SCOREBOARD, "Release register - warp:%d, reg: %d\n", wid,
                 regnum);
  reg_table[wid].erase(regnum);
  if (bam_warp_trace::enabled)
    bam_warp_trace::release(m_sid, wid, regnum, now());
}

const bool Scoreboard::islongop(unsigned warp_id, unsigned regnum) {
  return longopregs[warp_id].find(regnum) != longopregs[warp_id].end();
}

void Scoreboard::reserveRegisters(const class warp_inst_t* inst) {
  for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
    if (inst->out[r] > 0) {
      reserveRegister(inst->warp_id(), inst->out[r]);
      SHADER_DPRINTF(SCOREBOARD, "Reserved register - warp:%d, reg: %d\n",
                     inst->warp_id(), inst->out[r]);
    }
  }

  // Keep track of long operations
  if (inst->is_load() && (inst->space.get_type() == global_space ||
                          inst->space.get_type() == local_space ||
                          inst->space.get_type() == param_space_kernel ||
                          inst->space.get_type() == param_space_local ||
                          inst->space.get_type() == param_space_unclassified ||
                          inst->space.get_type() == tex_space)) {
    for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
      if (inst->out[r] > 0) {
        SHADER_DPRINTF(SCOREBOARD, "New longopreg marked - warp:%d, reg: %d\n",
                       inst->warp_id(), inst->out[r]);
        longopregs[inst->warp_id()].insert(inst->out[r]);
      }
    }
  }
}

unsigned long long Scoreboard::now() const {
  return m_gpu->gpu_sim_cycle + m_gpu->gpu_tot_sim_cycle;
}

void Scoreboard::reserveUntil(class warp_inst_t* inst,
                              unsigned long long ready) {
  inst->set_timed_scoreboard();
  const unsigned wid = inst->warp_id();
  if (timed_regs[wid].size() > 64) {  // forget registers long free
    const unsigned long long t = now();
    for (auto it = timed_regs[wid].begin(); it != timed_regs[wid].end();)
      it = it->second <= t ? timed_regs[wid].erase(it) : std::next(it);
  }
  for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
    if (inst->out[r] > 0) {
      reg_table[wid].erase(inst->out[r]);
      timed_regs[wid][inst->out[r]] = ready;
    }
  }
}

void Scoreboard::releaseRegisters(const class warp_inst_t* inst) {
  // Its dependency gate expires on the clock. A later load/atomic may already
  // own the same register when this instruction finally reaches writeback.
  if (inst->timed_scoreboard()) return;
  for (unsigned r = 0; r < MAX_OUTPUT_VALUES; r++) {
    if (inst->out[r] > 0) {
      SHADER_DPRINTF(SCOREBOARD, "Register Released - warp:%d, reg: %d\n",
                     inst->warp_id(), inst->out[r]);
      releaseRegister(inst->warp_id(), inst->out[r]);
      longopregs[inst->warp_id()].erase(inst->out[r]);
    }
  }
}

/**
 * Checks to see if registers used by an instruction are reserved in the
 *scoreboard
 *
 * @return
 * true if WAW or RAW hazard (no WAR since in-order issue)
 **/
bool Scoreboard::checkCollision(unsigned wid, const class inst_t* inst) const {
  const auto& reserved = reg_table[wid];
  const auto& timed = timed_regs[wid];
  if (reserved.empty() && timed.empty()) return false;

  const auto cycle = timed.empty() ? 0 : now();
  auto pending = [&](unsigned reg) {
    if (reserved.count(reg)) return true;
    const auto it = timed.find(reg);
    return it != timed.end() && it->second > cycle;
  };

  for (unsigned i = 0; i < inst->outcount; ++i)
    if (pending(inst->out[i])) return true;
  for (unsigned i = 0; i < inst->incount; ++i)
    if (pending(inst->in[i])) return true;
  return (inst->pred > 0 && pending(inst->pred)) ||
         (inst->ar1 > 0 && pending(inst->ar1)) ||
         (inst->ar2 > 0 && pending(inst->ar2));
}

bool Scoreboard::longopCollision(unsigned wid, const class inst_t* inst) const {
  auto pending_long = [&](int r) {
    return r > 0 && reg_table[wid].count(r) && longopregs[wid].count(r);
  };
  for (unsigned i = 0; i < inst->outcount; i++)
    if (pending_long(inst->out[i])) return true;
  for (unsigned i = 0; i < inst->incount; i++)
    if (pending_long(inst->in[i])) return true;
  return pending_long(inst->pred) || pending_long(inst->ar1) ||
         pending_long(inst->ar2);
}

void Scoreboard::longopRegs(unsigned wid, const class inst_t* inst,
                            std::vector<unsigned>& regs) const {
  auto add = [&](int r) {
    if (r > 0 && reg_table[wid].count(r) && longopregs[wid].count(r))
      regs.push_back((unsigned)r);
  };
  for (unsigned i = 0; i < inst->outcount; i++) add(inst->out[i]);
  for (unsigned i = 0; i < inst->incount; i++) add(inst->in[i]);
  add(inst->pred);
  add(inst->ar1);
  add(inst->ar2);
}

bool Scoreboard::pendingWrites(unsigned wid) const {
  if (!reg_table[wid].empty()) return true;
  const unsigned long long t = now();
  for (const auto& kv : timed_regs[wid])
    if (kv.second > t) return true;
  return false;
}
