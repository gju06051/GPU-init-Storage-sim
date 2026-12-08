// Run against the simulator's libcudart (no CUDA device required).
// A timed ALU result may be consumed and its register reused before writeback.
#include "gpgpu-sim/scoreboard.h"
#include "gpgpu_context.h"
#include <cstdio>

struct test_core_config : core_config {
  explicit test_core_config(gpgpu_context *ctx) : core_config(ctx) {
    warp_size = 32;
  }
  void init() override {}
};

int main() {
  gpgpu_context ctx;
  gpgpu_functional_sim_config functional{};
  gpgpu_t gpu(functional, &ctx);
  test_core_config config(&ctx);
  Scoreboard sb(0, 2, &gpu);
  active_mask_t mask;
  mask.set();
  auto writer = [&](unsigned reg, unsigned warp = 0) {
    warp_inst_t inst(&config);
    std::fill(std::begin(inst.out), std::end(inst.out), 0);
    inst.memory_op = no_memory_op;
    inst.out[0] = reg;
    inst.outcount = 1;
    inst.issue(mask, warp, gpu.gpu_sim_cycle, warp, 0, 0);
    return inst;
  };
  inst_t reader;
  reader.outcount = 0;
  reader.pred = reader.ar1 = reader.ar2 = 0;
  reader.in[0] = 1;
  reader.incount = 1;

  auto alu = writer(1);
  sb.reserveRegisters(&alu);
  sb.reserveUntil(&alu, 4);
  assert(sb.checkCollision(0, &reader));
  assert(!sb.checkCollision(1, &reader));
  gpu.gpu_sim_cycle = 3;
  assert(sb.pendingWrites(0));
  gpu.gpu_sim_cycle = 4;
  assert(!sb.checkCollision(0, &reader));
  assert(!sb.pendingWrites(0));

  auto load = writer(1);
  load.op = LOAD_OP;
  load.space = global_space;
  sb.reserveRegisters(&load);
  assert(sb.islongop(0, 1));
  sb.releaseRegisters(&alu);  // late writeback must not release the newer load
  assert(sb.checkCollision(0, &reader));
  assert(sb.pendingWrites(0));
  assert(sb.islongop(0, 1));
  sb.releaseRegisters(&load);
  assert(!sb.checkCollision(0, &reader));
  assert(!sb.islongop(0, 1));

  auto first = writer(1);
  sb.reserveRegisters(&first);
  sb.reserveUntil(&first, 8);
  gpu.gpu_sim_cycle = 8;
  auto second = writer(1);
  sb.reserveRegisters(&second);
  sb.reserveUntil(&second, 15);
  sb.releaseRegisters(&first);
  assert(sb.checkCollision(0, &reader));
  sb.releaseRegisters(&second);  // even early writeback keeps the timing gate
  assert(sb.pendingWrites(0));
  gpu.gpu_sim_cycle = 15;
  assert(!sb.pendingWrites(0));
  puts("PASS: timed dependencies, WAW reuse, long loads, warp isolation");
}
