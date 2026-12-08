#include "gids_v2_model.h"

#include <cassert>
#include <string>

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "positive";
  // The read phase already owns the atomic operation. Its write continuation
  // must not be skipped behind a younger same-warp waiter for that address.
  for (unsigned has_warp = 0; has_warp < 2; ++has_warp) {
    for (unsigned blocked = 0; blocked < 2; ++blocked) {
      for (unsigned owns_atomic = 0; owns_atomic < 2; ++owns_atomic) {
        assert(gids::v2::defer_for_blocked_warp(has_warp, blocked, owns_atomic) ==
               (has_warp && blocked && !owns_atomic));
      }
    }
  }
  gids::v2::traffic_ledger origins[4];
  for (unsigned origin = 0; origin != 4; ++origin) {
    auto &traffic = origins[origin];
    traffic.issue(32, false);
    traffic.issue(128, true);
    traffic.issue(64, false);
    traffic.complete(128);  // Out-of-order native memory returns are legal.
    traffic.complete(64);
    traffic.complete(32);
    assert(traffic.issued == 3 && traffic.completed == 3);
    assert(traffic.read_bytes == 96 && traffic.write_bytes == 128);
    assert(traffic.completed_bytes == 224);
  }
  if (mode == "duplicate_completion") origins[0].complete(32);
  if (mode == "excess_completion_bytes") {
    gids::v2::traffic_ledger traffic;
    traffic.issue(32, false);
    traffic.complete(64);
  }

  gids::v2::atomic_gate gate;
  unsigned owner1 = 1, owner2 = 2;
  assert(gate.pending() == 0);
  assert(gate.acquire(0x1000, &owner1));
  assert(gate.acquire(0x1000, &owner1));  // Same pending event retries safely.
  assert(!gate.acquire(0x1000, &owner2));
  assert(gate.acquire(0x2000, &owner2));  // Independent metadata address progresses.
  assert(gate.pending() == 2);
  if (mode == "wrong_release_owner") gate.release(0x1000, &owner2);
  if (mode == "null_owner") gate.acquire(0x3000, nullptr);
  gate.release(0x1000, &owner1);
  assert(gate.acquire(0x1000, &owner2));
  gate.release(0x1000, &owner2);
  gate.release(0x2000, &owner2);
  assert(gate.pending() == 0);
  if (mode == "duplicate_release") gate.release(0x1000, &owner2);
  assert(gate.acquire(0x1000, &owner1));
  gate.reset();
  assert(gate.pending() == 0);
  return 0;
}
