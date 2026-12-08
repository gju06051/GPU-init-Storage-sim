#include "gids_control_layout_geometry.h"

#include <cassert>
#include <stdexcept>

int main() {
  using gids::v2::control_layout_depth;
  assert(control_layout_depth(0, 0) == 1);
  assert(control_layout_depth(1, 0) == 1);
  assert(control_layout_depth(8192, 0) == 8192);
  const unsigned capacities[] = {1, 2, 32, 64, 128, 512, 1024, 2048, 4096};
  for (unsigned sq : capacities) {
    for (unsigned cq : capacities) {
      for (unsigned cid : capacities) {
        // Test the actual allocation scalar for all independent logical rings.
        assert(control_layout_depth(sq, 4096) == 4096);
        assert(control_layout_depth(cq, 4096) == 4096);
        assert(control_layout_depth(cid, 4096) == 4096);
      }
    }
  }
  for (unsigned invalid : {0U, 4097U, 8192U}) {
    bool rejected = false;
    try { (void)control_layout_depth(invalid, 4096); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
  }
  const unsigned long long initial = 14695981039346656037ULL;
  const auto h = gids::v2::layout_fingerprint_add(initial, 4096);
  assert(h == gids::v2::layout_fingerprint_add(initial, 4096));
  assert(h != gids::v2::layout_fingerprint_add(initial, 1024));
  assert(gids::v2::layout_fingerprint_add(h, 32) !=
         gids::v2::layout_fingerprint_add(h, 64));
}
