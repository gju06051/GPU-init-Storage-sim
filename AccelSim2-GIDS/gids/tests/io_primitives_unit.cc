#include "gids_io_calendar.h"
#include "gids_io_service.h"
#include <cassert>
#include <iostream>
#include <random>

int main() {
  using tick = uint64_t;
  std::vector<std::map<tick, tick>> lanes(1);
  auto future = gids::io::reserve(lanes, tick(100), tick(20));
  auto early = gids::io::reserve(lanes, tick(0), tick(30));
  auto overlap = gids::io::reserve(lanes, tick(90), tick(20));
  auto gap = gids::io::reserve(lanes, tick(80), tick(20));
  assert(future.start == 100 && early.start == 0 && overlap.start == 120 && gap.start == 80);
  lanes.resize(2);
  assert(gids::io::reserve(lanes, tick(0), tick(30)).lane == 1);
  const auto before = lanes;
  assert(gids::io::reserve(lanes, tick(5), tick(0)).end == 5);
  assert(lanes == before);
  bool overflow = false;
  try { gids::io::reserve(lanes, UINT64_MAX - 1, tick(3)); }
  catch (const std::overflow_error &) { overflow = true; }
  assert(overflow && lanes == before);
  std::mt19937 rng(12);
  for (int i = 0; i < 1000; ++i) {
    const tick ready = rng() % 10000, duration = 1 + rng() % 80;
    const auto r = gids::io::reserve(lanes, ready, duration);
    assert(r.start >= ready && r.end - r.start == duration);
    for (const auto &lane : lanes) {
      tick end = 0;
      for (const auto &v : lane) { assert(v.first >= end); end = v.second; }
    }
  }
  // Exactly preserve the pre-extraction simulator envelope under mixed R/W
  // profiles, ideal commands, idle intervals, and max/sum latency semantics.
  for (bool sum : {false, true}) {
    tick old_clock = 0, new_clock = 0;
    for (unsigned i = 0; i < 10000; ++i) {
      const tick ready = i * tick(10000), bytes = (1 + rng() % 128) * 512;
      gids::io::service_envelope p{rng() % 100000, rng() % 300, rng() % 10000000, sum};
      if (i % 17 == 0) p.command_ps = p.byte_ps = 0;
      const tick cost = std::max(p.command_ps, bytes * p.byte_ps);
      tick rate = ready;
      if (cost) rate = old_clock = std::max(old_clock, ready) + cost;
      const tick expected = sum ? rate + p.latency_ps : std::max(rate, ready + p.latency_ps);
      assert(gids::io::command_due(ready, bytes, p, new_clock) == expected);
      assert(old_clock == new_clock);
    }
  }
  tick clock_a = 0, clock_b = 0;
  gids::io::service_envelope p{1000, 1, 10, true};
  assert(gids::io::command_due(0, 512, p, clock_a) == 1010);
  assert(gids::io::command_due(0, 512, p, clock_a) == 2010);
  assert(gids::io::command_due(0, 512, p, clock_b) == 1010); // independent SSD
  assert(gids::io::command_due(100000, 512, p, clock_a) == 101010); // no idle credit
  std::cout << "PASS: transport reservations and SSD service equivalence\n";
}
