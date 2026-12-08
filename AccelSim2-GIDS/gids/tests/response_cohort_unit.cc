#include "gids_v2_model.h"
#include "gids_cycle_queue.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

typedef unsigned long long cycle_t;
struct event_t {
  unsigned id, warp;
  cycle_t address, arrival, dispatch_at, read_at, write_at;
  bool owned, read_ready, done;
  unsigned phase;
  event_t(unsigned i, unsigned w, cycle_t a, cycle_t c)
      : id(i), warp(w), address(a), arrival(c), dispatch_at(c), read_at(~0ULL),
        write_at(~0ULL), owned(false), read_ready(false), done(false), phase(0) {}
};
struct run_t {
  std::vector<std::tuple<cycle_t, unsigned, unsigned> > edges;
  cycle_t scans = 0, sleeps = 0;
};
static run_t run(bool optimized, unsigned seed, bool between_scans,
                 bool capacity, bool arrivals) {
  std::vector<event_t> events;
  events.reserve(24);
  for (unsigned i = 0; i < 24; ++i)
    events.emplace_back(i, 1 + (i % 4), 0x1000 + ((i + seed) % 3) * 128,
                        arrivals ? (i / 6) * 11 : 0);
  if (arrivals)
    for (auto &event : events)
      if (event.id % 6 == 5) event.dispatch_at += 7;
  gids::v2::atomic_gate gate;
  gids::v2::response_address_index<unsigned> addresses;
  gids_cycle_queue<event_t *> blocked(true);
  std::deque<event_t *> ready;
  run_t out;
  bool dormant = false, force = false;
  cycle_t virtual_next = 0;
  unsigned completed = 0;
  auto response = [&](cycle_t cycle) {
    for (auto &event : events) {
      if (event.read_at == cycle) {
        event.read_ready = true;
        out.edges.emplace_back(cycle, event.id, 1);
        if (dormant) force = true;
      }
      if (event.write_at == cycle) {
        gate.release(event.address, &event);
        event.owned = false;
        event.done = true;
        ++completed;
        out.edges.emplace_back(cycle, event.id, 3);
        if (addresses.subscribers(event.address).count(1)) force = true;
      }
    }
  };
  auto scan = [&](cycle_t cycle) {
    if (dormant) {
      if (!force) {
        if (cycle >= virtual_next) virtual_next = cycle + 1;
        return;
      }
      dormant = false;
      addresses.erase_owner(1);
      if (cycle < virtual_next) {
        std::vector<event_t *> cohort;
        event_t *event = nullptr;
        while (blocked.pop_ready(~0ULL, &event)) cohort.push_back(event);
        for (auto waiting : cohort) blocked.push(virtual_next, waiting);
      }
    }
    event_t *p = nullptr;
    while (blocked.pop_ready(cycle, &p)) ready.push_back(p);
    force = false;
    std::set<unsigned> warp_blocked, response_warps;
    std::set<cycle_t> address_waits;
    cycle_t response_waiters = 0;
    unsigned accepted = 0;
    while (!ready.empty()) {
      event_t *event = ready.front();
      ready.pop_front();
      ++out.scans;
      bool response_wait = false;
      if (gids::v2::defer_for_blocked_warp(
              true, warp_blocked.count(event->warp), event->owned)) {
        response_wait = response_warps.count(event->warp);
      } else {
        if (event->dispatch_at > cycle) {
          // Known future work must prevent sleeping the mixed cohort and
          // preserve its existing FIFO position when it later becomes due.
          blocked.push(event->dispatch_at, event);
          continue;
        }
        if (!event->owned) {
          if (!gate.acquire(event->address, event)) {
            response_wait = true;
            address_waits.insert(event->address);
          } else event->owned = true;
        }
        if (event->owned) {
          if (event->phase == 1 && !event->read_ready) response_wait = true;
          else if (capacity && (cycle % 17 == 0 || accepted >= 2)) {
            response_wait = false;
          } else if (event->phase == 0) {
            ++accepted;
            event->phase = 1;
            event->read_at = cycle + 4 + (event->id % 3);
            out.edges.emplace_back(cycle, event->id, 0);
            response_wait = true;
          } else {
            assert(event->phase == 1 && event->read_ready);
            ++accepted;
            event->phase = 2;
            event->write_at = cycle + 3;
            out.edges.emplace_back(cycle, event->id, 2);
            continue;  // Inflight write has no retry queue entry.
          }
        }
      }
      warp_blocked.insert(event->warp);
      if (response_wait) {
        response_warps.insert(event->warp);
        ++response_waiters;
      } else response_warps.erase(event->warp);
      blocked.push(cycle + 1, event);
    }
    if (optimized && gids::v2::response_cohort_can_sleep(
                         blocked.size(), response_waiters, ready.empty())) {
      dormant = true;
      virtual_next = cycle + 1;
      ++out.sleeps;
      for (auto address : address_waits) addresses.subscribe(address, 1);
    }
  };
  for (cycle_t cycle = 0; completed < events.size() && cycle < 10000; ++cycle) {
    for (auto &event : events)
      if (event.arrival == cycle) {
        ready.push_back(&event);
        force = true;  // pre-admission timed/new work.
      }
    if (!between_scans) response(cycle);
    scan(cycle);
    if (between_scans) response(cycle);
    scan(cycle);
  }
  assert(completed == events.size());
  assert(gate.pending() == 0);
  assert(blocked.empty() && ready.empty());
  return out;
}
int main() {
  assert(!gids::v2::response_cohort_can_sleep(0, 0, true));
  assert(!gids::v2::response_cohort_can_sleep(3, 2, true));
  assert(!gids::v2::response_cohort_can_sleep(2, 2, false));
  assert(gids::v2::response_cohort_can_sleep(2, 2, true));
  gids::v2::response_address_index<unsigned> addresses;
  addresses.subscribe(128, 1);
  addresses.subscribe(128, 1);  // duplicate subscription is idempotent.
  addresses.subscribe(128, 2);
  addresses.subscribe(256, 2);
  assert(addresses.subscribers(128) == std::set<unsigned>({1, 2}));
  assert(addresses.subscribers(256) == std::set<unsigned>({2}));
  assert(addresses.subscribers(512).empty());
  addresses.erase_owner(2);  // backend release/destruction.
  assert(addresses.subscribers(128) == std::set<unsigned>({1}));
  assert(addresses.subscribers(256).empty());
  addresses.reset();
  assert(addresses.subscribers(128).empty());
  cycle_t savings = 0, sleeps = 0;
  for (unsigned seed = 0; seed < 12; ++seed)
    for (unsigned timing = 0; timing < 2; ++timing)
      for (unsigned capacity = 0; capacity < 2; ++capacity)
        for (unsigned arrivals = 0; arrivals < 2; ++arrivals) {
          run_t reference = run(false, seed, timing, capacity, arrivals);
          run_t candidate = run(true, seed, timing, capacity, arrivals);
          if (reference.edges != candidate.edges) {
            std::fprintf(stderr, "mismatch seed=%u timing=%u capacity=%u arrivals=%u\n",
                         seed, timing, capacity, arrivals);
            for (unsigned i = 0; i < reference.edges.size(); ++i) {
              if (reference.edges[i] == candidate.edges[i]) continue;
              const auto &a = reference.edges[i], &b = candidate.edges[i];
              std::fprintf(stderr, "edge%u reference=(%llu,%u,%u) candidate=(%llu,%u,%u)\n", i,
                           std::get<0>(a), std::get<1>(a), std::get<2>(a),
                           std::get<0>(b), std::get<1>(b), std::get<2>(b));
              break;
            }
            assert(false);
          }
          assert(reference.scans >= candidate.scans);
          savings += reference.scans - candidate.scans;
          sleeps += candidate.sleeps;
        }
  assert(savings > 0 && sleeps > 0);
}
