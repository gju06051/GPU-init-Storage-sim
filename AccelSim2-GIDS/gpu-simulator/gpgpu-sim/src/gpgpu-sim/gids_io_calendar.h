#ifndef GIDS_IO_CALENDAR_H
#define GIDS_IO_CALENDAR_H

// Transport-only primitive extracted from the legacy BaM cost backend.
// Units belong to the caller (legacy core cycles or I/O-model picoseconds).
// Reservations may arrive out of timestamp order: a later-issued transfer
// can occupy a gap before a previously reserved future transfer.
#include <algorithm>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace gids {
namespace io {

template <typename Tick> struct reservation {
  Tick start, end;
  unsigned lane;
};

template <typename Tick> Tick checked_add(Tick a, Tick b) {
  if (b > std::numeric_limits<Tick>::max() - a)
    throw std::overflow_error("I/O calendar timestamp overflow");
  return a + b;
}

template <typename Tick>
reservation<Tick> reserve(std::vector<std::map<Tick, Tick>> &lanes,
                          Tick ready, Tick duration) {
  if (lanes.empty()) throw std::invalid_argument("I/O calendar needs a lane");
  reservation<Tick> chosen{ready, ready, 0};
  for (unsigned i = 0; i < lanes.size(); ++i) {
    Tick candidate = ready;
    const auto &intervals = lanes[i];
    if (duration) {
      auto it = intervals.lower_bound(candidate);
      if (it != intervals.begin()) candidate = std::max(candidate, std::prev(it)->second);
      for (it = intervals.lower_bound(candidate); it != intervals.end(); ++it) {
        if (checked_add(candidate, duration) <= it->first) break;
        candidate = std::max(candidate, it->second);
      }
    }
    if (i == 0 || candidate < chosen.start ||
        (candidate == chosen.start && intervals.size() < lanes[chosen.lane].size()))
      chosen = {candidate, checked_add(candidate, duration), i};
  }
  if (duration && !lanes[chosen.lane].emplace(chosen.start, chosen.end).second)
    throw std::logic_error("overlapping I/O calendar reservation");
  return chosen;
}

}  // namespace io
}  // namespace gids
#endif
