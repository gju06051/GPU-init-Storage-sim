#ifndef GIDS_V2_MODEL_H
#define GIDS_V2_MODEL_H

#include <algorithm>
#include <cassert>
#include <deque>
#include <map>
#include <set>

namespace gids {
namespace v2 {

inline bool defer_for_blocked_warp(bool has_warp, bool blocked,
                                   bool owns_atomic) {
  // A later address-gate waiter must not prevent the in-flight RMW that owns
  // that address from issuing its write phase. It is not a new warp dispatch.
  return has_warp && blocked && !owns_atomic;
}

// Only a complete next-cycle FIFO cohort may sleep. Its queue entries stay in
// place: callbacks do not choose winners or append address waiters in a new
// order. Timed/capacity retries force the reference traversal. New admissions
// likewise rearm the original queue before any scheduling decision is made.
inline bool response_cohort_can_sleep(unsigned long long queued,
                                      unsigned long long response_waiters,
                                      bool ready_empty) {
  return ready_empty && queued != 0 && queued == response_waiters;
}

// Non-owning, address-specific subscription index; payloads are backends, not
// control events, so event retirement cannot leave an event pointer dangling.
template <typename Owner>
class response_address_index {
 public:
  void subscribe(unsigned long long address, Owner owner) {
    waiters[address].insert(owner);
  }
  std::set<Owner> subscribers(unsigned long long address) const {
    auto it = waiters.find(address);
    return it == waiters.end() ? std::set<Owner>() : it->second;
  }
  void erase_owner(Owner owner) {
    for (auto it = waiters.begin(); it != waiters.end();) {
      it->second.erase(owner);
      if (it->second.empty()) it = waiters.erase(it);
      else ++it;
    }
  }
  void reset() { waiters.clear(); }
 private:
  std::map<unsigned long long, std::set<Owner> > waiters;
};

// Requested bytes, not cache-line transport bytes. Count only accepted native
// requests; retries do not create traffic and completion may arrive out of order.
struct traffic_ledger {
  unsigned long long issued = 0, completed = 0;
  unsigned long long read_bytes = 0, write_bytes = 0, completed_bytes = 0;
  void issue(unsigned bytes, bool write) {
    ++issued;
    (write ? write_bytes : read_bytes) += bytes;
  }
  void complete(unsigned bytes) {
    ++completed;
    completed_bytes += bytes;
    assert(completed <= issued);
    assert(completed_bytes <= read_bytes + write_bytes);
  }
};

// A timing-level RMW exclusion domain, NOT functional PTX atomic execution.
// Hold until the native memory response, across all partition-side producers.
// With `enqueue` (GIDS_METADATA_ATOMIC_UNIT_HANDOFF=fifo) a refused acquirer
// joins the key's arrival-order queue and release() hands the key straight to
// the oldest waiter, the way an L2 slice's atomic unit drains its input queue;
// without it (historical) the key simply becomes free and whichever partition
// scans first re-acquires it.
class atomic_gate {
 public:
  bool acquire(unsigned long long address, const void *owner, bool enqueue = false) {
    assert(owner);
    auto found = owners.find(address);
    if (found != owners.end()) {
      if (found->second.owner == owner) return true;
      if (enqueue) found->second.waiters.push_back(owner);
      return false;
    }
    owners[address].owner = owner;
    return true;
  }
  // Returns the waiter that now holds the key (FIFO hand-off), or NULL.
  const void *release(unsigned long long address, const void *owner) {
    auto found = owners.find(address);
    assert(found != owners.end() && found->second.owner == owner);
    if (found->second.waiters.empty()) {
      owners.erase(found);
      return NULL;
    }
    found->second.owner = found->second.waiters.front();
    found->second.waiters.pop_front();
    return found->second.owner;
  }
  // A queued waiter that retires before it ever acquires (rare) leaves the queue.
  bool abandon(unsigned long long address, const void *owner) {
    auto found = owners.find(address);
    if (found == owners.end()) return false;
    std::deque<const void *> &waiters = found->second.waiters;
    auto it = std::find(waiters.begin(), waiters.end(), owner);
    if (it == waiters.end()) return false;
    waiters.erase(it);
    return true;
  }
  bool holds(unsigned long long address, const void *owner) const {
    auto found = owners.find(address);
    return found != owners.end() && found->second.owner == owner;
  }
  unsigned long long pending() const { return owners.size(); }
  unsigned long long queued() const {
    unsigned long long total = 0;
    for (auto const &entry : owners) total += entry.second.waiters.size();
    return total;
  }
  void reset() { owners.clear(); }

 private:
  struct entry_t {
    const void *owner = NULL;
    std::deque<const void *> waiters;
  };
  std::map<unsigned long long, entry_t> owners;
};

}  // namespace v2
}  // namespace gids
#endif
