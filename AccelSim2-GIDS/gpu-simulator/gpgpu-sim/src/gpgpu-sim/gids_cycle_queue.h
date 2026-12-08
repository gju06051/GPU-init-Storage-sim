#ifndef GIDS_CYCLE_QUEUE_H
#define GIDS_CYCLE_QUEUE_H

#include <assert.h>
#include <stddef.h>
#include <deque>
#include <map>
#include <utility>

// Stable cycle-ordered, non-owning queue. A FIFO bucket shares one tree node
// among all equal-cycle retries. The reference path preserves the original
// per-event multimap for same-binary, exact simulated-result comparisons.
template <typename T>
class gids_cycle_queue {
 public:
  explicit gids_cycle_queue(bool bucketed) : m_bucketed(bucketed), m_size(0) {}

  bool empty() const { return m_size == 0; }
  size_t size() const { return m_size; }

  unsigned long long next_cycle() const {
    assert(!empty());
    return m_bucketed ? m_buckets.begin()->first : m_reference.begin()->first;
  }

  void push(unsigned long long cycle, T event) {
    if (m_bucketed) m_buckets[cycle].push_back(event);
    else m_reference.insert(std::make_pair(cycle, event));
    ++m_size;
  }

  bool pop_ready(unsigned long long cycle, T *event) {
    if (empty() || next_cycle() > cycle) return false;
    if (m_bucketed) {
      auto it = m_buckets.begin();
      *event = it->second.front();
      it->second.pop_front();
      if (it->second.empty()) m_buckets.erase(it);
    } else {
      auto it = m_reference.begin();
      *event = it->second;
      m_reference.erase(it);
    }
    --m_size;
    return true;
  }

 private:
  bool m_bucketed;
  size_t m_size;
  std::map<unsigned long long, std::deque<T> > m_buckets;
  std::multimap<unsigned long long, T> m_reference;
};

#endif  // GIDS_CYCLE_QUEUE_H
