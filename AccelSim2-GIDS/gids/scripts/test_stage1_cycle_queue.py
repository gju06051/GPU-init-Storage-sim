#!/usr/bin/env python3
"""Differential tests for stable GIDS cycle buckets versus legacy ordering.

Compile the actual C++11 header, then check both implementations against a
separate insertion-ordered vector oracle. These are host-container regressions;
integrated simulator timing equivalence is checked separately.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


DRIVER = r'''
#include "gids_cycle_queue.h"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

typedef unsigned long long value_type;

static void require(bool condition, const char *what) {
  if (!condition) { std::cerr << what << "\n"; std::abort(); }
}

struct oracle_entry {
  value_type cycle, value;
  oracle_entry(value_type when, value_type item) : cycle(when), value(item) {}
};

class differential {
 public:
  differential() : bucketed(true), reference(false) {}
  void push(value_type cycle, value_type value) {
    bucketed.push(cycle, value);
    reference.push(cycle, value);
    oracle.push_back(oracle_entry(cycle, value));
    check();
  }
  bool pop(value_type cycle, value_type *value = NULL) {
    const value_type sentinel = ULLONG_MAX;
    value_type bucket_result = sentinel, reference_result = sentinel;
    const bool bucket_ready = bucketed.pop_ready(cycle, &bucket_result);
    const bool reference_ready = reference.pop_ready(cycle, &reference_result);
    require(bucket_ready == reference_ready, "pop readiness mismatch");
    require(bucket_result == reference_result, "FIFO output mismatch");
    size_t earliest = oracle.size();
    for (size_t i = 0; i < oracle.size(); ++i)
      if (oracle[i].cycle <= cycle &&
          (earliest == oracle.size() || oracle[i].cycle < oracle[earliest].cycle))
        earliest = i;
    const bool oracle_ready = earliest != oracle.size();
    require(bucket_ready == oracle_ready, "oracle readiness mismatch");
    if (oracle_ready) {
      require(bucket_result == oracle[earliest].value, "oracle stable output mismatch");
      oracle.erase(oracle.begin() + earliest);
      if (value) *value = bucket_result;
    } else {
      require(bucket_result == sentinel, "failed pop modified output");
    }
    check();
    return bucket_ready;
  }
  void expect(value_type cycle, value_type expected) {
    value_type value = ULLONG_MAX;
    require(pop(cycle, &value) && value == expected, "targeted FIFO mismatch");
  }
  void check() const {
    require(bucketed.size() == oracle.size(), "bucket size mismatch");
    require(reference.size() == oracle.size(), "reference size mismatch");
    require(bucketed.empty() == oracle.empty(), "bucket empty mismatch");
    require(reference.empty() == oracle.empty(), "reference empty mismatch");
    if (!oracle.empty()) {
      value_type next = ULLONG_MAX;
      for (size_t i = 0; i < oracle.size(); ++i) next = std::min(next, oracle[i].cycle);
      require(bucketed.next_cycle() == next, "bucket next cycle mismatch");
      require(reference.next_cycle() == next, "reference next cycle mismatch");
    }
  }
  void drain() { while (pop(ULLONG_MAX)) {} }
  gids_cycle_queue<value_type> bucketed, reference;
  std::vector<oracle_entry> oracle;
};

static void same_cycle() {
  differential q;
  for (value_type i = 0; i < 4096; ++i) q.push(50, i);
  require(!q.pop(49), "future entry became ready");
  for (value_type i = 0; i < 4096; ++i) q.expect(50, i);
  require(!q.pop(50), "drained queue was nonempty");
}

static void old_future_new_retry() {
  differential q;
  q.push(10, 1); q.push(11, 3); q.push(10, 2);
  q.expect(10, 1); q.push(11, 1);
  q.expect(10, 2); q.push(11, 2);
  require(!q.pop(10), "retry became ready early");
  q.expect(11, 3); q.expect(11, 1); q.expect(11, 2);
}

static void descending_cycles() {
  differential q;
  q.push(ULLONG_MAX, 1001); q.push(ULLONG_MAX - 1, 1000);
  for (value_type i = 101; i > 0; --i) q.push(i - 1, i - 1);
  for (value_type i = 0; i < 101; ++i) q.expect(i, i);
  require(!q.pop(ULLONG_MAX - 2), "max-cycle entry became ready early");
  q.expect(ULLONG_MAX - 1, 1000); q.expect(ULLONG_MAX, 1001);
}

static void two_passes() {
  differential q;
  q.push(0, 1); q.push(1, 2); q.push(1, 3);
  q.expect(0, 1); q.push(1, 1);  // First-pass retry joins existing future bucket.
  q.push(1, 4);                 // Another stage appends before second pass.
  q.expect(1, 2); q.push(1, 5);  // Same-cycle insertion while bucket is draining.
  q.expect(1, 3); q.expect(1, 1); q.expect(1, 4); q.expect(1, 5);
}

static void empty_and_reinsert() {
  differential q;
  require(!q.pop(0), "empty pop succeeded");
  for (value_type i = 0; i < 1024; ++i) {
    q.push(i, 42); q.expect(i, 42);
    require(!q.pop(i), "empty transition failed");
    q.push(i, 42); q.expect(i, 42);  // Recreate erased same-cycle bucket.
  }
}

static void randomized(unsigned seed) {
  std::mt19937_64 random(seed);
  differential q;
  value_type next_id = 0;
  for (unsigned i = 0; i < 5000; ++i) {
    const value_type choice = random() % 100;
    if (choice < 48) {
      const value_type cycle = random() % 256;
      q.push(cycle, next_id++);
    } else if (choice < 88) {
      q.pop(random() % 300);
    } else if (choice < 96) {
      value_type event;
      if (q.pop(random() % 300, &event)) q.push(random() % 256, event);
    } else {
      // Mix huge timestamps and zero to catch sentinel/unsigned assumptions.
      q.push((random() & 1) ? ULLONG_MAX - random() % 4 : 0, next_id++);
    }
  }
  q.drain();
}

struct payload {
  static unsigned destroyed;
  ~payload() { ++destroyed; }
};
unsigned payload::destroyed = 0;

static void nonowning() {
  std::vector<std::unique_ptr<payload> > owners;
  for (unsigned i = 0; i < 8; ++i) owners.push_back(std::unique_ptr<payload>(new payload));
  {
    gids_cycle_queue<payload *> bucketed(true), reference(false);
    for (unsigned i = 0; i < owners.size(); ++i) {
      bucketed.push(i % 2, owners[i].get());
      reference.push(i % 2, owners[i].get());
    }
    payload *a = NULL, *b = NULL;
    require(bucketed.pop_ready(0, &a) && reference.pop_ready(0, &b) && a == b,
            "pointer payload ordering mismatch");
    require(payload::destroyed == 0, "pop deleted nonowning payload");
    // Leave queued objects to ensure queue destruction also does not own them.
  }
  require(payload::destroyed == 0, "queue destructor deleted nonowning payload");
  owners.clear();
  require(payload::destroyed == 8, "payload lifetime mismatch");
}

int main(int argc, char **argv) {
  const std::string scenario = argc > 1 ? argv[1] : "all";
  if (scenario == "same_cycle" || scenario == "all") same_cycle();
  if (scenario == "old_future_new_retry" || scenario == "all") old_future_new_retry();
  if (scenario == "descending_cycles" || scenario == "all") descending_cycles();
  if (scenario == "two_passes" || scenario == "all") two_passes();
  if (scenario == "empty_and_reinsert" || scenario == "all") empty_and_reinsert();
  if (scenario == "nonowning" || scenario == "all") nonowning();
  if (scenario == "randomized" || scenario == "all")
    for (unsigned seed = 0; seed < 32; ++seed) randomized(seed);
  std::cout << "PASS " << scenario << "\n";
  return 0;
}
'''


class CycleQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("g++")
        if not compiler:
            raise unittest.SkipTest("C++11 g++ is required for cycle-queue tests")
        cls.directory = tempfile.TemporaryDirectory(prefix="gids-cycle-queue-")
        cls.addClassCleanup(cls.directory.cleanup)
        root = Path(cls.directory.name)
        source = root / "cycle_queue_test.cc"
        source.write_text(DRIVER, encoding="utf-8")
        include = Path(__file__).resolve().parents[2] / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
        common = [compiler, "-std=c++11", "-Wall", "-Wextra", "-Werror", "-I", str(include), str(source)]
        cls.binary = root / "queue_test"
        subprocess.run([*common, "-O2", "-o", str(cls.binary)],
                       check=True, capture_output=True, text=True)
        cls.sanitized_binary = root / "queue_test_sanitized"
        sanitizer = subprocess.run([
            *common, "-O1", "-g", "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined", "-o", str(cls.sanitized_binary),
        ], capture_output=True, text=True)
        cls.sanitizer_compile_error = sanitizer.stderr if sanitizer.returncode else ""

    def run_case(self, scenario):
        result = subprocess.run([str(self.binary), scenario], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"PASS {scenario}")

    def test_same_cycle_fifo(self):
        self.run_case("same_cycle")

    def test_old_future_before_new_retry(self):
        self.run_case("old_future_new_retry")

    def test_descending_and_unsigned_boundary_cycles(self):
        self.run_case("descending_cycles")

    def test_two_passes_and_dynamic_same_cycle_append(self):
        self.run_case("two_passes")

    def test_empty_bucket_recreation_and_reinsert(self):
        self.run_case("empty_and_reinsert")

    def test_payloads_remain_nonowning(self):
        self.run_case("nonowning")

    def test_randomized_differential_against_independent_oracle(self):
        self.run_case("randomized")

    def test_all_scenarios_under_address_and_undefined_sanitizers(self):
        if self.sanitizer_compile_error:
            self.skipTest(f"ASan/UBSan unavailable: {self.sanitizer_compile_error[:200]}")
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:halt_on_error=1",
                   UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        result = subprocess.run([str(self.sanitized_binary), "all"], env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "PASS all")


if __name__ == "__main__":
    unittest.main()
