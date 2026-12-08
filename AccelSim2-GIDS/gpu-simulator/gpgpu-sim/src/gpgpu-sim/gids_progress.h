#ifndef GIDS_PROGRESS_H
#define GIDS_PROGRESS_H

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <chrono>
#include <atomic>
#include <limits>
#include <mutex>

// The handler never reads simulator objects or performs I/O. The simulator
// thread consumes the flag only at a cycle/work-loop boundary.
static volatile sig_atomic_t gids_progress_pending_signal = 0;
static void gids_progress_signal_handler(int signal_number) {
  if (!gids_progress_pending_signal)
    gids_progress_pending_signal = signal_number;
}

// Host-only diagnostic observer. Its templated target interface also permits
// isolated signal/format tests without linking the GPU simulator. No method
// calls print_stats(), active(), or any simulated-state transition.
class gids_progress_observer {
 public:
  gids_progress_observer()
      : m_initialized(false),
        m_file(NULL),
        m_output_enabled(false),
        m_interval_ms(10000),
        m_interval_cycles(0),
        m_last_cycle_snapshot(0),
        m_check_cycles(256),
        m_checks_remaining(0),
        m_sequence(0),
        m_kernel_interval_active(false) {}

  ~gids_progress_observer() { shutdown(); }

  bool enabled() const { return m_output_enabled.load(std::memory_order_acquire); }

  // Normal host-process exit can overlap a final simulator-thread snapshot.
  // Stop new records, wait for the entire in-flight record (not one fprintf),
  // then close. This never reads GPU state or advances simulator work.
  void shutdown() {
    m_output_enabled.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(m_write_mutex);
    if (!m_file) return;
    if (ferror(m_file) || fflush(m_file) != 0)
      fail("cannot flush GIDS_PROGRESS_FILE during shutdown");
    report_cost();
    FILE *file = m_file;
    m_file = NULL;
    if (fclose(file) != 0) fail("cannot close GIDS_PROGRESS_FILE");
  }

  template <typename Gpu>
  void initialize(Gpu *gpu) {
    if (m_initialized) return;
    m_initialized = true;
    const char *path = getenv("GIDS_PROGRESS_FILE");
    if (!path || !*path) return;
    if (!gpu->gids_enabled()) {
      fprintf(stderr,
              "GIDS progress: GIDS_PROGRESS_FILE ignored because this GPU has "
              "no GIDS backend; signal handling is unchanged.\n");
      return;
    }
    m_interval_ms = static_cast<unsigned>(parse_unsigned(
        "GIDS_PROGRESS_INTERVAL_MS", 10000, true,
        std::numeric_limits<unsigned>::max()));
    m_check_cycles = static_cast<unsigned>(parse_unsigned(
        "GIDS_PROGRESS_CHECK_CYCLES", 256, false,
        std::numeric_limits<unsigned>::max()));
    m_interval_cycles = parse_unsigned("GIDS_PROGRESS_INTERVAL_CYCLES", 0, true);
    const char *detail = getenv("GIDS_PROGRESS_DETAIL");
    if (detail && strcmp(detail, "full") && strcmp(detail, "compact"))
      fail("GIDS_PROGRESS_DETAIL must be full or compact");
    parse_unsigned("GIDS_PROGRESS_DETAIL_EVERY", 60, false);
    m_file = fopen(path, "w");
    if (!m_file) fail("cannot open GIDS_PROGRESS_FILE");
    m_output_enabled.store(true, std::memory_order_release);
    m_start = clock_type::now();
    m_last_write = m_start;
    struct sigaction action = {};
    action.sa_handler = gids_progress_signal_handler;
    sigemptyset(&action.sa_mask);
    // Block both signals while the handler runs, preserving the first reason.
    sigaddset(&action.sa_mask, SIGINT);
    sigaddset(&action.sa_mask, SIGTERM);
    action.sa_flags = 0;
    if (sigaction(SIGINT, &action, NULL) != 0 ||
        sigaction(SIGTERM, &action, NULL) != 0)
      fail("cannot install progress signal handlers");
    write(gpu, "start", 0);
    checkpoint(gpu);
  }

  template <typename Gpu>
  void begin(Gpu *gpu) {
    if (!enabled()) return;
    m_kernel_interval_active = true;
    checkpoint(gpu);
  }

  template <typename Gpu>
  void checkpoint(Gpu *gpu) {
    if (!enabled()) return;
    const int signal_number = gids_progress_pending_signal;
    if (signal_number) {
      write(gpu, "interrupt", signal_number);
      report_cost();
      // This is not clean completion. Skip all atexit/final-stat paths and
      // leave the last snapshot explicitly diagnostic_partial.
      _Exit(128 + signal_number);
    }
    if (m_interval_cycles && m_kernel_interval_active) {
      const unsigned long long cycle = gpu->gids_progress_cycle(true);
      if (cycle / m_interval_cycles > m_last_cycle_snapshot / m_interval_cycles) {
        write(gpu, "periodic", 0);
        m_last_cycle_snapshot = cycle;
      }
    }
    if (!m_interval_ms) return;
    if (m_checks_remaining) {
      --m_checks_remaining;
      return;
    }
    m_checks_remaining = m_check_cycles - 1;
    const clock_type::time_point now = clock_type::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - m_last_write)
            .count() >= m_interval_ms)
      write(gpu, "periodic", 0);
  }

  template <typename Gpu>
  void end(Gpu *gpu) {
    if (!enabled()) return;
    checkpoint(gpu);
    write(gpu, "end", 0);
    m_kernel_interval_active = false;
  }

 private:
  typedef std::chrono::steady_clock clock_type;

  static double thread_cpu_seconds() {
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0)
      fail("cannot read observer thread CPU clock");
    return ts.tv_sec + ts.tv_nsec * 1e-9;
  }

  void report_cost() const {
    fprintf(stderr, "GIDS progress observer: records=%llu bytes=%llu cpu_seconds=%.9f wall_seconds=%.9f\n",
            m_sequence, m_observer_bytes, m_observer_cpu_seconds, m_observer_wall_seconds);
    fflush(stderr);
  }

  static void fail(const char *message) {
    fprintf(stderr, "GIDS progress: %s (errno=%d)\n", message, errno);
    fflush(stderr);
    _Exit(2);
  }

  static unsigned long long parse_unsigned(
      const char *name, unsigned long long fallback, bool allow_zero,
      unsigned long long maximum =
          std::numeric_limits<unsigned long long>::max()) {
    const char *value = getenv(name);
    if (!value) return fallback;
    if (!*value) {
      errno = EINVAL;
      fail(name);
    }
    for (const char *p = value; *p; ++p) {
      if (*p < '0' || *p > '9') {
        errno = EINVAL;
        fail(name);
      }
    }
    errno = 0;
    char *end = NULL;
    const unsigned long long result = strtoull(value, &end, 10);
    if (errno || *end || result > maximum ||
        (!allow_zero && !result)) {
      errno = EINVAL;
      fail(name);
    }
    return result;
  }

  template <typename Gpu>
  void write(Gpu *gpu, const char *reason, int signal_number) {
    std::lock_guard<std::mutex> lock(m_write_mutex);
    // A worker may have passed enabled() just before normal-exit shutdown.
    // Recheck under the record lock; a closed stream is never reused.
    if (!enabled()) return;
    const clock_type::time_point now = clock_type::now();
    const double cpu_start = thread_cpu_seconds();
    const double elapsed = std::chrono::duration<double>(now - m_start).count();
    gpu->print_gids_progress(m_file, reason, elapsed, signal_number, ++m_sequence,
                             m_kernel_interval_active);
    if (ferror(m_file) || fflush(m_file) != 0)
      fail("cannot flush GIDS_PROGRESS_FILE");
    const long bytes = ftell(m_file);
    if (bytes < 0) fail("cannot measure GIDS_PROGRESS_FILE");
    m_observer_bytes = static_cast<unsigned long long>(bytes);
    m_observer_cpu_seconds += thread_cpu_seconds() - cpu_start;
    m_observer_wall_seconds += std::chrono::duration<double>(clock_type::now() - now).count();
    m_last_write = now;
  }

  bool m_initialized;
  FILE *m_file;
  std::atomic<bool> m_output_enabled;
  std::mutex m_write_mutex;
  unsigned m_interval_ms;
  unsigned long long m_interval_cycles;
  unsigned long long m_last_cycle_snapshot;
  unsigned m_check_cycles;
  unsigned m_checks_remaining;
  unsigned long long m_sequence;
  unsigned long long m_observer_bytes = 0;
  double m_observer_cpu_seconds = 0;
  double m_observer_wall_seconds = 0;
  bool m_kernel_interval_active;
  clock_type::time_point m_start;
  clock_type::time_point m_last_write;
};

#endif  // GIDS_PROGRESS_H
