#ifndef GIDS_STORAGE_SERVICE_H
#define GIDS_STORAGE_SERVICE_H

// GIDS storage service interface (docs/bam_compat_plan.md, M4-1;
// AccelSim2-GIDS/gids/docs/storage_service_interface.md).
//
// The backend's per-device storage path hands every NVMe command to a
// gids_storage_service_t and learns about its completion only by pulling
// completions whose device-side done time has passed (advance_to / pop):
// an event-driven SSD model (MQSim / SimpleSSD class) implements the same
// three calls.  The analytical envelope (gids_ssd_model.h ssd_array_model)
// is one implementation; a hardware-trace replay and a hybrid that samples
// whole warp instructions into a reference path are the other two.
//
// Time on this interface is integer picoseconds.  The GPU side converts
// once, at the boundary: cycles_to_ps() is the truncated start time of a
// core cycle and ps_to_cycle() the first core cycle whose start is >= the
// picosecond time (the deterministic tie-break of coupling problem 4).  For
// any core clock <= 1 THz the pair round-trips every cycle count exactly, so
// the envelope's cycle arithmetic survives the conversion bit for bit.

#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gids {

class ssd_array_model;

// floor(cycle * 1e12 / core_clock_hz), saturating at INT64_MAX.
int64_t cycles_to_ps(uint64_t cycle, uint64_t core_clock_hz);
// ceil(ps * core_clock_hz / 1e12): the first cycle whose start is >= ps.
// Negative picoseconds map to cycle 0.
uint64_t ps_to_cycle(int64_t ps, uint64_t core_clock_hz);

// Who issued the command (statistics and hybrid sampling; the service
// never changes its timing by origin).
enum storage_origin_t : uint32_t {
  STORAGE_ORIGIN_PAGE_FILL = 0,
  STORAGE_ORIGIN_WRITEBACK = 1,
  STORAGE_ORIGIN_DIRECT_IO = 2,
  STORAGE_ORIGIN_SECOND_READ = 3,
  STORAGE_ORIGIN_COUNT = 4,
};

const char *storage_origin_name(uint32_t origin);

struct gids_storage_request_t {
  // Caller-assigned identity: unique for the process lifetime and
  // monotonic in submission order (ties in done time pop in id order).
  uint64_t id = 0;
  // NVMe command: first logical block and block count in the caller's
  // block size (BaM: 512-byte blocks), read or write.
  uint64_t lba = 0;
  uint32_t n_blocks = 0;
  bool is_write = false;
  // Queue pair (GIDS numbering) and the SSD it belongs to.
  uint32_t queue_id = 0;
  uint32_t controller = 0;
  uint32_t origin = STORAGE_ORIGIN_PAGE_FILL;
  // Doorbell time: the SQE is visible to the device.  The service's own time
  // never exceeds the last advance_to(); issue_ps <= that time.
  int64_t issue_ps = 0;
  uint64_t size_bytes = 0;
  // Fields the analytical envelope consumes (an event-driven model may
  // ignore them): the deterministic-sampling identity of the command and
  // the time it already spent in a caller-owned admission queue before
  // the doorbell (statistics only).
  uint64_t tag = 0;
  int64_t prior_queue_ps = 0;
  // Dynamic warp-instruction identity (0 = no warp instruction, e.g. a
  // write-back).  The hybrid service samples whole instructions.
  uint64_t instruction_key = 0;
};

struct gids_storage_completion_t {
  uint64_t id = 0;
  // Command complete at the device: data ready for the host-side DMA the
  // backend owns (PCIe fabric, GPU memory landing, CQE).
  int64_t done_ps = 0;
  // Diagnostic split of done_ps - issue_ps as the service accounts it:
  // rate (IOPS / bandwidth) service interval, sampled media/controller
  // latency, device-side queueing before service (including prior_queue_ps).
  int64_t service_ps = 0;
  int64_t media_ps = 0;
  int64_t queue_ps = 0;
};

class gids_storage_service_t {
 public:
  virtual ~gids_storage_service_t() {}

  // Short token without spaces (printed as key=value evidence).
  virtual const char *name() const = 0;

  // Hand a command to the device.  Returns false when the service refuses
  // admission at issue_ps (the envelope's finite controller queue); then
  // *retry_ps is the earliest time a resubmission can succeed, or -1 when
  // the service cannot say.  An accepted request completes exactly once.
  virtual bool submit(const gids_storage_request_t &request,
                      int64_t *retry_ps) = 0;

  // Let the service's time reach now_ps (monotonic; a repeated value is a
  // no-op).  O(pending work), never O(elapsed cycles): the caller invokes it
  // once per backend cycle.
  virtual void advance_to(int64_t now_ps) = 0;

  // Pop the next completion whose done_ps <= the last advance_to() time, in
  // (done_ps, id) order.  Returns false when none is due.
  virtual bool pop_completion(gids_storage_completion_t *completion) = 0;

  // Optional analytical prediction (coupling problem 3): true when the
  // service already knows the completion of an accepted, still pending
  // request.  The backend's host-side placement (PCIe read DMA, CQ poll
  // target) consumes it when available; an event-driven model returns
  // false.  Whatever is predicted must equal the completion popped later.
  virtual bool predict_completion(uint64_t id,
                                  gids_storage_completion_t *completion) const {
    (void)id;
    (void)completion;
    return false;
  }

  // Coupling problem 5: the backend reports how many bytes of a read's DMA
  // it has landed so far so a model that paces its host-interface DMA can
  // react.  Default: no-op (the envelope has no DMA flow control).
  virtual void dma_credit(uint64_t id, uint64_t bytes_accepted) {
    (void)id;
    (void)bytes_accepted;
  }

  // Coupling problem 7: checkpoint hooks.  Default: unsupported (false).
  virtual bool snapshot(std::string *state) const {
    (void)state;
    return false;
  }
  virtual bool restore(const std::string &state) {
    (void)state;
    return false;
  }

  // Accepted requests whose completion has not been popped.
  virtual size_t pending() const = 0;
  virtual uint64_t submitted() const = 0;
  virtual uint64_t refused() const = 0;
  virtual uint64_t completed() const = 0;

  // Append this service's own counters as " key=value" tokens (no spaces
  // inside a token) to the evidence line the backend prints.
  virtual void append_stats(std::string *out) const = 0;
};

// Shared (done_ps, id)-ordered completion calendar.
class storage_completion_calendar_t {
 public:
  void push(const gids_storage_completion_t &completion);
  bool pop_due(int64_t now_ps, gids_storage_completion_t *completion);
  size_t size() const { return m_heap.size(); }
  bool empty() const { return m_heap.empty(); }
  // Earliest pending done_ps or -1.
  int64_t next_done_ps() const;

 private:
  struct entry_t {
    gids_storage_completion_t completion;
    bool operator>(const entry_t &other) const {
      if (completion.done_ps != other.completion.done_ps)
        return completion.done_ps > other.completion.done_ps;
      return completion.id > other.completion.id;
    }
  };
  std::priority_queue<entry_t, std::vector<entry_t>, std::greater<entry_t> >
      m_heap;
};

// (a) The analytical envelope: wraps a (caller-owned) ssd_array_model so that
// every accepted request's completion equals the model's ready_cycle --
// exactly what the backend's inline per-device path computed before M4-1.
// The model's own statistics (GIDS SSD array / device lines) keep counting.
struct envelope_storage_service_config_t {
  uint64_t core_clock_hz = 1000000000ULL;
  // GIDS_STORAGE_TARGET_UNIT_BYTES: iops_units = ceil(size_bytes / unit).
  uint64_t iops_unit_bytes = 512;
};

class gids_envelope_storage_service_t : public gids_storage_service_t {
 public:
  gids_envelope_storage_service_t(ssd_array_model *model,
                                  const envelope_storage_service_config_t &config);

  const char *name() const override { return "envelope"; }
  bool submit(const gids_storage_request_t &request,
              int64_t *retry_ps) override;
  void advance_to(int64_t now_ps) override;
  bool pop_completion(gids_storage_completion_t *completion) override;
  bool predict_completion(uint64_t id,
                          gids_storage_completion_t *completion) const override;
  size_t pending() const override { return m_calendar.size(); }
  uint64_t submitted() const override { return m_submitted; }
  uint64_t refused() const override { return m_refused; }
  uint64_t completed() const override { return m_completed; }
  void append_stats(std::string *out) const override;

  uint64_t core_clock_hz() const { return m_config.core_clock_hz; }
  int64_t now_ps() const { return m_now_ps; }
  const ssd_array_model *model() const { return m_model; }
  // Inline-arithmetic helper shared with the backend's legacy path and the
  // unit harness: ceil(bytes / unit), at least 1.
  static uint64_t iops_units_for(uint64_t bytes, uint64_t unit_bytes);

 private:
  ssd_array_model *m_model;
  envelope_storage_service_config_t m_config;
  int64_t m_now_ps;
  bool m_advanced;
  storage_completion_calendar_t m_calendar;
  std::unordered_map<uint64_t, gids_storage_completion_t> m_predictions;
  uint64_t m_submitted;
  uint64_t m_refused;
  uint64_t m_completed;
};

// (b) Trace replay: completion latencies from a file, one request per line
// `lba n_blocks latency_ns` (whitespace or comma separated; `#` comments and
// blank lines ignored; latency may carry a fraction, kept to the
// picosecond).  Requests are matched by (lba, n_blocks) in file order (a
// FIFO per key), so a replay does not depend on the simulated issue order
// matching the recorded one.  A request without a remaining entry is a
// hard failure: has_entry() lets the caller fail closed before submit().
class gids_trace_storage_service_t : public gids_storage_service_t {
 public:
  // Throws std::invalid_argument on a malformed file.
  explicit gids_trace_storage_service_t(const std::string &path);
  // Build from parsed entries (unit tests).
  struct entry_t {
    uint64_t lba = 0;
    uint32_t n_blocks = 0;
    int64_t latency_ps = 0;
  };
  explicit gids_trace_storage_service_t(const std::vector<entry_t> &entries,
                                        const std::string &path = "");

  static std::vector<entry_t> parse(const std::string &text,
                                    const std::string &path);

  const char *name() const override { return "trace"; }
  bool submit(const gids_storage_request_t &request,
              int64_t *retry_ps) override;
  void advance_to(int64_t now_ps) override;
  bool pop_completion(gids_storage_completion_t *completion) override;
  bool predict_completion(uint64_t id,
                          gids_storage_completion_t *completion) const override;
  size_t pending() const override { return m_calendar.size(); }
  uint64_t submitted() const override { return m_submitted; }
  uint64_t refused() const override { return 0; }
  uint64_t completed() const override { return m_completed; }
  void append_stats(std::string *out) const override;

  bool has_entry(uint64_t lba, uint32_t n_blocks) const;
  uint64_t entries() const { return m_entries; }
  uint64_t remaining() const { return m_remaining; }
  const std::string &path() const { return m_path; }

 private:
  void index(const std::vector<entry_t> &entries);

  std::string m_path;
  std::map<std::pair<uint64_t, uint32_t>, std::deque<int64_t> > m_by_key;
  uint64_t m_entries;
  uint64_t m_remaining;
  int64_t m_now_ps;
  storage_completion_calendar_t m_calendar;
  std::unordered_map<uint64_t, gids_storage_completion_t> m_predictions;
  uint64_t m_submitted;
  uint64_t m_completed;
};

// (c) Hybrid: the primary service (the envelope) answers every request and
// alone determines timing; every Nth distinct warp instruction's requests
// are also submitted to a reference service whose completions are compared
// against the primary's (HBFSim's sampled anchoring).  Drift counters:
// sampled requests, signed and absolute drift sums (reference done -
// primary done, picoseconds) and the largest absolute drift.  Requests with
// instruction_key 0 (no warp instruction) are never sampled.  The
// reference's admission verdicts are ignored (a refusal counts).
class gids_hybrid_storage_service_t : public gids_storage_service_t {
 public:
  gids_hybrid_storage_service_t(std::unique_ptr<gids_storage_service_t> primary,
                                std::unique_ptr<gids_storage_service_t> reference,
                                uint64_t sample_every);

  const char *name() const override { return "hybrid"; }
  bool submit(const gids_storage_request_t &request,
              int64_t *retry_ps) override;
  void advance_to(int64_t now_ps) override;
  bool pop_completion(gids_storage_completion_t *completion) override;
  bool predict_completion(uint64_t id,
                          gids_storage_completion_t *completion) const override;
  void dma_credit(uint64_t id, uint64_t bytes_accepted) override;
  size_t pending() const override { return m_primary->pending(); }
  uint64_t submitted() const override { return m_primary->submitted(); }
  uint64_t refused() const override { return m_primary->refused(); }
  uint64_t completed() const override { return m_primary->completed(); }
  void append_stats(std::string *out) const override;

  const gids_storage_service_t *primary() const { return m_primary.get(); }
  const gids_storage_service_t *reference() const { return m_reference.get(); }
  uint64_t sample_every() const { return m_sample_every; }
  uint64_t sampled() const { return m_sampled; }
  uint64_t instructions_seen() const { return m_instructions_seen; }
  uint64_t instructions_sampled() const { return m_instructions_sampled; }
  uint64_t reference_refused() const { return m_reference_refused; }
  uint64_t reference_completed() const { return m_reference_completed; }
  // Sampled requests whose drift is not yet resolved (one side pending).
  uint64_t reference_pending() const { return m_samples.size(); }
  uint64_t drift_resolved() const { return m_drift_resolved; }
  int64_t drift_ps_sum() const { return m_drift_ps_sum; }
  int64_t drift_abs_ps_sum() const { return m_drift_abs_ps_sum; }
  int64_t max_drift_ps() const { return m_max_drift_ps; }

 private:
  struct sample_t {
    bool primary_known = false;
    bool reference_known = false;
    int64_t primary_done_ps = 0;
    int64_t reference_done_ps = 0;
  };
  void drain_reference();
  void record_drift(std::unordered_map<uint64_t, sample_t>::iterator sample);

  std::unique_ptr<gids_storage_service_t> m_primary;
  std::unique_ptr<gids_storage_service_t> m_reference;
  uint64_t m_sample_every;
  // Distinct warp instructions in first-seen order decide the sample; the
  // decision map is bounded (oldest keys dropped) so a long run does not
  // grow without limit.
  std::unordered_map<uint64_t, bool> m_instruction_sampled;
  std::deque<uint64_t> m_instruction_order;
  uint64_t m_instructions_seen;
  uint64_t m_instructions_sampled;
  uint64_t m_sampled;
  uint64_t m_reference_refused;
  uint64_t m_reference_completed;
  // Every sampled request whose drift is unresolved: the reference may
  // complete before or after the primary.
  std::unordered_map<uint64_t, sample_t> m_samples;
  uint64_t m_drift_resolved;
  int64_t m_drift_ps_sum;
  int64_t m_drift_abs_ps_sum;
  int64_t m_max_drift_ps;
};

}  // namespace gids

#endif  // GIDS_STORAGE_SERVICE_H
