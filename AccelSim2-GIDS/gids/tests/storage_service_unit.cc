#include "gids_storage_service.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gids_ssd_model.h"

// Compiled unit for the M4-1 storage service interface
// (gids_storage_service.{h,cc} against the shipped gids_ssd_model.{h,cc}):
//   * picosecond <-> core-cycle conversion and its tie-break;
//   * the envelope's completion equals the inline ssd_array_model::schedule
//     arithmetic for every request of a synthetic stream (rate limits,
//     jitter, tails, reads and writes, several queues, a finite controller
//     queue), and completions pop at exactly the first advance whose time
//     reaches the ready cycle, in (done, id) order;
//   * trace parsing / keyed FIFO replay;
//   * hybrid sampling and drift counters (reference never changes timing);
//   * the interface's default hooks.
// The Python wrapper (scripts/test_storage_service.py) compiles and runs it.

namespace {

using gids::cycles_to_ps;
using gids::gids_envelope_storage_service_t;
using gids::gids_hybrid_storage_service_t;
using gids::gids_storage_completion_t;
using gids::gids_storage_request_t;
using gids::gids_storage_service_t;
using gids::gids_trace_storage_service_t;
using gids::ps_to_cycle;

#define CHECK(condition)                                                    \
  do {                                                                      \
    if (!(condition)) {                                                     \
      fprintf(stderr, "storage_service_unit: %s:%d: CHECK(%s) failed\n",    \
              __FILE__, __LINE__, #condition);                              \
      abort();                                                              \
    }                                                                       \
  } while (0)

const uint64_t kClocks[] = {1000000000ULL, 1410000000ULL, 1755000000ULL,
                            1980000000ULL, 2100000000ULL, 999999937ULL,
                            1000000000000ULL};

void test_ps_cycle_round_trip_and_tie_break() {
  for (uint64_t hz : kClocks) {
    const uint64_t cycles[] = {0, 1, 2, 3, 7, 63, 64, 65, 1000, 21780,
                               31032, 117235, 275477, 1342387,
                               4000000000ULL, 123456789012ULL};
    for (uint64_t c : cycles) {
      const int64_t ps = cycles_to_ps(c, hz);
      CHECK(ps >= 0);
      // Round trip: the first cycle whose start >= the truncated start of c
      // is c itself.
      CHECK(ps_to_cycle(ps, hz) == c);
      if (hz < 1000000000000ULL) {
        // One picosecond after a cycle start already belongs to the next
        // cycle (a cycle is longer than 1 ps); one before does not.
        CHECK(ps_to_cycle(ps + 1, hz) == c + 1);
        if (ps > 0) CHECK(ps_to_cycle(ps - 1, hz) == c);
      }
      // Monotone: later cycles start later.
      CHECK(cycles_to_ps(c + 1, hz) > ps);
    }
    // Exhaustive tie-break for a window: every picosecond in
    // (start(c-1), start(c)] maps to c.
    for (uint64_t c = 1; c < 40; ++c) {
      const int64_t previous = cycles_to_ps(c - 1, hz);
      const int64_t start = cycles_to_ps(c, hz);
      for (int64_t ps = previous + 1; ps <= start; ++ps) {
        CHECK(ps_to_cycle(ps, hz) == c);
      }
    }
    // Duration round trip (statistics fields travel the same way).
    for (uint64_t d = 0; d < 3000; d += 7) CHECK(ps_to_cycle(cycles_to_ps(d, hz), hz) == d);
  }
  // Boundaries.
  CHECK(ps_to_cycle(0, 1980000000ULL) == 0);
  CHECK(ps_to_cycle(-5, 1980000000ULL) == 0);
  CHECK(cycles_to_ps(0, 1980000000ULL) == 0);
  // 1 GHz: exactly 1000 ps per cycle.
  CHECK(cycles_to_ps(21780, 1000000000ULL) == 21780000);
  CHECK(ps_to_cycle(21780000, 1000000000ULL) == 21780);
  CHECK(ps_to_cycle(21780001, 1000000000ULL) == 21781);
  CHECK(ps_to_cycle(21779999, 1000000000ULL) == 21780);
  // 1980 MHz: 21780 cycles are exactly 11 us.
  CHECK(cycles_to_ps(21780, 1980000000ULL) == 11000000LL);
  // Saturation instead of overflow.
  CHECK(cycles_to_ps(~0ULL, 1000000000ULL) == INT64_MAX);
  CHECK(ps_to_cycle(INT64_MAX, 1000000000000ULL) == static_cast<uint64_t>(INT64_MAX));
  printf("storage_service_unit: ps_cycle ok\n");
}

gids::ssd_array_config synthetic_config(uint64_t hz, uint32_t controller_queue_depth) {
  gids::ssd_array_config config;
  config.core_clock_hz = hz;
  config.num_queues = 4;
  for (uint32_t device_id = 0; device_id < 2; ++device_id) {
    gids::ssd_device_config device;
    device.device_id = device_id;
    device.name = "synthetic";
    device.controller_count = 1;
    device.controller_queue_depth = controller_queue_depth;
    // Rates that bite at 4 KiB / 8 units: 5.1 MIOPS shared, 3 GB/s read,
    // 1 GB/s write, so queueing and rate-limited service cycles appear.
    device.shared_iops = 5100000.0;
    device.read_bandwidth_bytes_per_second = 3.0e9;
    device.write_bandwidth_bytes_per_second = 1.0e9;
    device.read_latency.base_cycles = 21780;
    device.read_latency.uniform_jitter_cycles = 512;
    device.read_latency.tail_extra_cycles = 40000;
    device.read_latency.tail_probability_ppm = 200000;
    device.read_latency.seed = 7;
    device.write_latency.base_cycles = 30000;
    device.write_latency.uniform_jitter_cycles = 128;
    device.write_latency.tail_extra_cycles = 5000;
    device.write_latency.tail_probability_ppm = 100000;
    device.write_latency.seed = 7 ^ 0x5752495445ULL;
    config.devices.push_back(device);
  }
  return config;
}

struct synthetic_request_t {
  uint64_t dispatch_cycle;
  uint32_t queue_id;
  uint64_t bytes;
  bool is_write;
  uint64_t prior_queue_cycles;
  uint64_t storage_page;
  uint64_t instruction_key;
};

std::vector<synthetic_request_t> synthetic_stream() {
  std::vector<synthetic_request_t> stream;
  uint64_t cycle = 100;
  for (unsigned i = 0; i < 96; ++i) {
    synthetic_request_t request;
    request.dispatch_cycle = cycle;
    request.queue_id = i % 4;
    request.bytes = (i % 5 == 0) ? 512 : 4096;
    request.is_write = (i % 7 == 3);
    request.prior_queue_cycles = (i % 11 == 0) ? 40 : 0;
    request.storage_page = 1000 + (i * 37) % 64;
    request.instruction_key = 500 + i / 8;  // 8 sectors per warp instruction
    stream.push_back(request);
    // Bursts: several requests in one cycle, then a gap.
    if (i % 3 == 2) cycle += (i % 9 == 8) ? 3000 : 17;
  }
  return stream;
}

gids_storage_request_t interface_request(const synthetic_request_t &s, uint64_t id,
                                         uint64_t hz, uint64_t page_size,
                                         uint64_t block_size) {
  gids_storage_request_t request;
  request.id = id;
  request.lba = (s.storage_page * page_size) / block_size;
  request.n_blocks = static_cast<uint32_t>((s.bytes + block_size - 1) / block_size);
  request.is_write = s.is_write;
  request.queue_id = s.queue_id;
  request.controller = s.queue_id % 2;
  request.origin = s.is_write ? gids::STORAGE_ORIGIN_WRITEBACK : gids::STORAGE_ORIGIN_PAGE_FILL;
  request.issue_ps = cycles_to_ps(s.dispatch_cycle, hz);
  request.size_bytes = s.bytes;
  request.tag = s.storage_page ^ (static_cast<uint64_t>(s.queue_id) << 48) ^
                (s.is_write ? (1ULL << 63) : 0ULL);
  request.prior_queue_ps = cycles_to_ps(s.prior_queue_cycles, hz);
  request.instruction_key = s.instruction_key;
  return request;
}

// The inline arithmetic of gids_backend_t::try_schedule_gids_per_device_ssd
// (legacy path) on a private model, compared request by request with the
// envelope on an identical second model.
void test_envelope_matches_inline_arithmetic(uint64_t hz) {
  const uint64_t unit_bytes = 512, page_size = 4096, block_size = 512;
  gids::ssd_array_model inline_model(synthetic_config(hz, 0));
  gids::ssd_array_model wrapped_model(synthetic_config(hz, 0));
  gids::envelope_storage_service_config_t config;
  config.core_clock_hz = hz;
  config.iops_unit_bytes = unit_bytes;
  gids_envelope_storage_service_t envelope(&wrapped_model, config);
  CHECK(strcmp(envelope.name(), "envelope") == 0);
  CHECK(envelope.pending() == 0);

  std::vector<synthetic_request_t> stream = synthetic_stream();
  std::vector<uint64_t> expected_ready;
  std::vector<uint64_t> ids;
  uint64_t next_id = 1;
  uint64_t current = 0;
  for (size_t i = 0; i < stream.size(); ++i) {
    const synthetic_request_t &s = stream[i];
    if (s.dispatch_cycle != current) {
      current = s.dispatch_cycle;
      inline_model.advance(current);
      envelope.advance_to(cycles_to_ps(current, hz));
    }
    // Inline.
    gids::ssd_request model_request;
    model_request.dispatch_cycle = s.dispatch_cycle;
    model_request.queue_id = s.queue_id;
    model_request.bytes = s.bytes;
    model_request.prior_queue_delay_cycles = s.prior_queue_cycles;
    model_request.iops_units = (s.bytes + unit_bytes - 1) / unit_bytes;
    if (model_request.iops_units == 0) model_request.iops_units = 1;
    model_request.operation = s.is_write ? gids::ssd_operation::write : gids::ssd_operation::read;
    model_request.request_tag = s.storage_page ^ (static_cast<uint64_t>(s.queue_id) << 48) ^
                                (s.is_write ? (1ULL << 63) : 0ULL);
    const gids::ssd_schedule_result inline_result = inline_model.schedule(model_request);
    CHECK(inline_result.accepted());
    // Envelope.
    const uint64_t id = next_id++;
    int64_t retry_ps = -1;
    CHECK(envelope.submit(interface_request(s, id, hz, page_size, block_size), &retry_ps));
    CHECK(retry_ps == -1);
    gids_storage_completion_t predicted;
    CHECK(envelope.predict_completion(id, &predicted));
    CHECK(predicted.id == id);
    CHECK(ps_to_cycle(predicted.done_ps, hz) == inline_result.ready_cycle);
    CHECK(ps_to_cycle(predicted.service_ps, hz) ==
          std::max(inline_result.iops_service_cycles, inline_result.bandwidth_service_cycles));
    CHECK(ps_to_cycle(predicted.media_ps, hz) == inline_result.sampled_latency_cycles);
    CHECK(ps_to_cycle(predicted.queue_ps, hz) == inline_result.queue_delay_cycles);
    // The statistics the two models accumulate agree too (same object type,
    // same stream).
    CHECK(inline_model.stats().accepted == wrapped_model.stats().accepted);
    CHECK(inline_model.stats().inflight_current == wrapped_model.stats().inflight_current);
    expected_ready.push_back(inline_result.ready_cycle);
    ids.push_back(id);
  }
  CHECK(envelope.submitted() == stream.size());
  CHECK(envelope.pending() == stream.size());
  CHECK(envelope.refused() == 0);
  // Some requests must have been rate limited and some tails sampled, or the
  // comparison would be vacuous.
  uint64_t queued = 0, tails = 0;
  for (const gids::ssd_device_stats &device : inline_model.stats().devices) {
    queued += device.queue_delay_cycles;
    tails += device.tail_samples;
  }
  CHECK(queued > 0);
  CHECK(tails > 0);

  // Pull completions cycle by cycle over the interesting window and check
  // that each pops at the first cycle >= its ready cycle, in (ready, id)
  // order, with the popped completion equal to the prediction.
  uint64_t max_ready = 0;
  for (uint64_t ready : expected_ready) max_ready = std::max(max_ready, ready);
  std::vector<std::pair<uint64_t, uint64_t> > order;  // (ready, id)
  for (size_t i = 0; i < ids.size(); ++i) order.push_back(std::make_pair(expected_ready[i], ids[i]));
  std::sort(order.begin(), order.end());
  size_t next = 0;
  // Step in irregular strides to exercise "visible between two backend
  // cycles": the completion pops at the first step whose time >= ready.
  uint64_t step = current;
  unsigned stride_index = 0;
  const uint64_t strides[] = {1, 2, 5, 1, 13, 1, 1, 64, 3};
  while (next < order.size()) {
    CHECK(step <= max_ready + 64);
    envelope.advance_to(cycles_to_ps(step, hz));
    gids_storage_completion_t completion;
    while (envelope.pop_completion(&completion)) {
      CHECK(next < order.size());
      CHECK(completion.id == order[next].second);
      const uint64_t visible = ps_to_cycle(completion.done_ps, hz);
      CHECK(visible == order[next].first);
      CHECK(visible <= step);
      // It was not due at the previous step.
      CHECK(visible > step - strides[(stride_index + 8) % 9] || step == current);
      gids_storage_completion_t stale;
      CHECK(!envelope.predict_completion(completion.id, &stale));
      next++;
    }
    // Nothing due remains.
    CHECK(!envelope.pop_completion(&completion));
    step += strides[stride_index % 9];
    stride_index++;
  }
  CHECK(next == order.size());
  CHECK(envelope.pending() == 0);
  CHECK(envelope.completed() == stream.size());
  CHECK(wrapped_model.stats().inflight_current == 0);
  std::string tokens;
  envelope.append_stats(&tokens);
  CHECK(tokens.find(" service_submitted=96") != std::string::npos);
  CHECK(tokens.find(" service_completed=96") != std::string::npos);
  CHECK(tokens.find(" service_pending=0") != std::string::npos);
  CHECK(tokens.find(' ') == 0);
  // Default hooks the envelope does not override.
  std::string state;
  CHECK(!envelope.snapshot(&state));
  CHECK(!envelope.restore(state));
  envelope.dma_credit(1, 4096);
  printf("storage_service_unit: envelope_inline hz=%llu ok\n",
         static_cast<unsigned long long>(hz));
}

// A finite controller queue: the envelope refuses exactly when the inline
// model does and hands back the same retry cycle.
void test_envelope_controller_queue_refusal() {
  const uint64_t hz = 1980000000ULL;
  gids::ssd_array_model inline_model(synthetic_config(hz, 2));
  gids::ssd_array_model wrapped_model(synthetic_config(hz, 2));
  gids::envelope_storage_service_config_t config;
  config.core_clock_hz = hz;
  config.iops_unit_bytes = 512;
  gids_envelope_storage_service_t envelope(&wrapped_model, config);
  uint64_t id = 1;
  for (unsigned i = 0; i < 3; ++i) {
    synthetic_request_t s = {10, 0, 4096, false, 0, 5 + i, 9};
    gids::ssd_request model_request;
    model_request.dispatch_cycle = 10;
    model_request.queue_id = 0;
    model_request.bytes = 4096;
    model_request.iops_units = 8;
    model_request.request_tag = s.storage_page;
    const gids::ssd_schedule_result inline_result = inline_model.schedule(model_request);
    int64_t retry_ps = -1;
    gids_storage_request_t request = interface_request(s, id++, hz, 4096, 512);
    request.tag = s.storage_page;
    const bool accepted = envelope.submit(request, &retry_ps);
    CHECK(accepted == inline_result.accepted());
    if (!accepted) {
      CHECK(inline_result.status == gids::ssd_schedule_status::controller_queue_full);
      std::optional<uint64_t> next_ready = inline_model.next_ready_cycle_for_queue(0);
      CHECK(next_ready.has_value());
      CHECK(retry_ps >= 0);
      CHECK(ps_to_cycle(retry_ps, hz) == *next_ready);
      CHECK(envelope.refused() == 1);
      // Both models count the refusal identically.
      CHECK(inline_model.stats().rejected_controller_queue_full ==
            wrapped_model.stats().rejected_controller_queue_full);
      CHECK(wrapped_model.stats().rejected_controller_queue_full == 1);
    }
  }
  CHECK(envelope.submitted() == 2);
  CHECK(envelope.pending() == 2);
  printf("storage_service_unit: envelope_refusal ok\n");
}

void test_trace_parse_and_replay() {
  const std::string text =
      "# lba n_blocks latency_ns\n"
      "\n"
      "8000 8 11000\n"
      "8000, 8, 11000.5   # same key again: FIFO order\n"
      "8008\t8\t12000.123\n"
      "16 1 0.001\n";
  std::vector<gids_trace_storage_service_t::entry_t> entries =
      gids_trace_storage_service_t::parse(text, "inline");
  CHECK(entries.size() == 4);
  CHECK(entries[0].lba == 8000 && entries[0].n_blocks == 8 && entries[0].latency_ps == 11000000);
  CHECK(entries[1].latency_ps == 11000500);
  CHECK(entries[2].lba == 8008 && entries[2].latency_ps == 12000123);
  CHECK(entries[3].lba == 16 && entries[3].n_blocks == 1 && entries[3].latency_ps == 1);
  const char *const malformed[] = {"8000 8\n", "8000 8 11000 extra\n", "x 8 11000\n",
                                   "8000 0 11000\n", "8000 8 -5\n", "8000 8 1.0005\n",
                                   "8000 8 1e3\n"};
  for (const char *bad : malformed) {
    bool threw = false;
    try {
      gids_trace_storage_service_t::parse(bad, "bad");
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }

  gids_trace_storage_service_t trace(entries, "inline");
  CHECK(strcmp(trace.name(), "trace") == 0);
  CHECK(trace.entries() == 4 && trace.remaining() == 4);
  CHECK(trace.has_entry(8000, 8));
  CHECK(trace.has_entry(16, 1));
  CHECK(!trace.has_entry(8000, 7));
  CHECK(!trace.has_entry(1, 1));
  // Requests arrive in a different order than the file: matched by key.
  gids_storage_request_t r;
  int64_t retry = 0;
  r.id = 11; r.lba = 8008; r.n_blocks = 8; r.issue_ps = 1000;
  CHECK(trace.submit(r, &retry) && retry == -1);
  r.id = 12; r.lba = 8000; r.n_blocks = 8; r.issue_ps = 2000;
  CHECK(trace.submit(r, &retry));
  r.id = 13; r.lba = 8000; r.n_blocks = 8; r.issue_ps = 2000;
  CHECK(trace.submit(r, &retry));
  CHECK(!trace.has_entry(8000, 8));
  CHECK(trace.remaining() == 1);
  gids_storage_completion_t predicted;
  CHECK(trace.predict_completion(11, &predicted) && predicted.done_ps == 1000 + 12000123 &&
        predicted.media_ps == 12000123 && predicted.service_ps == 0 && predicted.queue_ps == 0);
  CHECK(trace.predict_completion(12, &predicted) && predicted.done_ps == 2000 + 11000000);
  CHECK(trace.predict_completion(13, &predicted) && predicted.done_ps == 2000 + 11000500);
  CHECK(!trace.predict_completion(14, &predicted));
  // Pull by time: nothing before the first done, then in done order.
  gids_storage_completion_t completion;
  trace.advance_to(2000 + 11000000 - 1);
  CHECK(!trace.pop_completion(&completion));
  trace.advance_to(2000 + 11000000);
  CHECK(trace.pop_completion(&completion) && completion.id == 12);
  CHECK(!trace.pop_completion(&completion));
  trace.advance_to(2000 + 11000500);
  CHECK(trace.pop_completion(&completion) && completion.id == 13);
  trace.advance_to(1000 + 12000123);
  CHECK(trace.pop_completion(&completion) && completion.id == 11);
  CHECK(!trace.pop_completion(&completion));
  CHECK(trace.pending() == 0 && trace.completed() == 3 && trace.submitted() == 3);
  std::string tokens;
  trace.append_stats(&tokens);
  CHECK(tokens.find(" trace_entries=4") != std::string::npos);
  CHECK(tokens.find(" trace_replayed=3") != std::string::npos);
  CHECK(tokens.find(" trace_remaining=1") != std::string::npos);
  // A file path that cannot be opened is rejected at construction.
  bool threw = false;
  try {
    gids_trace_storage_service_t missing("/nonexistent/gids-storage-trace-unit");
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
  printf("storage_service_unit: trace ok\n");
}

// Hybrid: the primary's timing is the bare envelope's, bit for bit; every
// second distinct warp instruction is sampled into the reference; drift is
// reference done - primary done.
void test_hybrid_sampling_and_drift() {
  const uint64_t hz = 1000000000ULL;  // 1 ns cycles: latencies read directly
  gids::ssd_array_model bare_model(synthetic_config(hz, 0));
  gids::ssd_array_model hybrid_model(synthetic_config(hz, 0));
  gids::envelope_storage_service_config_t config;
  config.core_clock_hz = hz;
  config.iops_unit_bytes = 512;
  gids_envelope_storage_service_t bare(&bare_model, config);

  std::vector<synthetic_request_t> stream = synthetic_stream();
  // The reference trace: every request's key, latency = bare envelope's
  // latency + a per-instruction offset (+1000 ns for even instruction
  // indices, -500 ns for odd), in file order matching submission order.
  std::vector<gids_trace_storage_service_t::entry_t> entries;
  std::vector<int64_t> bare_done;
  {
    gids::ssd_array_model probe_model(synthetic_config(hz, 0));
    gids_envelope_storage_service_t probe(&probe_model, config);
    uint64_t current = 0;
    for (size_t i = 0; i < stream.size(); ++i) {
      if (stream[i].dispatch_cycle != current) {
        current = stream[i].dispatch_cycle;
        probe.advance_to(cycles_to_ps(current, hz));
      }
      gids_storage_request_t request = interface_request(stream[i], i + 1, hz, 4096, 512);
      int64_t retry = -1;
      CHECK(probe.submit(request, &retry));
      gids_storage_completion_t predicted;
      CHECK(probe.predict_completion(i + 1, &predicted));
      bare_done.push_back(predicted.done_ps);
      gids_trace_storage_service_t::entry_t entry;
      entry.lba = request.lba;
      entry.n_blocks = request.n_blocks;
      const int64_t offset_ps = ((i / 8) % 2 == 0) ? 1000000 : -500000;
      entry.latency_ps = predicted.done_ps - request.issue_ps + offset_ps;
      CHECK(entry.latency_ps > 0);
      entries.push_back(entry);
    }
  }
  std::unique_ptr<gids_storage_service_t> primary(
      new gids_envelope_storage_service_t(&hybrid_model, config));
  std::unique_ptr<gids_storage_service_t> reference(
      new gids_trace_storage_service_t(entries, "reference"));
  gids_hybrid_storage_service_t hybrid(std::move(primary), std::move(reference), 2);
  CHECK(strcmp(hybrid.name(), "hybrid") == 0);
  CHECK(hybrid.sample_every() == 2);

  // Submit the stream to both; the hybrid's predictions equal the bare
  // envelope's (the reference never changes timing).  Request 0 of every
  // instruction decides the sample; a write-back without an instruction key
  // (0) is never sampled.
  uint64_t current = 0;
  int64_t expected_drift_sum = 0, expected_drift_abs = 0, expected_max = 0;
  uint64_t expected_sampled = 0;
  for (size_t i = 0; i < stream.size(); ++i) {
    if (stream[i].dispatch_cycle != current) {
      current = stream[i].dispatch_cycle;
      bare.advance_to(cycles_to_ps(current, hz));
      hybrid.advance_to(cycles_to_ps(current, hz));
    }
    gids_storage_request_t request = interface_request(stream[i], i + 1, hz, 4096, 512);
    if (i == 5) request.instruction_key = 0;  // one request without an instruction
    int64_t retry = -1;
    CHECK(bare.submit(request, &retry));
    CHECK(hybrid.submit(request, &retry));
    gids_storage_completion_t bare_predicted, hybrid_predicted;
    CHECK(bare.predict_completion(i + 1, &bare_predicted));
    CHECK(hybrid.predict_completion(i + 1, &hybrid_predicted));
    CHECK(bare_predicted.done_ps == hybrid_predicted.done_ps);
    CHECK(bare_predicted.done_ps == bare_done[i]);
    const uint64_t instruction_index = i / 8;
    const bool sampled = request.instruction_key != 0 && (instruction_index % 2 == 0);
    if (sampled) {
      expected_sampled++;
      const int64_t offset_ps = ((i / 8) % 2 == 0) ? 1000000 : -500000;
      expected_drift_sum += offset_ps;
      expected_drift_abs += offset_ps < 0 ? -offset_ps : offset_ps;
      expected_max = std::max<int64_t>(expected_max, offset_ps < 0 ? -offset_ps : offset_ps);
    }
  }
  CHECK(hybrid.instructions_seen() == 12);
  CHECK(hybrid.instructions_sampled() == 6);
  CHECK(hybrid.sampled() == expected_sampled);
  CHECK(expected_sampled == 6 * 8 - 1);  // request 5 (instruction 0) carried no key
  CHECK(hybrid.reference_refused() == 0);
  // The primary predicted every sampled request at submit, so the faster
  // (-500 ns) reference completions already resolved their drift while the
  // stream was being submitted; the slower ones are still pending.
  CHECK(hybrid.reference_pending() + hybrid.drift_resolved() == expected_sampled);
  CHECK(hybrid.reference_pending() > 0);

  // Pull both to the end: identical primary completions, then the drift.
  uint64_t max_ready = 0;
  for (int64_t done : bare_done) max_ready = std::max(max_ready, ps_to_cycle(done, hz));
  for (uint64_t step = current; step <= max_ready + 2; step += 1) {
    bare.advance_to(cycles_to_ps(step, hz));
    hybrid.advance_to(cycles_to_ps(step, hz));
    gids_storage_completion_t a, b;
    while (bare.pop_completion(&a)) {
      CHECK(hybrid.pop_completion(&b));
      CHECK(a.id == b.id && a.done_ps == b.done_ps && a.media_ps == b.media_ps);
    }
    CHECK(!hybrid.pop_completion(&b));
  }
  // The reference's slower (+1000 ns) completions trail the primary's: pull
  // it the rest of the way.
  hybrid.advance_to(cycles_to_ps(max_ready + 2000, hz));
  CHECK(hybrid.completed() == stream.size());
  CHECK(hybrid.reference_completed() == expected_sampled);
  CHECK(hybrid.reference_pending() == 0);
  CHECK(hybrid.drift_resolved() == expected_sampled);
  CHECK(hybrid.drift_ps_sum() == expected_drift_sum);
  CHECK(hybrid.drift_abs_ps_sum() == expected_drift_abs);
  CHECK(hybrid.max_drift_ps() == expected_max);
  CHECK(expected_max == 1000000);
  std::string tokens;
  hybrid.append_stats(&tokens);
  CHECK(tokens.find(" hybrid_primary=envelope") != std::string::npos);
  CHECK(tokens.find(" hybrid_reference=trace") != std::string::npos);
  CHECK(tokens.find(" hybrid_sample_every=2") != std::string::npos);
  CHECK(tokens.find(" hybrid_sampled=47") != std::string::npos);
  CHECK(tokens.find(" hybrid_max_drift_ps=1000000") != std::string::npos);
  CHECK(tokens.find(" reference_service_submitted=47") != std::string::npos);
  CHECK(tokens.find(" reference_trace_remaining=49") != std::string::npos);
  printf("storage_service_unit: hybrid ok\n");
}

// A minimal event-driven-style implementation: the interface's defaults
// (no prediction, no DMA credit, no checkpoint) are what such a model gets
// for free.
class opaque_service_t : public gids_storage_service_t {
 public:
  const char *name() const override { return "opaque"; }
  bool submit(const gids_storage_request_t &request, int64_t *retry_ps) override {
    if (retry_ps) *retry_ps = -1;
    gids_storage_completion_t completion;
    completion.id = request.id;
    completion.done_ps = request.issue_ps + 5;
    m_calendar.push(completion);
    m_submitted++;
    return true;
  }
  void advance_to(int64_t now_ps) override { m_now_ps = now_ps; }
  bool pop_completion(gids_storage_completion_t *completion) override {
    if (!m_calendar.pop_due(m_now_ps, completion)) return false;
    m_completed++;
    return true;
  }
  size_t pending() const override { return m_calendar.size(); }
  uint64_t submitted() const override { return m_submitted; }
  uint64_t refused() const override { return 0; }
  uint64_t completed() const override { return m_completed; }
  void append_stats(std::string *out) const override { *out += " opaque=1"; }

 private:
  gids::storage_completion_calendar_t m_calendar;
  int64_t m_now_ps = 0;
  uint64_t m_submitted = 0;
  uint64_t m_completed = 0;
};

void test_interface_defaults_and_calendar_order() {
  opaque_service_t opaque;
  gids_storage_request_t request;
  request.id = 3;
  request.issue_ps = 10;
  int64_t retry = 0;
  CHECK(opaque.submit(request, &retry) && retry == -1);
  request.id = 1;
  CHECK(opaque.submit(request, &retry));
  request.id = 2;
  request.issue_ps = 4;
  CHECK(opaque.submit(request, &retry));
  gids_storage_completion_t completion;
  CHECK(!opaque.predict_completion(3, &completion));
  std::string state;
  CHECK(!opaque.snapshot(&state));
  CHECK(!opaque.restore("x"));
  opaque.dma_credit(3, 64);
  opaque.advance_to(8);
  CHECK(!opaque.pop_completion(&completion));
  opaque.advance_to(9);
  CHECK(opaque.pop_completion(&completion) && completion.id == 2);
  opaque.advance_to(15);
  // Equal done_ps (15): id order breaks the tie.
  CHECK(opaque.pop_completion(&completion) && completion.id == 1);
  CHECK(opaque.pop_completion(&completion) && completion.id == 3);
  CHECK(!opaque.pop_completion(&completion));
  CHECK(opaque.completed() == 3 && opaque.pending() == 0);
  // The hybrid works with an opaque primary too: drift resolves when the
  // primary pops (no prediction at submit).
  std::vector<gids_trace_storage_service_t::entry_t> entries(1);
  entries[0].lba = 0;
  entries[0].n_blocks = 0;
  entries[0].latency_ps = 7;
  std::unique_ptr<gids_storage_service_t> primary(new opaque_service_t());
  std::unique_ptr<gids_storage_service_t> reference(
      new gids_trace_storage_service_t(entries, "inline"));
  gids_hybrid_storage_service_t hybrid(std::move(primary), std::move(reference), 1);
  request.id = 9;
  request.issue_ps = 100;
  request.instruction_key = 77;
  CHECK(hybrid.submit(request, &retry));
  CHECK(!hybrid.predict_completion(9, &completion));
  CHECK(hybrid.reference_pending() == 1);
  hybrid.advance_to(107);  // reference done (107) before primary (105)? no: 105 < 107
  CHECK(hybrid.pop_completion(&completion) && completion.id == 9 && completion.done_ps == 105);
  CHECK(hybrid.drift_resolved() == 1);
  CHECK(hybrid.drift_ps_sum() == 2 && hybrid.max_drift_ps() == 2);
  CHECK(gids::storage_origin_name(gids::STORAGE_ORIGIN_WRITEBACK) == std::string("writeback"));
  CHECK(gids::storage_origin_name(99) == std::string("unknown"));
  printf("storage_service_unit: interface_defaults ok\n");
}

}  // namespace

int main() {
  test_ps_cycle_round_trip_and_tie_break();
  for (uint64_t hz : kClocks) {
    if (hz == 1000000000000ULL) continue;  // 1 THz: no jitter arithmetic difference, skip cost
    test_envelope_matches_inline_arithmetic(hz);
  }
  test_envelope_controller_queue_refusal();
  test_trace_parse_and_replay();
  test_hybrid_sampling_and_drift();
  test_interface_defaults_and_calendar_order();
  printf("storage_service_unit: ok\n");
  return 0;
}
