#include "gids_storage_service.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "gids_ssd_model.h"

namespace gids {
namespace {

__extension__ typedef unsigned __int128 u128_t;

const uint64_t kPicosecondsPerSecond = 1000000000000ULL;
// Bound of the hybrid's instruction-decision map (distinct warp
// instructions remembered; the oldest are forgotten first).
const size_t kHybridInstructionMemory = 65536;

void clock_must_be_positive(uint64_t core_clock_hz) {
  if (core_clock_hz == 0) {
    fprintf(stderr, "GIDS storage service requires core_clock_hz > 0\n");
    abort();
  }
}

std::string u64_token(const char *key, unsigned long long value) {
  char buffer[96];
  snprintf(buffer, sizeof(buffer), " %s=%llu", key, value);
  return buffer;
}

std::string i64_token(const char *key, long long value) {
  char buffer[96];
  snprintf(buffer, sizeof(buffer), " %s=%lld", key, value);
  return buffer;
}

}  // namespace

int64_t cycles_to_ps(uint64_t cycle, uint64_t core_clock_hz) {
  clock_must_be_positive(core_clock_hz);
  const u128_t numerator = static_cast<u128_t>(cycle) * kPicosecondsPerSecond;
  const u128_t quotient = numerator / core_clock_hz;
  const u128_t limit = static_cast<u128_t>(std::numeric_limits<int64_t>::max());
  if (quotient > limit) return std::numeric_limits<int64_t>::max();
  return static_cast<int64_t>(quotient);
}

uint64_t ps_to_cycle(int64_t ps, uint64_t core_clock_hz) {
  clock_must_be_positive(core_clock_hz);
  if (ps <= 0) return 0;
  const u128_t numerator = static_cast<u128_t>(ps) * core_clock_hz;
  u128_t quotient = numerator / kPicosecondsPerSecond;
  if (numerator % kPicosecondsPerSecond != 0) quotient++;
  const u128_t limit = static_cast<u128_t>(std::numeric_limits<uint64_t>::max());
  if (quotient > limit) return std::numeric_limits<uint64_t>::max();
  return static_cast<uint64_t>(quotient);
}

const char *storage_origin_name(uint32_t origin) {
  switch (origin) {
    case STORAGE_ORIGIN_PAGE_FILL:
      return "page_fill";
    case STORAGE_ORIGIN_WRITEBACK:
      return "writeback";
    case STORAGE_ORIGIN_DIRECT_IO:
      return "direct_io";
    case STORAGE_ORIGIN_SECOND_READ:
      return "second_read";
    default:
      return "unknown";
  }
}

// ---------------------------------------------------------------------------
// Completion calendar

void storage_completion_calendar_t::push(
    const gids_storage_completion_t &completion) {
  entry_t entry;
  entry.completion = completion;
  m_heap.push(entry);
}

bool storage_completion_calendar_t::pop_due(
    int64_t now_ps, gids_storage_completion_t *completion) {
  if (m_heap.empty() || m_heap.top().completion.done_ps > now_ps) return false;
  if (completion) *completion = m_heap.top().completion;
  m_heap.pop();
  return true;
}

int64_t storage_completion_calendar_t::next_done_ps() const {
  if (m_heap.empty()) return -1;
  return m_heap.top().completion.done_ps;
}

// ---------------------------------------------------------------------------
// (a) Analytical envelope

gids_envelope_storage_service_t::gids_envelope_storage_service_t(
    ssd_array_model *model, const envelope_storage_service_config_t &config)
    : m_model(model),
      m_config(config),
      m_now_ps(0),
      m_advanced(false),
      m_calendar(),
      m_predictions(),
      m_submitted(0),
      m_refused(0),
      m_completed(0) {
  if (!m_model) {
    fprintf(stderr, "GIDS envelope storage service requires an SSD array model\n");
    abort();
  }
  clock_must_be_positive(m_config.core_clock_hz);
  if (m_config.iops_unit_bytes == 0) {
    fprintf(stderr,
            "GIDS envelope storage service requires iops_unit_bytes > 0\n");
    abort();
  }
}

uint64_t gids_envelope_storage_service_t::iops_units_for(uint64_t bytes,
                                                         uint64_t unit_bytes) {
  if (unit_bytes == 0) return 1;
  uint64_t units = (bytes + unit_bytes - 1) / unit_bytes;
  return units == 0 ? 1 : units;
}

bool gids_envelope_storage_service_t::submit(
    const gids_storage_request_t &request, int64_t *retry_ps) {
  if (retry_ps) *retry_ps = -1;
  const uint64_t hz = m_config.core_clock_hz;
  const unsigned long long dispatch_cycle = ps_to_cycle(request.issue_ps, hz);

  ssd_request model_request;
  model_request.dispatch_cycle = dispatch_cycle;
  model_request.queue_id = request.queue_id;
  model_request.bytes = request.size_bytes;
  model_request.prior_queue_delay_cycles =
      ps_to_cycle(request.prior_queue_ps, hz);
  model_request.iops_units =
      iops_units_for(request.size_bytes, m_config.iops_unit_bytes);
  model_request.operation =
      request.is_write ? ssd_operation::write : ssd_operation::read;
  model_request.request_tag = request.tag;

  const ssd_schedule_result result = m_model->schedule(model_request);
  if (result.status == ssd_schedule_status::controller_queue_full) {
    m_refused++;
    std::optional<uint64_t> next_ready =
        m_model->next_ready_cycle_for_queue(request.queue_id);
    if (retry_ps && next_ready) *retry_ps = cycles_to_ps(*next_ready, hz);
    return false;
  }
  if (result.status == ssd_schedule_status::nonmonotonic_dispatch) {
    fprintf(stderr,
            "GIDS SSD nonmonotonic actual-cycle submit: queue=%u cycle=%llu\n",
            request.queue_id, dispatch_cycle);
    abort();
  }
  if (result.status == ssd_schedule_status::unsupported_profile_operation ||
      result.status == ssd_schedule_status::unsupported_profile_request_size) {
    const ssd_device_config *device = m_model->device_config(result.device_id);
    fprintf(stderr,
            "GIDS SSD profile applicability violation: id=%s queue=%u "
            "operation=%s bytes=%llu expected_read_bytes=%llu cycle=%llu\n",
            device ? device->profile_id.c_str() : "unknown", request.queue_id,
            request.is_write ? "write" : "read",
            static_cast<unsigned long long>(request.size_bytes),
            static_cast<unsigned long long>(
                device ? device->profile_request_bytes : 0),
            dispatch_cycle);
    abort();
  }
  if (!result.accepted()) {
    fprintf(stderr, "GIDS SSD request has invalid queue mapping: queue=%u\n",
            request.queue_id);
    abort();
  }

  gids_storage_completion_t completion;
  completion.id = request.id;
  completion.done_ps = cycles_to_ps(result.ready_cycle, hz);
  completion.service_ps = cycles_to_ps(
      std::max(result.iops_service_cycles, result.bandwidth_service_cycles),
      hz);
  completion.media_ps = cycles_to_ps(result.sampled_latency_cycles, hz);
  completion.queue_ps = cycles_to_ps(result.queue_delay_cycles, hz);
  m_calendar.push(completion);
  m_predictions[request.id] = completion;
  m_submitted++;
  return true;
}

void gids_envelope_storage_service_t::advance_to(int64_t now_ps) {
  if (now_ps < m_now_ps) {
    fprintf(stderr,
            "GIDS envelope storage service: time moved backwards "
            "(%lld ps -> %lld ps)\n",
            static_cast<long long>(m_now_ps), static_cast<long long>(now_ps));
    abort();
  }
  // Repeated calls within one backend cycle are free: the model retires by
  // cycle, and the cycle has not moved.
  if (m_advanced && now_ps == m_now_ps) return;
  m_advanced = true;
  m_now_ps = now_ps;
  m_model->advance(ps_to_cycle(now_ps, m_config.core_clock_hz));
}

bool gids_envelope_storage_service_t::pop_completion(
    gids_storage_completion_t *completion) {
  gids_storage_completion_t popped;
  if (!m_calendar.pop_due(m_now_ps, &popped)) return false;
  m_predictions.erase(popped.id);
  m_completed++;
  if (completion) *completion = popped;
  return true;
}

bool gids_envelope_storage_service_t::predict_completion(
    uint64_t id, gids_storage_completion_t *completion) const {
  std::unordered_map<uint64_t, gids_storage_completion_t>::const_iterator
      found = m_predictions.find(id);
  if (found == m_predictions.end()) return false;
  if (completion) *completion = found->second;
  return true;
}

void gids_envelope_storage_service_t::append_stats(std::string *out) const {
  if (!out) return;
  *out += u64_token("service_submitted", m_submitted);
  *out += u64_token("service_refused", m_refused);
  *out += u64_token("service_completed", m_completed);
  *out += u64_token("service_pending", m_calendar.size());
  *out += i64_token("service_now_ps", m_now_ps);
  *out += u64_token("service_core_clock_hz", m_config.core_clock_hz);
  *out += u64_token("service_iops_unit_bytes", m_config.iops_unit_bytes);
}

// ---------------------------------------------------------------------------
// (b) Trace replay

namespace {

bool parse_decimal_u64(const std::string &token, uint64_t *out) {
  if (token.empty()) return false;
  const char *text = token.c_str();
  char *end = NULL;
  errno = 0;
  unsigned long long value = strtoull(text, &end, 0);
  if (errno != 0 || end == text || *end != '\0') return false;
  if (!token.empty() && token[0] == '-') return false;
  *out = value;
  return true;
}

// `digits[.digits]` nanoseconds -> picoseconds, exact to the picosecond
// (more than three fraction digits are rejected rather than rounded).
bool parse_latency_ns_to_ps(const std::string &token, int64_t *out) {
  if (token.empty()) return false;
  size_t dot = token.find('.');
  std::string whole = dot == std::string::npos ? token : token.substr(0, dot);
  std::string fraction = dot == std::string::npos ? "" : token.substr(dot + 1);
  if (whole.empty() && fraction.empty()) return false;
  if (fraction.size() > 3) return false;
  uint64_t whole_ns = 0;
  for (size_t i = 0; i < whole.size(); ++i) {
    if (whole[i] < '0' || whole[i] > '9') return false;
    const uint64_t digit = static_cast<uint64_t>(whole[i] - '0');
    if (whole_ns > (std::numeric_limits<uint64_t>::max() - digit) / 10)
      return false;
    whole_ns = whole_ns * 10 + digit;
  }
  uint64_t fraction_ps = 0;
  for (size_t i = 0; i < 3; ++i) {
    char ch = i < fraction.size() ? fraction[i] : '0';
    if (ch < '0' || ch > '9') return false;
    fraction_ps = fraction_ps * 10 + static_cast<uint64_t>(ch - '0');
  }
  const uint64_t limit_ns =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / 1000;
  if (whole_ns >= limit_ns) return false;
  *out = static_cast<int64_t>(whole_ns * 1000 + fraction_ps);
  return true;
}

std::string read_file(const std::string &path) {
  std::ifstream input(path.c_str());
  if (!input) {
    throw std::invalid_argument("GIDS storage trace file cannot be opened: " +
                                path);
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

}  // namespace

std::vector<gids_trace_storage_service_t::entry_t>
gids_trace_storage_service_t::parse(const std::string &text,
                                    const std::string &path) {
  std::vector<entry_t> entries;
  std::istringstream lines(text);
  std::string line;
  unsigned long long line_number = 0;
  while (std::getline(lines, line)) {
    line_number++;
    size_t comment = line.find('#');
    if (comment != std::string::npos) line = line.substr(0, comment);
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == ',' || line[i] == '\t' || line[i] == '\r') line[i] = ' ';
    }
    std::istringstream fields(line);
    std::vector<std::string> tokens;
    std::string token;
    while (fields >> token) tokens.push_back(token);
    if (tokens.empty()) continue;
    entry_t entry;
    uint64_t n_blocks = 0;
    if (tokens.size() != 3 || !parse_decimal_u64(tokens[0], &entry.lba) ||
        !parse_decimal_u64(tokens[1], &n_blocks) || n_blocks == 0 ||
        n_blocks > std::numeric_limits<uint32_t>::max() ||
        !parse_latency_ns_to_ps(tokens[2], &entry.latency_ps)) {
      std::ostringstream message;
      message << "GIDS storage trace " << path << " line " << line_number
              << ": expected `lba n_blocks latency_ns` (n_blocks > 0, latency "
                 "a nonnegative decimal with at most three fraction digits)";
      throw std::invalid_argument(message.str());
    }
    entry.n_blocks = static_cast<uint32_t>(n_blocks);
    entries.push_back(entry);
  }
  return entries;
}

gids_trace_storage_service_t::gids_trace_storage_service_t(
    const std::string &path)
    : m_path(path),
      m_by_key(),
      m_entries(0),
      m_remaining(0),
      m_now_ps(0),
      m_calendar(),
      m_predictions(),
      m_submitted(0),
      m_completed(0) {
  if (path.empty()) {
    throw std::invalid_argument(
        "GIDS storage trace replay requires a trace file path");
  }
  index(parse(read_file(path), path));
}

gids_trace_storage_service_t::gids_trace_storage_service_t(
    const std::vector<entry_t> &entries, const std::string &path)
    : m_path(path),
      m_by_key(),
      m_entries(0),
      m_remaining(0),
      m_now_ps(0),
      m_calendar(),
      m_predictions(),
      m_submitted(0),
      m_completed(0) {
  index(entries);
}

void gids_trace_storage_service_t::index(const std::vector<entry_t> &entries) {
  for (size_t i = 0; i < entries.size(); ++i) {
    m_by_key[std::make_pair(entries[i].lba, entries[i].n_blocks)].push_back(
        entries[i].latency_ps);
  }
  m_entries = entries.size();
  m_remaining = entries.size();
}

bool gids_trace_storage_service_t::has_entry(uint64_t lba,
                                             uint32_t n_blocks) const {
  std::map<std::pair<uint64_t, uint32_t>, std::deque<int64_t> >::const_iterator
      found = m_by_key.find(std::make_pair(lba, n_blocks));
  return found != m_by_key.end() && !found->second.empty();
}

bool gids_trace_storage_service_t::submit(
    const gids_storage_request_t &request, int64_t *retry_ps) {
  if (retry_ps) *retry_ps = -1;
  std::map<std::pair<uint64_t, uint32_t>, std::deque<int64_t> >::iterator
      found = m_by_key.find(std::make_pair(request.lba, request.n_blocks));
  if (found == m_by_key.end() || found->second.empty()) {
    fprintf(stderr,
            "GIDS storage trace %s has no completion for lba=%llu "
            "n_blocks=%u (request id=%llu, %s, issue_ps=%lld)\n",
            m_path.c_str(), static_cast<unsigned long long>(request.lba),
            request.n_blocks, static_cast<unsigned long long>(request.id),
            request.is_write ? "write" : "read",
            static_cast<long long>(request.issue_ps));
    abort();
  }
  const int64_t latency_ps = found->second.front();
  found->second.pop_front();
  if (found->second.empty()) m_by_key.erase(found);
  m_remaining--;

  gids_storage_completion_t completion;
  completion.id = request.id;
  completion.done_ps =
      request.issue_ps > std::numeric_limits<int64_t>::max() - latency_ps
          ? std::numeric_limits<int64_t>::max()
          : request.issue_ps + latency_ps;
  completion.service_ps = 0;
  completion.media_ps = latency_ps;
  completion.queue_ps = 0;
  m_calendar.push(completion);
  m_predictions[request.id] = completion;
  m_submitted++;
  return true;
}

void gids_trace_storage_service_t::advance_to(int64_t now_ps) {
  if (now_ps < m_now_ps) {
    fprintf(stderr,
            "GIDS trace storage service: time moved backwards "
            "(%lld ps -> %lld ps)\n",
            static_cast<long long>(m_now_ps), static_cast<long long>(now_ps));
    abort();
  }
  m_now_ps = now_ps;
}

bool gids_trace_storage_service_t::pop_completion(
    gids_storage_completion_t *completion) {
  gids_storage_completion_t popped;
  if (!m_calendar.pop_due(m_now_ps, &popped)) return false;
  m_predictions.erase(popped.id);
  m_completed++;
  if (completion) *completion = popped;
  return true;
}

bool gids_trace_storage_service_t::predict_completion(
    uint64_t id, gids_storage_completion_t *completion) const {
  std::unordered_map<uint64_t, gids_storage_completion_t>::const_iterator
      found = m_predictions.find(id);
  if (found == m_predictions.end()) return false;
  if (completion) *completion = found->second;
  return true;
}

void gids_trace_storage_service_t::append_stats(std::string *out) const {
  if (!out) return;
  *out += u64_token("service_submitted", m_submitted);
  *out += u64_token("service_refused", 0);
  *out += u64_token("service_completed", m_completed);
  *out += u64_token("service_pending", m_calendar.size());
  *out += i64_token("service_now_ps", m_now_ps);
  *out += u64_token("trace_entries", m_entries);
  *out += u64_token("trace_replayed", m_entries - m_remaining);
  *out += u64_token("trace_remaining", m_remaining);
}

// ---------------------------------------------------------------------------
// (c) Hybrid

gids_hybrid_storage_service_t::gids_hybrid_storage_service_t(
    std::unique_ptr<gids_storage_service_t> primary,
    std::unique_ptr<gids_storage_service_t> reference, uint64_t sample_every)
    : m_primary(std::move(primary)),
      m_reference(std::move(reference)),
      m_sample_every(sample_every == 0 ? 1 : sample_every),
      m_instruction_sampled(),
      m_instruction_order(),
      m_instructions_seen(0),
      m_instructions_sampled(0),
      m_sampled(0),
      m_reference_refused(0),
      m_reference_completed(0),
      m_samples(),
      m_drift_resolved(0),
      m_drift_ps_sum(0),
      m_drift_abs_ps_sum(0),
      m_max_drift_ps(0) {
  if (!m_primary || !m_reference) {
    fprintf(stderr,
            "GIDS hybrid storage service requires a primary and a reference "
            "service\n");
    abort();
  }
}

bool gids_hybrid_storage_service_t::submit(
    const gids_storage_request_t &request, int64_t *retry_ps) {
  if (!m_primary->submit(request, retry_ps)) return false;
  if (request.instruction_key == 0) return true;
  bool sampled = false;
  std::unordered_map<uint64_t, bool>::iterator decided =
      m_instruction_sampled.find(request.instruction_key);
  if (decided != m_instruction_sampled.end()) {
    sampled = decided->second;
  } else {
    sampled = (m_instructions_seen % m_sample_every) == 0;
    m_instructions_seen++;
    if (sampled) m_instructions_sampled++;
    m_instruction_sampled[request.instruction_key] = sampled;
    m_instruction_order.push_back(request.instruction_key);
    while (m_instruction_order.size() > kHybridInstructionMemory) {
      m_instruction_sampled.erase(m_instruction_order.front());
      m_instruction_order.pop_front();
    }
  }
  if (!sampled) return true;
  m_sampled++;
  int64_t ignored_retry = -1;
  if (!m_reference->submit(request, &ignored_retry)) {
    m_reference_refused++;
    return true;
  }
  sample_t &sample = m_samples[request.id];
  gids_storage_completion_t predicted;
  if (m_primary->predict_completion(request.id, &predicted)) {
    sample.primary_known = true;
    sample.primary_done_ps = predicted.done_ps;
  }
  return true;
}

void gids_hybrid_storage_service_t::record_drift(
    std::unordered_map<uint64_t, sample_t>::iterator sample) {
  if (!sample->second.primary_known || !sample->second.reference_known) return;
  const int64_t drift =
      sample->second.reference_done_ps - sample->second.primary_done_ps;
  m_drift_ps_sum += drift;
  const int64_t magnitude = drift < 0 ? -drift : drift;
  m_drift_abs_ps_sum += magnitude;
  m_max_drift_ps = std::max(m_max_drift_ps, magnitude);
  m_drift_resolved++;
  m_samples.erase(sample);
}

void gids_hybrid_storage_service_t::drain_reference() {
  gids_storage_completion_t completion;
  while (m_reference->pop_completion(&completion)) {
    m_reference_completed++;
    std::unordered_map<uint64_t, sample_t>::iterator sample =
        m_samples.find(completion.id);
    if (sample == m_samples.end()) continue;
    sample->second.reference_known = true;
    sample->second.reference_done_ps = completion.done_ps;
    record_drift(sample);
  }
}

void gids_hybrid_storage_service_t::advance_to(int64_t now_ps) {
  m_primary->advance_to(now_ps);
  m_reference->advance_to(now_ps);
  drain_reference();
}

bool gids_hybrid_storage_service_t::pop_completion(
    gids_storage_completion_t *completion) {
  gids_storage_completion_t popped;
  if (!m_primary->pop_completion(&popped)) return false;
  std::unordered_map<uint64_t, sample_t>::iterator sample =
      m_samples.find(popped.id);
  if (sample != m_samples.end()) {
    if (sample->second.primary_known &&
        sample->second.primary_done_ps != popped.done_ps) {
      fprintf(stderr,
              "GIDS hybrid storage service: primary %s predicted done_ps=%lld "
              "for request %llu but completed at %lld\n",
              m_primary->name(),
              static_cast<long long>(sample->second.primary_done_ps),
              static_cast<unsigned long long>(popped.id),
              static_cast<long long>(popped.done_ps));
      abort();
    }
    sample->second.primary_known = true;
    sample->second.primary_done_ps = popped.done_ps;
    record_drift(sample);
  }
  if (completion) *completion = popped;
  return true;
}

bool gids_hybrid_storage_service_t::predict_completion(
    uint64_t id, gids_storage_completion_t *completion) const {
  return m_primary->predict_completion(id, completion);
}

void gids_hybrid_storage_service_t::dma_credit(uint64_t id,
                                              uint64_t bytes_accepted) {
  m_primary->dma_credit(id, bytes_accepted);
  m_reference->dma_credit(id, bytes_accepted);
}

void gids_hybrid_storage_service_t::append_stats(std::string *out) const {
  if (!out) return;
  m_primary->append_stats(out);
  *out += std::string(" hybrid_primary=") + m_primary->name();
  *out += std::string(" hybrid_reference=") + m_reference->name();
  *out += u64_token("hybrid_sample_every", m_sample_every);
  *out += u64_token("hybrid_instructions_seen", m_instructions_seen);
  *out += u64_token("hybrid_instructions_sampled", m_instructions_sampled);
  *out += u64_token("hybrid_sampled", m_sampled);
  *out += u64_token("hybrid_reference_refused", m_reference_refused);
  *out += u64_token("hybrid_reference_completed", m_reference_completed);
  *out += u64_token("hybrid_drift_resolved", m_drift_resolved);
  *out += u64_token("hybrid_reference_pending", m_samples.size());
  *out += i64_token("hybrid_drift_ps_sum", m_drift_ps_sum);
  *out += i64_token("hybrid_drift_abs_ps_sum", m_drift_abs_ps_sum);
  *out += i64_token("hybrid_max_drift_ps", m_max_drift_ps);
  std::string reference;
  m_reference->append_stats(&reference);
  // Prefix the reference's tokens so they cannot collide with the primary's.
  size_t position = 0;
  while ((position = reference.find(' ', position)) != std::string::npos) {
    reference.insert(position + 1, "reference_");
    position += 1 + strlen("reference_");
  }
  *out += reference;
}

}  // namespace gids
