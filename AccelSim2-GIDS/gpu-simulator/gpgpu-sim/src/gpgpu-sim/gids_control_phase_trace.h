#ifndef GIDS_CONTROL_PHASE_TRACE_H
#define GIDS_CONTROL_PHASE_TRACE_H

// Observational only: never use this helper's state to choose modeled timing.
// One process-wide sink covers all partitions without pointer-valued identities.
// Legacy full traces flush every edge. Compact traces aggregate control edges
// and buffer entity summaries; explicit snapshots flush a parseable prefix.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

class gids_control_phase_trace_t {
 public:
  typedef unsigned long long counter_t;
  static gids_control_phase_trace_t &instance() {
    static gids_control_phase_trace_t sink;
    return sink;
  }

  bool enabled() const { return file_ != NULL; }

  // related_id is meaningful only with the explicit relation in stage. Zero
  // means no supplied relation, not an inferred FIFO/one-parent association.
  void record(const char *domain, counter_t id, const char *stage,
              counter_t cycle, unsigned partition = 0,
              counter_t related_id = 0, counter_t address = 0,
              counter_t detail = 0, bool terminal = false,
              bool diagnostic = false,
              counter_t observation_cycle = ~0ULL) {
    if (!file_) return;
    ++observed_;
    if (observation_cycle == ~0ULL) observation_cycle = cycle;
    last_cycle_ = observation_cycle;
    if (compact_) {
      compact_->record(domain, id, stage, cycle, partition, related_id,
                       address, detail, terminal, diagnostic,
                       observation_cycle);
      return;
    }
    if (!safe_label(domain) || !safe_label(stage)) {
      ++invalid_;
      return;
    }
    const entity_t key(partition, std::string(domain), id);
    // Sample entities, not individual edges. All selected lifecycle edges are
    // eligible until the cap; ID numbering starts at either zero or one.
    if (id % sample_every_ != 0) {
      ++sampled_out_;
      return;
    }
    if (records_ >= max_records_) {
      ++dropped_cap_;
      if (terminal) pending_.erase(key);
      return;
    }
    if (terminal)
      pending_.erase(key);
    else
      pending_.insert(key);
    ++records_;
    const int result = std::fprintf(
        file_,
        "{\"type\":\"event\",\"seq\":%llu,\"domain\":\"%s\",\"id\":%llu,"
        "\"stage\":\"%s\",\"cycle\":%llu,\"observation_cycle\":%llu,\"partition\":%u,"
        "\"related_id\":%llu,\"address\":%llu,\"detail\":%llu,"
        "\"terminal\":%s,\"diagnostic\":%s}\n",
        records_, domain, id, stage, cycle, observation_cycle, partition, related_id, address,
        detail, terminal ? "true" : "false", diagnostic ? "true" : "false");
    flush_checked(result);
  }

  void snapshot(counter_t cycle) {
    if (!file_) return;
    last_cycle_ = cycle;
    write_status("snapshot");
  }

  ~gids_control_phase_trace_t() {
    if (file_) {
      write_status("footer");
      std::fclose(file_);
    }
    delete compact_;
  }

 private:
  // Compact control observation has no per-event identity map, allocation,
  // JSON formatting, or fflush. Fixed stage/kind counts are aggregate evidence,
  // not a claim about individual event ordering or whole-event equivalence.
  struct compact_state_t {
    enum { CONTROL_STAGES = 12, CONTROL_KINDS = 31, ENTITY_STAGES = 17 };
    enum { FOOTER_RESERVE = 32768, BUFFER_BYTES = 1048576, MAX_LINKS = 16 };
    typedef std::tuple<unsigned, unsigned, counter_t> key_t;
    struct link_t {
      unsigned stage;
      counter_t related_id, detail;
    };
    struct entity_state_t {
      counter_t address, observed_edges;
      counter_t counts[ENTITY_STAGES], cycles[ENTITY_STAGES];
      counter_t observations[ENTITY_STAGES], details[ENTITY_STAGES];
      std::vector<link_t> links;
      explicit entity_state_t(counter_t addr = 0)
          : address(addr), observed_edges(0) {
        std::memset(counts, 0, sizeof(counts));
        std::memset(cycles, 0, sizeof(cycles));
        std::memset(observations, 0, sizeof(observations));
        std::memset(details, 0, sizeof(details));
      }
    };

    gids_control_phase_trace_t *owner;
    counter_t max_bytes, max_active, output_bytes, active_peak;
    counter_t dropped_active, dropped_links, dropped_records, dropped_bytes;
    counter_t snapshots_suppressed, lifecycle_errors;
    counter_t domain_observed[3], domain_started[3], domain_terminal[3];
    counter_t pending[3], control_stages[CONTROL_STAGES];
    counter_t control_kinds[CONTROL_STAGES][CONTROL_KINDS];
    bool active_admission_closed;
    std::map<key_t, entity_state_t> active;
    std::vector<char> buffer;

    static const char *const *control_names() {
      static const char *const names[CONTROL_STAGES] = {
          "created", "link_parent", "link_io_token", "admitted",
          "atomic_contention_begin", "atomic_acquire", "first_issue",
          "atomic_read_response", "atomic_write_issue", "atomic_release",
          "complete", "retire"};
      return names;
    }
    static const char *const *entity_names() {
      static const char *const names[ENTITY_STAGES] = {
          "admission", "complete", "created", "link_poll_owner", "link_parent",
          "submission", "storage_ready", "dma_visible", "cq_visible", "poll",
          "position_lock", "contiguous_head", "sqhd", "cid_release_control",
          "cq_resource_release", "cid_release", "resources_released_without_cid"};
      return names;
    }
    static int control_stage(const char *stage) {
      if (!stage || !*stage) return -1;
      // At most a few fixed comparisons, rather than label walking, string
      // construction and tree lookup for every frequently repeated CQ poll.
      switch (*stage) {
        case 'c':
          if (std::strcmp(stage, "created") == 0) return 0;
          if (std::strcmp(stage, "complete") == 0) return 10;
          break;
        case 'l':
          if (std::strcmp(stage, "link_parent") == 0) return 1;
          if (std::strcmp(stage, "link_io_token") == 0) return 2;
          break;
        case 'a':
          if (std::strcmp(stage, "admitted") == 0) return 3;
          if (std::strcmp(stage, "atomic_contention_begin") == 0) return 4;
          if (std::strcmp(stage, "atomic_acquire") == 0) return 5;
          if (std::strcmp(stage, "atomic_read_response") == 0) return 7;
          if (std::strcmp(stage, "atomic_write_issue") == 0) return 8;
          if (std::strcmp(stage, "atomic_release") == 0) return 9;
          break;
        case 'f':
          if (std::strcmp(stage, "first_issue") == 0) return 6;
          break;
        case 'r':
          if (std::strcmp(stage, "retire") == 0) return 11;
          break;
      }
      return -1;
    }
    static int entity_stage(const char *stage) {
      if (!stage) return -1;
      for (int i = 0; i < ENTITY_STAGES; ++i)
        if (std::strcmp(stage, entity_names()[i]) == 0) return i;
      return -1;
    }
    static void names_json(std::ostringstream &out, const char *const *names,
                           unsigned count) {
      out << '[';
      for (unsigned i = 0; i < count; ++i) {
        if (i) out << ',';
        out << '"' << names[i] << '"';
      }
      out << ']';
    }
    static void counts_json(std::ostringstream &out, const counter_t *values,
                            unsigned count) {
      out << '[';
      for (unsigned i = 0; i < count; ++i) {
        if (i) out << ',';
        out << values[i];
      }
      out << ']';
    }
    static void singleton_json(std::ostringstream &out, const counter_t *values,
                               const counter_t *counts) {
      out << '[';
      for (unsigned i = 0; i < ENTITY_STAGES; ++i) {
        if (i) out << ',';
        if (counts[i] == 1) out << values[i];
        else out << "null";
      }
      out << ']';
    }
    compact_state_t(gids_control_phase_trace_t *sink, counter_t byte_limit,
                    counter_t active_limit)
        : owner(sink), max_bytes(byte_limit), max_active(active_limit),
          output_bytes(0), active_peak(0), dropped_active(0), dropped_links(0),
          dropped_records(0), dropped_bytes(0), snapshots_suppressed(0),
          lifecycle_errors(0), active_admission_closed(false),
          buffer(BUFFER_BYTES) {
      std::memset(domain_observed, 0, sizeof(domain_observed));
      std::memset(domain_started, 0, sizeof(domain_started));
      std::memset(domain_terminal, 0, sizeof(domain_terminal));
      std::memset(pending, 0, sizeof(pending));
      std::memset(control_stages, 0, sizeof(control_stages));
      std::memset(control_kinds, 0, sizeof(control_kinds));
      if (std::setvbuf(owner->file_, &buffer[0], _IOFBF, buffer.size()) != 0)
        ++owner->write_errors_;
    }
    void emit(const std::string &line) {
      const size_t count = std::fwrite(line.data(), 1, line.size(), owner->file_);
      output_bytes += count;
      if (count != line.size()) ++owner->write_errors_;
    }
    void flush() {
      if (std::fflush(owner->file_) != 0) ++owner->write_errors_;
    }
    bool payload_fits(size_t bytes) const {
      return output_bytes <= max_bytes - FOOTER_RESERVE &&
             bytes <= max_bytes - FOOTER_RESERVE - output_bytes;
    }
    void header() {
      std::ostringstream out;
      out << "{\"type\":\"header\",\"schema_version\":2,\"mode\":\"compact\","
             "\"clock\":\"gpu_core_cycle\","
             "\"ordering\":\"entity_terminal_observation_order\","
             "\"full_event_equivalence\":false,\"sample_every\":1,\"max_records\":"
          << owner->max_records_ << ",\"max_bytes\":" << max_bytes
          << ",\"max_active_entities\":" << max_active
          << ",\"control_stage_names\":";
      names_json(out, control_names(), CONTROL_STAGES);
      out << ",\"control_kind_count\":" << CONTROL_KINDS
          << ",\"entity_stage_names\":";
      names_json(out, entity_names(), ENTITY_STAGES);
      out << "}\n";
      emit(out.str());
      flush();
    }
    void record(const char *domain, counter_t id, const char *stage,
                counter_t cycle, unsigned partition, counter_t related_id,
                counter_t address, counter_t detail, bool terminal,
                bool diagnostic, counter_t observation_cycle) {
      if (!domain || diagnostic) {
        ++owner->invalid_;
        return;
      }
      if (std::strcmp(domain, "control") == 0) {
        const int index = control_stage(stage);
        if (index < 0 || detail >= CONTROL_KINDS) {
          ++owner->invalid_;
          return;
        }
        ++domain_observed[0];
        ++control_stages[index];
        ++control_kinds[index][detail];
        if (index == 0) {
          ++domain_started[0];
          ++pending[0];
        }
        if ((index == 11) != terminal) ++lifecycle_errors;
        if (terminal) {
          ++domain_terminal[0];
          if (pending[0]) --pending[0];
          else ++lifecycle_errors;
        }
        return;
      }
      const unsigned which = std::strcmp(domain, "request") == 0 ? 1 :
                             std::strcmp(domain, "io_token") == 0 ? 2 : 0;
      const int index = entity_stage(stage);
      if (which == 0 || index < 0) {
        ++owner->invalid_;
        return;
      }
      ++domain_observed[which];
      if ((which == 1 && index == 0) || (which == 2 && index == 2))
        ++domain_started[which];
      const bool expected_terminal = which == 1 ? index == 1 :
                                     index == 15 || index == 16;
      if (expected_terminal != terminal) ++lifecycle_errors;
      if (terminal) ++domain_terminal[which];
      const key_t key(partition, which, id);
      typename std::map<key_t, entity_state_t>::iterator found = active.find(key);
      if (found == active.end()) {
        if (active_admission_closed || active.size() >= max_active) {
          // Once an active-state cap is hit, do not admit a suffix of an
          // omitted entity after space becomes free. Existing entities drain.
          active_admission_closed = true;
          ++dropped_active;
          return;
        }
        found = active.insert(std::make_pair(key, entity_state_t(address))).first;
        ++pending[which];
        if (active.size() > active_peak) active_peak = active.size();
      }
      entity_state_t &entity = found->second;
      if (entity.address != address) ++lifecycle_errors;
      ++entity.observed_edges;
      if (entity.counts[index]++ == 0) {
        entity.cycles[index] = cycle;
        entity.observations[index] = observation_cycle;
        entity.details[index] = detail;
      }
      if (index == 3 || index == 4) {
        if (entity.links.size() < MAX_LINKS) {
          const link_t link = {static_cast<unsigned>(index), related_id, detail};
          entity.links.push_back(link);
        } else {
          ++dropped_links;
        }
      }
      if (!terminal) return;
      write_entity(key, entity, index);
      active.erase(found);
      --pending[which];
    }
    void write_entity(const key_t &key, const entity_state_t &entity,
                      unsigned terminal_stage) {
      if (owner->records_ >= owner->max_records_) {
        ++dropped_records;
        return;
      }
      std::ostringstream out;
      out << "{\"type\":\"entity_summary\",\"seq\":" << owner->records_ + 1
          << ",\"domain\":\"" << (std::get<1>(key) == 1 ? "request" : "io_token")
          << "\",\"id\":" << std::get<2>(key)
          << ",\"partition\":" << std::get<0>(key)
          << ",\"address\":" << entity.address
          << ",\"terminal_stage\":\"" << entity_names()[terminal_stage]
          << "\",\"observed_edges\":" << entity.observed_edges
          << ",\"stage_counts\":";
      counts_json(out, entity.counts, ENTITY_STAGES);
      out << ",\"stage_cycles\":";
      singleton_json(out, entity.cycles, entity.counts);
      out << ",\"stage_observation_cycles\":";
      singleton_json(out, entity.observations, entity.counts);
      out << ",\"stage_details\":";
      singleton_json(out, entity.details, entity.counts);
      out << ",\"links\":[";
      for (size_t i = 0; i < entity.links.size(); ++i) {
        if (i) out << ',';
        out << "{\"stage\":\"" << entity_names()[entity.links[i].stage]
            << "\",\"related_id\":" << entity.links[i].related_id
            << ",\"detail\":" << entity.links[i].detail << '}';
      }
      out << "]}\n";
      const std::string line = out.str();
      if (!payload_fits(line.size())) {
        ++dropped_bytes;
        return;
      }
      emit(line);
      ++owner->records_;
    }
    void status(const char *type) {
      std::ostringstream out;
      out << "{\"type\":\"" << type << "\",\"cycle\":" << owner->last_cycle_
          << ",\"observed\":" << owner->observed_
          << ",\"records\":" << owner->records_
          << ",\"output_bytes_before_status\":" << output_bytes
          << ",\"invalid\":" << owner->invalid_
          << ",\"write_errors\":" << owner->write_errors_
          << ",\"lifecycle_errors\":" << lifecycle_errors
          << ",\"domain_observed\":";
      counts_json(out, domain_observed, 3);
      out << ",\"domain_started\":";
      counts_json(out, domain_started, 3);
      out << ",\"domain_terminal\":";
      counts_json(out, domain_terminal, 3);
      out << ",\"control_stage_counts\":";
      counts_json(out, control_stages, CONTROL_STAGES);
      out << ",\"control_stage_kind_counts\":[";
      for (unsigned i = 0; i < CONTROL_STAGES; ++i) {
        if (i) out << ',';
        counts_json(out, control_kinds[i], CONTROL_KINDS);
      }
      out << "],\"pending\":";
      counts_json(out, pending, 3);
      out << ",\"active_peak\":" << active_peak
          << ",\"dropped_active_observations\":" << dropped_active
          << ",\"dropped_links\":" << dropped_links
          << ",\"dropped_record_cap\":" << dropped_records
          << ",\"dropped_byte_cap\":" << dropped_bytes
          << ",\"snapshots_suppressed\":" << snapshots_suppressed << "}\n";
      const std::string line = out.str();
      const bool footer = std::strcmp(type, "footer") == 0;
      if (!footer && !payload_fits(line.size())) {
        ++snapshots_suppressed;
        flush();
        return;
      }
      if (line.size() > FOOTER_RESERVE ||
          output_bytes > max_bytes || line.size() > max_bytes - output_bytes) {
        ++owner->write_errors_;
        flush();
        return;
      }
      emit(line);
      flush();
    }
  };

  typedef std::tuple<unsigned, std::string, counter_t> entity_t;
  gids_control_phase_trace_t()
      : file_(NULL), sample_every_(1), max_records_(1000000), observed_(0),
        records_(0), sampled_out_(0), dropped_cap_(0), invalid_(0),
        write_errors_(0), last_cycle_(0), compact_(NULL) {
    const char *path = std::getenv("GIDS_CONTROL_TRACE_FILE");
    if (!path || !*path) return;
    const char *mode = std::getenv("GIDS_CONTROL_TRACE_MODE");
    const bool compact = mode && std::strcmp(mode, "compact") == 0;
    if (mode && !compact && std::strcmp(mode, "full") != 0) {
      std::fprintf(stderr, "GIDS control trace: unsupported trace mode\n");
      return;
    }
    if (!read_positive("GIDS_CONTROL_TRACE_SAMPLE_EVERY", &sample_every_) ||
        !read_positive("GIDS_CONTROL_TRACE_MAX_RECORDS", &max_records_)) {
      std::fprintf(stderr, "GIDS control trace: invalid positive integer setting\n");
      return;
    }
    counter_t byte_limit = 67108864, active_limit = 65536;
    if (compact &&
        (sample_every_ != 1 ||
         !read_positive("GIDS_CONTROL_TRACE_MAX_BYTES", &byte_limit) ||
         !read_positive("GIDS_CONTROL_TRACE_MAX_ACTIVE_ENTITIES", &active_limit) ||
         byte_limit < 65536 || active_limit > 1048576)) {
      std::fprintf(stderr, "GIDS compact trace: sampling must be 1, byte cap >= 65536, active cap in 1..1048576\n");
      return;
    }
    // The simulator is built on Linux. C11's exclusive-open mode prevents
    // accidental reuse of another run's evidence (including symlink targets).
    file_ = std::fopen(path, "wx");
    if (!file_) {
      std::fprintf(stderr, "GIDS control trace: cannot exclusively create %s: %s\n",
                   path, std::strerror(errno));
      return;
    }
    if (compact) {
      compact_ = new compact_state_t(this, byte_limit, active_limit);
      compact_->header();
      return;
    }
    const int result = std::fprintf(
        file_,
        "{\"type\":\"header\",\"schema_version\":1,"
        "\"clock\":\"gpu_core_cycle\",\"ordering\":\"observation_sequence\","
        "\"sample_every\":%llu,\"max_records\":%llu,"
        "\"request_spine\":\"only_explicitly_observed_links\","
        "\"pending_scope\":\"selected_entities_with_recorded_nonterminal_edges\"}\n",
        sample_every_, max_records_);
    flush_checked(result);
  }

  gids_control_phase_trace_t(const gids_control_phase_trace_t &);
  gids_control_phase_trace_t &operator=(const gids_control_phase_trace_t &);

  static bool safe_label(const char *s) {
    if (!s || !*s) return false;
    for (const char *p = s; *p; ++p) {
      if (!((*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9') ||
            *p == '_')) return false;
      if (p - s >= 95) return false;
    }
    return true;
  }

  static bool read_positive(const char *name, counter_t *value) {
    const char *raw = std::getenv(name);
    if (!raw) return true;
    if (!*raw) return false;
    for (const char *p = raw; *p; ++p)
      if (*p < '0' || *p > '9') return false;
    errno = 0;
    char *end = NULL;
    const counter_t parsed = std::strtoull(raw, &end, 10);
    if (errno == ERANGE || !end || *end || parsed == 0) return false;
    *value = parsed;
    return true;
  }

  void flush_checked(int result) {
    if (result < 0 || std::fflush(file_) != 0) ++write_errors_;
  }

  void write_status(const char *type) {
    if (compact_) {
      compact_->status(type);
      return;
    }
    const int result = std::fprintf(
        file_,
        "{\"type\":\"%s\",\"cycle\":%llu,\"observed\":%llu,"
        "\"records\":%llu,\"sampled_out\":%llu,\"dropped_cap\":%llu,"
        "\"invalid\":%llu,\"write_errors\":%llu,\"pending\":%llu}\n",
        type, last_cycle_, observed_, records_, sampled_out_, dropped_cap_,
        invalid_, write_errors_, static_cast<counter_t>(pending_.size()));
    flush_checked(result);
  }

  std::FILE *file_;
  counter_t sample_every_, max_records_, observed_, records_, sampled_out_;
  counter_t dropped_cap_, invalid_, write_errors_, last_cycle_;
  std::set<entity_t> pending_;
  compact_state_t *compact_;
};

#endif  // GIDS_CONTROL_PHASE_TRACE_H
