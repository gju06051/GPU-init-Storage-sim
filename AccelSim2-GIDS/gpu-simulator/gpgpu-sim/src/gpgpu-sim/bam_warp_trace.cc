#include "bam_warp_trace.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "../../libcuda/gpgpu_context.h"
#include "../cuda-sim/ptx_ir.h"

namespace bam_warp_trace {
namespace {
const char *const directory = std::getenv("GIDS_BAM_REQUEST_TRACE_DIR");
typedef std::vector<std::string> Labels;
typedef std::tuple<unsigned, unsigned, unsigned> Register;

void fail(const std::string &message) {
  fprintf(stderr, "BaM warp request trace: %s\n", message.c_str());
  std::abort();
}

struct Issued {
  std::string fields;
  std::string lanes;
  unsigned remaining = 0;
};

struct Trace {
  std::map<std::pair<std::string, unsigned>, Labels> points;
  std::unordered_map<address_type, Labels> pc_labels;
  std::unordered_map<unsigned, Issued> loads;
  std::map<Register, unsigned> destinations;
  std::ofstream events;

  Trace() {
    const std::string prefix = std::string(directory) + "/";
    std::ifstream map(prefix + "warp_points.tsv");
    std::string line;
    if (!std::getline(map, line) || line != "ptx_file\tptx_line\tevent")
      fail("missing or invalid header in " + prefix + "warp_points.tsv");
    while (std::getline(map, line)) {
      if (line.empty() || line[0] == '#') continue;
      const size_t first = line.find('\t');
      const size_t second = line.find('\t', first + 1);
      if (first == std::string::npos || second == std::string::npos)
        fail("expected PTX filename, line and event: " + line);
      const std::string file = line.substr(0, first);
      const std::string number = line.substr(first + 1, second - first - 1);
      const std::string label = line.substr(second + 1);
      char *end = NULL;
      errno = 0;
      const unsigned long n = std::strtoul(number.c_str(), &end, 10);
      if (file.empty() || file.find('/') != std::string::npos ||
          number.empty() || !n || errno || *end || n > UINT_MAX ||
          label.empty() || label == "payload_ready" ||
          label.find_first_of("\t\r") != std::string::npos)
        fail("invalid trace point: " + line);
      Labels &labels = points[{file, static_cast<unsigned>(n)}];
      if (std::find(labels.begin(), labels.end(), label) != labels.end())
        fail("duplicate trace point: " + line);
      labels.push_back(label);
    }
    if (points.empty()) fail("no trace points specified");
    events.open(prefix + "warp_events.tsv");
    if (!events) fail("could not create " + prefix + "warp_events.tsv");
    events << "cycle\tkernel_uid\tkernel\tsm\twarp\tdynamic_warp\tinst_uid\tpc\t"
              "event\tlane_mask\tlane_addresses\n";
  }

  const Labels &labels(gpgpu_context &context, address_type pc) {
    auto inserted = pc_labels.emplace(pc, Labels());
    if (inserted.second) {
      const ptx_instruction *insn = context.pc_to_instruction(pc);
      if (insn) {
        const std::string file = insn->source_file();
        const std::string base = file.substr(file.find_last_of('/') + 1);
        const auto match = points.find({base, insn->source_line()});
        if (match != points.end()) inserted.first->second = match->second;
      }
    }
    return inserted.first->second;
  }

  void emit(unsigned long long cycle, const Issued &row,
            const std::string &event) {
    events << cycle << '\t' << row.fields << '\t' << event << '\t'
           << row.lanes << '\n';
    if (!events) fail("could not write warp_events.tsv");
  }
};

Trace &trace() {
  static Trace value;
  return value;
}
}  // namespace

const bool enabled = directory && *directory;

void issue(gpgpu_context &context, const warp_inst_t &inst,
           const kernel_info_t &kernel, unsigned sm, unsigned long long cycle) {
  Trace &t = trace();
  const Labels &labels = t.labels(context, inst.pc);
  const active_mask_t &mask = inst.get_active_mask();
  if (labels.empty() || mask.none()) return;

  std::ostringstream fields, lanes;
  fields << kernel.get_uid() << '\t' << kernel.name() << '\t' << sm << '\t'
         << inst.warp_id() << '\t' << inst.dynamic_warp_id() << '\t'
         << inst.get_uid() << '\t' << inst.pc;
  lanes << "0x" << std::hex << mask.to_ullong() << '\t';
  bool first = true;
  if (inst.is_load() || inst.is_store() || inst.isatomic()) {
    for (unsigned lane = 0; lane != mask.size(); ++lane) {
      if (!mask[lane] || !inst.has_addr(lane)) continue;
      if (!first) lanes << ',';
      lanes << std::dec << lane << ":0x" << std::hex << inst.get_addr(lane);
      first = false;
    }
  }
  Issued row;
  row.fields = fields.str();
  row.lanes = lanes.str();
  for (const auto &label : labels) {
    t.emit(cycle, row, label);
    if (label != "payload") continue;
    if (!inst.is_load() || inst.isatomic() || inst.space.get_type() != global_space)
      fail("payload marker must select a global data load");
    // A split warp load can generate several requests. GPGPU-Sim releases
    // each destination register only after its last pending write completes.
    for (unsigned r = 0; r < MAX_OUTPUT_VALUES; ++r) {
      if (inst.out[r] <= 0) continue;
      if (!t.destinations.emplace(Register(sm, inst.warp_id(), inst.out[r]),
                                  inst.get_uid()).second)
        fail("overlapping payloads for a reserved destination register");
      ++row.remaining;
    }
    if (!row.remaining || !t.loads.emplace(inst.get_uid(), row).second)
      fail("payload must have a unique dynamic ID and a live register result");
  }
}

void release(unsigned sm, unsigned warp, unsigned reg, unsigned long long cycle) {
  Trace &t = trace();
  const auto dest = t.destinations.find(Register(sm, warp, reg));
  if (dest == t.destinations.end()) return;
  auto load = t.loads.find(dest->second);
  t.destinations.erase(dest);
  if (--load->second.remaining == 0) {
    t.emit(cycle, load->second, "payload_ready");
    t.loads.erase(load);
  }
}
}  // namespace bam_warp_trace
