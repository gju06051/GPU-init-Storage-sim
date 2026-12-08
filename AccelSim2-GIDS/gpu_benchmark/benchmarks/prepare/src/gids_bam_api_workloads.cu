// Deterministic, algorithm-equivalent BaM workload proxies, not the unmodified
// BaM binaries or paper datasets. Storage is read-only; all mutable state stays
// in native CUDA memory. Host uploads establish functional data, not SSD I/O.
#include <cuda_runtime.h>
#include <gids/storage.hpp>
#include "gids_bam_api_capacity.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <set>
#include <string>
#include <vector>

typedef std::uint64_t word;
static const unsigned unreachable = 0x3fffffffU;

static void checked(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "gids_bam_api_workloads: %s: cuda_status=%d (%s)\n", operation,
                 static_cast<int>(status), cudaGetErrorString(status));
    std::exit(2);
  }
}

static void invalid(const std::string &reason) {
  std::fprintf(stderr, "gids_bam_api_workloads: %s\n", reason.c_str());
  std::exit(2);
}

static word number(const char *text, const char *option) {
  if (!text[0] || std::strspn(text, "0123456789") != std::strlen(text))
    invalid(std::string(option) + " requires an unsigned decimal integer");
  errno = 0;
  char *end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (errno == ERANGE || !end || *end)
    invalid(std::string(option) + " is out of range");
  return static_cast<word>(value);
}

struct Options {
  std::string workload = "vector_add";
  std::string placement = "mixed";
  std::string storage_csv;
  unsigned elements = 128;
  unsigned vertices = 32;
  unsigned degree = 4;
  unsigned iterations = 0;
  word seed = 1;
  bool explicit_arrays = false;
  gids_bam_capacity::Budget budget;
};

static Options options(int argc, char **argv) {
  Options result;
  bool have_placement = false;
  unsigned budget_fields = 0;
  std::set<std::string> seen;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--help") {
      std::puts("Usage: gids_bam_api_workloads --workload vector_add|sequential_read|random_read|bfs|cc\n"
                "  [--placement memory|storage|mixed|reverse_mixed | --storage-arrays CSV|none]\n"
                "  [--elements N] [--vertices N] [--degree N] [--iterations N] [--seed N]\n"
                "  [--hbm-budget-bytes N --cache-bytes N --reserved-hbm-bytes N]\n"
                "Immutable names: values_a,values_b; values; values,indices; row_offsets,col_indices.\n"
                "Mixed puts values_a/values/col_indices in storage; reverse_mixed selects the rest.\n"
                "Graph degree is per-vertex fanout before undirected expansion and deduplication.\n"
                "Graph iterations is a convergence cap (default vertices); otherwise repeats (default 1).\n"
                "All mutable outputs/state remain native. Graphs have two disconnected components.\n"
                "HBM flags are all-or-none; reserve may be zero. Cache must match the simulator.\n"
                "Admission is a frontend requested-byte check, not global cudaMalloc capacity enforcement.");
      std::exit(0);
    }
    if (!seen.insert(key).second) invalid("duplicate option: " + key);
    if (i + 1 == argc) invalid("missing value for " + key);
    const char *value = argv[++i];
    if (key == "--workload") result.workload = value;
    else if (key == "--placement") { result.placement = value; have_placement = true; }
    else if (key == "--storage-arrays") { result.storage_csv = value; result.explicit_arrays = true; }
    else if (key == "--seed") result.seed = number(value, key.c_str());
    else if (key == "--hbm-budget-bytes" || key == "--cache-bytes" || key == "--reserved-hbm-bytes") {
      const word parsed = number(value, key.c_str());
      if (key == "--hbm-budget-bytes") { result.budget.hbm_bytes = parsed; budget_fields |= 1; }
      else if (key == "--cache-bytes") { result.budget.cache_bytes = parsed; budget_fields |= 2; }
      else { result.budget.reserved_bytes = parsed; budget_fields |= 4; }
    }
    else if (key == "--elements" || key == "--vertices" || key == "--degree" || key == "--iterations") {
      const word parsed = number(value, key.c_str());
      if (!parsed || parsed > std::numeric_limits<unsigned>::max())
        invalid(key + " must be in [1, UINT_MAX]");
      if (key == "--elements") result.elements = static_cast<unsigned>(parsed);
      else if (key == "--vertices") result.vertices = static_cast<unsigned>(parsed);
      else if (key == "--degree") result.degree = static_cast<unsigned>(parsed);
      else result.iterations = static_cast<unsigned>(parsed);
    } else invalid("unknown option: " + key);
  }
  if (result.explicit_arrays && have_placement)
    invalid("--storage-arrays and --placement are mutually exclusive");
  if (budget_fields && budget_fields != 7)
    invalid("--hbm-budget-bytes, --cache-bytes and --reserved-hbm-bytes must be supplied together");
  result.budget.configured = budget_fields == 7;
  if (result.budget.configured && (!result.budget.hbm_bytes || !result.budget.cache_bytes))
    invalid("--hbm-budget-bytes and --cache-bytes must be positive");
  if (result.workload != "vector_add" && result.workload != "sequential_read" &&
      result.workload != "random_read" && result.workload != "bfs" && result.workload != "cc")
    invalid("unsupported workload: " + result.workload);
  if (result.placement != "memory" && result.placement != "storage" &&
      result.placement != "mixed" && result.placement != "reverse_mixed")
    invalid("unsupported placement: " + result.placement);
  // Explicit resource limits keep malformed CLI values from exhausting the host
  // or overflowing CUDA grid, byte-size, CSR, or logical-read arithmetic.
  if (result.elements > (1U << 24) || result.vertices < 4 || result.vertices > (1U << 20) ||
      result.degree > 64 || word(result.vertices) * result.degree > (1U << 24) ||
      result.iterations > (1U << 20))
    invalid("limits: elements<=2^24, 4<=vertices<=2^20, degree<=64, vertices*degree<=2^24, iterations<=2^20");
  if (result.explicit_arrays) result.placement = "custom";
  return result;
}

static std::set<std::string> select_storage(const Options &opt,
                                           const std::vector<std::string> &inputs,
                                           const std::string &primary) {
  std::set<std::string> selected;
  if (opt.explicit_arrays) {
    if (opt.storage_csv.empty() || opt.storage_csv == "none") return selected;
    std::size_t begin = 0;
    while (begin <= opt.storage_csv.size()) {
      const std::size_t end = opt.storage_csv.find(',', begin);
      const std::string name = opt.storage_csv.substr(begin, end == std::string::npos ? end : end - begin);
      if (std::find(inputs.begin(), inputs.end(), name) == inputs.end())
        invalid("unknown or mutable storage array: " + name);
      if (!selected.insert(name).second) invalid("duplicate storage array: " + name);
      if (end == std::string::npos) break;
      begin = end + 1;
    }
  } else {
    for (const std::string &name : inputs)
      if (opt.placement == "storage" || (opt.placement == "mixed" && name == primary) ||
          (opt.placement == "reverse_mixed" && name != primary)) selected.insert(name);
  }
  return selected;
}

template <typename T> struct ReadView {
  const T *native;
  gids::storage_view<T> storage;
  unsigned in_storage;
  __device__ __forceinline__ T read(std::size_t index) const {
    return in_storage ? storage.read(index) : native[index];
  }
};

template <typename T> struct ReadArray {
  T *native = nullptr;
  gids::storage_array<T> storage;
  bool in_storage = false;
  void allocate(const std::vector<T> &host, bool selected) {
    in_storage = selected;
    if (selected) {
      checked(storage.allocate(host.size()), "storage.allocate");
      checked(storage.upload(host.data(), host.size()), "storage.upload (functional setup)");
    } else {
      checked(cudaMalloc(reinterpret_cast<void **>(&native), host.size() * sizeof(T)), "native input allocation");
      checked(cudaMemcpy(native, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "native input upload");
    }
  }
  ReadView<T> view() const {
    ReadView<T> result = {native, storage.view(), in_storage ? 1U : 0U};
    return result;
  }
  void release() {
    if (in_storage) checked(storage.release(), "storage.release");
    else if (native) checked(cudaFree(native), "native input free");
    native = nullptr;
  }
};

__global__ void vector_add(ReadView<word> a, ReadView<word> b, word *output, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) output[i] = a.read(i) + b.read(i);
}

__global__ void sequential_read(ReadView<word> values, word *output, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) output[i] = values.read(i);
}

__global__ void random_read(ReadView<word> values, ReadView<word> indices,
                            word *output, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) output[i] = values.read(indices.read(i));
}

// Pull updates use a stable previous state and write each next-state location
// once. This is a deterministic synchronous BFS/min-label CC proxy, not BaM's
// warp-centric frontier implementation or a storage-write/atomic benchmark.
__global__ void graph_relax(ReadView<word> rows, ReadView<word> columns,
                            const unsigned *previous, unsigned *next,
                            unsigned vertices, unsigned connected_components) {
  const unsigned vertex = blockIdx.x * blockDim.x + threadIdx.x;
  if (vertex >= vertices) return;
  unsigned best = previous[vertex];
  const word begin = rows.read(vertex);
  const word end = rows.read(vertex + 1);
  for (word edge = begin; edge < end; ++edge) {
    const unsigned neighbor = static_cast<unsigned>(columns.read(edge));
    unsigned candidate = previous[neighbor];
    if (!connected_components && candidate != unreachable) ++candidate;
    if (candidate < best) best = candidate;
  }
  next[vertex] = best;
}

static word random_next(word &state) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}

static word hash_word(word hash, word value) {
  for (unsigned byte = 0; byte < 8; ++byte) {
    hash ^= (value >> (byte * 8)) & 255;
    hash *= 1099511628211ULL;
  }
  return hash;
}

template <typename T> static word hash_vector(const std::vector<T> &values) {
  word hash = 14695981039346656037ULL;
  for (T value : values) hash = hash_word(hash, static_cast<word>(value));
  return hash;
}

struct Graph {
  std::vector<word> rows;
  std::vector<word> columns;
  word hash;
};

static Graph make_graph(const Options &opt) {
  std::vector<std::vector<unsigned> > adjacency(opt.vertices);
  word rng = opt.seed ? opt.seed : 0x9e3779b97f4a7c15ULL;
  const unsigned split = opt.vertices / 2;
  // Independently shuffled rings guarantee exactly two nonempty, connected
  // components. Seeded fanout adds undirected edges, never cross-component.
  for (unsigned component = 0; component < 2; ++component) {
    const unsigned begin = component ? split : 0;
    const unsigned end = component ? opt.vertices : split;
    const unsigned count = end - begin;
    std::vector<unsigned> order(count);
    for (unsigned i = 0; i < count; ++i) order[i] = begin + i;
    for (unsigned i = count - 1; i > 0; --i)
      std::swap(order[i], order[static_cast<unsigned>(random_next(rng) % (i + 1))]);
    for (unsigned i = 0; i < count; ++i) {
      for (unsigned fanout = 0; fanout < opt.degree; ++fanout) {
        const unsigned target = fanout ? static_cast<unsigned>(random_next(rng) % count) : (i + 1) % count;
        const unsigned a = order[i], b = order[target];
        if (a != b) { adjacency[a].push_back(b); adjacency[b].push_back(a); }
      }
    }
  }
  Graph graph;
  graph.rows.push_back(0);
  for (std::vector<unsigned> &neighbors : adjacency) {
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    for (unsigned neighbor : neighbors) graph.columns.push_back(neighbor);
    graph.rows.push_back(graph.columns.size());
  }
  graph.hash = hash_word(hash_vector(graph.rows), opt.vertices);
  for (word column : graph.columns) graph.hash = hash_word(graph.hash, column);
  return graph;
}

// Independent CPU algorithms: ordinary queue-based BFS and component walks,
// not a replay of the GPU's relaxation updates.
static std::vector<unsigned> graph_oracle(const Graph &graph, unsigned vertices, bool cc) {
  std::vector<unsigned> expected(vertices, unreachable);
  for (unsigned root = 0; root < (cc ? vertices : 1); ++root) {
    if (expected[root] != unreachable) continue;
    std::queue<unsigned> queue;
    expected[root] = cc ? root : 0;
    queue.push(root);
    while (!queue.empty()) {
      const unsigned vertex = queue.front();
      queue.pop();
      for (word edge = graph.rows[vertex]; edge < graph.rows[vertex + 1]; ++edge) {
        const unsigned neighbor = static_cast<unsigned>(graph.columns[edge]);
        if (expected[neighbor] == unreachable) {
          expected[neighbor] = cc ? root : expected[vertex] + 1;
          queue.push(neighbor);
        }
      }
    }
  }
  return expected;
}

static void print_names(const std::vector<std::string> &names) {
  std::printf("[");
  for (std::size_t i = 0; i < names.size(); ++i)
    std::printf("%s\"%s\"", i ? "," : "", names[i].c_str());
  std::printf("]");
}

static word environment_number(const char *name, word fallback) {
  const char *value = std::getenv(name);
  return value ? number(value, name) : fallback;
}

static gids_bam_capacity::Ledger make_capacity_ledger() {
  const word page_size = environment_number("GIDS_CACHE_PAGE_SIZE",
      environment_number("GIDS_PAGE_SIZE", 4096));
  const word cache_size = gids_bam_capacity::effective_cache_bytes(
      environment_number("GIDS_CACHE_CAPACITY_BYTES", 64ULL * 1024 * 1024),
      page_size, environment_number("GIDS_CACHE_PAGES", 0));
  return gids_bam_capacity::Ledger(page_size, cache_size);
}

static void print_capacity(const gids_bam_capacity::Ledger &ledger,
                           const gids_bam_capacity::Budget &budget) {
  std::printf("{\"scope\":\"frontend_requested_allocation_bytes\",\"schema_version\":1,"
              "\"native_bytes_exclude_allocator_padding\":true,"
              "\"global_allocation_enforcement\":false,\"storage_backing_counted_in_hbm\":false,"
              "\"reserved_hbm_bytes_source\":\"%s\",\"arrays\":[",
              budget.configured ? "caller_estimate" : "unconfigured");
  for (std::size_t i = 0; i < ledger.arrays.size(); ++i) {
    const gids_bam_capacity::Array &array = ledger.arrays[i];
    std::printf("%s{\"name\":\"%s\",\"immutable_input\":%s,\"placement\":\"%s\","
                "\"elements\":%llu,\"element_bytes\":%llu,\"logical_bytes\":%llu,"
                "\"native_resident_bytes\":%llu,\"storage_functional_backing_bytes\":%llu,"
                "\"storage_logical_page_rounded_bytes\":%llu,\"storage_page_rounded_bytes\":%llu}",
                i ? "," : "", array.name.c_str(), array.immutable_input ? "true" : "false",
                array.storage ? "storage" : "native",
                static_cast<unsigned long long>(array.elements),
                static_cast<unsigned long long>(array.element_bytes),
                static_cast<unsigned long long>(array.logical_bytes),
                static_cast<unsigned long long>(array.native_resident_bytes),
                static_cast<unsigned long long>(array.storage_functional_backing_bytes),
                static_cast<unsigned long long>(array.storage_logical_page_rounded_bytes),
                static_cast<unsigned long long>(array.storage_page_rounded_bytes));
  }
  std::printf("],\"immutable_input_bytes\":%llu,\"mutable_state_bytes\":%llu,"
              "\"workload_allocation_bytes\":%llu,\"native_resident_bytes\":%llu,"
              "\"storage_logical_bytes\":%llu,\"storage_functional_backing_bytes\":%llu,"
              "\"storage_logical_page_rounded_bytes\":%llu,\"storage_page_rounded_bytes\":%llu,"
              "\"page_bytes\":%llu,\"cache_capacity_bytes\":%llu,\"native_and_cache_bytes\":%llu,"
              "\"storage_footprint_exceeds_cache_capacity\":%s,\"capacity_admission\":\"%s\","
              "\"hbm_budget_bytes\":",
              static_cast<unsigned long long>(ledger.immutable_input_bytes),
              static_cast<unsigned long long>(ledger.mutable_state_bytes),
              static_cast<unsigned long long>(ledger.workload_allocation_bytes),
              static_cast<unsigned long long>(ledger.native_resident_bytes),
              static_cast<unsigned long long>(ledger.storage_logical_bytes),
              static_cast<unsigned long long>(ledger.storage_functional_backing_bytes),
              static_cast<unsigned long long>(ledger.storage_logical_page_rounded_bytes),
              static_cast<unsigned long long>(ledger.storage_page_rounded_bytes),
              static_cast<unsigned long long>(ledger.page_bytes),
              static_cast<unsigned long long>(ledger.cache_capacity_bytes),
              static_cast<unsigned long long>(ledger.native_and_cache_bytes()),
              ledger.storage_page_rounded_bytes > ledger.cache_capacity_bytes ? "true" : "false",
              budget.configured ? "pass" : "unconfigured");
  if (budget.configured) {
    std::printf("%llu,\"reserved_hbm_bytes\":%llu,\"modeled_hbm_required_bytes\":%llu,"
                "\"immutable_input_exceeds_hbm_budget\":%s,\"workload_allocation_exceeds_hbm_budget\":%s}",
                static_cast<unsigned long long>(budget.hbm_bytes),
                static_cast<unsigned long long>(budget.reserved_bytes),
                static_cast<unsigned long long>(ledger.admit(budget)),
                ledger.immutable_input_bytes > budget.hbm_bytes ? "true" : "false",
                ledger.workload_allocation_bytes > budget.hbm_bytes ? "true" : "false");
  } else {
    std::printf("null,\"reserved_hbm_bytes\":null,\"modeled_hbm_required_bytes\":null,"
                "\"immutable_input_exceeds_hbm_budget\":null,\"workload_allocation_exceeds_hbm_budget\":null}");
  }
}

template <typename T> static bool verify(const std::vector<T> &actual,
                                         const std::vector<T> &expected) {
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (actual[i] != expected[i]) {
      if (!mismatches) std::fprintf(stderr,
          "oracle mismatch index=%llu actual=%llu expected=%llu\n",
          static_cast<unsigned long long>(i), static_cast<unsigned long long>(actual[i]),
          static_cast<unsigned long long>(expected[i]));
      ++mismatches;
    }
  }
  if (mismatches) std::fprintf(stderr, "oracle mismatches=%llu/%llu\n",
      static_cast<unsigned long long>(mismatches), static_cast<unsigned long long>(expected.size()));
  return mismatches == 0;
}

static int run(int argc, char **argv) {
  const Options opt = options(argc, argv);
  gids_bam_capacity::Ledger memory = make_capacity_ledger();
  const bool graph_mode = opt.workload == "bfs" || opt.workload == "cc";
  const bool cc = opt.workload == "cc";
  std::vector<std::string> inputs;
  if (graph_mode) inputs = {"row_offsets", "col_indices"};
  else if (opt.workload == "vector_add") inputs = {"values_a", "values_b"};
  else if (opt.workload == "random_read") inputs = {"values", "indices"};
  else inputs = {"values"};
  const std::set<std::string> selected = select_storage(opt, inputs, graph_mode ? "col_indices" : inputs[0]);
  std::vector<std::string> storage_names, native_names;
  for (const std::string &name : inputs)
    (selected.count(name) ? storage_names : native_names).push_back(name);
  native_names.push_back(graph_mode ? "state_current" : "output");
  if (graph_mode) native_names.push_back("state_next");
  ReadArray<word> first, second;
  unsigned executed = 0;
  word edges = 0, checksum = 0, topology_hash = 0, logical_reads = 0;
  std::vector<word> reads_by_array(inputs.size(), 0);
  bool oracle_ok = false, converged = true;
  if (graph_mode) {
    const Graph graph = make_graph(opt);
    edges = graph.columns.size();
    topology_hash = graph.hash;
    const std::vector<unsigned> expected = graph_oracle(graph, opt.vertices, cc);
    std::vector<unsigned> previous(opt.vertices, unreachable), actual(opt.vertices);
    if (cc) for (unsigned i = 0; i < opt.vertices; ++i) previous[i] = i;
    else previous[0] = 0;
    memory.append(inputs[0], graph.rows.size(), sizeof(word), true, selected.count(inputs[0]) != 0);
    memory.append(inputs[1], graph.columns.size(), sizeof(word), true, selected.count(inputs[1]) != 0);
    memory.append("state_current", opt.vertices, sizeof(unsigned), false, false);
    memory.append("state_next", opt.vertices, sizeof(unsigned), false, false);
    memory.admit(opt.budget);
    first.allocate(graph.rows, selected.count(inputs[0]) != 0);
    second.allocate(graph.columns, selected.count(inputs[1]) != 0);
    unsigned *current = nullptr, *next = nullptr;
    checked(cudaMalloc(reinterpret_cast<void **>(&current), opt.vertices * sizeof(unsigned)), "native state_current allocation");
    checked(cudaMalloc(reinterpret_cast<void **>(&next), opt.vertices * sizeof(unsigned)), "native state_next allocation");
    checked(cudaMemcpy(current, previous.data(), opt.vertices * sizeof(unsigned), cudaMemcpyHostToDevice), "native initial state");
    // All arrays and storage registrations exist before the first launch.
    const unsigned limit = opt.iterations ? opt.iterations : opt.vertices;
    converged = false;
    for (; executed < limit;) {
      graph_relax<<<(opt.vertices + 127) / 128, 128>>>(first.view(), second.view(), current, next, opt.vertices, cc ? 1 : 0);
      checked(cudaGetLastError(), "graph kernel launch");
      checked(cudaDeviceSynchronize(), "graph kernel completion");
      checked(cudaMemcpy(actual.data(), next, opt.vertices * sizeof(unsigned), cudaMemcpyDeviceToHost), "native graph output");
      ++executed;
      std::swap(current, next);
      if (actual == previous) { converged = true; break; }
      previous = actual;
    }
    oracle_ok = verify(actual, expected) && converged;
    if (!converged) std::fprintf(stderr, "graph convergence cap reached after %u iterations\n", executed);
    checksum = hash_vector(actual);
    reads_by_array[0] = word(executed) * opt.vertices * 2;
    reads_by_array[1] = word(executed) * edges;
    checked(cudaFree(current), "native state_current free");
    checked(cudaFree(next), "native state_next free");
  } else {
    word rng = opt.seed ? opt.seed : 0x9e3779b97f4a7c15ULL;
    std::vector<word> a(opt.elements), b(opt.elements), expected(opt.elements), actual(opt.elements);
    for (unsigned i = 0; i < opt.elements; ++i) {
      a[i] = random_next(rng) & 0xffffff;
      b[i] = opt.workload == "random_read" ? i : random_next(rng) & 0xffffff;
    }
    if (opt.workload == "random_read")
      for (unsigned i = opt.elements - 1; i > 0; --i)
        std::swap(b[i], b[static_cast<unsigned>(random_next(rng) % (i + 1))]);
    for (unsigned i = 0; i < opt.elements; ++i)
      expected[i] = opt.workload == "vector_add" ? a[i] + b[i] :
                    opt.workload == "random_read" ? a[b[i]] : a[i];
    for (const std::string &name : inputs)
      memory.append(name, opt.elements, sizeof(word), true, selected.count(name) != 0);
    memory.append("output", opt.elements, sizeof(word), false, false);
    memory.admit(opt.budget);
    first.allocate(a, selected.count(inputs[0]) != 0);
    if (inputs.size() == 2) second.allocate(b, selected.count(inputs[1]) != 0);
    word *output = nullptr;
    checked(cudaMalloc(reinterpret_cast<void **>(&output), opt.elements * sizeof(word)), "native output allocation");
    const unsigned limit = opt.iterations ? opt.iterations : 1;
    for (; executed < limit; ++executed) {
      if (opt.workload == "vector_add")
        vector_add<<<(opt.elements + 127) / 128, 128>>>(first.view(), second.view(), output, opt.elements);
      else if (opt.workload == "random_read")
        random_read<<<(opt.elements + 127) / 128, 128>>>(first.view(), second.view(), output, opt.elements);
      else sequential_read<<<(opt.elements + 127) / 128, 128>>>(first.view(), output, opt.elements);
      checked(cudaGetLastError(), "read kernel launch");
      checked(cudaDeviceSynchronize(), "read kernel completion");
      checked(cudaMemcpy(actual.data(), output, opt.elements * sizeof(word), cudaMemcpyDeviceToHost), "native output download");
      // Validate every iteration, including repeated warm-cache executions.
      if (!verify(actual, expected)) { checked(cudaFree(output), "native output free"); return 4; }
    }
    oracle_ok = true;
    checksum = hash_vector(actual);
    for (word &count : reads_by_array) count = word(executed) * opt.elements;
    checked(cudaFree(output), "native output free");
  }
  checked(cudaDeviceSynchronize(), "final synchronization");
  first.release();
  if (inputs.size() == 2) second.release();
  word storage_reads = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    logical_reads += reads_by_array[i];
    if (selected.count(inputs[i])) storage_reads += reads_by_array[i];
  }
  std::printf("GIDS_API_WORKLOAD_RESULT {\"workload\":\"%s\",\"placement\":\"%s\",\"storage_arrays\":",
              opt.workload.c_str(), opt.placement.c_str());
  print_names(storage_names);
  std::printf(",\"native_arrays\":");
  print_names(native_names);
  std::printf(",\"elements\":%u,\"vertices\":%u,\"edges\":%llu,\"seed\":%llu,\"iterations\":%u,"
              "\"requested_degree\":%u,\"oracle_ok\":%s,\"converged\":%s,\"logical_input_reads\":%llu,"
              "\"logical_storage_reads\":%llu,\"checksum\":\"%016llx\",\"topology_hash\":\"%016llx\","
              "\"model_scope\":\"deterministic_algorithm_proxy\",\"logical_reads_by_array\":{",
              graph_mode ? 0 : opt.elements, graph_mode ? opt.vertices : 0,
              static_cast<unsigned long long>(edges), static_cast<unsigned long long>(opt.seed), executed,
              graph_mode ? opt.degree : 0, oracle_ok ? "true" : "false", converged ? "true" : "false",
              static_cast<unsigned long long>(logical_reads), static_cast<unsigned long long>(storage_reads),
              static_cast<unsigned long long>(checksum), static_cast<unsigned long long>(topology_hash));
  for (std::size_t i = 0; i < inputs.size(); ++i)
    std::printf("%s\"%s\":%llu", i ? "," : "", inputs[i].c_str(), static_cast<unsigned long long>(reads_by_array[i]));
  std::printf("},\"memory_accounting\":");
  print_capacity(memory, opt.budget);
  std::printf("}\n");
  // Logical scalar input reads are an algorithm count, not coalesced GIDS
  // parent requests, native transactions, SSD requests, or simulated cycles.
  return oracle_ok ? 0 : 4;
}

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &error) {
    invalid(error.what());
  }
  return 2;
}
