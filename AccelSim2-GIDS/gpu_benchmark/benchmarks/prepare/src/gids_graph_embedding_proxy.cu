#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "gids_sim_alloc.hpp"

namespace {

constexpr std::uint32_t kModeEmbedding = 0;
constexpr std::uint32_t kModeGraphFetch = 1;
constexpr std::uint32_t kModeFrontierBfs = 2;
constexpr std::uint32_t kModeFrontierBfsDynamic = 3;
constexpr std::uint32_t kModeFrontierBfsCompact = 4;
constexpr std::uint32_t kModeFrontierBfsPrefixCompact = 5;
constexpr std::uint32_t kModeFrontierBfsMultiPrefixCompact = 6;
constexpr std::uint32_t kModeFrontierBfsAtomicQueue = 7;
constexpr std::uint32_t kModeConnectedComponents = 8;
constexpr std::uint32_t kAllocGids = 0;
constexpr std::uint32_t kAllocNative = 1;
constexpr std::uint32_t kPatternRandom = 0;
constexpr std::uint32_t kPatternSequential = 1;

std::uint32_t mix32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__global__ void embedding_gather_kernel(const float *table,
                                        const std::uint32_t *indices,
                                        float *out,
                                        std::uint32_t requests,
                                        std::uint32_t dim) {
  std::uint32_t request = blockIdx.x * blockDim.x + threadIdx.x;
  if (request >= requests) return;

  std::uint32_t index = indices[request];
  const float *row = table + static_cast<std::size_t>(index) * dim;
  float sum = 0.0f;
  for (std::uint32_t d = 0; d < dim; ++d) {
    sum += row[d] * (1.0f + 0.0001f * static_cast<float>(d & 31u));
  }
  out[request] = sum;
}

__global__ void graph_feature_fetch_kernel(const float *features,
                                           const std::uint32_t *src,
                                           const std::uint32_t *dst,
                                           float *out,
                                           std::uint32_t edges,
                                           std::uint32_t dim) {
  std::uint32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edges) return;

  std::uint32_t node = src[edge];
  const float *row = features + static_cast<std::size_t>(node) * dim;
  float sum = 0.0f;
  for (std::uint32_t d = 0; d < dim; ++d) {
    sum += row[d] * (1.0f + 0.00001f * static_cast<float>((dst[edge] + d) & 63u));
  }
  out[edge] = sum;
}

__device__ inline bool mark_frontier_visited(std::uint32_t *visited,
                                             std::uint32_t neighbor) {
  unsigned int *slot = reinterpret_cast<unsigned int *>(&visited[neighbor]);
  return atomicCAS(slot, 0u, 1u) == 0u;
}

__device__ inline bool reserve_frontier_queue_slot(std::uint32_t *counter,
                                                   std::uint32_t capacity,
                                                   std::uint32_t *slot) {
  unsigned int *raw_counter = reinterpret_cast<unsigned int *>(counter);
  unsigned int old = *raw_counter;
  while (old < capacity) {
    unsigned int assumed = old;
    old = atomicCAS(raw_counter, assumed, assumed + 1u);
    if (old == assumed) {
      *slot = assumed;
      return true;
    }
  }
  return false;
}

__global__ void frontier_bfs_kernel(const std::uint32_t *edges,
                                    const std::uint32_t *row_offsets,
                                    const std::uint32_t *frontier,
                                    std::uint32_t *visited,
                                    std::uint32_t *out,
                                    std::uint32_t frontier_size,
                                    std::uint32_t nodes) {
  std::uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
  if (item >= frontier_size) return;

  std::uint32_t node = frontier[item] % nodes;
  std::uint32_t begin = row_offsets[node];
  std::uint32_t end = row_offsets[node + 1u];
  std::uint32_t discovered = 0;
  for (std::uint32_t pos = begin; pos < end; ++pos) {
    std::uint32_t edge_value = edges[pos];
    std::uint32_t neighbor = (node + pos) % nodes;
    if (((edge_value ^ pos ^ node) & 3u) == 0u) {
      mark_frontier_visited(visited, neighbor);
      ++discovered;
    }
  }
  out[item] = discovered;
}

__global__ void connected_components_kernel(
    const std::uint32_t *edges,
    const std::uint32_t *row_offsets,
    std::uint32_t *labels,
    std::uint32_t *out,
    std::uint32_t nodes) {
  std::uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
  if (node >= nodes) return;

  std::uint32_t component = labels[node];
  std::uint32_t begin = row_offsets[node];
  std::uint32_t end = row_offsets[node + 1u];
  for (std::uint32_t pos = begin; pos < end; ++pos) {
    std::uint32_t neighbor = edges[pos] % nodes;
    std::uint32_t neighbor_component = labels[neighbor];
    if (neighbor_component < component) component = neighbor_component;
  }
  // Each node has one owning GPU thread.  Neighbor labels are read-only in
  // this relaxation step and the next kernel launch observes the completed
  // iteration, so an atomic reduction is neither required nor desirable.
  labels[node] = component;
  out[node] = component;
}

__global__ void frontier_bfs_dynamic_kernel(const std::uint32_t *edges,
                                            const std::uint32_t *row_offsets,
                                            const std::uint32_t *frontier,
                                            std::uint32_t *next_frontier,
                                            std::uint32_t *visited,
                                            std::uint32_t *out,
                                            std::uint32_t frontier_size,
                                            std::uint32_t nodes,
                                            std::uint32_t iter) {
  std::uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
  if (item >= frontier_size) return;

  std::uint32_t node = frontier[item] % nodes;
  std::uint32_t begin = row_offsets[node];
  std::uint32_t end = row_offsets[node + 1u];
  std::uint32_t discovered = 0;
  std::uint32_t selected = (node + item + iter) % nodes;
  for (std::uint32_t pos = begin; pos < end; ++pos) {
    std::uint32_t edge_value = edges[pos];
    std::uint32_t neighbor = (node + edge_value + pos + iter + 1u) % nodes;
    if (((edge_value ^ pos ^ node ^ iter) & 3u) == 0u) {
      mark_frontier_visited(visited, neighbor);
      ++discovered;
      selected = neighbor;
    }
  }
  out[item] = discovered;
  next_frontier[item] = (selected + discovered + (item * 13u) + iter) % nodes;
}

__global__ void frontier_bfs_compact_kernel(const std::uint32_t *edges,
                                            const std::uint32_t *row_offsets,
                                            const std::uint32_t *frontier,
                                            const std::uint32_t *frontier_count,
                                            std::uint32_t *next_frontier,
                                            std::uint32_t *next_frontier_count,
                                            std::uint32_t *visited,
                                            std::uint32_t *out,
                                            std::uint32_t max_frontier,
                                            std::uint32_t nodes,
                                            std::uint32_t iter) {
  std::uint32_t active = frontier_count[0];
  if (active > max_frontier) active = max_frontier;

  std::uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
  if (item == 0) {
    std::uint32_t shrink = active > 3u ? ((active + 3u) >> 2) : 1u;
    std::uint32_t next_active = active > shrink ? active - shrink : 1u;
    next_frontier_count[0] = next_active;
  }
  if (item >= active) return;

  std::uint32_t node = frontier[item] % nodes;
  std::uint32_t begin = row_offsets[node];
  std::uint32_t end = row_offsets[node + 1u];
  std::uint32_t discovered = 0;
  std::uint32_t selected = (node + item + iter) % nodes;
  for (std::uint32_t pos = begin; pos < end; ++pos) {
    std::uint32_t edge_value = edges[pos];
    std::uint32_t neighbor = (node + edge_value + pos + iter + 3u) % nodes;
    if (((edge_value + pos + node + iter) & 3u) == 0u) {
      mark_frontier_visited(visited, neighbor);
      ++discovered;
      selected = neighbor;
    }
  }
  out[item] = discovered;
  std::uint32_t write_pos = item;
  next_frontier[write_pos] =
      (selected + discovered + (item * 17u) + iter) % nodes;
}

__global__ void frontier_bfs_prefix_flag_kernel(
    const std::uint32_t *edges,
    const std::uint32_t *row_offsets,
    const std::uint32_t *frontier,
    const std::uint32_t *frontier_count,
    std::uint32_t *candidate_frontier,
    std::uint32_t *frontier_flags,
    std::uint32_t *visited,
    std::uint32_t *out,
    std::uint32_t max_frontier,
    std::uint32_t nodes,
    std::uint32_t iter) {
  std::uint32_t active = frontier_count[0];
  if (active > max_frontier) active = max_frontier;

  std::uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
  if (item >= active) return;

  std::uint32_t node = frontier[item] % nodes;
  std::uint32_t begin = row_offsets[node];
  std::uint32_t end = row_offsets[node + 1u];
  std::uint32_t discovered = 0;
  std::uint32_t selected = (node + item + iter) % nodes;
  for (std::uint32_t pos = begin; pos < end; ++pos) {
    std::uint32_t edge_value = edges[pos];
    std::uint32_t neighbor = (node + edge_value + pos + iter + 5u) % nodes;
    if (((edge_value ^ pos ^ (node << 1u) ^ iter) & 3u) == 0u) {
      mark_frontier_visited(visited, neighbor);
      ++discovered;
      selected = neighbor;
    }
  }
  out[item] = discovered;
  candidate_frontier[item] =
      (selected + discovered + (item * 19u) + iter) % nodes;
  frontier_flags[item] = discovered != 0u ? 1u : 0u;
}

__global__ void frontier_bfs_prefix_compact_kernel(
    const std::uint32_t *candidate_frontier,
    const std::uint32_t *frontier_flags,
    const std::uint32_t *frontier_count,
    std::uint32_t *next_frontier,
    std::uint32_t *next_frontier_count,
    std::uint32_t max_frontier,
    std::uint32_t nodes) {
  extern __shared__ std::uint32_t scan[];
  std::uint32_t active = frontier_count[0];
  if (active > max_frontier) active = max_frontier;

  std::uint32_t tid = threadIdx.x;
  std::uint32_t value = tid < active ? frontier_flags[tid] : 0u;
  scan[tid] = value;
  __syncthreads();

  for (std::uint32_t offset = 1u; offset < blockDim.x; offset <<= 1u) {
    std::uint32_t addend = tid >= offset ? scan[tid - offset] : 0u;
    __syncthreads();
    scan[tid] += addend;
    __syncthreads();
  }

  if (tid < active && value != 0u) {
    std::uint32_t position = scan[tid] - 1u;
    next_frontier[position] = candidate_frontier[tid] % nodes;
  }

  if (tid == 0u) {
    std::uint32_t count = active == 0u ? 0u : scan[active - 1u];
    if (count == 0u) {
      next_frontier[0] = (candidate_frontier[0] + 1u) % nodes;
      count = 1u;
    }
    next_frontier_count[0] = count;
  }
}

__global__ void frontier_bfs_atomic_queue_kernel(
    const std::uint32_t *edges,
    const std::uint32_t *row_offsets,
    const std::uint32_t *frontier,
    const std::uint32_t *frontier_count,
    std::uint32_t *next_frontier,
    std::uint32_t *next_frontier_count,
    std::uint32_t *visited,
    std::uint32_t *out,
    std::uint32_t max_frontier,
    std::uint32_t nodes,
    std::uint32_t iter) {
  std::uint32_t active = frontier_count[0];
  if (active > max_frontier) active = max_frontier;

  std::uint32_t item = blockIdx.x * blockDim.x + threadIdx.x;
  if (item >= active) return;

  std::uint32_t node = frontier[item] % nodes;
  std::uint32_t begin = row_offsets[node];
  std::uint32_t end = row_offsets[node + 1u];
  for (std::uint32_t pos = begin; pos < end; ++pos) {
    std::uint32_t edge_value = edges[pos];
    std::uint32_t neighbor = (edge_value + pos + iter * 17u) % nodes;
    if (((edge_value ^ pos ^ node ^ (iter << 1u)) & 1u) != 0u) {
      continue;
    }
    if (!mark_frontier_visited(visited, neighbor)) {
      continue;
    }
    std::uint32_t queue_slot = 0;
    if (reserve_frontier_queue_slot(next_frontier_count, max_frontier,
                                    &queue_slot)) {
      next_frontier[queue_slot] = neighbor;
      out[queue_slot] = neighbor;
    }
  }
}

__global__ void frontier_bfs_block_local_compact_kernel(
    const std::uint32_t *candidate_frontier,
    const std::uint32_t *frontier_flags,
    const std::uint32_t *frontier_count,
    std::uint32_t *block_compact_frontier,
    std::uint32_t *block_counts,
    std::uint32_t max_frontier) {
  extern __shared__ std::uint32_t scan[];
  std::uint32_t active = frontier_count[0];
  if (active > max_frontier) active = max_frontier;

  std::uint32_t tid = threadIdx.x;
  std::uint32_t block_base = blockIdx.x * blockDim.x;
  std::uint32_t item = block_base + tid;
  std::uint32_t value = item < active ? frontier_flags[item] : 0u;
  scan[tid] = value;
  __syncthreads();

  for (std::uint32_t offset = 1u; offset < blockDim.x; offset <<= 1u) {
    std::uint32_t addend = tid >= offset ? scan[tid - offset] : 0u;
    __syncthreads();
    scan[tid] += addend;
    __syncthreads();
  }

  if (item < active && value != 0u) {
    std::uint32_t position = block_base + scan[tid] - 1u;
    block_compact_frontier[position] = candidate_frontier[item];
  }

  if (tid == 0u) {
    std::uint32_t local_active = 0u;
    if (active > block_base) {
      local_active = active - block_base;
      if (local_active > blockDim.x) local_active = blockDim.x;
    }
    block_counts[blockIdx.x] =
        local_active == 0u ? 0u : scan[local_active - 1u];
  }
}

__global__ void frontier_bfs_block_count_scan_kernel(
    const std::uint32_t *block_counts,
    std::uint32_t *block_offsets,
    std::uint32_t *next_frontier_count,
    std::uint32_t num_blocks) {
  extern __shared__ std::uint32_t scan[];
  std::uint32_t tid = threadIdx.x;
  std::uint32_t value = tid < num_blocks ? block_counts[tid] : 0u;
  scan[tid] = value;
  __syncthreads();

  for (std::uint32_t offset = 1u; offset < blockDim.x; offset <<= 1u) {
    std::uint32_t addend = tid >= offset ? scan[tid - offset] : 0u;
    __syncthreads();
    scan[tid] += addend;
    __syncthreads();
  }

  if (tid < num_blocks) {
    block_offsets[tid] = scan[tid] - value;
  }
  if (tid == 0u) {
    std::uint32_t count = num_blocks == 0u ? 0u : scan[num_blocks - 1u];
    if (count == 0u) count = 1u;
    next_frontier_count[0] = count;
  }
}

__global__ void frontier_bfs_block_scatter_kernel(
    const std::uint32_t *block_compact_frontier,
    const std::uint32_t *candidate_frontier,
    const std::uint32_t *block_counts,
    const std::uint32_t *block_offsets,
    std::uint32_t *next_frontier,
    const std::uint32_t *next_frontier_count,
    std::uint32_t num_blocks,
    std::uint32_t nodes) {
  if (blockIdx.x >= num_blocks) return;
  std::uint32_t tid = threadIdx.x;
  std::uint32_t count = block_counts[blockIdx.x];
  if (tid < count) {
    std::uint32_t source = blockIdx.x * blockDim.x + tid;
    std::uint32_t destination = block_offsets[blockIdx.x] + tid;
    next_frontier[destination] = block_compact_frontier[source] % nodes;
  }

  if (blockIdx.x == 0u && tid == 0u &&
      next_frontier_count[0] == 1u && block_counts[0] == 0u) {
    next_frontier[0] = (candidate_frontier[0] + 1u) % nodes;
  }
}

bool arg_eq(const char *a, const char *b) { return std::strcmp(a, b) == 0; }

std::uint64_t parse_u64_arg(int argc, char **argv, const char *name,
                            std::uint64_t value) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (arg_eq(argv[i], name)) {
      return static_cast<std::uint64_t>(std::strtoull(argv[i + 1], nullptr, 0));
    }
  }
  return value;
}

const char *parse_str_arg(int argc, char **argv, const char *name,
                          const char *value) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (arg_eq(argv[i], name)) return argv[i + 1];
  }
  return value;
}

const char *env_str(const char *name, const char *value) {
  const char *text = std::getenv(name);
  if (text == nullptr || text[0] == '\0') return value;
  return text;
}

std::uint64_t env_u64(const char *name, std::uint64_t value) {
  const char *text = std::getenv(name);
  if (text == nullptr || text[0] == '\0') return value;
  return static_cast<std::uint64_t>(std::strtoull(text, nullptr, 0));
}

bool check_cuda(cudaError_t err, const char *where) {
  if (err == cudaSuccess) return true;
  std::fprintf(stderr, "%s failed: %s\n", where, cudaGetErrorString(err));
  return false;
}

bool parse_mode(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "embedding") == 0 ||
      std::strcmp(text, "dlrm") == 0) {
    *mode = kModeEmbedding;
    return true;
  }
  if (std::strcmp(text, "graph") == 0 ||
      std::strcmp(text, "graph_fetch") == 0 ||
      std::strcmp(text, "gnn") == 0) {
    *mode = kModeGraphFetch;
    return true;
  }
  if (std::strcmp(text, "frontier") == 0 ||
      std::strcmp(text, "frontier_bfs") == 0 ||
      std::strcmp(text, "bfs") == 0 ||
      std::strcmp(text, "csr_bfs") == 0) {
    *mode = kModeFrontierBfs;
    return true;
  }
  if (std::strcmp(text, "frontier_bfs_dynamic") == 0 ||
      std::strcmp(text, "dynamic_frontier_bfs") == 0 ||
      std::strcmp(text, "bfs_dynamic") == 0 ||
      std::strcmp(text, "csr_bfs_dynamic") == 0) {
    *mode = kModeFrontierBfsDynamic;
    return true;
  }
  if (std::strcmp(text, "frontier_bfs_compact") == 0 ||
      std::strcmp(text, "compact_frontier_bfs") == 0 ||
      std::strcmp(text, "bfs_compact") == 0 ||
      std::strcmp(text, "csr_bfs_compact") == 0) {
    *mode = kModeFrontierBfsCompact;
    return true;
  }
  if (std::strcmp(text, "frontier_bfs_prefix_compact") == 0 ||
      std::strcmp(text, "frontier_bfs_prefix") == 0 ||
      std::strcmp(text, "prefix_frontier_bfs") == 0 ||
      std::strcmp(text, "bfs_prefix_compact") == 0) {
    *mode = kModeFrontierBfsPrefixCompact;
    return true;
  }
  if (std::strcmp(text, "frontier_bfs_multiblock_prefix_compact") == 0 ||
      std::strcmp(text, "frontier_bfs_multi_prefix_compact") == 0 ||
      std::strcmp(text, "multiblock_prefix_frontier_bfs") == 0 ||
      std::strcmp(text, "bfs_multiblock_prefix_compact") == 0) {
    *mode = kModeFrontierBfsMultiPrefixCompact;
    return true;
  }
  if (std::strcmp(text, "frontier_bfs_atomic_queue") == 0 ||
      std::strcmp(text, "atomic_frontier_bfs") == 0 ||
      std::strcmp(text, "bfs_atomic_queue") == 0 ||
      std::strcmp(text, "csr_bfs_atomic_queue") == 0) {
    *mode = kModeFrontierBfsAtomicQueue;
    return true;
  }
  if (std::strcmp(text, "connected_components") == 0 ||
      std::strcmp(text, "connected_component") == 0 ||
      std::strcmp(text, "components") == 0 ||
      std::strcmp(text, "cc") == 0) {
    *mode = kModeConnectedComponents;
    return true;
  }
  return false;
}

bool parse_alloc_mode(const char *text, std::uint32_t *mode) {
  if (std::strcmp(text, "gids") == 0 ||
      std::strcmp(text, "storage") == 0 ||
      std::strcmp(text, "storage_backed") == 0 ||
      std::strcmp(text, "storage-backed") == 0) {
    *mode = kAllocGids;
    return true;
  }
  if (std::strcmp(text, "native") == 0 ||
      std::strcmp(text, "cuda") == 0 ||
      std::strcmp(text, "hbm") == 0) {
    *mode = kAllocNative;
    return true;
  }
  return false;
}

bool parse_pattern(const char *text, std::uint32_t *pattern) {
  if (std::strcmp(text, "random") == 0) {
    *pattern = kPatternRandom;
    return true;
  }
  if (std::strcmp(text, "sequential") == 0 ||
      std::strcmp(text, "seq") == 0) {
    *pattern = kPatternSequential;
    return true;
  }
  return false;
}

const char *mode_name(std::uint32_t mode) {
  if (mode == kModeEmbedding) return "embedding";
  if (mode == kModeFrontierBfs) return "frontier_bfs";
  if (mode == kModeFrontierBfsDynamic) return "frontier_bfs_dynamic";
  if (mode == kModeFrontierBfsCompact) return "frontier_bfs_compact";
  if (mode == kModeFrontierBfsPrefixCompact) {
    return "frontier_bfs_prefix_compact";
  }
  if (mode == kModeFrontierBfsMultiPrefixCompact) {
    return "frontier_bfs_multiblock_prefix_compact";
  }
  if (mode == kModeFrontierBfsAtomicQueue) {
    return "frontier_bfs_atomic_queue";
  }
  if (mode == kModeConnectedComponents) return "connected_components";
  return "graph_fetch";
}

const char *alloc_name(std::uint32_t mode) {
  return mode == kAllocGids ? "gids" : "native";
}

const char *pattern_name(std::uint32_t pattern) {
  return pattern == kPatternSequential ? "sequential" : "random";
}

std::uint64_t choose_stride(std::uint64_t pages) {
  if (pages <= 2) return 1;
  std::uint64_t stride = pages / 2 + 1;
  if ((stride & 1ull) == 0) ++stride;
  while (stride < pages) {
    std::uint64_t a = stride;
    std::uint64_t b = pages;
    while (b != 0) {
      std::uint64_t t = a % b;
      a = b;
      b = t;
    }
    if (a == 1) return stride;
    stride += 2;
  }
  return 1;
}

}  // namespace

int main(int argc, char **argv) {
  const char *mode_text = env_str("GIDS_GRAPH_MODE", "graph_fetch");
  const char *alloc_text = env_str("GIDS_GRAPH_ALLOC_MODE", "gids");
  const char *pattern_text = env_str("GIDS_GRAPH_PATTERN", "random");
  std::uint64_t requests = env_u64("GIDS_GRAPH_REQUESTS", 128);
  std::uint64_t entries = env_u64("GIDS_GRAPH_ENTRIES", 128);
  std::uint64_t dim = env_u64("GIDS_GRAPH_DIM", 128);
  std::uint64_t locality = env_u64("GIDS_GRAPH_LOCALITY", entries);
  std::uint64_t iters = env_u64("GIDS_GRAPH_ITERS", 1);
  std::uint64_t block_size = env_u64("GIDS_GRAPH_BLOCK_SIZE", 128);
  std::uint64_t seed = env_u64("GIDS_GRAPH_SEED", 1);

  mode_text = parse_str_arg(argc, argv, "--mode", mode_text);
  alloc_text = parse_str_arg(argc, argv, "--alloc-mode", alloc_text);
  pattern_text = parse_str_arg(argc, argv, "--pattern", pattern_text);
  requests = parse_u64_arg(argc, argv, "--requests", requests);
  entries = parse_u64_arg(argc, argv, "--entries", entries);
  dim = parse_u64_arg(argc, argv, "--dim", dim);
  locality = parse_u64_arg(argc, argv, "--locality", locality);
  iters = parse_u64_arg(argc, argv, "--iters", iters);
  block_size = parse_u64_arg(argc, argv, "--block-size", block_size);
  seed = parse_u64_arg(argc, argv, "--seed", seed);

  std::uint32_t mode = kModeGraphFetch;
  std::uint32_t alloc_mode = kAllocGids;
  std::uint32_t pattern = kPatternRandom;
  bool valid = parse_mode(mode_text, &mode) &&
               parse_alloc_mode(alloc_text, &alloc_mode) &&
               parse_pattern(pattern_text, &pattern);
  if (!valid || requests == 0 || entries == 0 || dim == 0 || locality == 0 ||
      locality > entries || iters == 0 || block_size == 0 ||
      requests > std::numeric_limits<std::uint32_t>::max() ||
      entries > std::numeric_limits<std::uint32_t>::max() ||
      dim > std::numeric_limits<std::uint32_t>::max()) {
    std::fprintf(stderr,
                 "usage: gids_graph_embedding_proxy "
                 "[--mode embedding|graph_fetch|frontier_bfs|frontier_bfs_dynamic|frontier_bfs_compact|frontier_bfs_prefix_compact|frontier_bfs_multiblock_prefix_compact|frontier_bfs_atomic_queue|connected_components] "
                 "[--alloc-mode gids|native] [--pattern random|sequential] "
                 "[--requests N] [--entries N] [--dim N] [--locality N] "
                 "[--iters N] [--block-size N] [--seed N]\n");
    return 2;
  }
  std::uint64_t initial_grid64 = (requests + block_size - 1u) / block_size;
  if (mode == kModeFrontierBfsPrefixCompact && requests > block_size) {
    std::fprintf(stderr,
                 "frontier_bfs_prefix_compact requires requests <= block-size "
                 "for the single-block prefix-sum smoke\n");
    return 2;
  }
  if (mode == kModeFrontierBfsMultiPrefixCompact && initial_grid64 > block_size) {
    std::fprintf(stderr,
                 "frontier_bfs_multiblock_prefix_compact requires "
                 "ceil(requests / block-size) <= block-size for the "
                 "one-block block-count prefix scan\n");
    return 2;
  }
  if (mode == kModeConnectedComponents && requests != entries) {
    std::fprintf(stderr,
                 "connected_components requires requests == entries so one "
                 "GPU thread owns each node label\n");
    return 2;
  }

  if (entries > std::numeric_limits<std::uint64_t>::max() / dim ||
      dim > std::numeric_limits<std::uint64_t>::max() / sizeof(float)) {
    std::fprintf(stderr, "storage allocation is too large\n");
    return 2;
  }
  std::uint64_t storage_elems = entries * dim;
  std::uint64_t record_bytes = dim * sizeof(float);
  if (storage_elems > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    std::fprintf(stderr, "storage allocation is too large\n");
    return 2;
  }
  std::uint64_t storage_bytes = storage_elems * sizeof(float);
  std::uint64_t frontier_capacity64 = requests;
  if (mode == kModeFrontierBfsAtomicQueue) {
    if (requests > std::numeric_limits<std::uint64_t>::max() / dim) {
      std::fprintf(stderr, "atomic frontier capacity is too large\n");
      return 2;
    }
    frontier_capacity64 = requests * dim;
    if (frontier_capacity64 < requests) frontier_capacity64 = requests;
  }
  if (frontier_capacity64 > std::numeric_limits<std::uint32_t>::max()) {
    std::fprintf(stderr, "frontier capacity is too large for uint32 counters\n");
    return 2;
  }
  if (frontier_capacity64 > std::numeric_limits<std::size_t>::max() /
                                sizeof(std::uint32_t)) {
    std::fprintf(stderr, "frontier allocation is too large\n");
    return 2;
  }
  std::uint64_t grid64 = (frontier_capacity64 + block_size - 1u) / block_size;
  if ((mode == kModeFrontierBfs || mode == kModeFrontierBfsDynamic ||
       mode == kModeFrontierBfsCompact ||
       mode == kModeFrontierBfsPrefixCompact ||
       mode == kModeFrontierBfsMultiPrefixCompact ||
       mode == kModeFrontierBfsAtomicQueue ||
       mode == kModeConnectedComponents) &&
      storage_elems > std::numeric_limits<std::uint32_t>::max()) {
    std::fprintf(stderr, "frontier_bfs storage is too large for uint32 CSR offsets\n");
    return 2;
  }

  std::vector<std::uint32_t> host_src(static_cast<std::size_t>(requests));
  std::vector<std::uint32_t> host_dst(static_cast<std::size_t>(requests));
  std::uint64_t stride = choose_stride(locality);
  for (std::uint64_t i = 0; i < requests; ++i) {
    std::uint64_t local = 0;
    if (pattern == kPatternSequential) {
      local = i % locality;
    } else {
      local = (i * stride + mix32(static_cast<std::uint32_t>(seed + i))) % locality;
    }
    host_src[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(local);
    host_dst[static_cast<std::size_t>(i)] =
        static_cast<std::uint32_t>((i * 17 + seed) % entries);
  }

  if (mode == kModeFrontierBfs || mode == kModeFrontierBfsDynamic ||
      mode == kModeFrontierBfsCompact ||
      mode == kModeFrontierBfsPrefixCompact ||
      mode == kModeFrontierBfsMultiPrefixCompact ||
      mode == kModeFrontierBfsAtomicQueue ||
      mode == kModeConnectedComponents) {
    gids_sim::gids_array<std::uint32_t> edge_storage;
    std::uint32_t *edge_data = nullptr;
    std::size_t frontier_capacity =
        static_cast<std::size_t>(frontier_capacity64);
    std::size_t frontier_bytes = frontier_capacity * sizeof(std::uint32_t);
    if (alloc_mode == kAllocGids) {
      if (!check_cuda(gids_sim::gids_malloc_array(
                          &edge_storage,
                          static_cast<std::size_t>(storage_elems),
                          "gids_frontier_edge_array"),
                      "gids_malloc_array edge array")) {
        return 1;
      }
      edge_data = edge_storage.data;
      if (!check_cuda(cudaMemset(edge_data, 0,
                                 static_cast<std::size_t>(storage_bytes)),
                      "cudaMemset gids edge array")) {
        gids_sim::gids_free_array(&edge_storage);
        return 1;
      }
    } else {
      if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&edge_data),
                                 static_cast<std::size_t>(storage_bytes)),
                      "cudaMalloc native edge array")) {
        return 1;
      }
      if (!check_cuda(cudaMemset(edge_data, 0,
                                 static_cast<std::size_t>(storage_bytes)),
                      "cudaMemset native edge array")) {
        cudaFree(edge_data);
        return 1;
      }
    }

    if (mode == kModeConnectedComponents) {
      std::vector<std::uint32_t> host_edges(
          static_cast<std::size_t>(storage_elems));
      std::uint64_t split = entries / 2u;
      if (split == 0u) split = 1u;
      for (std::uint64_t node = 0; node < entries; ++node) {
        std::uint64_t anchor = node < split ? 0u : split;
        std::uint64_t component_nodes =
            node < split ? split : entries - split;
        if (component_nodes == 0u) component_nodes = 1u;
        for (std::uint64_t edge = 0; edge < dim; ++edge) {
          std::uint64_t neighbor =
              anchor + ((node - anchor + edge) % component_nodes);
          if (edge == 0u) neighbor = anchor;
          host_edges[static_cast<std::size_t>(node * dim + edge)] =
              static_cast<std::uint32_t>(neighbor);
        }
      }
      if (!check_cuda(cudaMemcpy(edge_data, host_edges.data(),
                                 static_cast<std::size_t>(storage_bytes),
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy connected-components edge array")) {
        if (alloc_mode == kAllocGids) {
          gids_sim::gids_free_array(&edge_storage);
        } else {
          cudaFree(edge_data);
        }
        return 1;
      }
    }

    std::vector<std::uint32_t> host_offsets(static_cast<std::size_t>(entries) + 1u);
    for (std::uint64_t i = 0; i <= entries; ++i) {
      host_offsets[static_cast<std::size_t>(i)] =
          static_cast<std::uint32_t>(i * dim);
    }

    std::uint32_t *row_offsets = nullptr;
    std::uint32_t *frontier = nullptr;
    std::uint32_t *next_frontier = nullptr;
    std::uint32_t *frontier_count = nullptr;
    std::uint32_t *next_frontier_count = nullptr;
    std::uint32_t *candidate_frontier = nullptr;
    std::uint32_t *frontier_flags = nullptr;
    std::uint32_t *block_compact_frontier = nullptr;
    std::uint32_t *block_counts = nullptr;
    std::uint32_t *block_offsets = nullptr;
    std::uint32_t *visited = nullptr;
    std::uint32_t *out = nullptr;
    if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&row_offsets),
                               host_offsets.size() * sizeof(std::uint32_t)),
                    "cudaMalloc row_offsets") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&frontier),
                               frontier_bytes),
                    "cudaMalloc frontier") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&next_frontier),
                               frontier_bytes),
                    "cudaMalloc next_frontier") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&frontier_count),
                               sizeof(std::uint32_t)),
                    "cudaMalloc frontier_count") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&next_frontier_count),
                               sizeof(std::uint32_t)),
                    "cudaMalloc next_frontier_count") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&candidate_frontier),
                               frontier_bytes),
                    "cudaMalloc candidate_frontier") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&frontier_flags),
                               frontier_bytes),
                    "cudaMalloc frontier_flags") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&block_compact_frontier),
                               frontier_bytes),
                    "cudaMalloc block_compact_frontier") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&block_counts),
                               static_cast<std::size_t>(grid64) *
                                   sizeof(std::uint32_t)),
                    "cudaMalloc block_counts") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&block_offsets),
                               static_cast<std::size_t>(grid64) *
                                   sizeof(std::uint32_t)),
                    "cudaMalloc block_offsets") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&visited),
                               static_cast<std::size_t>(entries) *
                                   sizeof(std::uint32_t)),
                    "cudaMalloc visited") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void **>(&out),
                               frontier_bytes),
                    "cudaMalloc frontier out")) {
      cudaFree(row_offsets);
      cudaFree(frontier);
      cudaFree(next_frontier);
      cudaFree(frontier_count);
      cudaFree(next_frontier_count);
      cudaFree(candidate_frontier);
      cudaFree(frontier_flags);
      cudaFree(block_compact_frontier);
      cudaFree(block_counts);
      cudaFree(block_offsets);
      cudaFree(visited);
      cudaFree(out);
      if (alloc_mode == kAllocGids) {
        gids_sim::gids_free_array(&edge_storage);
      } else {
        cudaFree(edge_data);
      }
      return 1;
    }

    std::uint32_t initial_frontier_count = static_cast<std::uint32_t>(requests);
    if (!check_cuda(cudaMemcpy(row_offsets, host_offsets.data(),
                               host_offsets.size() * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy row_offsets") ||
        !check_cuda(cudaMemcpy(frontier, host_src.data(),
                               host_src.size() * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy frontier") ||
        !check_cuda(cudaMemcpy(next_frontier, host_src.data(),
                               host_src.size() * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice),
                    "cudaMemcpy next_frontier") ||
        !check_cuda(cudaMemcpy(frontier_count, &initial_frontier_count,
                               sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                    "cudaMemcpy frontier_count") ||
        !check_cuda(cudaMemcpy(next_frontier_count, &initial_frontier_count,
                               sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                    "cudaMemcpy next_frontier_count") ||
        !check_cuda(cudaMemset(candidate_frontier, 0,
                               frontier_bytes),
                    "cudaMemset candidate_frontier") ||
        !check_cuda(cudaMemset(frontier_flags, 0,
                               frontier_bytes),
                    "cudaMemset frontier_flags") ||
        !check_cuda(cudaMemset(block_compact_frontier, 0,
                               frontier_bytes),
                    "cudaMemset block_compact_frontier") ||
        !check_cuda(cudaMemset(block_counts, 0,
                               static_cast<std::size_t>(grid64) *
                                   sizeof(std::uint32_t)),
                    "cudaMemset block_counts") ||
        !check_cuda(cudaMemset(block_offsets, 0,
                               static_cast<std::size_t>(grid64) *
                                   sizeof(std::uint32_t)),
                    "cudaMemset block_offsets") ||
          !check_cuda(cudaMemset(visited, 0,
                                 static_cast<std::size_t>(entries) *
                                     sizeof(std::uint32_t)),
                      "cudaMemset visited") ||
          !check_cuda(cudaMemset(out, 0,
                                 frontier_bytes),
                      "cudaMemset frontier out")) {
      cudaFree(row_offsets);
      cudaFree(frontier);
      cudaFree(next_frontier);
      cudaFree(frontier_count);
      cudaFree(next_frontier_count);
      cudaFree(candidate_frontier);
      cudaFree(frontier_flags);
      cudaFree(block_compact_frontier);
      cudaFree(block_counts);
      cudaFree(block_offsets);
      cudaFree(visited);
      cudaFree(out);
        if (alloc_mode == kAllocGids) {
          gids_sim::gids_free_array(&edge_storage);
        } else {
          cudaFree(edge_data);
        }
        return 1;
      }

      if (mode == kModeFrontierBfsAtomicQueue) {
        std::vector<std::uint32_t> host_visited(static_cast<std::size_t>(entries),
                                                0u);
        for (std::size_t i = 0; i < host_src.size(); ++i) {
          host_visited[host_src[i] % static_cast<std::size_t>(entries)] = 1u;
        }
        if (!check_cuda(cudaMemcpy(visited, host_visited.data(),
                                   host_visited.size() * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy atomic initial visited")) {
          cudaFree(row_offsets);
          cudaFree(frontier);
          cudaFree(next_frontier);
          cudaFree(frontier_count);
          cudaFree(next_frontier_count);
          cudaFree(candidate_frontier);
          cudaFree(frontier_flags);
          cudaFree(block_compact_frontier);
          cudaFree(block_counts);
          cudaFree(block_offsets);
          cudaFree(visited);
          cudaFree(out);
          if (alloc_mode == kAllocGids) {
            gids_sim::gids_free_array(&edge_storage);
          } else {
            cudaFree(edge_data);
          }
          return 1;
        }
      }

      if (mode == kModeConnectedComponents) {
        std::vector<std::uint32_t> host_labels(
            static_cast<std::size_t>(entries));
        for (std::uint64_t node = 0; node < entries; ++node) {
          host_labels[static_cast<std::size_t>(node)] =
              static_cast<std::uint32_t>(node);
        }
        if (!check_cuda(cudaMemcpy(visited, host_labels.data(),
                                   host_labels.size() * sizeof(std::uint32_t),
                                   cudaMemcpyHostToDevice),
                        "cudaMemcpy connected-components labels")) {
          cudaFree(row_offsets);
          cudaFree(frontier);
          cudaFree(next_frontier);
          cudaFree(frontier_count);
          cudaFree(next_frontier_count);
          cudaFree(candidate_frontier);
          cudaFree(frontier_flags);
          cudaFree(block_compact_frontier);
          cudaFree(block_counts);
          cudaFree(block_offsets);
          cudaFree(visited);
          cudaFree(out);
          if (alloc_mode == kAllocGids) {
            gids_sim::gids_free_array(&edge_storage);
          } else {
            cudaFree(edge_data);
          }
          return 1;
        }
      }

      std::uint32_t grid = static_cast<std::uint32_t>(grid64);
      for (std::uint64_t iter = 0; iter < iters; ++iter) {
        if (mode == kModeConnectedComponents) {
          connected_components_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
              edge_data, row_offsets, visited, out,
              static_cast<std::uint32_t>(entries));
        } else if (mode == kModeFrontierBfsAtomicQueue) {
          if (!check_cuda(cudaMemset(next_frontier_count, 0,
                                     sizeof(std::uint32_t)),
                          "cudaMemset atomic next frontier count") ||
              !check_cuda(cudaMemset(out, 0, frontier_bytes),
                          "cudaMemset atomic frontier out")) {
            cudaFree(row_offsets);
            cudaFree(frontier);
            cudaFree(next_frontier);
            cudaFree(frontier_count);
            cudaFree(next_frontier_count);
            cudaFree(candidate_frontier);
            cudaFree(frontier_flags);
            cudaFree(block_compact_frontier);
            cudaFree(block_counts);
            cudaFree(block_offsets);
            cudaFree(visited);
            cudaFree(out);
            if (alloc_mode == kAllocGids) {
              gids_sim::gids_free_array(&edge_storage);
            } else {
              cudaFree(edge_data);
            }
            return 1;
          }
          frontier_bfs_atomic_queue_kernel<<<
              grid, static_cast<unsigned>(block_size)>>>(
              edge_data, row_offsets, frontier, frontier_count, next_frontier,
              next_frontier_count, visited, out,
              static_cast<std::uint32_t>(frontier_capacity64),
              static_cast<std::uint32_t>(entries),
              static_cast<std::uint32_t>(iter));
          std::uint32_t *tmp = frontier;
          frontier = next_frontier;
          next_frontier = tmp;
          tmp = frontier_count;
          frontier_count = next_frontier_count;
          next_frontier_count = tmp;
        } else if (mode == kModeFrontierBfsPrefixCompact ||
                   mode == kModeFrontierBfsMultiPrefixCompact) {
          frontier_bfs_prefix_flag_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
              edge_data, row_offsets, frontier, frontier_count,
              candidate_frontier, frontier_flags, visited, out,
              static_cast<std::uint32_t>(requests),
              static_cast<std::uint32_t>(entries),
              static_cast<std::uint32_t>(iter));
        if (!check_cuda(cudaGetLastError(), "gids prefix flag kernel launch")) {
          cudaFree(row_offsets);
          cudaFree(frontier);
          cudaFree(next_frontier);
          cudaFree(frontier_count);
          cudaFree(next_frontier_count);
          cudaFree(candidate_frontier);
          cudaFree(frontier_flags);
          cudaFree(block_compact_frontier);
          cudaFree(block_counts);
          cudaFree(block_offsets);
          cudaFree(visited);
          cudaFree(out);
          if (alloc_mode == kAllocGids) {
            gids_sim::gids_free_array(&edge_storage);
          } else {
            cudaFree(edge_data);
          }
          return 1;
        }
        if (mode == kModeFrontierBfsPrefixCompact) {
          frontier_bfs_prefix_compact_kernel<<<
              1, static_cast<unsigned>(block_size),
              static_cast<unsigned>(block_size * sizeof(std::uint32_t))>>>(
              candidate_frontier, frontier_flags, frontier_count, next_frontier,
              next_frontier_count, static_cast<std::uint32_t>(requests),
              static_cast<std::uint32_t>(entries));
        } else {
          frontier_bfs_block_local_compact_kernel<<<
              grid, static_cast<unsigned>(block_size),
              static_cast<unsigned>(block_size * sizeof(std::uint32_t))>>>(
              candidate_frontier, frontier_flags, frontier_count,
              block_compact_frontier, block_counts,
              static_cast<std::uint32_t>(requests));
          frontier_bfs_block_count_scan_kernel<<<
              1, static_cast<unsigned>(block_size),
              static_cast<unsigned>(block_size * sizeof(std::uint32_t))>>>(
              block_counts, block_offsets, next_frontier_count, grid);
          frontier_bfs_block_scatter_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
              block_compact_frontier, candidate_frontier, block_counts,
              block_offsets, next_frontier, next_frontier_count, grid,
              static_cast<std::uint32_t>(entries));
        }
        std::uint32_t *tmp = frontier;
        frontier = next_frontier;
        next_frontier = tmp;
        tmp = frontier_count;
        frontier_count = next_frontier_count;
        next_frontier_count = tmp;
      } else if (mode == kModeFrontierBfsCompact) {
        frontier_bfs_compact_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
            edge_data, row_offsets, frontier, frontier_count, next_frontier,
            next_frontier_count, visited, out,
            static_cast<std::uint32_t>(requests),
            static_cast<std::uint32_t>(entries),
            static_cast<std::uint32_t>(iter));
        std::uint32_t *tmp = frontier;
        frontier = next_frontier;
        next_frontier = tmp;
        tmp = frontier_count;
        frontier_count = next_frontier_count;
        next_frontier_count = tmp;
      } else if (mode == kModeFrontierBfsDynamic) {
        frontier_bfs_dynamic_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
            edge_data, row_offsets, frontier, next_frontier, visited, out,
            static_cast<std::uint32_t>(requests),
            static_cast<std::uint32_t>(entries),
            static_cast<std::uint32_t>(iter));
        std::uint32_t *tmp = frontier;
        frontier = next_frontier;
        next_frontier = tmp;
      } else {
        frontier_bfs_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
            edge_data, row_offsets, frontier, visited, out,
            static_cast<std::uint32_t>(requests),
            static_cast<std::uint32_t>(entries));
      }
      if (!check_cuda(cudaGetLastError(), "gids frontier kernel launch")) {
        cudaFree(row_offsets);
        cudaFree(frontier);
        cudaFree(next_frontier);
        cudaFree(frontier_count);
        cudaFree(next_frontier_count);
        cudaFree(candidate_frontier);
        cudaFree(frontier_flags);
        cudaFree(block_compact_frontier);
        cudaFree(block_counts);
        cudaFree(block_offsets);
        cudaFree(visited);
        cudaFree(out);
        if (alloc_mode == kAllocGids) {
          gids_sim::gids_free_array(&edge_storage);
        } else {
          cudaFree(edge_data);
        }
        return 1;
      }
    }
    if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize frontier")) {
      cudaFree(row_offsets);
      cudaFree(frontier);
      cudaFree(next_frontier);
      cudaFree(frontier_count);
      cudaFree(next_frontier_count);
      cudaFree(candidate_frontier);
      cudaFree(frontier_flags);
      cudaFree(block_compact_frontier);
      cudaFree(block_counts);
      cudaFree(block_offsets);
      cudaFree(visited);
      cudaFree(out);
      if (alloc_mode == kAllocGids) {
        gids_sim::gids_free_array(&edge_storage);
      } else {
        cudaFree(edge_data);
      }
      return 1;
    }

      std::uint32_t host_final_frontier_count = static_cast<std::uint32_t>(requests);
      if ((mode == kModeFrontierBfsCompact ||
           mode == kModeFrontierBfsPrefixCompact ||
           mode == kModeFrontierBfsMultiPrefixCompact ||
           mode == kModeFrontierBfsAtomicQueue) &&
          !check_cuda(cudaMemcpy(&host_final_frontier_count, frontier_count,
                                 sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
                      "cudaMemcpy final frontier_count")) {
      cudaFree(row_offsets);
      cudaFree(frontier);
      cudaFree(next_frontier);
      cudaFree(frontier_count);
      cudaFree(next_frontier_count);
      cudaFree(candidate_frontier);
      cudaFree(frontier_flags);
      cudaFree(block_compact_frontier);
      cudaFree(block_counts);
      cudaFree(block_offsets);
      cudaFree(visited);
      cudaFree(out);
      if (alloc_mode == kAllocGids) {
        gids_sim::gids_free_array(&edge_storage);
      } else {
        cudaFree(edge_data);
      }
      return 1;
    }

      std::vector<std::uint32_t> host_out(frontier_capacity);
      if (!check_cuda(cudaMemcpy(host_out.data(), out,
                                 frontier_bytes,
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy frontier out")) {
      cudaFree(row_offsets);
      cudaFree(frontier);
      cudaFree(next_frontier);
      cudaFree(frontier_count);
      cudaFree(next_frontier_count);
      cudaFree(candidate_frontier);
      cudaFree(frontier_flags);
      cudaFree(block_compact_frontier);
      cudaFree(block_counts);
      cudaFree(block_offsets);
      cudaFree(visited);
      cudaFree(out);
      if (alloc_mode == kAllocGids) {
        gids_sim::gids_free_array(&edge_storage);
      } else {
        cudaFree(edge_data);
      }
      return 1;
    }

      double checksum = 0.0;
      std::size_t checksum_items = host_out.size();
      if (mode == kModeFrontierBfsCompact ||
          mode == kModeFrontierBfsPrefixCompact ||
          mode == kModeFrontierBfsMultiPrefixCompact ||
          mode == kModeFrontierBfsAtomicQueue) {
        checksum_items = static_cast<std::size_t>(host_final_frontier_count);
        if (checksum_items > host_out.size()) checksum_items = host_out.size();
      }
      for (std::size_t i = 0; i < checksum_items; ++i) {
        if (mode == kModeFrontierBfsAtomicQueue) {
          checksum += static_cast<double>(host_out[i]);
        } else {
          checksum += static_cast<double>(host_out[i]) *
                      static_cast<double>((i & 31u) + 1u);
        }
      }

    std::printf("gids_graph_embedding_proxy mode=%s alloc=%s pattern=%s "
                "requests=%llu entries=%llu dim=%llu locality=%llu "
                "iters=%llu block_size=%llu record_bytes=%llu "
                "storage_bytes=%llu stride=%llu seed=%llu "
                "final_frontier=%u checksum=%0.6f\n",
                mode_name(mode), alloc_name(alloc_mode), pattern_name(pattern),
                static_cast<unsigned long long>(requests),
                static_cast<unsigned long long>(entries),
                static_cast<unsigned long long>(dim),
                static_cast<unsigned long long>(locality),
                static_cast<unsigned long long>(iters),
                static_cast<unsigned long long>(block_size),
                static_cast<unsigned long long>(record_bytes),
                static_cast<unsigned long long>(storage_bytes),
                static_cast<unsigned long long>(stride),
                static_cast<unsigned long long>(seed),
                host_final_frontier_count, checksum);

    cudaFree(row_offsets);
    cudaFree(frontier);
    cudaFree(next_frontier);
    cudaFree(frontier_count);
    cudaFree(next_frontier_count);
    cudaFree(candidate_frontier);
    cudaFree(frontier_flags);
    cudaFree(block_compact_frontier);
    cudaFree(block_counts);
    cudaFree(block_offsets);
    cudaFree(visited);
    cudaFree(out);
    if (alloc_mode == kAllocGids) {
      gids_sim::gids_free_array(&edge_storage);
    } else {
      cudaFree(edge_data);
    }
    return 0;
  }

  gids_sim::gids_array<float> storage;
  float *storage_data = nullptr;
  if (alloc_mode == kAllocGids) {
    if (!check_cuda(gids_sim::gids_malloc_array(
                        &storage, static_cast<std::size_t>(storage_elems),
                        "gids_graph_embedding_proxy"),
                      "gids_malloc_array storage")) {
        return 1;
      }
      storage_data = storage.data;
      if (!check_cuda(cudaMemset(storage_data, 0,
                                 static_cast<std::size_t>(storage_bytes)),
                      "cudaMemset gids storage")) {
        gids_sim::gids_free_array(&storage);
        return 1;
      }
    } else {
    if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&storage_data),
                               static_cast<std::size_t>(storage_bytes)),
                    "cudaMalloc native storage")) {
      return 1;
    }
    if (!check_cuda(cudaMemset(storage_data, 0,
                               static_cast<std::size_t>(storage_bytes)),
                    "cudaMemset native storage")) {
      cudaFree(storage_data);
      return 1;
    }
  }

  std::uint32_t *src = nullptr;
  std::uint32_t *dst = nullptr;
  float *out = nullptr;
  if (!check_cuda(cudaMalloc(reinterpret_cast<void **>(&src),
                             host_src.size() * sizeof(std::uint32_t)),
                  "cudaMalloc src") ||
      !check_cuda(cudaMalloc(reinterpret_cast<void **>(&dst),
                             host_dst.size() * sizeof(std::uint32_t)),
                  "cudaMalloc dst") ||
      !check_cuda(cudaMalloc(reinterpret_cast<void **>(&out),
                             static_cast<std::size_t>(requests) * sizeof(float)),
                  "cudaMalloc out")) {
    cudaFree(src);
    cudaFree(dst);
    cudaFree(out);
    if (alloc_mode == kAllocGids) {
      gids_sim::gids_free_array(&storage);
    } else {
      cudaFree(storage_data);
    }
    return 1;
  }
  if (!check_cuda(cudaMemcpy(src, host_src.data(),
                             host_src.size() * sizeof(std::uint32_t),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy src") ||
      !check_cuda(cudaMemcpy(dst, host_dst.data(),
                             host_dst.size() * sizeof(std::uint32_t),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy dst") ||
      !check_cuda(cudaMemset(out, 0,
                             static_cast<std::size_t>(requests) * sizeof(float)),
                  "cudaMemset out")) {
    cudaFree(src);
    cudaFree(dst);
    cudaFree(out);
    if (alloc_mode == kAllocGids) {
      gids_sim::gids_free_array(&storage);
    } else {
      cudaFree(storage_data);
    }
    return 1;
  }

  std::uint32_t grid =
      static_cast<std::uint32_t>((requests + block_size - 1) / block_size);
  for (std::uint64_t iter = 0; iter < iters; ++iter) {
    if (mode == kModeEmbedding) {
      embedding_gather_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
          storage_data, src, out, static_cast<std::uint32_t>(requests),
          static_cast<std::uint32_t>(dim));
    } else {
      graph_feature_fetch_kernel<<<grid, static_cast<unsigned>(block_size)>>>(
          storage_data, src, dst, out, static_cast<std::uint32_t>(requests),
          static_cast<std::uint32_t>(dim));
    }
    if (!check_cuda(cudaGetLastError(), "gids graph kernel launch")) {
      cudaFree(src);
      cudaFree(dst);
      cudaFree(out);
      if (alloc_mode == kAllocGids) {
        gids_sim::gids_free_array(&storage);
      } else {
        cudaFree(storage_data);
      }
      return 1;
    }
  }
  if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
    cudaFree(src);
    cudaFree(dst);
    cudaFree(out);
    if (alloc_mode == kAllocGids) {
      gids_sim::gids_free_array(&storage);
    } else {
      cudaFree(storage_data);
    }
    return 1;
  }

  std::vector<float> host_out(static_cast<std::size_t>(requests));
  if (!check_cuda(cudaMemcpy(host_out.data(), out,
                             host_out.size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy out")) {
    cudaFree(src);
    cudaFree(dst);
    cudaFree(out);
    if (alloc_mode == kAllocGids) {
      gids_sim::gids_free_array(&storage);
    } else {
      cudaFree(storage_data);
    }
    return 1;
  }
  double checksum = 0.0;
  for (std::size_t i = 0; i < host_out.size(); ++i) {
    checksum += static_cast<double>(host_out[i]) *
                static_cast<double>((i & 31u) + 1u);
  }

  std::printf("gids_graph_embedding_proxy mode=%s alloc=%s pattern=%s "
              "requests=%llu entries=%llu dim=%llu locality=%llu "
              "iters=%llu block_size=%llu record_bytes=%llu storage_bytes=%llu "
              "stride=%llu seed=%llu checksum=%0.6f\n",
              mode_name(mode), alloc_name(alloc_mode), pattern_name(pattern),
              static_cast<unsigned long long>(requests),
              static_cast<unsigned long long>(entries),
              static_cast<unsigned long long>(dim),
              static_cast<unsigned long long>(locality),
              static_cast<unsigned long long>(iters),
              static_cast<unsigned long long>(block_size),
              static_cast<unsigned long long>(record_bytes),
              static_cast<unsigned long long>(storage_bytes),
              static_cast<unsigned long long>(stride),
              static_cast<unsigned long long>(seed), checksum);

  cudaFree(src);
  cudaFree(dst);
  cudaFree(out);
  if (alloc_mode == kAllocGids) {
    gids_sim::gids_free_array(&storage);
  } else {
    cudaFree(storage_data);
  }
  return 0;
}
