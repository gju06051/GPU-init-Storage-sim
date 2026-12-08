// CPU-only tests for the BaM-compatible shim headers (gids/include/bam_compat).
//
// Built by scripts/test_bam_compat_header.py with g++ -Werror -pedantic against
// a fake CUDA runtime and a fake gidsSimStorage* ABI. Fake device memory is
// host memory, so the device-side records (array_d_t, range_d_t) and the
// device read path (seq_read, bam_ptr/bam_ref) execute on the host; __trap()
// is routed through gids_bam_compat::trap_hook() and throws here. The tests
// check API shape, BaM semantics (find_range, offsets) and validation; they do
// not model GPU timing or the simulator's cache.

#include <page_cache.h>
#include <bafs_ptr.h>
#include <event.h>
#include <nvm_queue.h>
#include <util.h>

#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

// ---------------------------------------------------------------------------
// API shape checks (compile-time).
// ---------------------------------------------------------------------------
static_assert(std::is_constructible<Controller, const char *, uint32_t, uint32_t, uint64_t,
                                    uint64_t>::value, "BaM Controller ctor signature");
static_assert(std::is_constructible<page_cache_t, uint64_t, uint64_t, uint32_t, const Controller &,
                                    uint64_t, const std::vector<Controller *> &>::value,
              "BaM page_cache_t ctor signature");
static_assert(std::is_constructible<range_t<uint64_t>, uint64_t, uint64_t, uint64_t, uint64_t,
                                    uint64_t, uint64_t, page_cache_t *, uint32_t>::value,
              "BaM range_t ctor signature (dist defaulted)");
static_assert(std::is_constructible<range_t<uint64_t>, uint64_t, uint64_t, uint64_t, uint64_t,
                                    uint64_t, uint64_t, page_cache_t *, uint32_t, data_dist_t>::value,
              "BaM range_t ctor signature (explicit dist)");
static_assert(std::is_constructible<array_t<uint64_t>, uint64_t, uint64_t,
                                    const std::vector<range_t<uint64_t> *> &, uint32_t>::value,
              "BaM array_t ctor signature");
static_assert(std::is_same<decltype(std::declval<const array_d_t<uint64_t> &>()[0]), uint64_t>::value,
              "array_d_t::operator[] returns T");
static_assert(std::is_same<decltype(std::declval<const array_d_t<uint64_t> &>().seq_read(0)),
                           uint64_t>::value, "seq_read returns T");
static_assert(std::is_same<decltype(std::declval<bam_ptr<uint64_t> &>()[0]), bam_ref<uint64_t> >::value,
              "non-const bam_ptr::operator[] returns the element proxy");
static_assert(std::is_same<decltype(std::declval<const bam_ptr<uint64_t> &>()[0]), uint64_t>::value,
              "const bam_ptr::operator[] returns T");
static_assert(std::is_convertible<bam_ref<uint64_t>, uint64_t>::value, "proxy reads convert to T");
static_assert(std::is_same<decltype(std::declval<bam_ptr<uint64_t> &>().memref(0)), uint64_t *>::value,
              "memref returns T*");
static_assert(std::is_trivially_copyable<range_d_t<uint64_t> >::value, "range_d_t is memcpy'd");
static_assert(std::is_trivially_copyable<range_d_t<float> >::value, "range_d_t<float> is memcpy'd");
static_assert(std::is_trivially_copyable<array_d_t<uint32_t> >::value, "array_d_t is memcpy'd");
static_assert(std::is_trivially_copyable<QueuePair>::value, "QueuePair is memcpy'd to d_qps");
static_assert(std::is_trivially_copyable<page_cache_d_t>::value, "page_cache_d_t is memcpy'd");
static_assert(std::is_trivially_copyable<ControllerDeviceRecord>::value,
              "the Controller device mirror is memcpy'd");
static_assert(!std::is_trivially_copyable<Controller>::value,
              "Controller owns std::string/BufferPtr: never the source of a cudaMemcpy");
static_assert(std::is_same<decltype(std::declval<const Controller &>().device_record()),
                           ControllerDeviceRecord>::value, "device_record() builds the mirror");
static_assert(!std::is_copy_constructible<range_t<uint64_t> >::value, "range_t owns storage");
static_assert(std::is_same<decltype(NVM_IO_READ), enum nvm_io_command_set>::value, "opcode enum");
static_assert(sizeof(nvm_cmd_t) == 64 && sizeof(nvm_cpl_t) == 16, "NVMe entry sizes");

// ---------------------------------------------------------------------------
// Fake CUDA runtime and storage ABI.
// ---------------------------------------------------------------------------
namespace fake {
struct Registration { void *address; std::uint64_t bytes; std::uint64_t offset; };
struct Extent { std::uint64_t offset; std::uint64_t bytes; };
std::map<void *, std::size_t> allocations;
std::map<std::uint64_t, Registration> registrations;
std::vector<Extent> reserved;
std::vector<std::uint64_t> requested_offsets;
unsigned malloc_calls = 0, free_calls = 0, copy_calls = 0, sync_calls = 0, memset_calls = 0;
unsigned register_calls = 0, unregister_calls = 0, host_alloc_calls = 0, host_free_calls = 0;
int unregister_result = GIDS_STORAGE_SUCCESS;
std::uint64_t next_id = 1, next_offset = 0;
std::uint64_t page_size = 4096;

void empty() {
  assert(allocations.empty());
  assert(registrations.empty());
}
}  // namespace fake

cudaError_t cudaMalloc(void **address, std::size_t bytes) {
  ++fake::malloc_calls;
  void *value = std::calloc(1, bytes ? bytes : 1);
  if (!value) return cudaErrorMemoryAllocation;
  fake::allocations[value] = bytes;
  *address = value;
  return cudaSuccess;
}

cudaError_t cudaFree(void *address) {
  ++fake::free_calls;
  if (!address) return cudaSuccess;
  const auto found = fake::allocations.find(address);
  assert(found != fake::allocations.end());
  for (const auto &entry : fake::registrations)
    assert(entry.second.address != address);  // unregister must precede free
  fake::allocations.erase(found);
  std::free(address);
  return cudaSuccess;
}

cudaError_t cudaMemcpy(void *destination, const void *source, std::size_t bytes, cudaMemcpyKind) {
  ++fake::copy_calls;
  std::memcpy(destination, source, bytes);
  return cudaSuccess;
}

cudaError_t cudaMemset(void *destination, int value, std::size_t bytes) {
  ++fake::memset_calls;
  std::memset(destination, value, bytes);
  return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() {
  ++fake::sync_calls;
  return cudaSuccess;
}

cudaError_t cudaHostAlloc(void **address, std::size_t bytes, unsigned int) {
  ++fake::host_alloc_calls;
  *address = std::calloc(1, bytes ? bytes : 1);
  return *address ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t cudaFreeHost(void *address) {
  ++fake::host_free_calls;
  std::free(address);
  return cudaSuccess;
}

struct gids_test_cuda_event { unsigned sequence; };
static unsigned event_sequence = 0;
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, int) {
  *event = new gids_test_cuda_event{0};
  return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t) {
  event->sequence = ++event_sequence;
  return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
  delete event;
  return cudaSuccess;
}
cudaError_t cudaEventElapsedTime(float *milliseconds, cudaEvent_t start, cudaEvent_t end) {
  *milliseconds = static_cast<float>(end->sequence - start->sequence) * 1000.0f;
  return cudaSuccess;
}

extern "C" std::uint32_t gidsSimStorageApiVersion() { return GIDS_STORAGE_API_VERSION; }

// Mirrors the simulator registry: page-aligned offsets, no overlapping
// logical extents (reservations persist after unregister), auto offsets.
extern "C" int gidsSimStorageRegister(std::uint64_t address, std::uint64_t bytes,
                                      std::uint64_t requested_offset, std::uint64_t *actual_offset,
                                      std::uint64_t *registration_id) {
  ++fake::register_calls;
  fake::requested_offsets.push_back(requested_offset);
  void *pointer = reinterpret_cast<void *>(static_cast<std::uintptr_t>(address));
  assert(fake::allocations.at(pointer) == bytes);
  const std::uint64_t rounded = ((bytes + fake::page_size - 1) / fake::page_size) * fake::page_size;
  const std::uint64_t offset =
      requested_offset == GIDS_STORAGE_AUTO_OFFSET ? fake::next_offset : requested_offset;
  if (offset % fake::page_size != 0) return GIDS_STORAGE_INVALID_VALUE;
  for (const fake::Extent &extent : fake::reserved)
    if (offset < extent.offset + extent.bytes && extent.offset < offset + rounded)
      return GIDS_STORAGE_INVALID_VALUE;
  const std::uint64_t id = fake::next_id++;
  fake::reserved.push_back({offset, rounded});
  fake::registrations[id] = {pointer, bytes, offset};
  if (offset + rounded > fake::next_offset) fake::next_offset = offset + rounded;
  *actual_offset = offset;
  *registration_id = id;
  return GIDS_STORAGE_SUCCESS;
}

extern "C" int gidsSimStorageUnregister(std::uint64_t registration_id) {
  ++fake::unregister_calls;
  if (fake::unregister_result != GIDS_STORAGE_SUCCESS) return fake::unregister_result;
  assert(fake::registrations.erase(registration_id) == 1);
  return GIDS_STORAGE_SUCCESS;
}

// ---------------------------------------------------------------------------
// Test helpers.
// ---------------------------------------------------------------------------
struct trap_exception : std::runtime_error {
  explicit trap_exception(const char *message) : std::runtime_error(message) {}
};

static void throwing_trap(const char *message) { throw trap_exception(message); }

static std::string scratch_dir;

static std::string write_file(const std::string &name, const std::vector<std::uint64_t> &values,
                              std::size_t header_bytes = 0) {
  const std::string path = scratch_dir + "/" + name;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  assert(out.is_open());
  for (std::size_t i = 0; i < header_bytes; ++i) out.put(static_cast<char>(0xAB));
  out.write(reinterpret_cast<const char *>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(std::uint64_t)));
  assert(out.good());
  return path;
}

static std::vector<std::uint64_t> sequence(std::uint64_t first, std::size_t count) {
  std::vector<std::uint64_t> values(count);
  for (std::size_t i = 0; i < count; ++i) values[i] = first + i;
  return values;
}

template <typename Callable>
static std::string expect_throw(Callable &&callable) {
  try {
    callable();
  } catch (const std::exception &error) {
    return error.what();
  }
  assert(false && "expected an exception");
  return "";
}

template <typename Callable>
static std::string expect_trap(Callable &&callable) {
  try {
    callable();
  } catch (const trap_exception &error) {
    return error.what();
  }
  assert(false && "expected a trap");
  return "";
}

static bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

static void set_env(const char *name, const std::string &value) {
  assert(setenv(name, value.c_str(), 1) == 0);
}

// Reference implementation of BaM's array_d_t::find_range (page_cache.h:1318).
static int64_t bam_find_range(const std::vector<std::pair<uint64_t, uint64_t> > &ranges, size_t i) {
  for (size_t k = 0; k < ranges.size(); k++)
    if (ranges[k].first <= i && ranges[k].second > i) return static_cast<int64_t>(k);
  return -1;
}

// ---------------------------------------------------------------------------
// Scenarios.
// ---------------------------------------------------------------------------

// array/main.cu:93-135 and bfs/main.cu:1459-1484 construction, unmodified
// member access included.
static void test_ctor_signatures() {
  struct { uint32_t n_ctrls = 2, nvmNamespace = 1, cudaDevice = 0; size_t queueDepth = 16,
           numQueues = 2, pageSize = 4096, numPages = 16384; uint64_t numElems = 1 << 16;
           size_t ofileoffset = 1ULL << 30; } settings;  // distinct pages: offsets are never reused
  const char *const sam_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1"};

  std::vector<Controller *> ctrls(settings.n_ctrls);
  for (size_t i = 0; i < settings.n_ctrls; i++)
    ctrls[i] = new Controller(sam_ctrls_paths[i], settings.nvmNamespace, settings.cudaDevice,
                              settings.queueDepth, settings.numQueues);
  assert(ctrls[0]->ctrl->page_size == 4096 && ctrls[0]->page_size == 4096);
  assert(ctrls[0]->ns.lba_data_size == 512 && ctrls[0]->blk_size == 512 && ctrls[0]->blk_size_log == 9);
  assert(ctrls[0]->n_qps == 2 && ctrls[0]->d_qps != nullptr && ctrls[0]->d_ctrl_ptr != nullptr);
  assert(ctrls[0]->d_qps[1].block_size_log == 9 && ctrls[0]->d_qps[1].qp_id == 2);
  assert(ctrls[0]->queue_counter == 0 && ctrls[0]->access_counter == 0);
  assert((ctrls[0]->d_qps + 1) == &ctrls[0]->d_qps[1]);  // pointer arithmetic stays valid
  {  // d_ctrl_ptr holds the POD mirror, not a byte copy of the host record
    assert(fake::allocations.at(ctrls[0]->d_ctrl_ptr) == sizeof(ControllerDeviceRecord));
    assert(fake::allocations.at(ctrls[0]->d_ctrl_ptr) != sizeof(Controller));
    ControllerDeviceRecord mirror;
    std::memcpy(&mirror, ctrls[0]->d_ctrl_ptr, sizeof(mirror));  // fake device memory is host memory
    assert(mirror.n_qps == 2 && mirror.n_sqs == 2 && mirror.n_cqs == 2 && mirror.d_qps == ctrls[0]->d_qps);
    assert(mirror.page_size == 4096 && mirror.blk_size == 512 && mirror.blk_size_log == 9);
    assert(mirror.lba_data_size == 512 && mirror.ns_id == settings.nvmNamespace && mirror.deviceId == 0);
    assert(mirror.access_counter == 0 && mirror.queue_counter == 0 && mirror.pad_ == 0);
    const ControllerDeviceRecord rebuilt = ctrls[0]->device_record();
    assert(std::memcmp(&rebuilt, &mirror, sizeof(mirror)) == 0);
    assert(ctrls[1]->device_record().d_qps == ctrls[1]->d_qps && ctrls[1]->d_qps != ctrls[0]->d_qps);
  }
  ctrls[0]->print_reset_stats();

  {  // array/main.cu
    uint64_t page_size = settings.pageSize;
    uint64_t n_pages = settings.numPages;
    page_cache_t h_pc(page_size, n_pages, settings.cudaDevice, ctrls[0][0], (uint64_t)64, ctrls);
    page_cache_t *d_pc = (page_cache_t *)(h_pc.d_pc_ptr);
    assert(d_pc != nullptr);
    assert(h_pc.pdt.n_pages == n_pages && h_pc.pdt.page_size == page_size && h_pc.pdt.page_size_log == 12);
    assert(h_pc.pdt.d_ctrls != nullptr && h_pc.pdt.n_ctrls == 2 && h_pc.pdt.base_addr != nullptr);
    assert(h_pc.pdt.d_ctrls[1] == ctrls[1]->d_ctrl_ptr);
    assert(h_pc.pdt.n_blocks_per_page == 8 && h_pc.pdt.n_ranges_bits == 6 && h_pc.pdt.n_ranges_mask == 63);
#define TYPE uint64_t
    uint64_t n_elems = settings.numElems;
    uint64_t t_size = n_elems * sizeof(TYPE);
    range_t<uint64_t> h_range((uint64_t)0, (uint64_t)n_elems, (uint64_t)0, (uint64_t)(t_size / page_size),
                              (uint64_t)0, (uint64_t)page_size, &h_pc, settings.cudaDevice);
    range_t<uint64_t> *d_range = (range_t<uint64_t> *)h_range.d_range_ptr;
    assert(d_range != nullptr);
    std::vector<range_t<uint64_t> *> vr(1);
    vr[0] = &h_range;
    array_t<uint64_t> a(n_elems, 0, vr, settings.cudaDevice);
    assert(a.d_array_ptr != nullptr && a.adt.n_ranges == 1 && a.adt.n_elems == n_elems);
    assert(h_pc.pdt.n_ranges == 1 && h_range.rdt.range_id == 0);
    assert(h_range.rdt.n_elems_per_page == 512 && h_range.rdt.count == n_elems);
    assert(h_range.storage_byte_offset == 0 && h_range.storage_bytes == t_size);
    assert(fake::registrations.size() == 1 && fake::requested_offsets.back() == 0);
    a.print_reset_stats();
    h_pc.print_reset_stats();
    h_pc.flush_cache();
    h_pc.flush_cache();  // warns once
    Event before;
    Event after;
    double elapsed = after - before;
    assert(elapsed >= 0.0);
  }
  assert(fake::registrations.empty());

  {  // bfs/main.cu (heap objects, page_start from a byte offset)
    uint64_t pc_page_size = settings.pageSize;
    uint64_t pc_pages = settings.numPages;
    uint64_t edge_count = 1000;
    uint64_t edge_size = edge_count * sizeof(uint64_t);
    edge_size = edge_size + (4096 - (edge_size & 0xFFFULL));
    uint64_t n_pages = static_cast<uint64_t>(ceil(((float)edge_size) / pc_page_size));
    page_cache_t *h_pc;
    range_t<uint64_t> *h_range;
    std::vector<range_t<uint64_t> *> vec_range(1);
    array_t<uint64_t> *h_array;
    h_pc = new page_cache_t(pc_page_size, pc_pages, settings.cudaDevice, ctrls[0][0], (uint64_t)64, ctrls);
    h_range = new range_t<uint64_t>((uint64_t)0, (uint64_t)edge_count,
                                    (uint64_t)(ceil(settings.ofileoffset * 1.0 / pc_page_size)),
                                    (uint64_t)n_pages, (uint64_t)0, (uint64_t)pc_page_size, h_pc,
                                    settings.cudaDevice);
    vec_range[0] = h_range;
    h_array = new array_t<uint64_t>(edge_count, settings.ofileoffset, vec_range, settings.cudaDevice);
    assert(h_array->d_array_ptr != nullptr && h_array->adt.start_offset == settings.ofileoffset);
    assert(h_range->rdt.page_start == (1ULL << 30) / 4096 && h_range->storage_byte_offset == (1ULL << 30));
    assert(fake::requested_offsets.back() == (1ULL << 30));
    h_array->print_reset_stats();
    delete h_array;
    delete h_range;
    delete h_pc;
  }
  for (size_t i = 0; i < settings.n_ctrls; i++) delete ctrls[i];
  assert(fake::host_alloc_calls == 0);  // every mirror is a device allocation
}

// count is an exclusive end index: [index_start, count).
static void test_find_range_semantics() {
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  page_cache_t pc(4096, 16384, 0, ctrl, 64, ctrls);
  // Range A holds indices [0, 100) at page 0; B holds [100, 250) at page 1;
  // C holds [1000, 1024) at page 7 (a gap between B and C).
  range_t<uint64_t> a(0, 100, 0, 1, 0, 4096, &pc, 0);
  range_t<uint64_t> b(100, 250, 1, 1, 0, 4096, &pc, 0);
  range_t<uint64_t> c(1000, 1024, 7, 1, 0, 4096, &pc, 0);
  assert(a.storage.size() == 100 && b.storage.size() == 150 && c.storage.size() == 24);
  assert(b.storage_byte_offset == 4096 && c.storage_byte_offset == 7 * 4096);
  assert(a.rdt.range_id == 0 && b.rdt.range_id == 1 && c.rdt.range_id == 2 && pc.pdt.n_ranges == 3);
  std::vector<range_t<uint64_t> *> ranges = {&a, &b, &c};
  array_t<uint64_t> array(1024, 0, ranges, 0);
  const array_d_t<uint64_t> &adt = *array.d_array_ptr;  // fake device memory is host memory
  assert(adt.n_ranges == 3 && adt.d_ranges[1].index_start == 100 && adt.d_ranges[1].count == 250);
  const std::vector<std::pair<uint64_t, uint64_t> > reference = {{0, 100}, {100, 250}, {1000, 1024}};
  const size_t probes[] = {0, 1, 99, 100, 101, 249, 250, 251, 999, 1000, 1023, 1024, 5000, ~size_t(0)};
  for (size_t i : probes) assert(adt.find_range(i) == bam_find_range(reference, i));
  assert(adt.find_range(99) == 0 && adt.find_range(100) == 1);   // boundary belongs to the next range
  assert(adt.find_range(249) == 1 && adt.find_range(250) == -1);  // count is exclusive
  assert(adt.find_range(1000) == 2 && adt.find_range(1024) == -1);
  // get_page/get_subindex follow BaM's element arithmetic relative to index_start.
  assert(adt.d_ranges[1].get_page(100) == 0 && adt.d_ranges[1].get_subindex(101) == 8);
  assert(adt.d_ranges[1].get_page(100 + 512) == 1);
  range_d_t<uint64_t> *r_ = nullptr;
  size_t pg = 0, gid = 0;
  adt.get_page_gid(1001, r_, pg, gid);
  assert(r_ == adt.d_ranges + 2 && pg == 0 && gid == 2);
}

// Reads through the device records and every bam_ptr expression shape used
// by the benchmarks, with contents supplied by GIDS_BAM_SSD_IMAGE.
static void test_reads() {
  const std::string edges = write_file("edges.dst", sequence(1000, 600), 16);  // 16-byte BaM header
  const std::string weights = write_file("weights.val", sequence(5000, 300));
  set_env("GIDS_BAM_SSD_IMAGE", "0=" + edges + ":16;" + std::to_string(4096 * 8) + "=" + weights);
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  page_cache_t pc(4096, 16384, 0, ctrl, 64, ctrls);
  range_t<uint64_t> e0(0, 512, 0, 1, 0, 4096, &pc, 0);       // page 0: elements 0..511
  range_t<uint64_t> e1(512, 600, 1, 1, 0, 4096, &pc, 0);     // page 1: elements 512..599
  range_t<uint64_t> w(0, 300, 8, 1, 0, 4096, &pc, 0);        // page 8: weights
  assert(e0.uploaded_bytes == 512 * 8 && e1.uploaded_bytes == 88 * 8 && w.uploaded_bytes == 300 * 8);
  std::vector<range_t<uint64_t> *> edge_ranges = {&e0, &e1};
  std::vector<range_t<uint64_t> *> weight_ranges = {&w};
  array_t<uint64_t> edge_array(600, 0, edge_ranges, 0);
  array_t<uint64_t> weight_array(300, 4096 * 8, weight_ranges, 0);
  array_d_t<uint64_t> *da = edge_array.d_array_ptr;
  array_d_t<uint64_t> *dw = weight_array.d_array_ptr;
  assert(da->count_accesses == 0);

  for (size_t i : {size_t(0), size_t(1), size_t(511), size_t(512), size_t(599)}) {
    assert(da->seq_read(i) == 1000 + i);  // second range reads i - index_start
    assert((*da)[i] == 1000 + i);
  }
  assert(dw->seq_read(299) == 5299);

  bam_ptr<uint64_t> ptr(da);
  bam_ptr<uint64_t> Aptr(da), Bptr(dw);
  const uint64_t next = ptr[513];          // bfs: const EdgeT next = ptr[i];
  uint64_t next2 = ptr[2];                 // cc: EdgeT next = ptr[i];
  uint64_t val = 0;
  val += ptr[3];                           // pattern: val += ptr[i];
  uint64_t shared_mem[4] = {0, 0, 0, 0};
  shared_mem[1] = ptr[4];                  // reduction/scan: sharedMem[tid] = input[...];
  val = Aptr[5] + Bptr[5];                 // vectoradd: val = Aptr[idx] + Bptr[idx];
  uint64_t *tmp = ptr.memref(6);           // cc preload: uint64_t *tmp = ptr.memref(i);
  const bam_ptr<uint64_t> &cptr = ptr;
  assert(next == 1513 && next2 == 1002 && shared_mem[1] == 1004 && val == 1005 + 5005);
  assert(tmp == nullptr && cptr[7] == 1007);
  unsigned long long counters[2] = {0, 0};
  unsigned long long *req_count = counters;
  req_count += (*da)[1] - 1000;            // array: req_count += (*dr)[tid];
  assert(req_count == counters + 1);
  uint32_t label[2] = {0, 0};
  label[ptr[0] - 1000] = 7;                // bfs: label[next]
  assert(label[0] == 7);
  bafs_ptr<uint64_t> bptr(&edge_array, 10);
  assert(bptr[1] == 1011 && *bptr == 1010 && (bptr + 2)[0] == 1012);
  uint64_t copied[3] = {0, 0, 0};
  da->memcpy(510, 3, copied);
  assert(copied[0] == 1510 && copied[1] == 1511 && copied[2] == 1512);
  // No counting by default.
  assert(da->d_ranges[0].access_cnt == 0 && da->d_ranges[1].access_cnt == 0);
  edge_array.print_reset_stats();
}

static void test_image_parsing() {
  const std::string a = write_file("a.bin", sequence(0, 512));        // 4096 bytes
  const std::string b = write_file("b.bin", sequence(0, 1024), 16);   // 16 + 8192 bytes
  {
    const auto segments = gids_bam_compat::parse_image_spec(
        "0=" + a + ";; 0x2000=" + b + ":16 ;" + std::to_string(1 << 20) + "=" + a + ":0");
    assert(segments.size() == 3);
    assert(segments[0].offset == 0 && segments[0].skip == 0 && segments[0].length == 4096);
    assert(segments[1].offset == 8192 && segments[1].skip == 16 && segments[1].length == 8192);
    assert(segments[1].path == b);
    assert(segments[2].offset == (1u << 20) && segments[2].length == 4096);
    assert(gids_bam_compat::covering_segment(segments, 4095) == &segments[0]);
    assert(gids_bam_compat::covering_segment(segments, 4096) == nullptr);
    assert(gids_bam_compat::covering_segment(segments, 8192 + 100) == &segments[1]);
    assert(gids_bam_compat::covering_segment(segments, 16384) == nullptr);
  }
  {  // a ':' inside the path that is not a number stays part of the path
    const std::string odd = write_file("odd:name.bin", sequence(0, 8));
    const auto segments = gids_bam_compat::parse_image_spec("4096=" + odd);
    assert(segments.size() == 1 && segments[0].path == odd && segments[0].skip == 0 && segments[0].length == 64);
  }
  assert(gids_bam_compat::parse_image_spec("").empty());
  std::string message = expect_throw([&] { gids_bam_compat::parse_image_spec("0=" + a + ";4000=" + b); });
  assert(contains(message, "overlap"));
  message = expect_throw([&] { gids_bam_compat::parse_image_spec("0=" + scratch_dir + "/missing.bin"); });
  assert(contains(message, "missing.bin") && contains(message, "cannot be read"));
  message = expect_throw([&] { gids_bam_compat::parse_image_spec("0=" + a + ":5000"); });
  assert(contains(message, "skip") && contains(message, "exceeds"));
  message = expect_throw([&] { gids_bam_compat::parse_image_spec(a); });
  assert(contains(message, "<byte_offset>=<path>"));
  message = expect_throw([&] { gids_bam_compat::parse_image_spec("abc=" + a); });
  assert(contains(message, "byte offset"));
  message = expect_throw([&] { gids_bam_compat::parse_image_spec("-1=" + a); });
  assert(contains(message, "byte offset"));
  // Zero-length segments never overlap anything.
  const std::string empty_file = write_file("empty.bin", std::vector<std::uint64_t>());
  const auto zero = gids_bam_compat::parse_image_spec("0=" + a + ";0=" + empty_file);
  assert(zero.size() == 2 && zero[1].length == 0);
}

// Storage offset arithmetic, argument rejection and partial image coverage.
static void test_range_offsets() {
  const std::string data = write_file("partial.bin", sequence(0, 100));  // 800 bytes
  set_env("GIDS_BAM_SSD_IMAGE", std::to_string(3 * 4096) + "=" + data);
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  page_cache_t pc(4096, 16384, 0, ctrl, 64, ctrls);
  {
    range_t<uint32_t> r(0, 2048, 3, 2, 0, 4096, &pc, 0);  // 2048 x 4 B = 2 pages at page 3
    assert(r.storage_byte_offset == 3 * 4096 && r.storage_bytes == 8192);
    assert(fake::requested_offsets.back() == 3 * 4096 && fake::registrations.begin()->second.offset == 3 * 4096);
    assert(r.uploaded_bytes == 800);  // the segment covers only the first 800 bytes
    assert(r.storage.view().read(0) == 0 && r.storage.view().read(2) == 1);  // uint32 halves of uint64 values
    assert(r.rdt.n_elems_per_page == 1024 && r.rdt.page_size == 4096);
  }
  {
    range_t<float> f(0, 16, 5, 1, 0, 4096, &pc, 0);  // no covering segment: nothing uploaded
    assert(f.uploaded_bytes == 0 && f.storage_byte_offset == 5 * 4096 && f.storage.size() == 16);
  }
  {
    // A segment that starts inside the range (and one byte past an element
    // boundary) initialises the whole elements it covers; a second segment
    // covering the tail is also applied.
    const std::string mid = write_file("mid.bin", sequence(7000, 4));      // 32 bytes
    const std::string tail_data = write_file("tail.bin", sequence(9000, 2));  // 16 bytes
    const std::vector<gids_bam_compat::image_segment> segments = gids_bam_compat::parse_image_spec(
        std::to_string(6 * 4096 + 17) + "=" + mid + ";" + std::to_string(6 * 4096 + 512 - 16) + "=" + tail_data);
    range_t<uint64_t> m(0, 64, 6, 1, 0, 4096, &pc, 0);  // 512 bytes at page 6, not covered by env
    assert(m.uploaded_bytes == 0);
    const uint64_t uploaded = gids_bam_compat::upload_from_image(
        m.storage, segments, m.storage_byte_offset, m.storage_bytes, static_cast<const uint64_t *>(nullptr));
    // mid covers bytes [17, 49): whole elements 3..5 (bytes 24..48) come from file offsets 7..31.
    assert(uploaded == 3 * 8 + 2 * 8);
    std::uint64_t expected3 = 0;
    std::memcpy(&expected3, reinterpret_cast<const char *>(sequence(7000, 4).data()) + 7, 8);
    assert(m.storage.view().read(3) == expected3 && m.storage.view().read(2) == 0);
    assert(m.storage.view().read(62) == 9000 && m.storage.view().read(63) == 9001);
  }
  std::string message = expect_throw([&] { range_t<uint64_t> bad(0, 10, 0, 1, 512, 4096, &pc, 0); });
  assert(contains(message, "page_start_offset"));
  message = expect_throw([&] { range_t<uint64_t> bad(10, 10, 0, 1, 0, 4096, &pc, 0); });
  assert(contains(message, "exclusive end index"));
  message = expect_throw([&] { range_t<uint64_t> bad(0, 10, 0, 1, 0, 4096, nullptr, 0); });
  assert(contains(message, "page_cache_t"));
  const unsigned registrations = fake::register_calls;
  {
    range_t<uint64_t> first(0, 512, 9, 1, 0, 4096, &pc, 0);
    // A second range on the same storage pages is rejected by the registry; the
    // shim reports the offset and hints at the cause.
    message = expect_throw([&] { range_t<uint64_t> clash(0, 512, 9, 1, 0, 4096, &pc, 0); });
    assert(contains(message, "storage offset 36864") && contains(message, "non-overlapping"));
    assert(fake::register_calls == registrations + 2 && fake::registrations.size() == 1);
  }
  assert(fake::registrations.empty());
  // An exclusive-end count with a non-zero index_start allocates count - index_start elements.
  range_t<uint64_t> tail(100, 164, 11, 1, 0, 4096, &pc, 0);
  assert(tail.storage.size() == 64 && tail.storage_bytes == 512);
  // max_range is enforced by add_range.
  Controller ctrl2("/dev/libnvm1", 1, 0, 16, 1);
  std::vector<Controller *> ctrls2(1, &ctrl2);
  page_cache_t small(4096, 16384, 0, ctrl2, 1, ctrls2);
  range_t<uint64_t> only(0, 8, 20, 1, 0, 4096, &small, 0);
  const unsigned before_frees = fake::free_calls;
  message = expect_throw([&] { range_t<uint64_t> extra(0, 8, 21, 1, 0, 4096, &small, 0); });
  assert(contains(message, "max_range"));
  assert(fake::free_calls > before_frees && fake::registrations.size() == 2);  // extra's storage released
}

static void test_validation_strict() {
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  std::string message = expect_throw([&] { page_cache_t pc(8192, 8192, 0, ctrl, 64, ctrls); });
  assert(contains(message, "8192") && contains(message, "GIDS_CACHE_PAGE_SIZE=4096"));
  message = expect_throw([&] { page_cache_t pc(4096, 1024, 0, ctrl, 64, ctrls); });
  assert(contains(message, "1024 pages") && contains(message, std::to_string(1024 * 4096) + " B"));
  assert(contains(message, "16384 pages") && contains(message, std::to_string(64 << 20) + " B"));
  assert(contains(message, "GIDS_CACHE_CAPACITY_BYTES"));
  message = expect_throw([&] { page_cache_t pc(4096, 0, 0, ctrl, 64, ctrls); });
  assert(contains(message, "Can't have such page size or number of pages"));
  { page_cache_t ok(4096, 16384, 0, ctrl, 64, ctrls); }
  set_env("GIDS_CACHE_PAGES", "1000");
  message = expect_throw([&] { page_cache_t pc(4096, 16384, 0, ctrl, 64, ctrls); });
  assert(contains(message, "GIDS_CACHE_PAGES") && contains(message, "1000 pages"));
  { page_cache_t ok(4096, 1000, 0, ctrl, 64, ctrls); }
  assert(unsetenv("GIDS_CACHE_PAGES") == 0);
  set_env("GIDS_CACHE_CAPACITY_BYTES", "8388608");
  { page_cache_t ok(4096, 2048, 0, ctrl, 64, ctrls); }
  set_env("GIDS_CACHE_PAGE_SIZE", "8192");
  {
    Controller big("/dev/libnvm0", 1, 0, 16, 1);
    assert(big.page_size == 8192 && big.ctrl->page_size == 8192);
    std::vector<Controller *> bigs(1, &big);
    page_cache_t ok(8192, 1024, 0, big, 64, bigs);
    assert(ok.pdt.page_size_log == 13);
  }
  assert(unsetenv("GIDS_CACHE_PAGE_SIZE") == 0 && unsetenv("GIDS_CACHE_CAPACITY_BYTES") == 0);
  set_env("GIDS_SQ_DEPTH", "32");
  message = expect_throw([&] { Controller bad("/dev/libnvm0", 1, 0, 16, 1); });
  assert(contains(message, "queueDepth 16") && contains(message, "GIDS_SQ_DEPTH=32"));
  { Controller ok("/dev/libnvm0", 1, 0, 32, 4); assert(ok.n_qps == 4 && ok.queue_depth == 32); }
  assert(unsetenv("GIDS_SQ_DEPTH") == 0);
  message = expect_throw([&] { Controller bad("/dev/libnvm0", 1, 0, 16, 0); });
  assert(contains(message, "numQueues"));
  set_env("GIDS_NUM_QUEUES", "8");
  {
    Controller c0("/dev/libnvm0", 1, 0, 16, 4), c1("/dev/libnvm1", 1, 0, 16, 4);
    std::vector<Controller *> two = {&c0, &c1};
    page_cache_t ok(4096, 16384, 0, c0, 64, two);
    std::vector<Controller *> one = {&c0};
    message = expect_throw([&] { page_cache_t pc(4096, 16384, 0, c0, 64, one); });
    assert(contains(message, "4 queue pairs") && contains(message, "GIDS_NUM_QUEUES=8"));
  }
  assert(unsetenv("GIDS_NUM_QUEUES") == 0);
  set_env("GIDS_CACHE_PAGE_SIZE", "abc");
  message = expect_throw([&] { Controller bad("/dev/libnvm0", 1, 0, 16, 1); });
  assert(contains(message, "GIDS_CACHE_PAGE_SIZE") && contains(message, "unsigned integer"));
  assert(unsetenv("GIDS_CACHE_PAGE_SIZE") == 0);
  message = expect_throw([&] { page_cache_t pc(4096, 16384, 0, ctrl, 0, ctrls); });
  assert(contains(message, "max_range"));
  std::vector<Controller *> none;
  message = expect_throw([&] { page_cache_t pc(4096, 16384, 0, ctrl, 64, none); });
  assert(contains(message, "at least one Controller"));
}

// GIDS_BAM_COMPAT_STRICT=0 turns the same mismatches into warnings.
static void test_validation_lenient() {
  set_env("GIDS_BAM_COMPAT_STRICT", "0");
  set_env("GIDS_SQ_DEPTH", "32");
  set_env("GIDS_NUM_QUEUES", "8");
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  page_cache_t pc(8192, 100, 0, ctrl, 64, ctrls);
  assert(pc.pdt.page_size == 8192 && pc.pdt.n_pages == 100);
  // Argument errors that are not environment mismatches still throw.
  std::string message = expect_throw([&] { range_t<uint64_t> bad(0, 10, 0, 1, 512, 8192, &pc, 0); });
  assert(contains(message, "page_start_offset"));
  set_env("GIDS_BAM_COMPAT_STRICT", "1");
  message = expect_throw([&] { Controller bad("/dev/libnvm0", 1, 0, 16, 1); });
  assert(contains(message, "GIDS_SQ_DEPTH"));
  // Every false spelling the simulator accepts is lenient too.
  for (const char *spelling : {"false", "No", "OFF", " off "}) {
    set_env("GIDS_BAM_COMPAT_STRICT", spelling);
    Controller lenient("/dev/libnvm0", 1, 0, 16, 1);
    assert(lenient.n_qps == 1);
  }
}

// GIDS_BAM_COMPAT_STRICT / GIDS_BAM_COMPAT_COUNT_ACCESSES accept exactly the
// simulator's boolean spellings (gids_env_parse.h) and reject everything else.
static void test_env_bool() {
  using gids_bam_compat::env_bool;
  using gids_bam_compat::parse_bool;
  for (const char *spelling : {"1", "true", "TRUE", "True", "yes", "YES", "on", "On", " 1 ", "\ttrue\n"}) {
    assert(parse_bool(spelling, "x") == true);
    set_env("GIDS_BAM_COMPAT_STRICT", spelling);
    set_env("GIDS_BAM_COMPAT_COUNT_ACCESSES", spelling);
    assert(gids_bam_compat::strict() && gids_bam_compat::count_accesses_enabled());
  }
  for (const char *spelling : {"0", "false", "FALSE", "False", "no", "NO", "off", "Off", " 0 ", "\nfalse "}) {
    assert(parse_bool(spelling, "x") == false);
    set_env("GIDS_BAM_COMPAT_STRICT", spelling);
    set_env("GIDS_BAM_COMPAT_COUNT_ACCESSES", spelling);
    assert(!gids_bam_compat::strict() && !gids_bam_compat::count_accesses_enabled());
  }
  // Unset or empty: the compiled default (strict on, counting off).
  assert(unsetenv("GIDS_BAM_COMPAT_STRICT") == 0 && unsetenv("GIDS_BAM_COMPAT_COUNT_ACCESSES") == 0);
  assert(gids_bam_compat::strict() && !gids_bam_compat::count_accesses_enabled());
  set_env("GIDS_BAM_COMPAT_STRICT", "");
  set_env("GIDS_BAM_COMPAT_COUNT_ACCESSES", "");
  assert(gids_bam_compat::strict() && !gids_bam_compat::count_accesses_enabled());
  assert(env_bool("GIDS_BAM_COMPAT_STRICT", false) == false);  // empty really is "default", not "true"
  // The simulator's rejected spellings are rejected here too, with the name and the accepted set.
  for (const char *spelling : {"2", "yes please", "strict", "tru", "y", "n", "enable", "disabled", "T", "F",
                               "1.0", "-1", "on off", "00"}) {
    std::string message = expect_throw([&] { parse_bool(spelling, "GIDS_BAM_COMPAT_STRICT"); });
    assert(contains(message, "GIDS_BAM_COMPAT_STRICT") && contains(message, "not a boolean"));
    assert(contains(message, "true/false, yes/no, on/off, 1/0") && contains(message, spelling));
    set_env("GIDS_BAM_COMPAT_STRICT", spelling);
    message = expect_throw([&] { (void)gids_bam_compat::strict(); });
    assert(contains(message, "GIDS_BAM_COMPAT_STRICT='" + std::string(spelling) + "'"));
    // The first shim object rejects it eagerly, before any validation could run.
    message = expect_throw([&] { Controller bad("/dev/libnvm0", 1, 0, 16, 1); });
    assert(contains(message, "GIDS_BAM_COMPAT_STRICT") && contains(message, "not a boolean"));
  }
  assert(unsetenv("GIDS_BAM_COMPAT_STRICT") == 0);
  set_env("GIDS_BAM_COMPAT_COUNT_ACCESSES", "maybe");
  std::string message = expect_throw([&] { Controller bad("/dev/libnvm0", 1, 0, 16, 1); });
  assert(contains(message, "GIDS_BAM_COMPAT_COUNT_ACCESSES='maybe'"));
  message = expect_throw([&] { (void)gids_bam_compat::count_accesses_enabled(); });
  assert(contains(message, "not a boolean"));
  assert(unsetenv("GIDS_BAM_COMPAT_COUNT_ACCESSES") == 0);
  // Whitespace-only is BOOL_EMPTY for the simulator: the default here as well.
  set_env("GIDS_BAM_COMPAT_STRICT", " \t ");
  assert(env_bool("GIDS_BAM_COMPAT_STRICT", true) && !env_bool("GIDS_BAM_COMPAT_STRICT", false));
  assert(unsetenv("GIDS_BAM_COMPAT_STRICT") == 0);
  message = expect_throw([&] { parse_bool("   ", "GIDS_BAM_COMPAT_STRICT"); });
  assert(contains(message, "is empty"));
  message = expect_throw([&] { parse_bool(nullptr, "GIDS_BAM_COMPAT_STRICT"); });
  assert(contains(message, "has no value"));
  { Controller ok("/dev/libnvm0", 1, 0, 16, 1); assert(ok.n_qps == 1); }
}

// Writes/atomics/raw-page paths compile and trap; reads keep working.
static void test_write_traps() {
  gids_bam_compat::trap_hook() = &throwing_trap;
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  page_cache_t pc(4096, 16384, 0, ctrl, 64, ctrls);
  range_t<uint64_t> range(0, 512, 0, 1, 0, 4096, &pc, 0);
  std::vector<range_t<uint64_t> *> ranges = {&range};
  array_t<uint64_t> array(512, 0, ranges, 0);
  array_d_t<uint64_t> *da = array.d_array_ptr;
  bam_ptr<uint64_t> Aptr(da), Cptr(da);
  uint64_t val = 3;
  // M5: writes are typed stores through storage_span (the simulator's
  // software cache takes the dirty line); every BaM spelling reaches the
  // same element, visible to the read path.
  Cptr[1] = val;                                                                       // vectoradd
  assert(static_cast<uint64_t>(Aptr[1]) == 3);
  Cptr[2] = 5;
  Cptr[1] = Aptr[1] + Aptr[2];                                                         // vectoradd
  assert(static_cast<uint64_t>(Aptr[1]) == 8);
  Cptr[3] = Aptr[1];                                                                   // proxy-to-proxy
  assert(static_cast<uint64_t>(Aptr[3]) == 8);
  Cptr[3] += 1;
  ++Cptr[3];
  Cptr[3] -= 2;
  assert(static_cast<uint64_t>(Aptr[3]) == 8);
  da->seq_write(4, val);
  assert(da->seq_read(4) == 3);
  (*da)(4, val + 1);
  assert(da->seq_read(4) == 4);
  bafs_ptr<uint64_t> bptr(&array);
  bptr(5, val);
  assert(da->seq_read(5) == 3);
  da->d_ranges[0].mark_page_dirty(0);  // no-op: dirtiness is per line at the store
  assert(contains(expect_trap([&] { da->AtomicAdd(1, val); }), "storage atomics"));
  assert(contains(expect_trap([&] { da->seq_write(512, val); }), "index outside every range"));
  assert(contains(expect_trap([&] { da->seq_read(512); }), "index outside every range"));
  assert(contains(expect_trap([&] { da->get_raw(1); }), "raw cache pages"));
  assert(contains(expect_trap([&] { Aptr.update_page(1); }), "raw cache pages"));
  data_page_t *page = nullptr;
  size_t start = 0, end = 0;
  int64_t r = 0;
  assert(contains(expect_trap([&] { da->acquire_page(1, page, start, end, r); }), "raw cache pages"));
  assert(contains(expect_trap([&] { da->d_ranges[0].acquire_page(0, 1, false, 0, 0); }), "raw cache pages"));
  assert(contains(expect_trap([&] { pc.pdt.find_slot(0, 0, 0); }), "simulator-owned"));
  nvm_queue_t queue;
  assert(contains(expect_trap([&] { get_cid(&queue); }), "raw-queue"));
  assert(contains(expect_trap([&] { sq_enqueue(&queue, nullptr); }), "raw submission queues"));
  assert(contains(expect_trap([&] { cq_poll(&queue, 0); }), "raw completion queues"));
  // Without GIDS_BAM_RAW_DEVICE_BYTES the raw-queue family names the missing window.
  assert(contains(expect_trap([&] { read_data(&pc.pdt, ctrl.d_qps, 0, 8, 0); }), "GIDS_BAM_RAW_DEVICE_BYTES"));
  assert(contains(expect_trap([&] { write_data(&pc.pdt, ctrl.d_qps, 0, 8, 0); }), "GIDS_BAM_RAW_DEVICE_BYTES"));
  uint16_t cid = 0, pos = 0;
  assert(contains(expect_trap([&] { access_data_async(&pc.pdt, ctrl.d_qps, 0, 8, 0, NVM_IO_READ, &cid, &pos); }),
                  "GIDS_BAM_RAW_DEVICE_BYTES"));
  QueuePair bounded = {};
  bounded.gids_raw_bytes = 4096;
  bounded.block_size_log = 9;
  assert(contains(expect_trap([&] { access_data_async(&pc.pdt, &bounded, 0, 8, 0, NVM_IO_READ, &cid, &pos); }),
                  "request-level async is unsupported"));
  assert(contains(expect_trap([&] { poll_async(&bounded, 0, 0); }), "completion is unsupported"));
  bounded.gids_async_proxy = 1;
  poll_async(&bounded, 0, 0);  // explicitly opted-in traffic-only proxy
  assert(gids_bam_compat::raw_command_bounds(&bounded, 7, 1));
  for (uint64_t lba : {uint64_t(8), uint64_t(-1), uint64_t(1) << 63})
    assert(contains(expect_trap([&] { gids_bam_compat::raw_command_bounds(&bounded, lba, 1); }), "beyond"));
  assert(contains(expect_trap([&] { gids_bam_compat::raw_command_bounds(&bounded, 0, uint64_t(-1)); }), "beyond"));
  bounded.block_size_log = 64;
  assert(contains(expect_trap([&] { gids_bam_compat::raw_command_bounds(&bounded, 0, 1); }), "beyond"));
  assert(contains(expect_trap([&] { nvm_sq_enqueue(&queue); }), "not modeled"));
  // No-ops and reads stay usable after a trap was caught.
  da->release_raw(1);
  da->release_page(nullptr, 0, 1);
  da->d_ranges[0].release_page(0);
  da->d_ranges[0].release_page(0, 2);
  Aptr.fini();
  assert(Aptr.memref(3) == nullptr);
  uint64_t read_back = Aptr[1];
  (void)read_back;
  gids_bam_compat::trap_hook() = nullptr;
}

// range_t's destructor releases the storage (sync, unregister, free) and
// logs rather than throws when release fails.
static void test_dtor_release() {
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  page_cache_t pc(4096, 16384, 0, ctrl, 64, ctrls);
  unsigned syncs = 0;
  {
    range_t<uint64_t> range(0, 1024, 0, 2, 0, 4096, &pc, 0);
    std::vector<range_t<uint64_t> *> ranges = {&range};
    array_t<uint64_t> array(1024, 0, ranges, 0);
    assert(fake::registrations.size() == 1 && fake::register_calls == 1);
    syncs = fake::sync_calls;
  }
  assert(fake::registrations.empty() && fake::unregister_calls == 1 && fake::sync_calls == syncs + 1);
  {
    range_t<uint64_t> range(0, 1024, 2, 2, 0, 4096, &pc, 0);
    fake::unregister_result = GIDS_STORAGE_BUSY;
  }  // destructor must not throw
  assert(fake::registrations.size() == 1 && fake::unregister_calls == 2);
  fake::unregister_result = GIDS_STORAGE_SUCCESS;
  // Harness cleanup of the deliberately leaked registration.
  void *leaked = fake::registrations.begin()->second.address;
  fake::registrations.clear();
  assert(cudaFree(leaked) == cudaSuccess);
}

// GIDS_BAM_COMPAT_COUNT_ACCESSES=1 counts reads per range; the default does not.
static void test_count_accesses() {
  set_env("GIDS_BAM_COMPAT_COUNT_ACCESSES", "1");
  Controller ctrl("/dev/libnvm0", 1, 0, 16, 1);
  std::vector<Controller *> ctrls(1, &ctrl);
  page_cache_t pc(4096, 16384, 0, ctrl, 64, ctrls);
  range_t<uint64_t> a(0, 512, 0, 1, 0, 4096, &pc, 0);
  range_t<uint64_t> b(512, 1024, 1, 1, 0, 4096, &pc, 0);
  std::vector<range_t<uint64_t> *> ranges = {&a, &b};
  array_t<uint64_t> array(1024, 0, ranges, 0);
  array_d_t<uint64_t> *da = array.d_array_ptr;
  assert(da->count_accesses == 1);
  bam_ptr<uint64_t> ptr(da);
  uint64_t sink = 0;
  for (size_t i = 0; i < 5; ++i) sink += ptr[i];
  sink += da->seq_read(600);
  sink += (*da)[601];
  (void)sink;
  assert(da->d_ranges[0].access_cnt == 5 && da->d_ranges[1].access_cnt == 2);
  std::ostringstream captured;
  std::streambuf *previous = std::cout.rdbuf(captured.rdbuf());
  array.print_reset_stats();
  std::cout.rdbuf(previous);
  assert(contains(captured.str(), "#Accesses:5") && contains(captured.str(), "#Accesses:2"));
  std::cout << captured.str();  // let the wrapper see the report too
  assert(da->d_ranges[0].access_cnt == 0 && da->d_ranges[1].access_cnt == 0);
}

int main(int argc, char **argv) {
  assert(argc == 3);
  const std::string scenario = argv[1];
  scratch_dir = argv[2];
  assert(setenv("GIDS_STORAGE_API_MODE", "explicit", 1) == 0);
  if (scenario == "ctor_signatures") test_ctor_signatures();
  else if (scenario == "find_range") test_find_range_semantics();
  else if (scenario == "reads") test_reads();
  else if (scenario == "image_parsing") test_image_parsing();
  else if (scenario == "range_offsets") test_range_offsets();
  else if (scenario == "validation_strict") test_validation_strict();
  else if (scenario == "validation_lenient") test_validation_lenient();
  else if (scenario == "env_bool") test_env_bool();
  else if (scenario == "write_traps") test_write_traps();
  else if (scenario == "dtor_release") test_dtor_release();
  else if (scenario == "count_accesses") test_count_accesses();
  else assert(false && "unknown test scenario");
  fake::empty();
  return 0;
}
