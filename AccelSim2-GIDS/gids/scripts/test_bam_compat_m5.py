#!/usr/bin/env python3
"""M5 (full BaM artifact coverage) source contracts: typed-API writes and flush, the
PTX front-end additions, native-L2 write replay (dirty coherence), and the shim's
raw-queue model on direct-IO mode. Pure text checks; the compiled shim contracts
live in gids/tests/bam_compat_header_unit.cc (test_bam_compat_header)."""

from pathlib import Path
import re
import unittest


GIDS = Path(__file__).resolve().parent.parent
SIM = GIDS.parent / "gpu-simulator/gpgpu-sim"
CORE = SIM / "src/gpgpu-sim"
CUDA_SIM = SIM / "src/cuda-sim"
SHIM = GIDS / "include/bam_compat"
API = (GIDS / "include/gids/storage.hpp").read_text(encoding="utf-8")
ABI = (GIDS / "include/gids/storage_abi.h").read_text(encoding="utf-8")
BACKEND = (CORE / "gids_backend.cc").read_text(encoding="utf-8")
BACKEND_H = (CORE / "gids_backend.h").read_text(encoding="utf-8")
L2 = (CORE / "l2cache.cc").read_text(encoding="utf-8")
LIBCUDART = (SIM / "libcuda/cuda_runtime_api.cc").read_text(encoding="utf-8")
PTX_L = (CUDA_SIM / "ptx.l").read_text(encoding="utf-8")
PTX_Y = (CUDA_SIM / "ptx.y").read_text(encoding="utf-8")
PTX_IR = (CUDA_SIM / "ptx_ir.cc").read_text(encoding="utf-8")
PTX_IR_H = (CUDA_SIM / "ptx_ir.h").read_text(encoding="utf-8")
PTX_SIM = (CUDA_SIM / "ptx_sim.cc").read_text(encoding="utf-8")
CUDA_SIM_CC = (CUDA_SIM / "cuda-sim.cc").read_text(encoding="utf-8")
OPCODES = (CUDA_SIM / "opcodes.def").read_text(encoding="utf-8")
PAGE_CACHE = (SHIM / "page_cache.h").read_text(encoding="utf-8")
COMPAT = (SHIM / "gids_bam_compat.h").read_text(encoding="utf-8")
CTRL = (SHIM / "ctrl.h").read_text(encoding="utf-8")
QUEUE = (SHIM / "queue.h").read_text(encoding="utf-8")
TYPES = (SHIM / "nvm_types.h").read_text(encoding="utf-8")


class TypedApiWritesAndFlush(unittest.TestCase):
    def test_storage_span_is_the_only_writable_handle(self):
        self.assertIn("class storage_span {", API)
        self.assertIn("GIDS_DEVICE void write(std::size_t index, T value) const { address_[index] = value; }", API)
        self.assertIn("storage_span<T> span() const {", API)
        # storage_view stays read-only (no write/store member).
        view = API[API.index("class storage_view {"):API.index("class storage_span {")]
        self.assertNotIn("write(", view)
        self.assertNotIn("store(", view)

    def test_flush_abi_runtime_and_typed_entry(self):
        self.assertIn("int gidsSimStorageFlush(uint64_t *scheduled);", ABI)
        self.assertIn('extern "C" int gidsSimStorageFlush(uint64_t *scheduled) {', LIBCUDART)
        self.assertIn("gids_schedule_dirty_flush()", LIBCUDART)
        self.assertIn("inline cudaError_t storage_flush(std::size_t *scheduled = nullptr) {", API)
        self.assertIn('dlsym(RTLD_DEFAULT, "gidsSimStorageFlush")', API)
        self.assertIn("cudaError_t download(T *host, std::size_t count, std::size_t offset = 0) const {", API)

    def test_backend_flush_uses_the_dirty_writeback_chain_and_cleans_the_slot(self):
        self.assertIn("unsigned long long gids_backend_t::schedule_gids_dirty_flush() {", BACKEND)
        self.assertIn("if (entry.state != GIDS_PAGE_DIRTY) continue;", BACKEND)
        self.assertIn("event->flush_writeback = true;", BACKEND)
        # No fill follows a flush write-back; the completion turns the slot VALID.
        self.assertIn("if (event->flush_writeback) {", BACKEND)
        self.assertIn("if (event->flush_slot != ~0U) {", BACKEND)
        self.assertIn("set_gids_page_state(&entry, GIDS_PAGE_VALID);", BACKEND)
        for token in ("unsigned flush_slot = ~0U;", "bool flush_writeback = false;",
                      "unsigned long long m_gids_flush_slots_scheduled = 0;",
                      "unsigned long long m_gids_flush_writebacks_completed = 0;"):
            self.assertIn(token, BACKEND_H)
        for key in ("_flush_calls = %llu", "_flush_slots_scheduled = %llu", "_flush_writebacks_completed = %llu"):
            self.assertIn(key, BACKEND)
        self.assertIn("flush_calls=%llu", BACKEND)  # anchor-knobs echo line

    def test_shim_flush_cache_drives_the_flush_and_a_work_window(self):
        self.assertIn("cudaError_t status = gids::storage_flush(&scheduled);", PAGE_CACHE)
        self.assertIn("gids_bam_compat_flush_work_window();", PAGE_CACHE)
        self.assertIn("__global__ void gids_bam_compat_flush_kernel() {}", PAGE_CACHE)
        self.assertIn("this runtime has no gidsSimStorageFlush", PAGE_CACHE)

    def test_shim_writes_go_through_the_span(self):
        self.assertIn("gids::storage_span<T> span;", PAGE_CACHE)
        self.assertIn("span.write(i - index_start, val);", PAGE_CACHE)
        self.assertIn("d_ranges[r].write(i, val);", PAGE_CACHE)
        self.assertIn("array->seq_write(index, value);", PAGE_CACHE)
        self.assertIn("rdt.span = storage.span();", PAGE_CACHE)
        self.assertIn('GIDS_BAM_COMPAT_TRAP("array_d_t::AtomicAdd: storage atomics are not part of the bam_compat shim");', PAGE_CACHE)


class NativeL2WriteReplay(unittest.TestCase):
    def test_write_replay_child_and_ack(self):
        body = L2[L2.index("bool memory_partition_unit::issue_gids_native_cache_replay("):
                  L2.index("void memory_partition_unit::complete_gids_native_cache_replay")]
        self.assertNotIn("|| is_write ||", body)
        self.assertIn("mem_access_t access(is_write ? GLOBAL_ACC_W : GLOBAL_ACC_R, sector_addr,", body)
        self.assertIn("is_write ? WRITE_PACKET_SIZE : READ_PACKET_SIZE", body)
        self.assertIn("if (is_write) ++m_gids_native_replay_writes;", body)
        completion = L2[L2.index("void memory_partition_unit::complete_gids_native_cache_replay"):
                        L2.index("bool memory_partition_unit::issue_gids_native_control_l2(")]
        self.assertIn("assert(mf->get_type() == READ_REPLY || mf->get_type() == WRITE_ACK);", completion)
        self.assertIn("if (mf->get_type() == WRITE_ACK) ++m_gids_native_replay_writes_completed;", completion)
        self.assertIn("assert(gids_return->get_type() == READ_REPLY || gids_return->get_type() == WRITE_ACK);", L2)
        for key in ("_writes = %llu", "_writes_completed = %llu"):
            self.assertIn(f'gids_native_replay[%u]{key}', L2)

    def test_dirty_slot_requires_native_writeback_before_dma(self):
        self.assertNotIn("GIDS v2 native replay / DMA visibility is read-only", BACKEND)
        self.assertIn("event->kind == GIDS_DRAM_CACHE_DIRTY_WRITEBACK_READ &&\n      !event->dirty_l2_writeback_ready)", BACKEND)
        self.assertIn("target->gids_writeback_l2_line(addr, event->tpc, this)", BACKEND)
        self.assertNotIn("m_gids_dirty_writeback_l2_drops +=", BACKEND)
        self.assertIn("if (!ready) return false;", BACKEND)
        self.assertIn("_dirty_writeback_l2_drops = %llu", BACKEND)


class DeviceOverrides(unittest.TestCase):
    def test_per_device_envelope_overrides(self):
        self.assertIn('getenv("GIDS_STORAGE_DEVICE_OVERRIDES")', BACKEND)
        self.assertIn("apply_gids_storage_device_overrides(device_id, &device);", BACKEND)
        for field in ("read_latency", "write_latency", "read_jitter", "read_miops", "write_miops", "read_gbps",
                      "write_gbps", "shared_gbps", "controllers", "controller_qdepth"):
            self.assertIn(f'name == "{field}"', BACKEND, field)
        self.assertIn("GIDS_STORAGE_DEVICE_OVERRIDES: unknown field", BACKEND)
        self.assertIn("device %lu >= GIDS_ACTIVE_SSDS=%u", BACKEND)
        self.assertIn("bool overridden = false;", (CORE / "gids_ssd_model.h").read_text(encoding="utf-8"))
        matrix = (GIDS / "configs/CONFIG_MATRIX.md").read_text(encoding="utf-8")
        self.assertRegex(matrix, re.compile(r"^\| .*`GIDS_STORAGE_DEVICE_OVERRIDES", re.M))
        self.assertRegex(matrix, re.compile(r"^\| .*`gidsSimStorageFlush`", re.M))


class PtxFrontEnd(unittest.TestCase):
    def test_scoped_memory_order_forms(self):
        # Order-first opcodes give the order back to the scanner (yyless), which
        # re-reads it as an option token (memory-ordering timing, 2026-10-03).
        for rule in ("ld.relaxed yyless(2); TC; yylval->int_value = LD_OP; return OPCODE;",
                     "ld.acquire yyless(2); TC; yylval->int_value = LD_OP; return OPCODE;",
                     "st.relaxed yyless(2); TC; yylval->int_value = ST_OP; return OPCODE;",
                     "st.release yyless(2); TC; yylval->int_value = ST_OP; return OPCODE;",
                     "atom.acq_rel yyless(4); TC; yylval->int_value = ATOM_OP; return OPCODE;",
                     "red.release yyless(3); TC; yylval->int_value = RED_OP; return OPCODE;",
                     "fence.acq_rel TC; yylval->int_value = MEMBAR_OP; return OPCODE;",
                     "\\.gpu   TC; return GPU_OPTION;",
                     "\\.relaxed TC; return RELAXED_OPTION;",
                     "\\.acquire TC; return ACQUIRE_OPTION;",
                     "\\.release TC; return RELEASE_OPTION;",
                     "\\.acq_rel TC; return ACQ_REL_OPTION;"):
            self.assertIn(rule, PTX_L, rule)
        for token in ("RELAXED_OPTION", "ACQUIRE_OPTION", "RELEASE_OPTION", "ACQ_REL_OPTION"):
            self.assertIn(f"%token  {token}", PTX_Y)
            self.assertIn(f"| {token} {{ recognizer->add_option({token}); }}", PTX_Y)
        self.assertIn("%token  GPU_OPTION", PTX_Y)
        self.assertIn("| GPU_OPTION { recognizer->add_option(GPU_OPTION); }", PTX_Y)
        self.assertIn("case GPU_OPTION:\n", PTX_IR)
        gpu = PTX_IR[PTX_IR.index("case GPU_OPTION:\n"):]
        gpu = gpu[:gpu.index("break;")]
        self.assertIn("m_membar_level = GLOBAL_OPTION;", gpu)
        self.assertIn("mem_scope = MS_GPU;", gpu)
        for option, order in (("RELAXED_OPTION", "MO_RELAXED"), ("ACQUIRE_OPTION", "MO_ACQUIRE"),
                              ("RELEASE_OPTION", "MO_RELEASE"), ("ACQ_REL_OPTION", "MO_ACQ_REL")):
            self.assertIn(f"case {option}:\n        mem_order = {order};\n        break;", PTX_IR)

    def test_64_bit_integer_immediates(self):
        self.assertIn("long long int_value;", PTX_Y)
        self.assertIn("static long long ptx_parse_int64(const char *text) {", PTX_L)
        self.assertIn("yylval->int_value = ptx_parse_int64(yytext); return INT_OPERAND;", PTX_L)
        self.assertIn("yylval->int_value = (long long)strtoull(yytext, NULL, 16); return INT_OPERAND;", PTX_L)
        self.assertNotIn("atoi(yytext); return INT_OPERAND;", PTX_L)
        self.assertIn("operand_info(long long x, gpgpu_context *ctx) {", PTX_IR_H)
        self.assertIn("    long long m_int;", PTX_IR_H)
        self.assertIn("long long get_int64() const { return m_value.m_int; }", PTX_IR_H)

    def test_nanosleep_and_special_registers(self):
        self.assertIn('OP_DEF(NANOSLEEP_PTX_OP,nanosleep_impl,"nanosleep",0,1)', OPCODES)
        self.assertIn("nanosleep TC; yylval->int_value = NANOSLEEP_PTX_OP; return OPCODE;", PTX_L)
        self.assertIn("case NANOSLEEP_PTX_OP:\n      // The trace path's warp sleep: issue_warp reads m_nanosleep_ns.\n      op = NANOSLEEP_OP;", CUDA_SIM_CC)
        self.assertIn("inst.m_nanosleep_ns = value.u32;", CUDA_SIM_CC)
        self.assertIn("case SMID_REG:\n      return get_hw_sid();", PTX_SIM)
        self.assertIn("case WARPID_REG:\n      return get_hw_wid();", PTX_SIM)
        self.assertNotIn('feature_not_implemented("%smid")', PTX_SIM)


class RawQueueShim(unittest.TestCase):
    def test_raw_device_window_and_payload_modes(self):
        self.assertIn('env_u64("GIDS_BAM_RAW_DEVICE_BYTES", 0, &set)', COMPAT)
        self.assertIn('std::getenv("GIDS_BAM_RAW_PAYLOAD")', COMPAT)
        self.assertIn("GIDS_BAM_RAW_PAYLOAD must be none, first_word or copy", COMPAT)
        self.assertIn("gids::storage_span<std::uint64_t> span;", COMPAT)
        self.assertIn('std::getenv("GIDS_BAM_RAW_DUMP")', COMPAT)
        self.assertIn("std::atexit(&raw_device_dump_at_exit);", COMPAT)
        self.assertIn("gids::storage_span<uint64_t> gids_raw_span;", QUEUE)

    def test_raw_functions_are_direct_io_commands(self):
        self.assertIn("const uint64_t value = qp->gids_raw_span.read(word);  // the command", PAGE_CACHE)
        self.assertIn("slot[0] = value;  // the wait for the command's completion", PAGE_CACHE)
        self.assertIn("qp->gids_raw_span.write(word, qp->gids_raw_payload == 0 ? uint64_t(0) : slot[0]);  // the command", PAGE_CACHE)
        self.assertIn("gids_bam_compat::keep_load(value);  // issued, not consumed: stays in flight", PAGE_CACHE)
        self.assertIn("raw-queue access without a raw device window (set GIDS_BAM_RAW_DEVICE_BYTES;", PAGE_CACHE)
        self.assertIn("if (opcode == NVM_IO_WRITE) write_data(pc, qp, starting_lba, n_blocks, pc_entry);", PAGE_CACHE)
        # enqueue_second (BaM's two-stage raw enqueue) still traps.
        self.assertIn("enqueue_second: BaM's two-stage raw enqueue has no counterpart in the direct-IO model", PAGE_CACHE)

    def test_controller_prefix_and_device_atomics(self):
        self.assertIn("struct Controller : public ControllerDeviceRecord {", CTRL)
        self.assertIn("simt::atomic<uint64_t, simt::thread_scope_device> queue_counter;", CTRL)
        self.assertIn("qp->gids_raw_span = raw.span;", CTRL)
        self.assertIn("#if defined(__CUDA_ARCH__)", TYPES)
        self.assertIn("T old = ::gids_bam_compat::atomic_add(&value, operand);", TYPES)
        self.assertIn("template <typename T> __device__ inline T atomic_cas(T *p, T c, T v) {", TYPES)
        self.assertIn("base_addr_buf = createBuffer(raw.bytes ? ps * np : ps, cudaDevice);", PAGE_CACHE)


class LauncherAndBuild(unittest.TestCase):
    def test_every_artifact_benchmark_is_built(self):
        makefile = (GIDS.parent / "gpu_benchmark/benchmarks/prepare/Makefile").read_text(encoding="utf-8")
        line = re.search(r"^BAM_COMPAT_BENCHMARKS := (.*)$", makefile, re.M).group(1).split()
        self.assertEqual(sorted(line), sorted(["array", "cache", "pattern", "reduction", "scan", "bfs", "cc", "sssp",
                                               "sssp_float", "pagerank", "vectoradd", "block", "iodepth-block",
                                               "readwrite"]))
        vendored = sorted(p.name for p in (GIDS.parent.parent / "third_party/bam/benchmarks").iterdir()
                          if p.is_dir() and (p / "main.cu").is_file())
        self.assertEqual(sorted(line), vendored)

    def test_vectoradd_patch_documents_the_int_overflow(self):
        patch = (GIDS / "bam_compat/patches/vectoradd.patch").read_text(encoding="utf-8")
        self.assertIn("720*1024*1024*1024", patch)
        self.assertIn("+        uint64_t cfileoffset = 720ULL*1024*1024*1024;", patch)
        self.assertIn("Why the shim cannot absorb this", patch)


if __name__ == "__main__":
    unittest.main()
