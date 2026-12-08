// Explicit GPU correctness probe; build with make build/emu_validate.
// Negative cases must exit nonzero promptly, never report success or hang.
#include "page_cache.h"
#include "emu_ssd.cuh"
#include "ubench_common.h"

__device__ void issue(Controller* c, uint64_t* mem, uint32_t opcode, uint64_t lba, uint32_t nsid,
                     uint32_t blocks = 1, uint64_t prp2 = 0) {
    QueuePair* qp = c->d_qps;
    const uint16_t cid = get_cid(&qp->sq);
    nvm_cmd_t cmd = {};
    nvm_cmd_header(&cmd, cid, opcode, nsid);
    nvm_cmd_data_ptr(&cmd, reinterpret_cast<uint64_t>(mem), prp2);
    nvm_cmd_rw_blks(&cmd, lba, blocks);
    sq_enqueue(&qp->sq, &cmd);
    uint32_t head, prev;
    const uint32_t pos = cq_poll(&qp->cq, cid, &head, &prev);
    cq_dequeue(&qp->cq, pos, &qp->sq, head, prev);
    put_cid(&qp->sq, cid);
}

__global__ void probe(Controller* a, Controller* b, uint64_t* mem, unsigned* bad, unsigned mode) {
    if (threadIdx.x) return;
    if (mode) {
        mem[512] = 0;  // malformed PRP-list entry for mode 6
        issue(a, mode == 4 ? nullptr : mem, mode == 1 ? 0xff : 2, mode == 2 ? 128 : 0, mode == 3 ? 2 : 1,
              mode == 5 ? 9 : mode == 6 ? 17 : 1, mode == 6 ? reinterpret_cast<uint64_t>(mem + 512) : 0);
        *bad = 999;  // an invalid command must never get a successful completion
        return;
    }
    for (unsigned i = 0; i < 64; ++i) mem[i] = 0xaaaaaaaaull;
    issue(a, mem, 1, 0, 1);
    issue(b, mem, 2, 0, 1);
    for (unsigned i = 0; i < 64; ++i) *bad += mem[i] != 0;
    for (unsigned i = 0; i < 64; ++i) mem[i] = 0xbbbbbbbbull;
    issue(b, mem, 1, 0, 1);
    issue(a, mem, 2, 0, 1);
    for (unsigned i = 0; i < 64; ++i) *bad += mem[i] != 0xaaaaaaaaull;
    issue(b, mem, 2, 0, 1);
    for (unsigned i = 0; i < 64; ++i) *bad += mem[i] != 0xbbbbbbbbull;
}

int main(int argc, char** argv) {
    emu::require_eager_loading();
    try {
        ub::Args args(argc, argv);
        const std::string backing = args.choice("backing", {"gpu", "host"}, "image backing");
        const std::string test = args.choice("test", {"isolation", "opcode", "lba", "nsid", "prp", "prp2", "list"}, "probe");
        const std::string save = args.str("save", "", "optional output image prefix");
        args.finish("emu_validate", "SSD backing isolation and invalid-request rejection");
        auto& cfg = bam_emu::config();
        cfg.data = bam_emu::DataMode::copy;
        cfg.image = "0=zero:64k";
        cfg.capacity_bytes = 65536;
        cfg.backing_on_host = backing == "host";
        Controller a("emu0", 1, 0, 64, 1), b("emu1", 1, 0, 64, 1);
        void* allocation = nullptr;
        unsigned* bad = nullptr;
        UB_CHECK(cudaMalloc(&allocation, 16384));
        UB_CHECK(cudaMalloc(&bad, sizeof(unsigned)));
        UB_CHECK(cudaMemset(bad, 0, sizeof(unsigned)));
        auto* mem = reinterpret_cast<uint64_t*>((reinterpret_cast<uint64_t>(allocation) + 4095) & ~4095ull);
        {
            emu::Options options;
            auto invalid_options = options;
            invalid_options.n_ctas = 0;
            bool rejected = false;
            try { emu::Runtime invalid(cfg, invalid_options, 0); }
            catch (const std::runtime_error&) { rejected = true; }
            if (!rejected) throw std::runtime_error("invalid runtime configuration accepted");
            UB_CHECK(cudaGetLastError());  // failed setup must leave a usable CUDA context
            emu::Runtime runtime(cfg, options, 0);
            cudaStream_t work;
            cudaEvent_t done;
            UB_CHECK(cudaStreamCreateWithFlags(&work, cudaStreamNonBlocking));
            UB_CHECK(cudaEventCreate(&done));
            runtime.start();
            const unsigned mode = test == "opcode" ? 1 : test == "lba" ? 2 : test == "nsid" ? 3 :
                                  test == "prp" ? 4 : test == "prp2" ? 5 : test == "list" ? 6 : 0;
            probe<<<1, 32, 0, work>>>((Controller*)a.d_ctrl_ptr, (Controller*)b.d_ctrl_ptr, mem, bad, mode);
            UB_CHECK(cudaGetLastError());
            UB_CHECK(cudaEventRecord(done, work));
            if (!ub::wait_event(done, 10)) std::_Exit(3);
            runtime.stop_after(work);
            runtime.join(10);
            unsigned errors = 0;
            UB_CHECK(cudaMemcpy(&errors, bad, sizeof(errors), cudaMemcpyDeviceToHost));
            if (errors) throw std::runtime_error("backing isolation mismatch");
            if (!save.empty()) {
                runtime.save_image(save, 0);
                runtime.save_image(save, 1);
            }
            std::printf("{\"bench\":\"emu_validate\",\"bad_words\":0,\"emu\":%s}\n", runtime.json().c_str());
            UB_CHECK(cudaEventDestroy(done));
            UB_CHECK(cudaStreamDestroy(work));
        }
        UB_CHECK(cudaFree(bad));
        UB_CHECK(cudaFree(allocation));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "emu_validate: %s\n", e.what());
        std::fflush(nullptr);
        std::_Exit(2);  // a poisoned context must not block in CUDA teardown
    }
}
