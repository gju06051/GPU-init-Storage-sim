// Supported command envelope, not a complete NVMe validator. Pointer checks
// establish shape/alignment only; CUDA owns virtual-address validity.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define EMU_REQUEST_INLINE __host__ __device__ __forceinline__
#else
#define EMU_REQUEST_INLINE inline
#endif
namespace emu {
enum class RequestError : uint32_t { ok, opcode, nsid, lba, transfer, prp1, prp2 };

EMU_REQUEST_INLINE RequestError request_error(uint32_t opcode, uint32_t nsid, uint32_t expected_nsid,
    uint64_t slba, uint32_t nlb, uint64_t capacity_lbas, uint32_t lba_bytes, uint32_t mps,
    uint64_t prp1, uint64_t prp2, bool payload) {
    if (opcode != 1 && opcode != 2) return RequestError::opcode;
    if (nsid != expected_nsid) return RequestError::nsid;
    if (!nlb || slba >= capacity_lbas || nlb > capacity_lbas - slba) return RequestError::lba;
    const uint64_t bytes = uint64_t(nlb) * lba_bytes;
    if (bytes > (2u << 20)) return RequestError::transfer;
    if (payload) {
        if (!prp1 || prp1 % 16) return RequestError::prp1;
        const uint64_t first = mps - (prp1 & (mps - 1));
        if (bytes > first && (!prp2 || prp2 % mps)) return RequestError::prp2;
    }
    return RequestError::ok;
}
}  // namespace emu
#undef EMU_REQUEST_INLINE
