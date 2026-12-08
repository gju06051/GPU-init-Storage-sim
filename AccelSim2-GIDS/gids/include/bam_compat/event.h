#ifndef __BENCHMARK_EVENT_H__
#define __BENCHMARK_EVENT_H__

// GIDS bam_compat shim of BaM include/event.h.
//
// Same cudaEvent-based timer as BaM. Under the simulator cudaEventElapsedTime
// reports whole host seconds, so BaM's printed timings are meaningless there;
// results come from the simulator summary and GIDS_*_RESULT lines.

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "gids_bam_compat.h"

struct Event {
  cudaEvent_t event;

  inline Event(cudaStream_t stream = 0) {
    cudaError_t err = cudaEventCreateWithFlags(&event, cudaEventDefault);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("Failed to create event: ") +
                               gids_bam_compat::cuda_error_text(err));
    err = cudaEventRecord(event, stream);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("Failed to record event on stream: ") +
                               gids_bam_compat::cuda_error_text(err));
  }

  inline ~Event() { cudaEventDestroy(event); }

  inline double operator-(const Event &other) const {
    float msecs = 0;
    cudaError_t err = cudaEventElapsedTime(&msecs, other.event, event);
    if (err != cudaSuccess)
      throw std::runtime_error(std::string("Could not calculate elapsed time: ") +
                               gids_bam_compat::cuda_error_text(err));
    return ((double)msecs) * 1e3;
  }
};

#endif  // __BENCHMARK_EVENT_H__
