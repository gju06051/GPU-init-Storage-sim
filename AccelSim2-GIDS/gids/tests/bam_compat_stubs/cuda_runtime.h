#ifndef GIDS_TEST_BAM_COMPAT_CUDA_RUNTIME_H
#define GIDS_TEST_BAM_COMPAT_CUDA_RUNTIME_H

// CPU-only test double for the bam_compat header unit test. Extends the
// storage API stub with the runtime entry points the shim's host objects use.
// Never put this directory on production include paths.
#include "../stubs/cuda_runtime.h"

#define cudaHostAllocDefault 0
#define cudaEventDefault 0

struct gids_test_cuda_event;
struct gids_test_cuda_stream;
typedef gids_test_cuda_event *cudaEvent_t;
typedef gids_test_cuda_stream *cudaStream_t;

cudaError_t cudaMemset(void *destination, int value, std::size_t bytes);
cudaError_t cudaHostAlloc(void **address, std::size_t bytes, unsigned int flags);
cudaError_t cudaFreeHost(void *address);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, int flags);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float *milliseconds, cudaEvent_t start, cudaEvent_t end);

#endif
