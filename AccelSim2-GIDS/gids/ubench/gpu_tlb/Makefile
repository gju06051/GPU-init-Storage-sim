# GPU TLB microbenchmarks (real hardware): docs/address_translation/hw_ubench.md
CUDA_HOME ?= /usr/local/cuda-12.3
CUDAHOSTCXX ?= /usr/bin/g++-11
ARCH ?= 86
NVCC := $(CUDA_HOME)/bin/nvcc

gpu_tlb_ubench: gpu_tlb_ubench.cu
	$(NVCC) -O3 -std=c++17 -lineinfo -ccbin $(CUDAHOSTCXX) \
		-gencode arch=compute_$(ARCH),code=sm_$(ARCH) $< -o $@ -lcuda

clean:
	rm -f gpu_tlb_ubench

.PHONY: clean
