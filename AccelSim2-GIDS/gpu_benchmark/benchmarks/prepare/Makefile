NVCC ?= nvcc
CUDAHOSTCXX ?= /usr/bin/g++-11
CUDA_HOME ?= /usr/local/cuda-12.3
CUDA_ARCH ?= 90
NVCOMP_ROOT ?= $(CUDA_HOME)
NVCOMP_INCLUDE_DIR ?= $(NVCOMP_ROOT)/include
NVCOMP_LIB_DIR ?= $(NVCOMP_ROOT)/lib64
NVCOMP_LIB ?= $(firstword $(wildcard $(NVCOMP_LIB_DIR)/libnvcomp.so $(NVCOMP_LIB_DIR)/libnvcomp.so.* $(NVCOMP_LIB_DIR)/libnvcomp.a))
BIN_DIR := bin
SRC_DIR := src
GIDS_INCLUDE_DIR := ../../../gids/include
GIDS_API_HEADERS := $(GIDS_INCLUDE_DIR)/gids/storage.hpp $(GIDS_INCLUDE_DIR)/gids/storage_abi.h $(GIDS_INCLUDE_DIR)/gids/async.hpp

NVCCFLAGS ?= -O3 -std=c++17 -lineinfo -ccbin $(CUDAHOSTCXX) \
	-gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) \
	-gencode arch=compute_$(CUDA_ARCH),code=compute_$(CUDA_ARCH)
LDFLAGS ?=
OFFICIAL_MEMORY_NVCCFLAGS ?= $(filter-out -lineinfo,$(NVCCFLAGS)) --cudart shared
NVCOMP_CPPFLAGS ?= -I$(NVCOMP_INCLUDE_DIR)
NVCOMP_LDFLAGS ?= -L$(NVCOMP_LIB_DIR) -l:$(notdir $(NVCOMP_LIB))

TARGETS := \
	$(BIN_DIR)/fft_stockham \
	$(BIN_DIR)/finance_monte_carlo \
	$(BIN_DIR)/gids_dirty_write_proxy \
	$(BIN_DIR)/gids_graph_embedding_proxy \
	$(BIN_DIR)/gids_scada_random_read_proxy \
	$(BIN_DIR)/gids_storage_api_proxy \
	$(BIN_DIR)/gids_bam_api_workloads \
	$(BIN_DIR)/gids_analytics_workloads \
	$(BIN_DIR)/official_memory_proxy \
	$(BIN_DIR)/sha256_batch \
	$(BIN_DIR)/smith_waterman

.PHONY: all clean smoke official_memory_proxy gids_analytics_workloads gids_vm_translation_probe
.PHONY: nvcomp nvcomp-smoke nvcomp-check
.PHONY: tango-fetch tango tango-smoke tango-clean

all: $(TARGETS)

official_memory_proxy: $(BIN_DIR)/official_memory_proxy
gids_dirty_write_proxy: $(BIN_DIR)/gids_dirty_write_proxy
gids_graph_embedding_proxy: $(BIN_DIR)/gids_graph_embedding_proxy
gids_scada_random_read_proxy: $(BIN_DIR)/gids_scada_random_read_proxy
gids_storage_api_proxy: $(BIN_DIR)/gids_storage_api_proxy
gids_native_writeback_probe: $(BIN_DIR)/gids_native_writeback_probe
gids_async_probe: $(BIN_DIR)/gids_async_probe
gids_bam_api_workloads: $(BIN_DIR)/gids_bam_api_workloads
gids_analytics_workloads: $(BIN_DIR)/gids_analytics_workloads
gids_vm_translation_probe: $(BIN_DIR)/gids_vm_translation_probe

$(BIN_DIR):
	mkdir -p $@

$(BIN_DIR)/%: $(SRC_DIR)/%.cu | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/official_memory_proxy: $(SRC_DIR)/official_memory_proxy.cu | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) $< -o $@ $(LDFLAGS)

# Address-translation validation probe (docs/address_translation/validation.md).
$(BIN_DIR)/gids_vm_translation_probe: $(SRC_DIR)/gids_vm_translation_probe.cu | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/gids_dirty_write_proxy: $(SRC_DIR)/gids_dirty_write_proxy.cu $(SRC_DIR)/gids_sim_alloc.hpp | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/gids_graph_embedding_proxy: $(SRC_DIR)/gids_graph_embedding_proxy.cu $(SRC_DIR)/gids_sim_alloc.hpp | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/gids_scada_random_read_proxy: $(SRC_DIR)/gids_scada_random_read_proxy.cu $(SRC_DIR)/gids_sim_alloc.hpp $(GIDS_API_HEADERS) | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(GIDS_INCLUDE_DIR) $< -o $@ $(LDFLAGS) -ldl

$(BIN_DIR)/gids_storage_api_proxy: $(SRC_DIR)/gids_storage_api_proxy.cu $(GIDS_API_HEADERS) | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(GIDS_INCLUDE_DIR) $< -o $@ $(LDFLAGS) -ldl

$(BIN_DIR)/gids_native_writeback_probe: $(SRC_DIR)/gids_native_writeback_probe.cu $(GIDS_API_HEADERS) | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(GIDS_INCLUDE_DIR) $< -o $@ $(LDFLAGS) -ldl

$(BIN_DIR)/gids_async_probe: $(SRC_DIR)/gids_async_probe.cu $(GIDS_API_HEADERS) | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(GIDS_INCLUDE_DIR) $< -o $@ $(LDFLAGS) -ldl

$(BIN_DIR)/gids_bam_api_workloads: $(SRC_DIR)/gids_bam_api_workloads.cu $(SRC_DIR)/gids_bam_api_capacity.hpp $(GIDS_API_HEADERS) | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(GIDS_INCLUDE_DIR) $< -o $@ $(LDFLAGS) -ldl

$(BIN_DIR)/gids_analytics_workloads: $(SRC_DIR)/gids_analytics_workloads.cu $(GIDS_API_HEADERS) | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(GIDS_INCLUDE_DIR) $< -o $@ $(LDFLAGS) -ldl

smoke: all
	$(BIN_DIR)/fft_stockham --points 1024 --batches 256 --iters 1
	$(BIN_DIR)/finance_monte_carlo --paths 262144 --steps 32
	$(BIN_DIR)/official_memory_proxy --mode dlrm_embedding_fixed --bags 4096 --lookups 16 --dim 32 --entries 32768
	$(BIN_DIR)/gids_graph_embedding_proxy --mode graph_fetch --alloc-mode gids --requests 64 --entries 128 --dim 128 --locality 128 --iters 1
	$(BIN_DIR)/gids_graph_embedding_proxy --mode frontier_bfs --alloc-mode gids --requests 32 --entries 64 --dim 8 --locality 32 --iters 1
	$(BIN_DIR)/gids_graph_embedding_proxy --mode frontier_bfs_dynamic --alloc-mode gids --requests 32 --entries 64 --dim 8 --locality 32 --iters 2
	$(BIN_DIR)/gids_graph_embedding_proxy --mode frontier_bfs_compact --alloc-mode gids --requests 32 --entries 64 --dim 8 --locality 32 --iters 3
	$(BIN_DIR)/gids_graph_embedding_proxy --mode frontier_bfs_prefix_compact --alloc-mode gids --requests 32 --entries 64 --dim 8 --locality 32 --iters 3
	$(BIN_DIR)/gids_graph_embedding_proxy --mode frontier_bfs_multiblock_prefix_compact --alloc-mode gids --requests 96 --entries 128 --dim 4 --locality 64 --iters 3 --block-size 32
	$(BIN_DIR)/gids_graph_embedding_proxy --mode frontier_bfs_atomic_queue --alloc-mode gids --requests 32 --entries 128 --dim 4 --locality 32 --iters 1 --block-size 32
	$(BIN_DIR)/gids_scada_random_read_proxy --threads 64 --reads-per-thread 1 --active-ssds 1 --queue-pairs 1 --record-bytes 512 --locality-pages 128
	$(BIN_DIR)/official_memory_proxy --mode gnn_feature_fetch --edges 32768 --nodes 8192 --dim 64
	$(BIN_DIR)/official_memory_proxy --mode coral_stream_triad --elements 1048576 --iters 1
	$(BIN_DIR)/sha256_batch --messages 262144 --iters 1
	$(BIN_DIR)/smith_waterman --pairs 8192 --len 96

nvcomp-check:
	@if [ ! -f "$(NVCOMP_INCLUDE_DIR)/nvcomp.hpp" ]; then \
		echo "nvCOMP headers not found at $(NVCOMP_INCLUDE_DIR). Set NVCOMP_ROOT=/path/to/nvcomp or install nvCOMP."; \
		exit 2; \
	fi
	@if ! find "$(NVCOMP_LIB_DIR)" -maxdepth 1 \( -name 'libnvcomp*.so*' -o -name 'libnvcomp*.a' \) | grep -q .; then \
		echo "nvCOMP library not found at $(NVCOMP_LIB_DIR). Set NVCOMP_ROOT=/path/to/nvcomp or install nvCOMP."; \
		exit 2; \
	fi

nvcomp: nvcomp-check $(BIN_DIR)/nvcomp_codec_bench

$(BIN_DIR)/nvcomp_codec_bench: $(SRC_DIR)/nvcomp_codec_bench.cu | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $(NVCOMP_CPPFLAGS) $< -o $@ $(NVCOMP_LDFLAGS)

nvcomp-smoke: nvcomp
	$(BIN_DIR)/nvcomp_codec_bench --codec lz4 --bytes 8388608 --chunk-size 65536 --iters 1
	$(BIN_DIR)/nvcomp_codec_bench --codec snappy --bytes 8388608 --chunk-size 65536 --iters 1
	$(BIN_DIR)/nvcomp_codec_bench --codec gdeflate --bytes 8388608 --chunk-size 65536 --iters 1
	$(BIN_DIR)/nvcomp_codec_bench --codec deflate --bytes 8388608 --chunk-size 65536 --iters 1
	$(BIN_DIR)/nvcomp_codec_bench --codec zstd --bytes 8388608 --chunk-size 65536 --iters 1
	$(BIN_DIR)/nvcomp_codec_bench --codec cascaded --bytes 8388608 --chunk-size 65536 --iters 1
	$(BIN_DIR)/nvcomp_codec_bench --codec bitcomp --bytes 8388608 --chunk-size 65536 --iters 1
	$(BIN_DIR)/nvcomp_codec_bench --codec ans --bytes 8388608 --chunk-size 65536 --iters 1

tango-fetch:
	tango/fetch_tango.sh

tango: tango-fetch
	tango/build_tango.sh

tango-smoke: tango
	tango/run_tango.sh cifarnet 1
	tango/run_tango.sh gru
	tango/run_tango.sh lstm 1

tango-clean:
	rm -rf tango/upstream

clean:
	rm -rf $(BIN_DIR)

# ---------------------------------------------------------------------------
# BaM artifact benchmarks compiled unmodified against the GIDS bam_compat shim.
# third_party/bam is the vendored reference and is never edited; the shim headers in
# gids/include/bam_compat shadow BaM's include/ names, so -I order matters:
# shim first, GIDS typed API second, the benchmark directory (settings.h) last.
# See gids/bam_compat/README.md for the launch flow and the blocked list.
# ---------------------------------------------------------------------------
BAM_ROOT ?= ../../../../third_party/bam
BAM_COMPAT_INCLUDE := ../../../gids/include/bam_compat
GIDS_SCRIPTS_DIR := ../../../gids/scripts
BAM_NVCCFLAGS := $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(BAM_COMPAT_INCLUDE) -I$(GIDS_INCLUDE_DIR) -ldl
# Optional per-benchmark source patches (plan convention). When
# $(GIDS_BAM_PATCH_DIR)/<bench>.patch exists the benchmark directory is copied to
# $(BAM_COMPAT_SRC_DIR)/<bench>, the patch is applied with `patch -p1`, and the
# binary is compiled from that copy. No patches exist by default.
GIDS_BAM_PATCH_DIR ?= ../../../gids/bam_compat/patches
BAM_COMPAT_SRC_DIR := build/bam_compat_src
BAM_COMPAT_HEADERS := $(wildcard $(BAM_COMPAT_INCLUDE)/*.h) $(GIDS_API_HEADERS)
# All artifact programs build. iodepth-block requires an explicit legacy
# traffic-only async opt-in; it does not provide request-level completion.
BAM_COMPAT_BENCHMARKS := array cache pattern reduction scan bfs cc sssp sssp_float pagerank vectoradd block iodepth-block readwrite
BAM_COMPAT_TARGETS := $(addprefix $(BIN_DIR)/bam_,$(BAM_COMPAT_BENCHMARKS))
bam_compat_src_dir = $(if $(wildcard $(GIDS_BAM_PATCH_DIR)/$(1).patch),$(BAM_COMPAT_SRC_DIR)/$(1),$(BAM_ROOT)/benchmarks/$(1))
# Simulator-level probes for the bam_compat enablement (functional model,
# libcudart stubs, atomic divert guard, PTX intrinsics). Each has a Python
# runner under gids/scripts (run_stage1_*_probe.py, run_storage_atomic_guard_probe.py)
# that compiles it itself; these rules give the same binaries a place under
# bin/ for manual runs.
BAM_COMPAT_PROBES := gids_ptx_atomic_probe gids_cudart_api_probe gids_storage_atomic_guard_probe gids_ptx_intrinsic_probe
BAM_COMPAT_PROBE_TARGETS := $(addprefix $(BIN_DIR)/,$(BAM_COMPAT_PROBES))
# Synthetic EMOGI graph the checked-in gids_bam_compat_manifest.tsv bfs row
# reads. gpu_benchmark/generated_inputs/ is gitignored; the generator is
# deterministic, so re-running rewrites identical files and make skips the
# rule once the .dst exists (idempotent).
BAM_COMPAT_INPUT_DIR ?= ../../generated_inputs/bam_compat
BAM_COMPAT_INPUT_STEM := $(BAM_COMPAT_INPUT_DIR)/ring_v256_d4_s1
BAM_COMPAT_INPUT_ARGS := --vertices 256 --degree 4 --seed 1

.PHONY: bam_compat bam_compat_clean bam_compat_probes bam_compat_inputs $(BAM_COMPAT_PROBES)

bam_compat: $(BAM_COMPAT_TARGETS)

bam_compat_probes: $(BAM_COMPAT_PROBE_TARGETS)

gids_ptx_atomic_probe: $(BIN_DIR)/gids_ptx_atomic_probe
gids_cudart_api_probe: $(BIN_DIR)/gids_cudart_api_probe
gids_storage_atomic_guard_probe: $(BIN_DIR)/gids_storage_atomic_guard_probe
gids_ptx_intrinsic_probe: $(BIN_DIR)/gids_ptx_intrinsic_probe

$(BIN_DIR)/gids_ptx_atomic_probe: $(SRC_DIR)/gids_ptx_atomic_probe.cu | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/gids_cudart_api_probe: $(SRC_DIR)/gids_cudart_api_probe.cu | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/gids_ptx_intrinsic_probe: $(SRC_DIR)/gids_ptx_intrinsic_probe.cu | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) $< -o $@ $(LDFLAGS)

# Registers a storage window through the C ABI (gidsSimStorageRegister via dlsym,
# hence the GIDS include and -ldl) and the legacy TSV shim in gids_sim_alloc.hpp.
$(BIN_DIR)/gids_storage_atomic_guard_probe: $(SRC_DIR)/gids_storage_atomic_guard_probe.cu $(SRC_DIR)/gids_sim_alloc.hpp $(GIDS_API_HEADERS) | $(BIN_DIR)
	$(NVCC) $(OFFICIAL_MEMORY_NVCCFLAGS) -I$(GIDS_INCLUDE_DIR) $< -o $@ $(LDFLAGS) -ldl

bam_compat_inputs: $(BAM_COMPAT_INPUT_STEM).bel.dst

$(BAM_COMPAT_INPUT_STEM).bel.dst: $(GIDS_SCRIPTS_DIR)/make_emogi_graph.py
	python3 $< --out $(BAM_COMPAT_INPUT_STEM) $(BAM_COMPAT_INPUT_ARGS)

# One static rule per benchmark, instantiated with $(eval). A pattern rule
# would need .SECONDEXPANSION to make the optional patch file a prerequisite,
# and that directive applies to every rule read after it; here the wildcard is
# evaluated once per benchmark when the rule is defined, so adding or removing
# <bench>.patch still retriggers that benchmark's build. Inside the template
# $(1) is the benchmark directory name and every other $ is doubled so it is
# expanded when make reads the generated rule, not when the template is called.
define BAM_COMPAT_RULE
$$(BIN_DIR)/bam_$(1): $$(BAM_ROOT)/benchmarks/$(1)/main.cu $$(BAM_ROOT)/benchmarks/$(1)/settings.h $$(BAM_COMPAT_HEADERS) $$(wildcard $$(GIDS_BAM_PATCH_DIR)/$(1).patch) | $$(BIN_DIR)
	@if [ -f "$$(GIDS_BAM_PATCH_DIR)/$(1).patch" ]; then \
		rm -rf "$$(BAM_COMPAT_SRC_DIR)/$(1)" && mkdir -p "$$(BAM_COMPAT_SRC_DIR)" && \
		cp -r "$$(BAM_ROOT)/benchmarks/$(1)" "$$(BAM_COMPAT_SRC_DIR)/$(1)" && \
		patch -p1 -d "$$(BAM_COMPAT_SRC_DIR)/$(1)" < "$$(GIDS_BAM_PATCH_DIR)/$(1).patch" && \
		echo "bam_compat: $(1) compiled from patched copy $$(BAM_COMPAT_SRC_DIR)/$(1)"; \
	fi
	$$(NVCC) $$(BAM_NVCCFLAGS) -I$$(call bam_compat_src_dir,$(1)) $$(call bam_compat_src_dir,$(1))/main.cu -o $$@ $$(LDFLAGS)
endef
$(foreach bench,$(BAM_COMPAT_BENCHMARKS),$(eval $(call BAM_COMPAT_RULE,$(bench))))

bam_compat_clean:
	rm -rf $(BAM_COMPAT_TARGETS) $(BAM_COMPAT_PROBE_TARGETS) $(BAM_COMPAT_SRC_DIR)
