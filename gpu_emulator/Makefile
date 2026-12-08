# gpu_emulator: CUDA microbenchmarks that run BaM's GPU-side code on a real GPU
# against a GPU-resident emulated NVMe SSD, plus standalone hardware probes.
#
#   make                  # sm_80 (A100) and sm_86 (RTX 30xx)
#   make ARCHS="80 90"    # A100 and H100
#
# BaM's device headers are staged from third_party/bam/include (hashes of the
# originals in BAM_SHA256) next to the emulation replacements in bam_emu/
# (ctrl.h, queue.h, buffer.h, simt/atomic); the documented patches in
# bam_emu/patches are applied to the staged copies (`make BUILD=build/unpatched
# BAM_PATCHES=` stages the originals). Quoted includes resolve inside the staging
# directory first, so page_cache.h picks up the emulated Controller.
# BaM's doorbell stores use st.mmio, which needs CUDA 12.2 or newer.

NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
PYTHON    ?= python3
ARCHS     ?= 80 86
BAM_INC   ?= ../third_party/bam/include
BUILD     ?= build
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
# nvcc 12.3 accepts host GCC <= 12; prefer an installed g++-12/-11.
HOST_CXX  ?= $(firstword $(wildcard /usr/bin/g++-12 /usr/bin/g++-11))

GENCODE   := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
CCBIN     := $(if $(HOST_CXX),-ccbin $(HOST_CXX),)
STAGE     := $(BUILD)/bam_include

BAM_HEADERS := page_cache.h nvm_parallel_queue.h nvm_types.h nvm_util.h nvm_cmd.h util.h host_util.h \
               event.h nvm_admin.h nvm_ctrl.h nvm_error.h nvm_io.h nvm_queue.h nvm_aq.h nvm_dma.h nvm_rpc.h bafs_ptr.h
# Documented fixes applied to the staged BaM headers (bam_emu/patches).
BAM_PATCHES := $(sort $(wildcard bam_emu/patches/*.patch))
EMU_HEADERS := bam_emu/ctrl.h bam_emu/queue.h bam_emu/buffer.h bam_emu/emu_config.h bam_emu/gpu_pages.h \
               bam_emu/simt/atomic

PROGS := env_probe queue_bench cache_bench atomic_probe page_probe
BINS  := $(addprefix $(BUILD)/,$(PROGS))

# BaM's own benchmark programs (third_party/bam/benchmarks), unmodified, against
# the emulated SSD: build/bam/<bench>. vectoradd gets the simulator's
# documented one-literal patch (an int overflow puts array C on top of A).
BAM_BENCH_ROOT ?= $(BAM_INC)/../benchmarks
BAM_PATCH_DIR  ?= ../AccelSim2-GIDS/gids/bam_compat/patches
BAM_BENCHES    := block iodepth-block readwrite array cache pattern reduction scan vectoradd bfs cc sssp sssp_float pagerank
BAM_BINS       := $(addprefix $(BUILD)/bam/,$(BAM_BENCHES))
BAM_WRAP       := -Xlinker --wrap=cudaFree -Xlinker --wrap=cudaFreeHost -Xlinker --wrap=cudaDeviceSynchronize \
                  -Xlinker --wrap=cudaDeviceReset
bam_src = $(if $(wildcard $(BAM_PATCH_DIR)/$(1).patch),$(BUILD)/bam_src/$(1),$(BAM_BENCH_ROOT)/$(1))
bam_inputs = $(wildcard $(BAM_BENCH_ROOT)/$(1)/*.cu $(BAM_BENCH_ROOT)/$(1)/*.h $(BAM_BENCH_ROOT)/$(1)/*.cuh)

# Re-evaluate on every make; rewrite only when the effective settings change.
# This also catches removed/reordered patches and switches of source roots.
BUILD_CONFIG := $(BUILD)/build_config.json
CONFIG_VARS := NVCC HOST_CXX NVCCFLAGS ARCHS GENCODE CCBIN BAM_INC BAM_BENCH_ROOT BAM_PATCH_DIR BAM_PATCHES BAM_WRAP
shell_quote = '$(subst ','"'"',$(1))'

# Revision stamped into every binary (GPU_UBENCH_GIT_REV): the last commit
# that touched the sources compiled into it, plus -dirty-<hash> of their
# uncommitted changes: the diff, the status and the contents of untracked
# files (sha256sum of each, sorted by path), so editing an already-untracked
# source changes the revision too.
# provenance.h is regenerated on every make but rewritten only when it
# changes, so commits that touch nothing compiled rebuild nothing.
# ubench/provenance.py supplies this identity for both the build and runners.
REV_PATHS := src include bam_emu Makefile ../third_party/bam/include ../third_party/bam/benchmarks \
             ../AccelSim2-GIDS/gids/bam_compat/patches
# One implementation for Git checkouts and source archives without .git.
GIT_REV = $(shell $(PYTHON) -c 'from ubench.provenance import source_rev; print(source_rev())')

# A failed compiler/patch must not leave a newer, partially written target
# that the next invocation could mistake for a successful build.
.DELETE_ON_ERROR:
.PHONY: all clean stage bam FORCE
all: $(BINS)
stage: $(STAGE)/.stamp
bam: $(BAM_BINS)

$(BUILD_CONFIG): FORCE
	@$(PYTHON) -m ubench.build $(call shell_quote,$@) $(foreach v,$(CONFIG_VARS),$(call shell_quote,$(v)=$($(v))))

$(STAGE)/.stamp: $(addprefix $(BAM_INC)/,$(BAM_HEADERS)) $(EMU_HEADERS) $(BAM_PATCHES) Makefile $(BUILD_CONFIG)
	rm -rf $(STAGE) && mkdir -p $(STAGE)/simt
	cp $(addprefix $(BAM_INC)/,$(BAM_HEADERS)) $(STAGE)/
	cp bam_emu/ctrl.h bam_emu/queue.h bam_emu/buffer.h bam_emu/emu_config.h bam_emu/gpu_pages.h $(STAGE)/
	cp bam_emu/simt/atomic $(STAGE)/simt/atomic
	cd $(STAGE) && sha256sum $(BAM_HEADERS) > BAM_SHA256
	for p in $(BAM_PATCHES); do patch -s -p1 -d $(STAGE) < $$p || exit 1; done
	$(if $(BAM_PATCHES),sha256sum $(BAM_PATCHES),true) > $(STAGE)/BAM_PATCHES_SHA256
	touch $@

$(STAGE)/provenance.h: $(STAGE)/.stamp FORCE
	@printf '#pragma once\n#define GPU_UBENCH_BAM_SHA256 "%s"\n#define GPU_UBENCH_GIT_REV "%s"\n' \
	  "$$(cat $(STAGE)/BAM_SHA256 $(STAGE)/BAM_PATCHES_SHA256 | sha256sum | cut -c1-16)" "$(GIT_REV)" > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; echo "provenance.h: $$(grep GIT_REV $@ | cut -d'"' -f2)"; fi

$(BUILD)/%: src/%.cu $(STAGE)/.stamp $(STAGE)/provenance.h $(wildcard include/*.cuh include/*.h)
	$(NVCC) $(CCBIN) $(NVCCFLAGS) $(GENCODE) -I$(STAGE) -Iinclude -o $@ $< -lcuda -ldl
	cp $(BUILD_CONFIG) $@.build.json

$(BUILD)/bam_src/%/main.cu: $(BAM_PATCH_DIR)/%.patch $(BUILD_CONFIG)
	rm -rf $(BUILD)/bam_src/$* && mkdir -p $(BUILD)/bam_src
	cp -r $(BAM_BENCH_ROOT)/$* $(BUILD)/bam_src/$*
	patch -s -p1 -d $(BUILD)/bam_src/$* < $<

define BAM_RULE
$(if $(wildcard $(BAM_PATCH_DIR)/$(1).patch),$(BUILD)/bam_src/$(1)/main.cu: $(call bam_inputs,$(1)))
$(BUILD)/bam/$(1): $(call bam_src,$(1))/main.cu src/auto_emu.cu $(STAGE)/.stamp $(STAGE)/provenance.h \
                  $(wildcard include/*.cuh include/*.h) $(call bam_inputs,$(1))
	@mkdir -p $(BUILD)/bam
	$(NVCC) $(CCBIN) $(NVCCFLAGS) $(GENCODE) -DGPU_UBENCH_AUTO_EMU -I$(STAGE) -Iinclude -I$(call bam_src,$(1)) \
	  $(call bam_src,$(1))/main.cu src/auto_emu.cu -o $$@ -lcuda -ldl $(BAM_WRAP)
	cp $(BUILD_CONFIG) $$@.build.json
endef
$(foreach b,$(BAM_BENCHES),$(eval $(call BAM_RULE,$(b))))

# The same programs on GPGPU-Sim (GPU-init-Storage-sim), the simulator playing the SSD
# (../AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h): build/simbam/<bench>,
# PTX for the simulator and the shared cudart it loads, src/sim_device.cu in
# place of auto_emu.cu (BaM's device code runs on the simulated SMs); without
# -lineinfo, whose inlined_at .loc lines GPGPU-Sim's PTX parser rejects:
#   make BUILD=build/sim simbam
SIM_GENCODE := -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90
SIM_ABI     := ../AccelSim2-GIDS/gids/include/gids/nvme_sim_abi.h
# Native emulation and simulation can be built in one make invocation. Keep
# their staged headers distinct even if both use the same BUILD directory.
SIM_STAGE := $(BUILD)/sim_bam/bam_include

# Matched read fixture for the selectable GPU I/O software stacks.
PAGE_READ_GENCODE := -arch=compute_80 -code=compute_80,sm_80
PAGE_READ_NVCCFLAGS := $(filter-out -lineinfo,$(NVCCFLAGS)) --cudart shared -DGPU_UBENCH_SIM_DEVICE
$(BUILD)/bam/page_read: io_software/bam_page_read.cu io_software/page_read_fixture.cuh src/sim_device.cu $(BUILD_CONFIG) $(SIM_STAGE)/provenance.h $(SIM_ABI) $(wildcard include/*.cuh include/*.h)
	@mkdir -p $(@D)
	$(NVCC) $(CCBIN) $(PAGE_READ_NVCCFLAGS) $(PAGE_READ_GENCODE) \
	  -I$(SIM_STAGE) -Iinclude -I../AccelSim2-GIDS/gids/include $< src/sim_device.cu -o $@ -ldl
	@$(PYTHON) -m ubench.build --inherit $(SIM_STAGE)/../build_config.json $@.build.json \
	  ARCHS=80 'GENCODE=$(PAGE_READ_GENCODE)' 'NVCCFLAGS=$(PAGE_READ_NVCCFLAGS)' \
	  "BINARY_SHA256=$$(sha256sum $@ | cut -d' ' -f1)"

# An explicit historical patch set remains reproducible. Otherwise remove the
# four range statistics atomics but keep page state, references and queue atomics.
ifeq ($(origin BAM_PATCHES),file)
SIM_DEFAULT_PATCHES := $(BAM_PATCHES) bam_emu/patches/experiments/no_stats.patch
else
SIM_DEFAULT_PATCHES := $(BAM_PATCHES)
endif
SIM_BAM_PATCHES ?= $(SIM_DEFAULT_PATCHES)
SIM_BFS_STAGE := $(BUILD)/sim_bfs/bam_include
SIM_BFS_MODEL := bam_emu/patches/simulator/sm80_coalesced_read_spills.patch
SIM_BFS_SPILLS ?= 1
SIM_BFS_ARCH ?= 80
SIM_BFS_CALIBRATED := $(and $(filter 1,$(SIM_BFS_SPILLS)),$(filter 80,$(SIM_BFS_ARCH)),$(filter %/no_stats.patch,$(SIM_BAM_PATCHES)))
SIM_BFS_FLAGS := $(if $(SIM_BFS_CALIBRATED),-DGDIO_BAM_SM80_COALESCE_SPILLS=1)
# These other register-limited kernels have matching SM80 local spills at their
# cache-read sites. Select them independently of the existing BFS calibration.
# cache also gets the stack traffic of its bam_ptr loop (-T 1: 19 loads and 7
# stores per element read under the kernel's 32 registers; the benchmark's patch
# in BAM_PATCH_DIR, docs/data/gpu2_stack_probe_20261127/README.ko.md).
SIM_SM80_READ_APPS ?=
ifneq ($(strip $(filter-out cache sssp sssp_float,$(SIM_SM80_READ_APPS))),)
$(error SIM_SM80_READ_APPS supports cache, sssp and sssp_float)
endif
sim_extra_spills = $(and $(filter $(1),$(SIM_SM80_READ_APPS)),$(filter %/no_stats.patch,$(SIM_BAM_PATCHES)))
sim_bamptr_spills = $(and $(filter cache,$(1)),$(call sim_extra_spills,$(1)))
sim_bam_flags = $(if $(filter bfs,$(1)),$(SIM_BFS_FLAGS),$(if $(call sim_extra_spills,$(1)),-DGDIO_BAM_SM80_COALESCE_SPILLS=1$(if $(call sim_bamptr_spills,$(1)), -DGDIO_BAM_SM80_BAMPTR_SPILLS=1)))
sim_bam_stage = $(if $(call sim_bam_flags,$(1)),$(SIM_BFS_STAGE),$(SIM_STAGE))
sim_bam_arch = $(if $(filter bfs,$(1)),$(SIM_BFS_ARCH),$(if $(call sim_extra_spills,$(1)),80,90))
sim_bam_gencode = -gencode arch=compute_$(call sim_bam_arch,$(1)),code=sm_$(call sim_bam_arch,$(1)) -gencode arch=compute_$(call sim_bam_arch,$(1)),code=compute_$(call sim_bam_arch,$(1))
SIM_CONFIG := $(BUILD)/sim_config.json
SIM_CONFIG_VARS := SIM_BAM_PATCHES SIM_BFS_ARCH SIM_BFS_SPILLS SIM_BFS_FLAGS SIM_SM80_READ_APPS
$(SIM_CONFIG): FORCE
	@$(PYTHON) -m ubench.build $(call shell_quote,$@) $(foreach v,$(SIM_CONFIG_VARS),$(call shell_quote,$(v)=$($(v))))
ifeq ($(SIM_STAGE_CONFIG),1)
CONFIG_VARS += SIM_BFS_ARCH SIM_BFS_SPILLS SIM_BFS_FLAGS
endif
ifneq ($(SIM_PTX_HOIST_MEM),)
CONFIG_VARS += SIM_PTX_HOIST_MEM
endif

.PHONY: sim-stage
sim-stage: $(SIM_STAGE)/provenance.h
$(SIM_STAGE)/provenance.h: FORCE
	$(MAKE) --no-print-directory BUILD=$(call shell_quote,$(BUILD)/sim_bam) SIM_STAGE_CONFIG=1 SIM_BFS_SPILLS=0 BAM_PATCHES=$(call shell_quote,$(strip $(SIM_BAM_PATCHES))) $(call shell_quote,$@)
$(SIM_BFS_STAGE)/provenance.h: FORCE
	$(MAKE) --no-print-directory BUILD=$(call shell_quote,$(BUILD)/sim_bfs) SIM_STAGE_CONFIG=1 SIM_PTX_HOIST_MEM=0 BAM_PATCHES=$(call shell_quote,$(strip $(SIM_BAM_PATCHES) $(SIM_BFS_MODEL))) $(call shell_quote,$@)

SIMBAM_BINS := $(addprefix $(BUILD)/simbam/,$(BAM_BENCHES))
.PHONY: simbam
simbam: $(SIMBAM_BINS)
define SIMBAM_RULE
$(BUILD)/simbam/$(1): $(call bam_src,$(1))/main.cu src/sim_device.cu $(BUILD_CONFIG) $(SIM_CONFIG) $(call sim_bam_stage,$(1))/provenance.h \
                     $(SIM_ABI) $(wildcard include/*.cuh include/*.h) $(call bam_inputs,$(1))
	@mkdir -p $(BUILD)/simbam
	$(NVCC) $(CCBIN) $(filter-out -lineinfo,$(NVCCFLAGS)) $(call sim_bam_gencode,$(1)) $(call sim_bam_flags,$(1)) --cudart shared -DGPU_UBENCH_SIM_DEVICE \
	  -I$(call sim_bam_stage,$(1)) -Iinclude \
	  -I$(call bam_src,$(1)) -I../AccelSim2-GIDS/gids/include $(call bam_src,$(1))/main.cu src/sim_device.cu -o $$@ -ldl
	@$(PYTHON) -m ubench.build --inherit $(call sim_bam_stage,$(1))/../build_config.json $$@.build.json \
	  SIM_DEVICE_ARCH=$(call sim_bam_arch,$(1)) 'SIM_DEVICE_FLAGS=$(call sim_bam_flags,$(1))' \
	  SIM_SPILL_ACCESS=$(if $(call sim_bam_flags,$(1)),$(if $(filter cache,$(1)),sequential_cache,graph_impl4)) \
	  SIM_BAMPTR_SPILLS=$(if $(call sim_bamptr_spills,$(1)),1)
endef
$(foreach b,$(BAM_BENCHES),$(eval $(call SIMBAM_RULE,$(b))))
# queue_bench likewise (build/simqb/queue_bench): the same instrumented BaM
# queue protocol on the simulated SMs, for phase-by-phase comparison with the
# A100 (emu_ssd.cuh's Runtime starts no emulator kernel there).
$(BUILD)/simqb/queue_bench: src/queue_bench.cu src/sim_device.cu $(BUILD_CONFIG) $(SIM_CONFIG) $(SIM_STAGE)/provenance.h $(SIM_ABI) \
                            $(wildcard include/*.cuh include/*.h)
	@mkdir -p $(BUILD)/simqb
	$(NVCC) $(CCBIN) $(filter-out -lineinfo,$(NVCCFLAGS)) $(SIM_GENCODE) --cudart shared -DGPU_UBENCH_SIM_DEVICE \
	  -I$(SIM_STAGE) -Iinclude -I../AccelSim2-GIDS/gids/include src/queue_bench.cu src/sim_device.cu -o $@ -ldl

# cache_bench likewise (build/simcb/cache_bench): BaM's hit path on the simulated SMs over a
# preloaded cache (--preload, --mode=probe), for comparison with the A100.
$(BUILD)/simcb/cache_bench: src/cache_bench.cu src/sim_device.cu $(BUILD_CONFIG) $(SIM_CONFIG) $(SIM_STAGE)/provenance.h $(SIM_ABI) \
                            $(wildcard include/*.cuh include/*.h)
	@mkdir -p $(BUILD)/simcb
	$(NVCC) $(CCBIN) $(filter-out -lineinfo,$(NVCCFLAGS)) $(SIM_GENCODE) --cudart shared -DGPU_UBENCH_SIM_DEVICE \
	  -I$(SIM_STAGE) -Iinclude -I../AccelSim2-GIDS/gids/include src/cache_bench.cu src/sim_device.cu -o $@ -ldl

# The stand-alone probes on GPGPU-Sim (build/simprobe/<prog>, e.g. atomic_probe),
# for the same measurement in the simulator as on the A100:
#   make BUILD=build/sim build/sim/simprobe/atomic_probe
$(BUILD)/simprobe/%: src/%.cu $(BUILD_CONFIG) $(SIM_CONFIG) $(SIM_STAGE)/provenance.h $(wildcard include/*.cuh include/*.h)
	@mkdir -p $(BUILD)/simprobe
	$(NVCC) $(CCBIN) $(filter-out -lineinfo,$(NVCCFLAGS)) $(SIM_GENCODE) --cudart shared -DGPU_UBENCH_SIM_DEVICE \
	  -I$(SIM_STAGE) -Iinclude -o $@ $< -ldl

# Experiments, not fixes (docs/artifact_audit_rtx3090_20260926.md section 7),
# into build/exp:
#   cache_nobound  BaM's cache program without its __launch_bounds__(64,32):
#                  sm_80 then allocates registers freely, as sm_86 always does
#   cache_reg32    the same capped at 32 registers (main.cu only): sm_80's
#                  allocation under the bound, spills included, on any GPU
# Builds of their own (build/exp_*), with the programs (all) and BaM's (bam):
#   BaM without its barrier ("second") read:
#     make BUILD=build/exp_no_second_read \
#       BAM_PATCHES="$$(echo bam_emu/patches/*.patch) bam_emu/patches/experiments/no_second_read.patch" all bam
#   BaM's back-off sleeps as the simulator models them (1: spin for exactly the
#   requested ns) or none (2); 0 is BaM's __nanosleep:
#     make BUILD=build/exp_backoff_exact NVCCFLAGS="-O3 -std=c++17 -lineinfo -DGPU_UBENCH_BACKOFF=1" \
#       BAM_PATCHES="$$(echo bam_emu/patches/*.patch) bam_emu/patches/experiments/backoff.patch" all bam
#   the A100's code (sm_80 only; runs on any cc 8.x GPU, e.g. an RTX 3090):
#     make BUILD=build/exp_sm80 ARCHS=80 all bam
#   BaM without the bam_ptr_page_state_index fix (the artifact's bam_ptr
#   marks the wrong page DIRTY, which cuts the graph rows' write-backs):
#     make BUILD=build/exp_no_ptrfix \
#       BAM_PATCHES="bam_emu/patches/cq_poll_null_outputs.patch bam_emu/patches/flush_skip_unused_slots.patch" bam
EXP := $(BUILD)/exp
AUTO_EMU_DEPS := src/auto_emu.cu $(STAGE)/.stamp $(STAGE)/provenance.h $(wildcard include/*.cuh include/*.h)

.PHONY: exp
exp: $(EXP)/cache_nobound $(EXP)/cache_reg32

$(EXP)/cache_src/main.cu: $(call bam_src,cache)/main.cu $(call bam_inputs,cache) $(BUILD_CONFIG)
	rm -rf $(EXP)/cache_src && mkdir -p $(EXP) && cp -r $(dir $<) $(EXP)/cache_src
	sed -i 's/__launch_bounds__(64,32)//' $@
	! grep -q '__launch_bounds__' $@

$(EXP)/cache_nobound: $(EXP)/cache_src/main.cu $(AUTO_EMU_DEPS)
	$(NVCC) $(CCBIN) $(NVCCFLAGS) $(GENCODE) -DGPU_UBENCH_AUTO_EMU -I$(STAGE) -Iinclude -I$(EXP)/cache_src \
	  $(EXP)/cache_src/main.cu src/auto_emu.cu -o $@ -lcuda -ldl $(BAM_WRAP)
	cp $(BUILD_CONFIG) $@.build.json

$(EXP)/cache_reg32: $(EXP)/cache_src/main.cu $(AUTO_EMU_DEPS)
	$(NVCC) $(CCBIN) $(NVCCFLAGS) $(GENCODE) -DGPU_UBENCH_AUTO_EMU -I$(STAGE) -Iinclude -I$(EXP)/cache_src \
	  -maxrregcount=32 -c $(EXP)/cache_src/main.cu -o $(EXP)/cache_reg32_main.o
	$(NVCC) $(CCBIN) $(NVCCFLAGS) $(GENCODE) -DGPU_UBENCH_AUTO_EMU -I$(STAGE) -Iinclude \
	  -c src/auto_emu.cu -o $(EXP)/auto_emu.o
	$(NVCC) $(CCBIN) $(GENCODE) $(EXP)/cache_reg32_main.o $(EXP)/auto_emu.o -o $@ -lcuda -ldl $(BAM_WRAP)
	cp $(BUILD_CONFIG) $@.build.json

clean:
	rm -rf $(BUILD)
