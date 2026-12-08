#!/usr/bin/env python3
"""Launch one unmodified BaM artifact benchmark under the GIDS simulator.

BaM constructor arguments cannot configure the simulator: the GIDS backend is
built on the first CUDA call, before any ``Controller`` or ``page_cache_t``
exists, so the bam_compat shim only *validates* its arguments against the
resolved ``GIDS_*`` environment. This launcher is the single component that
translates BaM's command line into runner options and environment. It

* parses the BaM arguments with BaM's own option tables (two disjoint
  short-flag families, ``getopt_long`` semantics, constructor defaults),
* derives page size, page count, queue depth, queue pairs (clamped to BaM's
  ``MAX_QUEUES``) and controller count, forces ``--gpu 0`` and applies
  launch-bound-safe thread defaults,
* writes a one-row manifest and starts ``run_fixed_backend_matrix.py`` from
  ``run_stage1_v2_native_validation.command_for`` for the chosen profile with
  ``--gids-storage-api explicit`` and a ``--max-cycle`` budget of
  ``DEFAULT_MAX_CYCLE`` (BaM runs need tens of millions of cycles),
* checks the run for the normal exit marker and the clean-drain/conservation
  gates the other validation scripts use, optionally compares BaM's printed
  result with a ``make_emogi_graph.py`` reference (``--ref-json``: bfs
  iteration count, cc component count), and prints a one-line verdict.

BaM's printed timings come from ``cudaEventElapsedTime``, which the simulator
implements as whole host seconds; they are meaningless under simulation and
the launcher says so. Results are the simulator summary counters plus, for
bfs and cc, the ``run ...: iteration N`` / ``total components: N`` lines
BaM prints itself (recorded as ``bfs_runs`` / ``cc_components``).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import time

import run_stage1_ssd_scaling_matrix as scaling
import run_stage1_v2_native_validation as native

SCRIPT = Path(__file__).resolve()
GIDS = SCRIPT.parent.parent
FRAMEWORK = GIDS.parent
BIN_DIR = FRAMEWORK / "gpu_benchmark/benchmarks/prepare/bin"
MANIFEST_BIN_PREFIX = "gpu_benchmark/benchmarks/prepare/bin/bam_"
MANIFEST_FIELDS = ("name", "suite", "class", "workdir", "command", "note")
EXIT_MARKER = "GPGPU-Sim: *** exit detected ***"
EMOGI_HEADER_BYTES = 16
EVIDENCE = "BAM_COMPAT_MECHANISM_SMOKE_NOT_HARDWARE_CALIBRATION"
TIMING_REMINDER = ("NOTE: BaM's printed Elapsed Time / IOPS / bandwidth lines use "
                   "cudaEventElapsedTime, which is host wall-clock seconds under the "
                   "simulator; ignore them and use summary.csv counters and tot_sim_cycles.")
ARRAY_FAMILY = "array"   # -p=pages -P=page_size, -t total threads, -b block size
GRAPH_FAMILY = "graph"   # -p=page_size -P=STRIDE -M=maxPCSize, -t threads per block
BAFS_DIRECT = 6
# BaM's Controller keeps at most MAX_QUEUES queue pairs (include/ctrl.h; the
# shim's ctrl.h mirrors the constant), so a larger -q would make the shim's
# n_qps disagree with GIDS_NUM_QUEUES derived from the raw flag.
MAX_QUEUES = 1024
# Simulated-cycle budget. BaM runs need tens of millions of cycles even at
# smoke size (array --reqs 2048 x 64 threads = 131072 accesses completed in
# 7,682,876 cycles in bam_compat_smoke_20260915), so command_for's 2,000,000
# is replaced unless --max-cycle overrides it.
DEFAULT_MAX_CYCLE = 200_000_000
# Planning figure for the manifest budget check: ~59 cycles per array access
# in that smoke, rounded up with margin. Only the array family is
# access-proportional; the level-synchronous graph benchmarks are dominated by
# kernel launches and carry an explicit budget instead.
ARRAY_CYCLES_PER_ACCESS_BUDGET = 128
MANIFEST_MAX_CYCLE_RE = re.compile(r"(?:--max-cycle[ =]|\bmax_cycle=)(\d+)\b")
GENERATED_INPUTS = FRAMEWORK / "gpu_benchmark/generated_inputs/bam_compat"  # gitignored
# Environment the launcher derives from BaM flags or that the runner owns; a
# --gids-env override of these would silently desynchronise the shim's
# validation from the benchmark's own arguments.
RESERVED_ENV = frozenset({
    "GIDS_CACHE_PAGE_SIZE", "GIDS_PAGE_SIZE", "GIDS_CACHE_CAPACITY_BYTES", "GIDS_CACHE_PAGES", "GIDS_NUM_QUEUES",
    "GIDS_QUEUE_PAIRS_PER_SSD", "GIDS_SQ_DEPTH", "GIDS_CQ_DEPTH", "GIDS_CID_COUNT",
    "GIDS_ACTIVE_SSDS", "GIDS_NUM_CONTROLLERS", "GIDS_BAM_SSD_IMAGE", "GIDS_STORAGE_API_MODE",
    "GIDS_STORAGE_WINDOW_FILE", "GIDS_STORAGE_WINDOW_FALLBACK", "GIDS_STORAGE_BASE",
    "GIDS_STORAGE_SIZE", "GIDS_ENABLE", "GIDS_BACKEND", "GIDS_PROGRESS_FILE",
    "GIDS_PROGRESS_INTERVAL_MS", "GIDS_DIRECT_IO_MODE", "GIDS_BAM_RAW_DEVICE_BYTES",
})
# --device-profile: the artifact-shape GPU + SSD envelope pair taken from the
# frozen calibration manifests (the same inputs run_bam_api_campaign.py uses),
# so a BaM artifact log's configuration runs against the profile that
# describes its machine rather than the tiny-fixture defaults of
# run_stage1_v2_native_validation.command_for.
SCALING_MANIFEST = GIDS / "calibration/stage1_ssd_scaling_manifest.json"
DEVICE_MANIFEST = GIDS / "calibration/stage1_fidelity_v2_manifest.json"
# Runner options that the tiny-fixture command_for sizes for 2-8 request
# fixtures; an artifact-shape run (QD 1024, 128+ queue pairs) takes the
# bam_api_campaign values instead.
ARTIFACT_SHAPE_OPTIONS = {"--queue-limits": "1024", "--gids-control-queue-depth": "1024",
                          "--gids-dram-cache-queue-depth": "1024", "--gids-storage-queue-depth": "0",
                          "--gids-pcie-fabric-base-cycles": "0"}


@dataclass(frozen=True)
class DeviceProfile:
    gpu: str
    product: str
    gpgpusim_config: Path
    core_clock_mhz: int
    pcie_bytes_per_core_cycle: int
    per_ssd_miops: float
    effective_latency_ns: int
    request_bytes: int

    def latency_cycles(self) -> int:
        return math.ceil(self.effective_latency_ns * self.core_clock_mhz / 1000)


def load_device_profile(spec: str) -> DeviceProfile:
    """`<gpu_profile>:<ssd_product>` from the frozen scaling / fidelity-v2 manifests."""
    gpu, separator, product = spec.partition(":")
    if not separator or not gpu or not product:
        raise ValueError("--device-profile expects <gpu_profile>:<ssd_product>, e.g. bam_a100_pcie4:bam_samsung_4kb_read")
    profiles = json.loads(SCALING_MANIFEST.read_text(encoding="utf-8"))["gpu_profiles"]
    devices = json.loads(DEVICE_MANIFEST.read_text(encoding="utf-8"))["device_service_inputs"]
    if gpu not in profiles:
        raise ValueError(f"unknown gpu profile {gpu!r}; choose from {', '.join(sorted(profiles))}")
    if product not in devices:
        raise ValueError(f"unknown ssd product {product!r}; choose from {', '.join(sorted(devices))}")
    profile, device = profiles[gpu], devices[product]
    config = (SCALING_MANIFEST.parent / profile["gpgpusim_config"]).resolve()
    if not config.is_file():
        raise ValueError(f"gpgpusim config for {gpu} not found: {config}")
    return DeviceProfile(gpu=gpu, product=product, gpgpusim_config=config,
                         core_clock_mhz=int(profile["core_clock_mhz"]),
                         pcie_bytes_per_core_cycle=int(profile["pcie_bytes_per_core_cycle"]),
                         per_ssd_miops=float(device["per_ssd_miops"]),
                         effective_latency_ns=int(device["effective_latency_ns"]),
                         request_bytes=int(device["request_bytes"]))


def apply_device_profile(command: list[str], mapping: "Mapping", device: DeviceProfile) -> dict[str, str]:
    """Point the runner at the profile's GPU config and SSD envelope; returns what was set."""
    applied = {"--gpgpusim-config": str(device.gpgpusim_config),
               "--latencies": str(device.latency_cycles()),
               "--gids-target-miops": repr(device.per_ssd_miops * mapping.n_ctrls),
               "--gids-target-unit-bytes": str(device.request_bytes),
               "--gids-pcie-fabric-bytes-per-cycle": str(device.pcie_bytes_per_core_cycle)}
    applied.update(ARTIFACT_SHAPE_OPTIONS)
    for option, value in applied.items():
        set_option(command, option, value)
    # BaM's benchmarks never pass STRIPE, so the data mapping stays `replicated`
    # (the C++ default; also what GIDS_BAM_CTRL_ROUND_ROBIN requires). The
    # queue mapping is the feature profile's decision (bam_smid / page_hash).
    environment = {"GIDS_STORAGE_READ_LATENCY": str(device.latency_cycles()),
                   "GIDS_STORAGE_READ_MIOPS_PER_SSD": "0", "GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD": "0",
                   "GIDS_STORAGE_DATA_MAPPING": "replicated"}
    for name, value in environment.items():
        set_extra_env(command, name, value)
    applied.update(environment)
    return applied


def resolve_accessor(bench: Benchmark, settings: dict[str, object]) -> str | None:
    """seq_read | bam_ptr | None for the kernels this invocation launches."""
    if bench.accessor_flag is not None:
        value = settings.get(bench.accessor_flag)
        if value is None:
            return None
        return "bam_ptr" if int(value) in bench.bam_ptr_values else "seq_read"
    return bench.accessor


def apply_accessor_pin_model(command: list[str], accessor: str | None, mode: str, notes: list[str]) -> None:
    """GIDS_BAM_PAGE_PIN models bam_ptr's pinned page; BaM's seq_read re-acquires every access."""
    if mode == "profile":
        return
    pinned = any(command[i] == "--extra-env" and command[i + 1] == "GIDS_BAM_PAGE_PIN=1" for i in range(len(command) - 1))
    if accessor == "seq_read" and pinned:
        set_extra_env(command, "GIDS_BAM_PAGE_PIN", "0")
        notes.append("accessor seq_read: GIDS_BAM_PAGE_PIN forced to 0 (BaM seq_read runs acquire_page on every "
                     "access; the pin model reproduces bam_ptr only; --pin-model profile keeps the profile value)")
    elif accessor is None and pinned:
        notes.append("accessor unknown for this impl_type: profile GIDS_BAM_PAGE_PIN kept; check which BaM kernel "
                     "(seq_read vs bam_ptr) the impl_type launches")


CONSERVATION_PAIRS = (
    ("gids_total_transactions_created", "gids_total_transactions_completed"),
    ("gids_total_storage_read_requests", "gids_total_storage_read_completions"),
    ("gids_total_storage_writeback_requests", "gids_total_storage_writeback_completions"),
    ("gids_total_cache_slot_ref_acquires", "gids_total_cache_slot_ref_releases"),
    ("gids_total_cache_slot_replay_requests", "gids_total_cache_slot_replay_completions"),
    ("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions"),
    ("gids_total_control_memory_requests", "gids_total_control_native_completions"),
)
RESULT_FIELDS = ("tot_sim_cycles", "kernel_launches", "gids_total_accesses", "gids_total_hits",
                 "gids_total_misses", "gids_total_storage_read_requests",
                 "gids_total_storage_read_completions", "gids_total_storage_writeback_requests",
                 "gids_total_storage_writeback_completions", "gids_total_transactions_completed")
RESULT_LINE_RE = re.compile(r"^GIDS_[A-Z0-9_]*RESULT\b.*$", re.M)
STORAGE_API_MODE_RE = re.compile(r"^gids_storage_api\[(\d+)\]_mode\s*=\s*(\S+)", re.M)
# BaM's own printed results (bfs/main.cu `printf("run %*d: ", 3, i); printf("src
# %*u, ", 10, src); printf("iteration %*u, ", 3, iter); ...`, only when iter > 1;
# cc/main.cu `printf("total components: %u\n", ...)`). They are the only
# functional evidence a run leaves: the drain and conservation gates passed a
# bfs whose frontier compaction was silently wrong (2 iterations instead of 5).
BFS_RUN_LINE_RE = re.compile(r"^run\s+\d+:\s+src\s+(\d+),\s+iteration\s+(\d+),", re.M)
CC_COMPONENTS_RE = re.compile(r"^total components:\s*(\d+)\s*$", re.M)
REFERENCE_BENCHMARKS = ("bfs", "cc")


class BamArgumentError(ValueError):
    """The BaM option table rejects the argument (mirrors BaM's thrown strings)."""


@dataclass(frozen=True)
class Flag:
    """One entry of a BaM ``Settings::parseArguments`` option table.

    ``kind`` is ``count`` (``strtoul`` base 0, optional ``Range`` bounds),
    ``u32`` (``Option<uint32_t>``), ``bool`` (``Option<bool>``) or ``path``
    (``Option<const char*>``). ``lower``/``upper`` follow BaM's ``Range``:
    zero disables that bound. ``default`` is the constructor value, which is
    what BaM actually uses; the help-string default is informational only.
    """
    long: str
    kind: str
    default: object
    lower: int = 0
    upper: int = 0


@dataclass(frozen=True)
class Benchmark:
    name: str
    family: str
    flags: dict[str, Flag]
    # Largest block size accepted by the kernels carrying an active
    # __launch_bounds__ attribute; None when no launched kernel is bounded.
    launch_bounds: int | None = None
    # impl_type values whose kernels carry that bound (None: every impl_type).
    launch_bounds_impls: frozenset[int] | None = None
    # Which BaM flag is the CUDA block size for the launch-bound check.
    block_threads_flag: str | None = None
    # Non-empty when the benchmark cannot complete under the simulator today;
    # the text is the reason shown by the launcher (see README "Benchmark
    # status"). --allow-blocked launches it anyway.
    blocked: str = ""
    inputs: tuple[tuple[str, str], ...] = ()  # (path flag long name, SSD byte-offset flag long name)
    # Files BaM opens for -f/-a/-b: it appends these suffixes to the flag value
    # itself (bfs: <stem>.col/.dst; sssp: + .val; pattern/reduction/scan/
    # vectoradd: <input_a>.dst and <input_b>.dst). The SSD image derivation
    # and the launch-time existence check use the same suffixes.
    input_suffixes: tuple[str, ...] = ()
    # True when the launched kernels store into a storage range (BaM seq_write /
    # bam_ptr assignment, or raw write commands): the run's summary must then
    # show storage writes; read-only benchmarks must show none; None skips
    # the gate (block / iodepth-block choose read, write or mixed at run time).
    writes_storage: bool | None = False
    # BaM's raw-queue API (read_data / write_data / access_data*): the shim
    # maps it onto the simulator's direct-IO mode (M5). The launcher then
    # runs with --gids-direct-io-mode 1, GIDS_DIRECT_IO_REQUEST_BYTES = the
    # request size (page_size), the raw device window of
    # GIDS_BAM_RAW_DEVICE_BYTES, and GIDS_BAM_RAW_PAYLOAD (raw_payload).
    raw_queue: bool = False
    raw_payload: str = "first_word"
    # Bytes of each input file skipped when it is placed on the emulated SSD
    # (EMOGI .bel payloads carry a 16-byte header; readwrite stores the raw file).
    image_header_bytes: int = EMOGI_HEADER_BYTES
    # Which BaM accessor the launched kernels read storage through. BaM's
    # `seq_read` / `operator[]` runs acquire_page (probe + statistics RMWs) on
    # EVERY access; `bam_ptr` keeps the page pinned across accesses of the same
    # thread. The simulator sees plain loads and cannot tell them apart, so the
    # launcher turns the page-pin model (GIDS_BAM_PAGE_PIN) off for seq_read
    # benchmarks when a profile enables it. None = unknown / mixed per impl.
    accessor: str | None = None
    accessor_flag: str | None = None           # settings key selecting the accessor
    bam_ptr_values: frozenset[int] = frozenset()  # accessor_flag values that use bam_ptr


def _count(long: str, default: int, lower: int = 0, upper: int = 0) -> Flag:
    return Flag(long, "count", default, lower, upper)


_UNBOUNDED = 0  # Range upper of numeric_limits<uint64_t>::max never rejects.


def _array_family(**overrides: Flag) -> dict[str, Flag]:
    flags = {
        "g": Flag("gpu", "u32", 0),
        "k": Flag("n_ctrls", "u32", 1),
        "n": _count("reqs", 1, 1, _UNBOUNDED),
        "p": _count("pages", 1024, 1, _UNBOUNDED),
        "P": _count("page_size", 4096, 1, _UNBOUNDED),
        "t": _count("threads", 64, 1, _UNBOUNDED),   # constructor default; help says 1024
        "b": _count("blk_size", 64, 1, _UNBOUNDED),
        "d": _count("queue_depth", 16, 2, 65536),
        "q": _count("num_queues", 1, 1, 65536),
    }
    flags.update(overrides)
    return flags


def _graph_family(**overrides: Flag) -> dict[str, Flag]:
    flags = {
        "f": Flag("input", "path", None),
        "l": _count("loffset", 0, 0, _UNBOUNDED),
        "v": _count("impl_type", 1, 0, 30),
        "m": _count("memalloc", 2, 0, 6),
        "r": _count("repeat", 32, 1, _UNBOUNDED),
        "s": _count("src", 0, 0, _UNBOUNDED),
        "t": _count("threads", 1024, 1, _UNBOUNDED),
        "b": _count("blk_size", 64, 1, _UNBOUNDED),
        "g": Flag("gpu", "u32", 0),
        "k": Flag("n_ctrls", "u32", 1),
        "p": _count("page_size", 4096, 1, _UNBOUNDED),
        "d": _count("queue_depth", 1024, 2, 65536),
        "q": _count("num_queues", 128, 1, 65536),
        "M": Flag("maxPCSize", "count", 8589934592),
    }
    flags.update(overrides)
    return flags


def _without(flags: dict[str, Flag], *shorts: str) -> dict[str, Flag]:
    return {short: flag for short, flag in flags.items() if short not in shorts}


_STRIDE = Flag("STRIDE", "count", 1)
_COARSE = Flag("COARSE", "count", 1)
_SSD = _count("ssd", 0, 0, 2)
_N_ELEMS = Flag("n_elems", "count", 1048576)
_INPUT_A = Flag("input_a", "path", None)
_AOFFSET = _count("aoffset", 0, 0, _UNBOUNDED)

BENCHMARKS: dict[str, Benchmark] = {
    "array": Benchmark(
        "array", ARRAY_FAMILY,
        _array_family(e=_count("num_elems", 2147483648, 1, _UNBOUNDED),
                      r=Flag("random", "bool", True), S=_SSD),
        block_threads_flag="blk_size", accessor="seq_read"),
    "cache": Benchmark(
        "cache", ARRAY_FAMILY,
        _array_family(e=_count("num_elems", 2147483648, 1, _UNBOUNDED),
                      r=Flag("random", "u32", 1), S=_STRIDE,
                      G=Flag("gran", "u32", 0), T=Flag("type", "u32", 0)),
        launch_bounds=64, block_threads_flag="blk_size",
        accessor_flag="type", bam_ptr_values=frozenset({1})),
    "block": Benchmark(
        "block", ARRAY_FAMILY,
        _array_family(e=_count("num_blks", 2097152, 1, _UNBOUNDED), r=Flag("random", "bool", True),
                      f=Flag("input", "path", None), o=_count("access_type", 0, 0, 3),
                      s=_count("ratio", 100, 0, 100), S=_SSD),
        launch_bounds=64, block_threads_flag="blk_size",
        # sequential_access_kernel / random_access_kernel: one raw command of
        # page_size bytes per thread per request (read, write or mixed by
        # --access_type), page-cache slot = tid.
        writes_storage=None, raw_queue=True),
    "iodepth-block": Benchmark(
        "iodepth-block", ARRAY_FAMILY,
        _array_family(e=_count("num_blks", 2097152, 1, _UNBOUNDED), r=Flag("random", "bool", True),
                      f=Flag("input", "path", None), o=_count("access_type", 0, 0, 3),
                      s=_count("ratio", 100, 0, 100)),
        launch_bounds=64, block_threads_flag="blk_size",
        # access_data_async x n then poll_async x n per thread: the n command
        # accesses issue without a consumer and stay in flight together.
        writes_storage=None, raw_queue=True),
    "readwrite": Benchmark(
        "readwrite", ARRAY_FAMILY,
        _array_family(e=_count("num_blks", 2097152, 1, _UNBOUNDED), r=Flag("random", "bool", False),
                      f=Flag("input", "path", None), i=_count("ioffset", 0, 0, _UNBOUNDED),
                      l=_count("loffset", 0, 0, _UNBOUNDED), o=_count("access_type", 0, 0, 3),
                      s=_count("ratio", 100, 0, 100)),
        block_threads_flag="blk_size",
        # -o 1 writes the input file's pages to the SSD through the raw
        # queues (the launcher dumps the raw window afterwards and compares it
        # with the file); -o 0 reads them back into <input>.nvme (the launcher
        # places the file on the emulated SSD at -l first and compares). The
        # payload must be exact, so the shim copies whole records: every extra
        # word is a direct command in the simulator's accounting -- a
        # functional run, not an IOPS row.
        inputs=(("input", "loffset"),), input_suffixes=(), image_header_bytes=0,
        writes_storage=None, raw_queue=True, raw_payload="copy"),
    "bfs": Benchmark(
        "bfs", GRAPH_FAMILY,
        _graph_family(g=Flag("gpu", "u32", 8), P=_STRIDE, C=_COARSE,
                      T=Flag("TileSize", "count", 0), S=_SSD),
        launch_bounds=128, block_threads_flag="threads",
        inputs=(("input", "loffset"),), input_suffixes=(".col", ".dst")),
    "cc": Benchmark(
        "cc", GRAPH_FAMILY,
        _graph_family(v=_count("impl_type", 1, 0, 50), s=_count("src", 0, 1, _UNBOUNDED),
                      P=_STRIDE, C=_COARSE, B=Flag("largebin", "count", 128),
                      E=Flag("binelems", "count", 64), S=_SSD),
        launch_bounds=128, launch_bounds_impls=frozenset({26, 27}), block_threads_flag="threads",
        inputs=(("input", "loffset"),), input_suffixes=(".col", ".dst")),
    "sssp": Benchmark(
        "sssp", GRAPH_FAMILY,
        _graph_family(v=_count("impl_type", 1, 0, 5), s=_count("src", 0, 1, _UNBOUNDED),
                      w=_count("woffset", 34359738368, 0, _UNBOUNDED)),
        launch_bounds=128, block_threads_flag="threads",
        inputs=(("input", "loffset"), ("input", "woffset")), input_suffixes=(".col", ".dst", ".val"), accessor="seq_read"),
    "sssp_float": Benchmark(
        "sssp_float", GRAPH_FAMILY,
        _graph_family(v=_count("impl_type", 1, 0, 5), s=_count("src", 0, 1, _UNBOUNDED),
                      w=_count("woffset", 34359738368, 0, _UNBOUNDED)),
        launch_bounds=1024, block_threads_flag="threads",
        inputs=(("input", "loffset"), ("input", "woffset")), input_suffixes=(".col", ".dst", ".val"), accessor="seq_read"),
    "pagerank": Benchmark(
        "pagerank", GRAPH_FAMILY,
        _graph_family(v=_count("impl_type", 1, 0, 11), s=_count("src", 0, 1, _UNBOUNDED)),
        launch_bounds=1024, block_threads_flag="threads",
        inputs=(("input", "loffset"),), input_suffixes=(".col", ".dst"), accessor="seq_read"),
    "pattern": Benchmark(
        "pattern", GRAPH_FAMILY,
        _without(_graph_family(v=_count("impl_type", 1, 0, 50), a=_INPUT_A, A=_AOFFSET, s=_N_ELEMS,
                               P=_STRIDE, S=Flag("sectorsize", "count", 4096),
                               E=Flag("seed", "count", 0), C=_COARSE), "f", "l", "r"),
        # blocksize is hard-coded to 64 in main.cu; -t is the total thread count.
        # main.cu opens input_a + ".dst" (pattern/main.cu:397).
        inputs=(("input_a", "aoffset"),), input_suffixes=(".dst",), accessor="bam_ptr"),
    "vectoradd": Benchmark(
        "vectoradd", GRAPH_FAMILY,
        _without(_graph_family(v=_count("impl_type", 1, 0, 50), a=_INPUT_A, A=_AOFFSET,
                               B=_count("boffset", 0, 0, _UNBOUNDED), s=_N_ELEMS, P=_STRIDE, C=_COARSE,
                               # std::map keeps the first 'b': --input_b shadows blk_size entirely.
                               b=Flag("input_b", "path", None)), "f", "l", "r"),
        launch_bounds=64, launch_bounds_impls=frozenset({1, 2}), block_threads_flag="threads",
        # main.cu opens input_a + ".dst" and input_b + ".dst" (vectoradd/main.cu:258-259).
        inputs=(("input_a", "aoffset"), ("input_b", "boffset")), input_suffixes=(".dst",),
        # Array C (storage offset 720 GiB, hard-coded in main.cu) is written
        # through bam_ref assignment -> storage_span<T>::write: the simulator's
        # software cache takes the dirty lines and writes them back (M5).
        accessor="bam_ptr", writes_storage=True),
    "reduction": Benchmark(
        "reduction", GRAPH_FAMILY,
        _without(_graph_family(v=_count("impl_type", 1, 0, 50), a=_INPUT_A, A=_AOFFSET, s=_N_ELEMS,
                               P=_STRIDE, C=_COARSE), "f", "l", "r"),
        # main.cu opens input_a + ".dst" (reduction/main.cu:298).
        inputs=(("input_a", "aoffset"),), input_suffixes=(".dst",), accessor="bam_ptr"),
    "scan": Benchmark(
        "scan", GRAPH_FAMILY,
        _without(_graph_family(v=_count("impl_type", 1, 0, 50), a=_INPUT_A, A=_AOFFSET, s=_N_ELEMS,
                               P=_STRIDE, C=_COARSE), "f", "l", "r"),
        # main.cu opens input_a + ".dst" (scan/main.cu:251).
        inputs=(("input_a", "aoffset"),), input_suffixes=(".dst",),
        # cub::DeviceScan's decoupled look-back (ld/st.relaxed.gpu.v2.u64) parses
        # since the M5 front-end change (scoped memory-order qualifiers).
        accessor="bam_ptr"),
}


def parse_bam_integer(text: str) -> int:
    """``strtoul(optarg, &endptr, 0)``: decimal, 0x hex or leading-zero octal, whole string."""
    value = text.strip()
    if not value or value.startswith(("-", "+")):
        raise BamArgumentError(f"expects an unsigned integer, but got `{text}'")
    try:
        if re.fullmatch(r"0[0-7]+", value):
            return int(value, 8)
        if re.fullmatch(r"0[xX][0-9a-fA-F]+", value):
            return int(value, 16)
        if re.fullmatch(r"[0-9]+", value):
            return int(value, 10)
    except ValueError:
        pass
    raise BamArgumentError(f"expects an unsigned integer, but got `{text}'")


def parse_bam_bool(text: str) -> bool:
    lowered = text.lower()
    if lowered in {"false", "0", "no", "n", "off", "disable", "disabled"}:
        return False
    if lowered in {"true", "1", "yes", "y", "on", "enable", "enabled"}:
        return True
    raise BamArgumentError(f"expects a bool, but got `{text}'")


def parse_flag_value(flag: Flag, text: str) -> object:
    if flag.kind == "path":
        return text
    if flag.kind == "bool":
        return parse_bam_bool(text)
    value = parse_bam_integer(text)
    if flag.kind == "u32":
        if value > 0xFFFFFFFF:
            raise BamArgumentError(f"Option {flag.long} does not fit uint32_t: {text}")
        return value
    if flag.lower and value < flag.lower:
        raise BamArgumentError(f"Option {flag.long} must be at least {flag.lower}")
    if flag.upper and value > flag.upper:
        raise BamArgumentError(f"Option {flag.long} expects a value between {flag.lower} and {flag.upper}")
    return value


def parse_bam_arguments(bench: Benchmark, argv: list[str]) -> tuple[dict[str, object], set[str]]:
    """Emulate BaM's getopt_long loop: ``-x V``, ``-xV``, ``--long V``, ``--long=V``.

    Every BaM option takes a required argument. Unknown options and missing
    arguments are errors, as in BaM. Positional arguments (which getopt would
    permute and BaM would silently ignore) and abbreviated long names are
    rejected so a typo cannot fall back to a default unnoticed.
    """
    by_long = {flag.long: flag for flag in bench.flags.values()}
    values: dict[str, object] = {flag.long: flag.default for flag in bench.flags.values()}
    given: set[str] = set()
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in ("-h", "--help"):
            raise BamArgumentError("--help: BaM would print its option table and exit")
        if arg.startswith("--") and len(arg) > 2:
            name, has_value, value = arg[2:].partition("=")
            if name not in by_long:
                raise BamArgumentError(f"Unknown option: `{arg}'")
            flag = by_long[name]
            if not has_value:
                index += 1
                if index >= len(argv):
                    raise BamArgumentError(f"Missing argument for option `{arg}'")
                value = argv[index]
        elif arg.startswith("-") and len(arg) > 1 and arg != "--":
            short, attached = arg[1], arg[2:]
            if short not in bench.flags:
                raise BamArgumentError(f"Unknown option: `{arg}'")
            flag = bench.flags[short]
            if attached:
                value = attached
            else:
                index += 1
                if index >= len(argv):
                    raise BamArgumentError(f"Missing argument for option `{arg}'")
                value = argv[index]
        else:
            raise BamArgumentError(f"positional argument `{arg}' would be silently ignored by BaM; refusing")
        values[flag.long] = parse_flag_value(flag, value)
        given.add(flag.long)
        index += 1
    return values, given


def bam_float32_ceil_div(numerator: int, denominator: int) -> int:
    """``ceil((float)numerator / denominator)`` as BaM's graph benchmarks size the page cache.

    ``pc_pages = ceil((float)settings.maxPageCacheSize/pc_page_size)`` is float32
    arithmetic: values above 2**24 lose precision, so e.g. 16777217/4096 gives
    4096 pages, not the exact 4097. The launcher reproduces that so the shim's
    capacity validation sees the same page count the benchmark computes.
    """
    if denominator <= 0 or numerator < 0:
        raise ValueError("page size must be positive and cache size nonnegative")

    def f32(value: float) -> float:
        return struct.unpack("f", struct.pack("f", value))[0]

    return int(math.ceil(f32(f32(float(numerator)) / f32(float(denominator)))))


@dataclass
class Mapping:
    """Resolved BaM CLI -> simulator configuration, printed before launch."""
    benchmark: str
    family: str
    page_size: int
    n_pages: int
    cache_capacity_bytes: int
    queue_depth: int
    num_queues_per_controller: int
    n_ctrls: int
    total_queue_pairs: int
    threads: int
    block_threads: int | None
    memalloc: int | None
    impl_type: int | None
    ssd_image: str
    bam_args: list[str]
    resolved_bam_settings: dict[str, object]
    # Runner --max-cycle and drain guard (DEFAULT_MAX_CYCLE unless overridden).
    max_cycle: int = DEFAULT_MAX_CYCLE
    notes: list[str] = field(default_factory=list)
    # Raw-queue benchmarks: bytes of the LBA space the shim registers
    # (GIDS_BAM_RAW_DEVICE_BYTES); 0 for the page-cache API benchmarks.
    raw_device_bytes: int = 0


def absolute_input(value: str) -> str:
    """Absolute path for the benchmark, which the runner starts inside its run directory.

    ``gpu_benchmark/...`` keeps the manifest convention of run_fixed_backend_matrix.py
    (resolved from the AccelSim2-GIDS root); anything else resolves from the cwd.
    """
    path = Path(value).expanduser()
    if not path.is_absolute() and path.parts and path.parts[0] == "gpu_benchmark":
        path = FRAMEWORK / path
    return str(path.resolve(strict=False))


def input_file(bench: Benchmark, path: str, offset_flag: str) -> str:
    """The file BaM opens for a path flag: ``-w`` names the ``.val`` payload, every other offset the ``.dst`` one."""
    if not bench.input_suffixes:
        return path
    return path + (".val" if offset_flag == "woffset" else ".dst")


def derive_ssd_image(bench: Benchmark, values: dict[str, object]) -> str:
    """Emulate ``write_emogi_graph_nvme.sh``: file payload after the 16-byte header lands at the -l/-w offset.

    The segment names the file BaM opens (``<input>.dst``, ``<input>.val``,
    ``<input_a>.dst``, ``<input_b>.dst``), not the flag value.
    """
    segments = []
    for path_flag, offset_flag in bench.inputs:
        path = values.get(path_flag)
        if not path:
            continue
        segments.append(f"{values[offset_flag]}={input_file(bench, str(path), offset_flag)}:{bench.image_header_bytes}")
    return ";".join(segments)


def missing_input_files(bench: Benchmark, values: dict[str, object]) -> list[str]:
    """Files BaM would fail to open (it ``exit(1)``s on a missing input whatever --memalloc says)."""
    missing: list[str] = []
    for path_flag, _ in bench.inputs:
        stem = values.get(path_flag)
        if not stem:
            continue
        for suffix in bench.input_suffixes or ("",):
            candidate = str(stem) + suffix
            if not Path(candidate).is_file() and candidate not in missing:
                missing.append(candidate)
    return missing


def estimate_cycles(bench: Benchmark, mapping: Mapping) -> int | None:
    """Planning estimate of simulated cycles, or None when the benchmark is not access-proportional.

    Array-family kernels issue ``reqs`` accesses per thread over
    ``ceil(threads / blk_size) * blk_size`` threads (array/main.cu:113-169).
    Graph benchmarks are level-synchronous and launch-bound; their budget must
    be stated explicitly (see manifest_cycle_budget).
    """
    if bench.family != ARRAY_FAMILY:
        return None
    settings = mapping.resolved_bam_settings
    block = int(settings["blk_size"])
    threads = -(-int(settings["threads"]) // block) * block
    return threads * int(settings["reqs"]) * ARRAY_CYCLES_PER_ACCESS_BUDGET


def manifest_cycle_budget(row: dict[str, str]) -> int:
    """Cycle budget a manifest row declares in its note (``--max-cycle N`` or ``max_cycle=N``), else the default."""
    found = MANIFEST_MAX_CYCLE_RE.findall(row.get("note", ""))
    if not found:
        return DEFAULT_MAX_CYCLE
    if len(set(found)) > 1:
        raise ValueError(f"manifest row {row.get('name')} declares conflicting cycle budgets: {sorted(set(found))}")
    return int(found[0])


def resolve_mapping(bench: Benchmark, bam_argv: list[str], ssd_image: str = "auto",
                    max_cycle: int = DEFAULT_MAX_CYCLE) -> Mapping:
    if max_cycle <= 0:
        raise ValueError("--max-cycle must be positive")
    values, given = parse_bam_arguments(bench, bam_argv)
    notes: list[str] = []
    forced: dict[str, object] = {}
    for flag in bench.flags.values():
        if flag.kind == "path" and values.get(flag.long):
            values[flag.long] = absolute_input(str(values[flag.long]))
            forced[flag.long] = values[flag.long]
    if values["gpu"] != 0:
        notes.append(f"--gpu {values['gpu']} replaced by --gpu 0: the simulator exposes one device"
                     " (bfs's constructor default is 8)")
    values["gpu"] = 0
    forced["gpu"] = 0
    impl = values.get("impl_type")
    bound_applies = (bench.launch_bounds is not None and bench.block_threads_flag is not None and
                     (bench.launch_bounds_impls is None or impl in bench.launch_bounds_impls))
    if bound_applies:
        flag = bench.block_threads_flag
        if flag not in given and values[flag] > bench.launch_bounds:
            notes.append(f"--{flag} defaulted to {bench.launch_bounds}: BaM's constructor default "
                         f"{values[flag]} exceeds the kernels' __launch_bounds__({bench.launch_bounds},...)")
            values[flag] = bench.launch_bounds
            forced[flag] = values[flag]
        elif values[flag] > bench.launch_bounds:
            raise BamArgumentError(f"--{flag} {values[flag]} exceeds __launch_bounds__({bench.launch_bounds}) "
                                   f"of {bench.name}'s kernels; the launch would fail")
    if bench.family == ARRAY_FAMILY:
        page_size, n_pages = int(values["page_size"]), int(values["pages"])
        if bench.name == "readwrite":
            notes.append("readwrite clamps n_pages to the input file size at run time; the launcher"
                         " maps the requested --pages")
        block_threads = int(values["blk_size"])
    else:
        page_size = int(values["page_size"])
        n_pages = bam_float32_ceil_div(int(values["maxPCSize"]), page_size)
        exact = -(-int(values["maxPCSize"]) // page_size)
        if exact != n_pages:
            notes.append(f"maxPCSize/page_size rounds to {n_pages} pages in BaM's float32 ceil (exact {exact})")
        block_threads = None if bench.block_threads_flag is None else int(values[bench.block_threads_flag])
        if bench.block_threads_flag is None:
            notes.append("blocksize is hard-coded to 64 in this benchmark; --threads is the total thread count")
        for _, offset_flag in bench.inputs:
            if int(values[offset_flag]) % page_size:
                raise BamArgumentError(f"--{offset_flag} {values[offset_flag]} is not a multiple of the page size "
                                       f"{page_size}; BaM rounds the range start up and would read shifted data")
        if values.get("memalloc") is not None and values["memalloc"] != BAFS_DIRECT:
            notes.append(f"--memalloc {values['memalloc']} is not BAFS_DIRECT (6): the benchmark reads its input"
                         " through cudaMalloc/cudaMallocManaged and issues no storage traffic")
    if n_pages * page_size > (1 << 30):
        notes.append(f"software cache capacity is {n_pages * page_size} bytes; pass "
                     f"{'-M' if bench.family == GRAPH_FAMILY else '--pages'} to bound it for simulation")
    n_ctrls = int(values["n_ctrls"])
    if n_ctrls < 1:
        raise BamArgumentError("--n_ctrls must be at least 1 (BaM indexes ctrls[0])")
    if int(values["num_queues"]) > MAX_QUEUES:
        notes.append(f"--num_queues {values['num_queues']} clamped to {MAX_QUEUES}: Controller keeps at most "
                     f"MAX_QUEUES={MAX_QUEUES} queue pairs per controller (BaM include/ctrl.h, mirrored by the shim), "
                     f"so GIDS_NUM_QUEUES/GIDS_QUEUE_PAIRS_PER_SSD follow the clamped value")
        values["num_queues"] = MAX_QUEUES
        forced["num_queues"] = MAX_QUEUES
    if ssd_image == "auto":
        image = derive_ssd_image(bench, values)
        if bench.name == "readwrite" and int(values.get("access_type", 0)) == 1:
            # A write run starts from a zeroed emulated SSD: placing the input
            # there first would make the after-write dump equal the file
            # whatever the raw writes did.
            image = ""
            notes.append("readwrite -o 1: no SSD image; the raw window starts zeroed and is dumped after the run "
                         "for comparison with the input file")
        if not image and bench.inputs:
            notes.append("no input path given; no SSD image segment derived (contents-agnostic run)")
    elif ssd_image == "none":
        image = ""
    else:
        image = ssd_image
    order = [flag.long for flag in bench.flags.values()]
    emitted = [name for name in order if name in given or name in forced]
    bam_args: list[str] = []
    for name in emitted:
        value = values[name]
        text = ("true" if value else "false") if isinstance(value, bool) else str(value)
        bam_args += [f"--{name}", text]
    raw_device_bytes = 0
    if bench.raw_queue:
        # The LBA space the kernels address: the random assignment picks one of
        # --num_blks requests of page_size bytes (`assignment[tid] * req_size`
        # in block/main.cu), the sequential walk uses every thread's own
        # request (tid x page_size; readwrite: pages x page_size plus its
        # offsets), page-rounded.
        threads_total = int(values["threads"])
        if block_threads:
            threads_total = ((threads_total + block_threads - 1) // block_threads) * block_threads
        span_bytes = max(int(values["num_blks"]) * page_size, threads_total * page_size, n_pages * page_size)
        span_bytes += int(values.get("ioffset", 0) or 0) + int(values.get("loffset", 0) or 0)
        raw_device_bytes = ((span_bytes + page_size - 1) // page_size) * page_size
        notes.append(f"raw-queue API on direct-IO mode: one command of {page_size} B per read_data/write_data, "
                     f"raw device window {raw_device_bytes} B, payload {bench.raw_payload}; the benchmark's "
                     "own controller/queue choice is executed but the backend's GIDS_DIRECT_IO_QUEUE_POLICY routes")
    return Mapping(
        benchmark=bench.name, family=bench.family, page_size=page_size, n_pages=n_pages,
        cache_capacity_bytes=n_pages * page_size, queue_depth=int(values["queue_depth"]),
        num_queues_per_controller=int(values["num_queues"]), n_ctrls=n_ctrls,
        total_queue_pairs=n_ctrls * int(values["num_queues"]), threads=int(values["threads"]),
        block_threads=block_threads, memalloc=values.get("memalloc"), impl_type=impl,
        ssd_image=image, bam_args=bam_args,
        resolved_bam_settings={name: values[name] for name in order}, max_cycle=max_cycle, notes=notes,
        raw_device_bytes=raw_device_bytes)


def manifest_row(bench: Benchmark, mapping: Mapping, name: str) -> dict[str, str]:
    return {
        "name": name, "suite": "bam-compat", "class": "Streaming", "workdir": ".",
        "command": MANIFEST_BIN_PREFIX + bench.name + (" " + shlex.join(mapping.bam_args) if mapping.bam_args else ""),
        "note": f"BaM {bench.name} via bam_compat shim; page_size={mapping.page_size} pages={mapping.n_pages} "
                f"queue_depth={mapping.queue_depth} queue_pairs={mapping.total_queue_pairs} n_ctrls={mapping.n_ctrls} "
                f"max_cycle={mapping.max_cycle}",
    }


def write_manifest(path: Path, row: dict[str, str]) -> None:
    for value in row.values():
        if "\t" in value or "\n" in value:
            raise ValueError("manifest values must not contain tabs or newlines")
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=MANIFEST_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def set_option(command: list[str], option: str, value: str) -> None:
    if option in command:
        command[command.index(option) + 1] = value
    else:
        command += [option, value]


def set_extra_env(command: list[str], name: str, value: str) -> None:
    if not re.fullmatch(r"GIDS_[A-Z0-9_]+", name):
        raise ValueError("invalid_environment_name:" + name)
    for index in range(len(command) - 1):
        if command[index] == "--extra-env" and command[index + 1].startswith(name + "="):
            command[index + 1] = f"{name}={value}"
            return
    command += ["--extra-env", f"{name}={value}"]


def parse_gids_env(items: list[str]) -> dict[str, str]:
    environment: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or not re.fullmatch(r"GIDS_[A-Z0-9_]+", name):
            raise ValueError(f"--gids-env expects GIDS_NAME=VALUE, got `{item}'")
        if name in RESERVED_ENV:
            raise ValueError(f"{name} is derived from BaM flags or owned by the runner; change the BaM flag instead")
        environment[name] = value
    return environment


def runner_command(bench: Benchmark, mapping: Mapping, manifest_path: Path, row_name: str, out_dir: Path,
                   profile: str, timeout: int = 0, gids_env: dict[str, str] | None = None,
                   device: DeviceProfile | None = None, config_overrides: str = "") -> list[str]:
    if profile not in native.PROFILE_FLAGS:
        raise ValueError("unknown_feature_profile:" + profile)
    if mapping.max_cycle <= 0:
        raise ValueError("--max-cycle must be positive")
    case = native.Case(f"bam_{bench.name}", row_name, 0, 0, 0, mapping.cache_capacity_bytes)
    command = native.command_for(case, out_dir / "raw", native.PROFILE_FLAGS[profile], timeout,
                                 config_overrides)
    set_option(command, "--manifest", str(manifest_path))
    set_option(command, "--benchmarks", row_name)
    set_option(command, "--gids-storage-window-file", "")
    set_option(command, "--gids-page-size", str(mapping.page_size))
    set_option(command, "--gids-cache-capacity", str(mapping.cache_capacity_bytes))
    set_option(command, "--gids-num-queues", str(mapping.total_queue_pairs))
    for option in ("--gids-sq-depth", "--gids-cq-depth", "--gids-cid-count"):
        set_option(command, option, str(mapping.queue_depth))
    # Both the cycle cap and the completion-drain guard follow the budget.
    set_option(command, "--max-cycle", str(mapping.max_cycle))
    set_option(command, "--gids-completion-drain-max-extra-cycle", str(mapping.max_cycle))
    command += ["--gids-storage-api", "explicit"]
    if bench.raw_queue:
        # The raw-queue model (shim page_cache.h): every read_data / write_data
        # is one intercepted access that the backend's direct-IO mode turns
        # into a raw command of the request size; bam_round_robin is the
        # queue assignment BaM's block bench makes (ctrl_counter, smid).
        set_option(command, "--gids-direct-io-mode", "1")
        set_extra_env(command, "GIDS_DIRECT_IO_REQUEST_BYTES", str(mapping.page_size))
        set_extra_env(command, "GIDS_DIRECT_IO_QUEUE_POLICY", "bam_round_robin")
        # One command per active lane: two lanes of a warp that read the same
        # block coalesce into one access, but BaM submits a command per thread
        # (the random block bench draws such a pair once in 262,144 reads).
        set_extra_env(command, "GIDS_DIRECT_IO_PRODUCER_RESIDENCY", "0")
        set_extra_env(command, "GIDS_BAM_RAW_DEVICE_BYTES", str(mapping.raw_device_bytes))
        set_extra_env(command, "GIDS_BAM_RAW_PAYLOAD", bench.raw_payload)
    set_extra_env(command, "GIDS_ACTIVE_SSDS", str(mapping.n_ctrls))
    set_extra_env(command, "GIDS_NUM_CONTROLLERS", str(mapping.n_ctrls))
    set_extra_env(command, "GIDS_QUEUE_PAIRS_PER_SSD", str(mapping.num_queues_per_controller))
    if mapping.ssd_image:
        set_extra_env(command, "GIDS_BAM_SSD_IMAGE", mapping.ssd_image)
    if device is not None:
        # Before --gids-env so an explicit GIDS_* override still wins.
        apply_device_profile(command, mapping, device)
    for name, value in sorted((gids_env or {}).items()):
        set_extra_env(command, name, value)
    return command


READWRITE_WRITE, READWRITE_READ = 1, 0


def readwrite_plan(bench: Benchmark, mapping: Mapping, out_dir: Path) -> dict[str, object] | None:
    """What a readwrite run leaves behind and how the launcher checks it.

    -o 1 (write): the raw window is dumped at exit (GIDS_BAM_RAW_DUMP) and its
    bytes at -l must equal the input file. -o 0 (read): the input is placed on
    the emulated SSD at -l (SSD image) and BaM's <input>.nvme must equal it.
    Other access types are run without a data check.
    """
    if bench.name != "readwrite":
        return None
    values = mapping.resolved_bam_settings
    path = values.get("input")
    if not path:
        return None
    size = Path(str(path)).stat().st_size if Path(str(path)).is_file() else 0
    offset = int(values.get("loffset", 0) or 0)
    access = int(values.get("access_type", 0))
    plan: dict[str, object] = {"input": str(path), "bytes": size, "loffset": offset, "access_type": access,
                               "writes_storage": True if access == READWRITE_WRITE else False if access == READWRITE_READ else None}
    if access == READWRITE_WRITE:
        plan["dump"] = str(out_dir / "raw_after_write.bin")
        plan["dump_spec"] = f"{plan['dump']}:{offset + size}"
    elif access == READWRITE_READ:
        plan["nvme_output"] = str(path) + ".nvme"
    return plan


def verify_readwrite(plan: dict[str, object]) -> list[str]:
    """Byte comparison of the raw-window dump (write) or the .nvme copy (read) with the input file."""
    errors: list[str] = []
    expected = Path(str(plan["input"])).read_bytes()
    if plan["access_type"] == READWRITE_WRITE:
        dump = Path(str(plan["dump"]))
        if not dump.is_file():
            return ["readwrite_dump_missing"]
        actual = dump.read_bytes()[int(plan["loffset"]):int(plan["loffset"]) + len(expected)]
    elif plan["access_type"] == READWRITE_READ:
        output = Path(str(plan["nvme_output"]))
        if not output.is_file():
            return ["readwrite_nvme_output_missing"]
        actual = output.read_bytes()[:len(expected)]
    else:
        return errors
    if actual != expected:
        first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
        errors.append(f"readwrite_data_mismatch:first_differing_byte={first}:actual_bytes={len(actual)}:expected_bytes={len(expected)}")
    return errors


def async_contract_for(environment: dict[str, str]) -> dict[str, object]:
    opt_in = environment.get("GIDS_BAM_ALLOW_ASYNC_PROXY", "0")
    proxy = opt_in.lower() in ("1", "true", "yes", "on")
    return {"mode": "traffic_proxy" if proxy else "request_raw",
            "runtime_verified": False, "request_level_completion": False,
            "cid_generation_ownership": False, "payload_completion_guarantee": False,
            "legacy_proxy_opt_in": opt_in}


def validate_async_completion(text: str, request_bytes: int) -> list[str]:
    """Fail closed: an old binary/proxy or incomplete API tokens is not async evidence."""
    snapshots = re.findall(r"^GIDS async API: (.*)$", text, re.M)
    if not snapshots:
        return ["missing_async_request_counters"]
    errors = []
    try:
        fields = dict(token.split("=") for token in snapshots[-1].split())
        submitted = native.integer(fields.get("submitted"), "submitted")
        if submitted <= 0:
            errors.append("no_async_requests")
        for key, expected in {"completed": submitted, "consumed": submitted,
                              "live": 0, "pending": 0, "invalid": 0,
                              "leaks": 0, "reaped": 0, "cancelled": 0, "conflicts": 0,
                              "dma_issued_bytes": submitted * request_bytes,
                              "dma_completed_bytes": submitted * request_bytes}.items():
            if native.integer(fields.get(key), key) != expected:
                errors.append("async_not_conserved:" + key)
    except (ValueError, TypeError) as exc:
        errors.append("invalid_async_counters:" + str(exc))
    if "ASYNC_TRAFFIC_PROXY_ONLY" in text:
        errors.append("unexpected_async_proxy")
    return errors


def validate_run(row: dict[str, str], text: str, writes_storage: bool | None = None) -> list[str]:
    """Normal exit, complete final statistics, clean drain and event conservation.

    `writes_storage` (the benchmark's declaration) adds the write-path gate: a
    benchmark that stores into a storage range must leave dirty write-backs in
    the summary and a read-only one must leave none; None skips the gate.
    """
    errors: list[str] = []
    if EXIT_MARKER not in text:
        errors.append("missing_normal_exit_marker")
    if row.get("status") != "OK":
        errors.append("incomplete_summary_status:" + str(row.get("status")))
    try:
        for name in ("exit_code", "timed_out", "max_cycle_hit", "gids_completion_drain_limit_hit",
                     "summary_recovered_from_logs"):
            if native.integer(row.get(name), name):
                errors.append("incomplete_execution:" + name)
        for name in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present"):
            if native.integer(row.get(name), name) != 1:
                errors.append("missing_final_stats:" + name)
        if not native.integer(row.get("tot_sim_cycles"), "tot_sim_cycles"):
            errors.append("zero_simulated_cycles")
        if not native.integer(row.get("kernel_launches"), "kernel_launches"):
            errors.append("no_kernel_launched")
        for name in native.ZERO_FIELDS:
            if native.integer(row.get(name), name):
                errors.append("not_drained_or_legacy:" + name)
        for start, end in CONSERVATION_PAIRS:
            if native.integer(row.get(start), start) != native.integer(row.get(end), end):
                errors.append("not_conserved:" + start)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    if writes_storage is not None:
        try:
            writebacks = native.integer(row.get("gids_total_storage_writeback_completions"),
                                        "gids_total_storage_writeback_completions")
        except (ValueError, TypeError) as exc:
            writebacks = None
            errors.append(str(exc))
        if writebacks is not None:
            if writes_storage and not writebacks:
                errors.append("no_storage_writeback_for_writing_benchmark")
            if not writes_storage and writebacks:
                errors.append("unexpected_storage_writeback_in_read_only_benchmark")
    modes = STORAGE_API_MODE_RE.findall(text)
    if not modes or any(mode != "explicit" for _, mode in modes):
        errors.append("missing_explicit_routing_capability")
    return sorted(set(errors))


def collect_results(row: dict[str, str], text: str) -> dict[str, object]:
    return {"summary": {name: row.get(name) for name in RESULT_FIELDS},
            "result_lines": RESULT_LINE_RE.findall(text),
            "bfs_runs": [{"src": int(src), "iterations": int(iterations)}
                         for src, iterations in BFS_RUN_LINE_RE.findall(text)],
            "cc_components": [int(count) for count in CC_COMPONENTS_RE.findall(text)]}


def load_reference(path: Path, bench: str) -> dict[str, object]:
    """make_emogi_graph.py's <stem>.ref.json, checked for the fields the benchmark needs."""
    if bench not in REFERENCE_BENCHMARKS:
        raise ValueError(f"--ref-json is supported for {', '.join(REFERENCE_BENCHMARKS)} only")
    try:
        reference = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"--ref-json {path}: {exc}") from exc
    needed = {"bfs": ("source", "levels"), "cc": ("component_count",)}[bench]
    section = reference.get(bench) if isinstance(reference, dict) else None
    if not isinstance(section, dict) or any(not isinstance(section.get(name), int) for name in needed):
        raise ValueError(f"--ref-json {path}: expected integer fields {bench}.{{{', '.join(needed)}}}")
    return reference


def reference_expectation(bench: str, reference: dict[str, object]) -> dict[str, int]:
    """The printed values the reference implies (what verdict.json records)."""
    if bench == "bfs":
        section = reference["bfs"]
        return {"source": int(section["source"]), "bfs_iterations": int(section["levels"]) + 1}
    if bench == "cc":
        return {"cc_components": int(reference["cc"]["component_count"])}
    raise ValueError(f"--ref-json is supported for {', '.join(REFERENCE_BENCHMARKS)} only")


def validate_reference(bench: str, reference: dict[str, object], text: str) -> list[str]:
    """BaM's printed result against the reference graph.

    bfs: the level-synchronous loop launches one kernel per level and stops when
    a kernel labels nothing, so a run from the reference source prints
    `iteration <max distance + 1>` (`levels` in the reference is the largest
    finite distance). Runs from other sources (`--src`, or the `src +=
    vertex_count / total_run` walk of `--repeat N`) are not checked. cc: every
    `total components:` line must equal the reference component count.
    """
    errors: list[str] = []
    expectation = reference_expectation(bench, reference)
    results = collect_results({}, text)
    if bench == "bfs":
        source, expected = expectation["source"], expectation["bfs_iterations"]
        checked = [run["iterations"] for run in results["bfs_runs"] if run["src"] == source]
        if not checked:
            errors.append(f"result_missing:bfs_run_line_for_source_{source}")
        errors.extend(f"result_mismatch:bfs_iterations expected={expected} actual={actual}"
                      for actual in checked if actual != expected)
    else:
        expected = expectation["cc_components"]
        counts = results["cc_components"]
        if not counts:
            errors.append("result_missing:cc_total_components_line")
        errors.extend(f"result_mismatch:cc_components expected={expected} actual={actual}"
                      for actual in counts if actual != expected)
    return sorted(set(errors))


def verdict_line(benchmark: str, status: str, results: dict[str, object] | None, errors: list[str]) -> str:
    summary = (results or {}).get("summary", {}) if results else {}
    return (f"BAM_COMPAT_VERDICT status={status} benchmark={benchmark} "
            f"cycles={summary.get('tot_sim_cycles')} storage_reads={summary.get('gids_total_storage_read_completions')} "
            f"accesses={summary.get('gids_total_accesses')} errors={','.join(errors) if errors else 'none'}")


def split_launcher_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        index = argv.index("--")
        return argv[:index], argv[index + 1:]
    return argv, []


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="%(prog)s <bench> [options] -- <BaM args...>")
    parser.add_argument("bench", choices=sorted(BENCHMARKS), help="BaM benchmark directory name")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Fresh evidence directory (default: gids/results/bam_compat_<bench>_<timestamp>)")
    parser.add_argument("--timeout", type=int, default=0, help="Per-run wall timeout in seconds; 0 disables it")
    parser.add_argument("--max-cycle", type=int, default=DEFAULT_MAX_CYCLE,
                        help=f"Runner --max-cycle and completion-drain guard (default {DEFAULT_MAX_CYCLE}; BaM runs "
                             "need tens of millions of cycles even at smoke size). Printed as mapping.max_cycle")
    parser.add_argument("--profile", choices=sorted(native.PROFILE_FLAGS), default="native_l2_v2",
                        help="Feature profile from run_stage1_v2_native_validation.PROFILE_FLAGS: native_l2_v2 "
                             "leaves every M2 knob at its C++ default, bam_gpu_side turns them all on "
                             "(bam_smid, ns, repeat, lock retry reads, publish events, statistics atomics, "
                             "controller round robin, warp_page grouping, page pin); --gids-env replaces a "
                             "profile entry in place")
    parser.add_argument("--ssd-image", default="auto",
                        help="GIDS_BAM_SSD_IMAGE spec; 'auto' derives <loffset>=<input>.dst:16"
                             "[;<woffset>=<input>.val:16] from the BaM -f/-l/-w flags and "
                             "<aoffset>=<input_a>.dst:16[;<boffset>=<input_b>.dst:16] from -a/-A/-b/-B; "
                             "'none' sets no image")
    parser.add_argument("--gids-env", action="append", default=[], metavar="GIDS_NAME=VALUE",
                        help="Extra GIDS_* environment forwarded as --extra-env (may repeat; derived names are rejected)")
    parser.add_argument("--device-profile", default=None, metavar="GPU:PRODUCT",
                        help="Run at an artifact machine shape: <gpu_profile>:<ssd_product> from the frozen "
                             "calibration manifests (e.g. bam_a100_pcie4:bam_samsung_4kb_read). Sets the "
                             "gpgpusim config, the SSD latency/IOPS envelope (per-SSD MIOPS x n_ctrls), the "
                             "PCIe rate and the artifact-shape queue depths instead of the tiny-fixture "
                             "defaults; --gids-env still overrides")
    parser.add_argument("--pin-model", choices=("auto", "profile"), default="auto",
                        help="auto (default): GIDS_BAM_PAGE_PIN follows the benchmark's BaM accessor (off for "
                             "seq_read kernels, profile value for bam_ptr kernels); profile: always the profile value")
    parser.add_argument("--gpgpusim-config", type=Path, default=None,
                        help="Override the gpgpusim.config (after --device-profile), e.g. the canonical "
                             "a100_hbm2e_1stack_8ch config to run one resident wave at 1/5 of the SM count")
    parser.add_argument("--config-overrides", default="", metavar="LINES",
                        help="Extra semicolon-separated gpgpusim.config lines, applied after the config, e.g. "
                             "\"-vm_mode full\" plus the lines of a translation profile "
                             "(docs/address_translation/README.md); none by default")
    parser.add_argument("--name", default=None, help="Manifest row name (default bam_<bench>)")
    parser.add_argument("--gpgpu-build", type=Path, default=None, metavar="DIR",
                        help="Simulator build tree whose libcudart.so the run loads (runner GIDS_GPGPU_BUILD; "
                             "default gpu-simulator/build/release/gpgpu-sim). Lets a second build tree run next "
                             "to simulations that still hold the default one; recorded in the verdict")
    parser.add_argument("--ref-json", type=Path, default=None,
                        help="make_emogi_graph.py <stem>.ref.json to check BaM's printed result against "
                             "(bfs: `iteration` of the run from the reference source == levels + 1; "
                             "cc: `total components`); a mismatch fails the verdict")
    parser.add_argument("--allow-blocked", action="store_true",
                        help="Launch a benchmark documented as blocked anyway (expect failure)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the mapping, manifest and runner command without launching")
    return parser


def main(argv: list[str] | None = None) -> int:
    launcher_argv, bam_argv = split_launcher_argv(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(launcher_argv)
    bench = BENCHMARKS[args.bench]
    if args.timeout < 0:
        parser.error("--timeout must be nonnegative")
    if bench.blocked and not args.allow_blocked:
        parser.error(f"{bench.name} is blocked: {bench.blocked}. Pass --allow-blocked to try anyway.")
    reference = None
    device = None
    try:
        gids_env = parse_gids_env(args.gids_env)
        if args.device_profile is not None:
            device = load_device_profile(args.device_profile)
        mapping = resolve_mapping(bench, bam_argv, args.ssd_image, args.max_cycle)
        if args.ref_json is not None:
            reference = load_reference(args.ref_json, bench.name)
    except (BamArgumentError, ValueError) as exc:
        parser.error(str(exc))
    row_name = args.name or f"bam_{bench.name}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", row_name):
        parser.error("--name must be a plain identifier")
    out_dir = (args.out_dir or GIDS / "results" / f"bam_compat_{bench.name}_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    if out_dir.exists():
        parser.error("output exists; preserve evidence and choose a new directory")
    manifest_path = out_dir / f"{row_name}_manifest.tsv"
    row = manifest_row(bench, mapping, row_name)
    try:
        command = runner_command(bench, mapping, manifest_path, row_name, out_dir, args.profile,
                                 args.timeout, gids_env, device, args.config_overrides)
        if args.gpgpusim_config is not None:
            if not args.gpgpusim_config.is_file():
                raise ValueError(f"--gpgpusim-config not found: {args.gpgpusim_config}")
            set_option(command, "--gpgpusim-config", str(args.gpgpusim_config.resolve()))
        accessor = resolve_accessor(bench, mapping.resolved_bam_settings)
        apply_accessor_pin_model(command, accessor, args.pin_model, mapping.notes)
        rw_plan = readwrite_plan(bench, mapping, out_dir)
        if rw_plan and "dump_spec" in rw_plan:
            set_extra_env(command, "GIDS_BAM_RAW_DUMP", str(rw_plan["dump_spec"]))
    except ValueError as exc:
        parser.error(str(exc))
    writes_storage = rw_plan["writes_storage"] if rw_plan else bench.writes_storage
    estimate = estimate_cycles(bench, mapping)
    if estimate is not None and estimate > mapping.max_cycle:
        mapping.notes.append(f"estimated {estimate} simulated cycles ({ARRAY_CYCLES_PER_ACCESS_BUDGET} per access) "
                             f"exceed --max-cycle {mapping.max_cycle}; the run would be cut off")
    if bench.blocked:
        mapping.notes.append("BLOCKED: " + bench.blocked)
    async_contract = (async_contract_for(gids_env)
                      if bench.name == "iodepth-block" else None)
    report = {"schema_version": 1, "evidence_class": EVIDENCE, "hardware_calibration": False,
              "benchmark": bench.name, "profile": args.profile, "mapping": asdict(mapping),
              "async_contract": async_contract,
              "device_profile": ({**asdict(device), "gpgpusim_config": str(device.gpgpusim_config),
                                  "latency_cycles": device.latency_cycles()} if device else None),
              "gpgpusim_config": command[command.index("--gpgpusim-config") + 1],
              "config_overrides": args.config_overrides,
              "accessor": accessor, "pin_model": args.pin_model, "writes_storage": writes_storage,
              "raw_queue": bench.raw_queue, "raw_device_bytes": mapping.raw_device_bytes, "readwrite": rw_plan,
              "manifest_row": row, "runner_command": command, "timing_note": TIMING_REMINDER,
              "reference": scaling.file_record(args.ref_json) if reference is not None else None,
              "gpgpu_build": str(args.gpgpu_build.resolve()) if args.gpgpu_build is not None else None}
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if args.dry_run:
        print(f"DRY_RUN: {bench.name} not launched; out-dir {out_dir} not created")
        return 0
    binary = BIN_DIR / f"bam_{bench.name}"
    if not binary.is_file():
        print(f"missing binary {binary}: build it with `make -C gpu_benchmark/benchmarks/prepare bam_compat`",
              file=sys.stderr)
        return 2
    missing = missing_input_files(bench, mapping.resolved_bam_settings)
    if missing:
        print("missing input files: " + ", ".join(missing), file=sys.stderr)
        if any(path.startswith(str(GENERATED_INPUTS) + os.sep) for path in missing):
            print("generate the manifest inputs with `make -C gpu_benchmark/benchmarks/prepare bam_compat_inputs`",
                  file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=False)
    write_manifest(manifest_path, row)
    scaling.write_json(out_dir / "mapping.json", report)
    if rw_plan and "nvme_output" in rw_plan:
        # BaM opens <input>.nvme O_RDWR and truncates it: it must exist.
        Path(str(rw_plan["nvme_output"])).write_bytes(b"")
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIDS_")}
    if args.gpgpu_build is not None:
        environment["GIDS_GPGPU_BUILD"] = str(args.gpgpu_build.resolve())
    start = time.monotonic()
    with (out_dir / "runner.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=GIDS, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, check=False)
    result: dict[str, object] = {"schema_version": 1, "evidence_class": EVIDENCE, "benchmark": bench.name,
                                 "async_contract": async_contract,
                                 "runner_exit": process.returncode, "wall_seconds": time.monotonic() - start,
                                 "errors": [], "results": None, "timing_note": TIMING_REMINDER}
    try:
        summary = native.read_row(out_dir / "raw/summary.csv")
        text = Path(summary["stdout"]).read_text(encoding="utf-8", errors="replace")
        result["errors"] = validate_run(summary, text, writes_storage)
        if async_contract and async_contract["mode"] == "request_raw":
            async_errors = validate_async_completion(text, int(mapping.page_size))
            result["errors"].extend(async_errors)
            if not result["errors"] and not process.returncode:
                for key in ("runtime_verified", "request_level_completion",
                            "cid_generation_ownership", "payload_completion_guarantee"):
                    async_contract[key] = True
        if rw_plan:
            result["errors"] = sorted(set(result["errors"]) | set(verify_readwrite(rw_plan)))
            result["readwrite"] = rw_plan
        if reference is not None:
            result["errors"] = sorted(set(result["errors"]) | set(validate_reference(bench.name, reference, text)))
            result["reference"] = {"path": str(args.ref_json), "expected": reference_expectation(bench.name, reference)}
        result["results"] = collect_results(summary, text)
        result["artifacts"] = {"summary": scaling.file_record(out_dir / "raw/summary.csv"),
                               "stdout": scaling.file_record(Path(summary["stdout"]))}
        if args.gpgpu_build is not None:
            result["artifacts"]["libcudart"] = scaling.file_record(args.gpgpu_build.resolve() / "libcudart.so")
    except (OSError, ValueError, KeyError) as exc:
        result["errors"] = ["missing_or_invalid_result:" + str(exc)]
    if process.returncode:
        result["errors"].append("runner_nonzero_exit")
    result["status"] = "PASS" if not result["errors"] else "FAIL"
    scaling.write_json(out_dir / "verdict.json", result)
    print(verdict_line(bench.name, str(result["status"]), result["results"], list(result["errors"])), flush=True)
    print(TIMING_REMINDER, flush=True)
    print(f"artifacts: {out_dir}", flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
