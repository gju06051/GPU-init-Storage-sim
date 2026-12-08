#!/usr/bin/env python3
"""31 native: nvCOMP batched CRC32 (nvcompCRC32 = CRC-32/PKZIP and nvcompCRC32_C = CRC-32C presets) over the
64 KiB chunks of compression_text.bin, through the C API of libnvcomp.so.5 (ctypes) on CuPy device buffers."""
import argparse
import ctypes
import re
import sys
import zlib
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUT = "compression_text.bin"
PRESETS = {"crc32": "nvcompCRC32", "crc32c": "nvcompCRC32_C"}  # export name -> preset in crc32.h
# (poly, init, ref_in, ref_out, xorout) the case specifies; the header presets must equal them
EXPECTED = {"nvcompCRC32": (0x04C11DB7, 0xFFFFFFFF, True, True, 0xFFFFFFFF),  # CRC-32/PKZIP
            "nvcompCRC32_C": (0x1EDC6F41, 0xFFFFFFFF, True, True, 0xFFFFFFFF)}  # CRC-32C (iSCSI)
CRC32C_REFLECTED = 0x82F63B78  # CPU oracle polynomial (bit-reversed 0x1EDC6F41)
CHECK = b"123456789"  # standard check string: CRC-32 0xCBF43926, CRC-32C 0xE3069283
ONLY_SEGMENT = 0  # nvcompCRC32OnlySegment: every chunk is a complete message
KERNEL_KINDS = {0: "nvcompCRC32WarpKernel", 1: "nvcompCRC32BlockKernel"}
PRESET_RE = re.compile(r"static const nvcompCRC32Spec_t (\w+) = \{(0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+), "
                       r"(true|false), (true|false), (0x[0-9A-Fa-f]+), \{0\}\};")


class Spec(ctypes.Structure):  # nvcompCRC32Spec_t
    _fields_ = [("poly", ctypes.c_uint32), ("init", ctypes.c_uint32), ("ref_in", ctypes.c_bool),
                ("ref_out", ctypes.c_bool), ("xorout", ctypes.c_uint32), ("reserved", ctypes.c_char * 16)]


class KernelConf(ctypes.Structure):  # nvcompCRC32KernelConf_t (kernel_kind is a C enum = int)
    _fields_ = [("kernel_kind", ctypes.c_int), ("bytes_per_read", ctypes.c_int32), ("blocks_per_msg", ctypes.c_int32),
                ("reserved", ctypes.c_char * 20)]


class Opts(ctypes.Structure):  # nvcompBatchedCRC32Opts_t, passed by value; reserved bytes stay zero
    _fields_ = [("spec", Spec), ("kernel_conf", KernelConf), ("reserved", ctypes.c_char * 64)]


def layout():
    return {s.__name__: {"bytes": ctypes.sizeof(s), "offsets": {f: getattr(s, f).offset for f, _ in s._fields_}}
            for s in (Spec, KernelConf, Opts)}


def header_presets(header):
    return {m[0]: (int(m[1], 16), int(m[2], 16), m[3] == "true", m[4] == "true", int(m[5], 16))
            for m in PRESET_RE.findall(header.read_text())}


def load_nvcomp(lib_path):
    lib = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_LOCAL)
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    lib.nvcompBatchedCRC32GetHeuristicConf.argtypes = [vp, sz, ctypes.POINTER(KernelConf), sz, vp]
    lib.nvcompBatchedCRC32GetHeuristicConf.restype = ctypes.c_int
    # (chunk ptrs, chunk bytes, num_chunks, crc32 out, opts by value, segment kind, statuses, stream)
    lib.nvcompBatchedCRC32Async.argtypes = [vp, vp, sz, vp, Opts, ctypes.c_int, vp, vp]
    lib.nvcompBatchedCRC32Async.restype = ctypes.c_int
    lib.nvcompGetStatusString.argtypes = [ctypes.c_int]
    lib.nvcompGetStatusString.restype = ctypes.c_char_p
    return lib


def reflect32(x):
    return int(f"{x:032b}"[::-1], 2)


def crc_table(poly_reflected):
    table = []
    for byte in range(256):
        c = byte
        for _ in range(8):
            c = (c >> 1) ^ (poly_reflected if c & 1 else 0)
        table.append(c)
    return table


def crc_reflected(data, table, init=0xFFFFFFFF, xorout=0xFFFFFFFF):
    """Byte-wise table CRC of a reflected model (ref_in = ref_out = true)."""
    c = init
    for b in data:
        c = table[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ xorout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    import nvidia.libnvcomp as libnvcomp  # package path only; loads no CUDA code

    cfg = nc.load_config(CASE_DIR)
    root = Path(libnvcomp.__file__).parent
    header, lib_path = root / "include/nvcomp/crc32.h", root / "lib64/libnvcomp.so.5"
    presets = header_presets(header)
    missing = [name for name in PRESETS.values() if name not in presets]
    if missing:
        raise RuntimeError(f"presets {missing} not found in {header}")
    specs = {k: presets[name] for k, name in PRESETS.items()}
    lib = load_nvcomp(lib_path)

    def check(status, what):
        if status != 0:
            raise RuntimeError(f"{what} returned {status} ({lib.nvcompGetStatusString(status).decode()})")

    step = cfg["chunk_bytes"]
    data = np.frombuffer(nc.load_input(INPUT), np.uint8)
    offsets = np.arange(0, data.size, step, dtype=np.int64)
    raw_sizes = np.minimum(step, data.size - offsets).astype(np.int64)
    raw = [data[o:o + s].tobytes() for o, s in zip(offsets, raw_sizes)]
    n = len(raw)
    stream = cp.cuda.Stream(non_blocking=True)
    ph = nc.Phases(sync=stream.synchronize)  # nvCOMP runs on this stream only
    with stream:
        with ph.phase("h2d"):  # one contiguous input buffer; chunk i starts at byte offsets[i]
            d_data = cp.asarray(data)
            d_ptrs = cp.asarray((d_data.data.ptr + offsets).astype(np.uint64))  # const void* const*
            d_sizes = cp.asarray(raw_sizes.astype(np.uint64))  # size_t
        d_crc = {k: cp.zeros(n, cp.uint32) for k in PRESETS}
        d_status = {k: cp.full(n, -1, cp.int32) for k in PRESETS}  # nvcompStatus_t per chunk
        conf = KernelConf()
        # max chunk size given directly (device chunk sizes = NULL): host-synchronous, no device sync
        check(lib.nvcompBatchedCRC32GetHeuristicConf(None, n, ctypes.byref(conf), int(raw_sizes.max()), stream.ptr),
              "nvcompBatchedCRC32GetHeuristicConf")
        opts = {k: Opts(spec=Spec(*specs[k]), kernel_conf=conf) for k in PRESETS}

        def crc(k):
            check(lib.nvcompBatchedCRC32Async(d_ptrs.data.ptr, d_sizes.data.ptr, n, d_crc[k].data.ptr, opts[k],
                                              ONLY_SEGMENT, d_status[k].data.ptr, stream.ptr),
                  f"nvcompBatchedCRC32Async({PRESETS[k]})")

        timing = {k: ph.repeat(k, lambda k=k: crc(k), args.warmup, args.repeats) for k in PRESETS}
        for k in PRESETS:  # one fresh call per preset for the exported values
            d_crc[k].fill(0)
            d_status[k].fill(-1)
            crc(k)
        with ph.phase("d2h"):
            got = {k: d_crc[k].get() for k in PRESETS}
            statuses = {k: d_status[k].get() for k in PRESETS}

    table32, table32c = crc_table(reflect32(EXPECTED["nvcompCRC32"][0])), crc_table(CRC32C_REFLECTED)
    ref32 = np.array([zlib.crc32(r) for r in raw], np.uint32)
    ref32c = np.array([crc_reflected(r, table32c) for r in raw], np.uint32)
    checks = {
        "chunks_match_config": n == cfg["chunks"] and bool(np.all(raw_sizes == step)),
        "header_presets_as_specified": all(presets.get(name) == EXPECTED[name] for name in PRESETS.values()),
        "ctypes_struct_sizes_32_32_128": [ctypes.sizeof(s) for s in (Spec, KernelConf, Opts)] == [32, 32, 128],
        "device_statuses_success": all(bool(np.all(s == 0)) for s in statuses.values()),
        "crc32_equals_zlib": bool(np.array_equal(got["crc32"], ref32)),
        "zlib_check_value": zlib.crc32(CHECK) == 0xCBF43926,
        "table_impl_crc32_equals_zlib": crc_reflected(CHECK, table32) == 0xCBF43926
        and all(crc_reflected(r, table32) == z for r, z in zip(raw, ref32.tolist())),
        "crc32c_poly_is_reflected_header_poly": reflect32(EXPECTED["nvcompCRC32_C"][0]) == CRC32C_REFLECTED,
        "crc32c_table_check_value": crc_reflected(CHECK, table32c) == 0xE3069283,
        "crc32c_equals_cpu_table": bool(np.array_equal(got["crc32c"], ref32c)),
    }
    passed = all(checks.values())
    status = "PASS" if passed else "FAIL"
    kernel = {"kernel_kind": KERNEL_KINDS.get(conf.kernel_kind, conf.kernel_kind),
              "bytes_per_read": conf.bytes_per_read, "blocks_per_msg": conf.blocks_per_msg,
              "source": f"nvcompBatchedCRC32GetHeuristicConf(NULL, {n}, &conf, max_input_chunk_bytes="
                        f"{int(raw_sizes.max())}, stream)"}
    spec_meta = {k: dict(zip(("poly", "init", "ref_in", "ref_out", "xorout"), specs[k]), preset=PRESETS[k])
                 for k in PRESETS}
    for v in spec_meta.values():
        v.update({f: f"0x{v[f]:08X}" for f in ("poly", "init", "xorout")})
    medians = {k: v["median"] for k, v in timing.items()}
    throughput = {k: round(data.size / v / 1e6, 4) for k, v in medians.items()}
    nc.export_derived(CASE, {"raw_sizes": raw_sizes, "crc32": got["crc32"], "crc32c": got["crc32c"]}, meta={
        "source": f"{CASE} native run.py", "status": status, "inputs": nc.input_hashes([INPUT]),
        "spec": spec_meta, "kernel_conf": kernel, "segment_kind": "nvcompCRC32OnlySegment",
        "layout": f"chunk i = {INPUT} bytes [i*{step}, i*{step} + raw_sizes[i]); crc32[i] and crc32c[i] are its "
                  "checksums (uint32, final value after ref_out and xorout)",
        "cpu_oracles": {"crc32": "zlib.crc32", "crc32c": f"byte-wise reflected table, poly 0x{CRC32C_REFLECTED:08X}, "
                                                         "init 0xFFFFFFFF, xorout 0xFFFFFFFF"},
        "timing_median_ms": medians, "throughput_gbps": throughput,
        "timing_clock": "host wall time between synchronizations of the CuPy stream passed to nvCOMP"})
    record = {
        "status": status, "evidence_class": "native_framework_correctness_fixture",
        "api": "nvcompBatchedCRC32GetHeuristicConf + nvcompBatchedCRC32Async (nvCOMP C API, libnvcomp.so.5 via "
               "ctypes) with the nvcompCRC32 and nvcompCRC32_C presets of crc32.h",
        "library": str(lib_path.relative_to(nc.ROOT)), "header": str(header.relative_to(nc.ROOT)),
        "ctypes_layout": layout(),
        "config": cfg, "environment": nc.environment(gpu), "inputs": nc.input_hashes([INPUT]), "oracle": checks,
        "data": {"input": INPUT, "bytes": int(data.size), "chunks": n, "chunk_bytes": step},
        "spec": spec_meta, "kernel_conf": kernel, "device_statuses": statuses, "phases_ms": ph.phases,
        "timing": timing, "throughput_gbps": throughput,
        "outputs": {k: [f"0x{v:08X}" for v in got[k].tolist()] for k in got},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{status} {CASE} kernel {kernel['kernel_kind']} bytes_per_read {conf.bytes_per_read} blocks_per_msg "
          f"{conf.blocks_per_msg} medians {medians} failed {[k for k, v in checks.items() if not v]}")
    print(run_dir)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
