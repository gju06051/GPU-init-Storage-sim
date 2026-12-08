#!/usr/bin/env python3
"""23 native: nvCOMP batched Snappy (raw chunks) encode/decode plus LZ4 raw encode sizes; exports the Snappy chunks."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import bam_reference as ref  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
ALIGN = 16  # compressed chunks start 16 B aligned in the exported storage blob (07's layout)


def pack(compressed):
    """Concatenate chunks with zero padding so that each one starts ALIGN-aligned."""
    offsets, blob = np.zeros(len(compressed), np.int64), bytearray()
    for i, c in enumerate(compressed):
        blob += bytes(-len(blob) % ALIGN)
        offsets[i] = len(blob)
        blob += c
    return offsets, bytes(blob)


def cpu_roundtrip(decode, compressed, raw, limit):
    """Every chunk through the public-format CPU decoder equals its original bytes; a decoder error is a mismatch."""
    try:
        return all(decode(c, limit) == r for c, r in zip(compressed, raw)), None
    except (ValueError, IndexError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from nvidia import nvcomp

    cfg = nc.load_config(CASE_DIR)
    name, step = cfg["input"], cfg["chunk_bytes"]
    data = np.frombuffer(nc.load_input(name), np.uint8)
    raw = [data[i:i + step].tobytes() for i in range(0, data.size, step)]
    ph = nc.Phases()
    with ph.phase("h2d"):
        chunks = [cp.asarray(data[i:i + step]) for i in range(0, data.size, step)]
    arrays = [nvcomp.as_array(c) for c in chunks]
    codecs = {a: nvcomp.Codec(algorithm=a, bitstream_kind=nvcomp.BitstreamKind.RAW, uncomp_chunk_size=step)
              for a in cfg["codecs"]}
    snappy, lz4 = codecs["Snappy"], codecs["LZ4"]
    encoded = snappy.encode(arrays)
    timing = {"snappy_encode": ph.repeat("snappy_encode", lambda: snappy.encode(arrays), args.warmup, args.repeats),
              "snappy_decode": ph.repeat("snappy_decode", lambda: snappy.decode(encoded), args.warmup, args.repeats)}
    if cfg["lz4_encode_reference"]:  # LZ4 is only a size/ratio reference for the BaM-side LZ4 encoder
        timing["lz4_encode"] = ph.repeat("lz4_encode", lambda: lz4.encode(arrays), args.warmup, args.repeats)
    with ph.phase("d2h"):
        comp = [cp.asarray(e).get().tobytes() for e in encoded]
        decoded = b"".join(cp.asarray(d).view(cp.uint8).get().tobytes() for d in snappy.decode(encoded))
    lz4_comp = [cp.asarray(e).get().tobytes() for e in lz4.encode(arrays)]
    again = [cp.asarray(e).get().tobytes() for e in snappy.encode(arrays)]

    snappy_ok, snappy_err = cpu_roundtrip(ref.snappy_raw_decode, comp, raw, step)
    lz4_ok, lz4_err = cpu_roundtrip(ref.lz4_block_decode, lz4_comp, raw, step)
    checks = {"gpu_snappy_decode_equal": decoded == data.tobytes(), "cpu_snappy_raw_decode_equal": snappy_ok,
              "cpu_lz4_block_decode_equal": lz4_ok}  # the LZ4 sizes are exported, so their blocks must be valid
    sizes = np.array([len(c) for c in comp], np.int64)
    lz4_sizes = np.array([len(c) for c in lz4_comp], np.int64)
    raw_sizes = np.array([len(r) for r in raw], np.int64)
    offsets, blob = pack(comp)
    ratio = {"Snappy": round(data.size / sizes.sum(), 4), "LZ4": round(data.size / lz4_sizes.sum(), 4)}
    prev = nc.DERIVED / "07_nvcomp_decompress" / f"{Path(name).stem}_comp_sizes.npy"
    row = {"input": name, "input_sha256": nc.sha256_bytes(data), "chunks": len(raw),
           "uncompressed_bytes": int(data.size), "snappy_compressed_bytes": int(sizes.sum()),
           "lz4_compressed_bytes": int(lz4_sizes.sum()), "compression_ratio": ratio, "blob_bytes": len(blob),
           "max_chunk_compressed_bytes": {"Snappy": int(sizes.max()), "LZ4": int(lz4_sizes.max())},
           "oracle": checks, "oracle_errors": {k: v for k, v in (("snappy", snappy_err), ("lz4", lz4_err)) if v},
           "snappy_encode_deterministic": again == comp,
           "lz4_sizes_equal_07_export": bool(np.array_equal(np.load(prev), lz4_sizes)) if prev.exists() else None,
           "timing": timing,
           "snappy_decode_throughput_gbps": round(data.size / timing["snappy_decode"]["median"] / 1e6, 4)}
    passed = all(checks.values())
    medians = {k: v["median"] for k, v in timing.items()}
    nc.export_derived(CASE, {"snappy_comp_offsets": offsets, "snappy_comp_sizes": sizes, "raw_sizes": raw_sizes,
                             "lz4_comp_sizes": lz4_sizes}, {f"{Path(name).stem}.snappychunks": blob},
                      meta={"source": f"{CASE} native run.py", "status": "PASS" if passed else "FAIL",
                            "inputs": nc.input_hashes([name]),
                            "layout": f"{Path(name).stem}.snappychunks: raw Snappy blocks (varint uncompressed "
                                      "length + literal/copy elements; no framing, no CRC), chunk i starts "
                                      f"{ALIGN} B aligned at snappy_comp_offsets[i] (zero padding between), is "
                                      "snappy_comp_sizes[i] bytes and decodes to raw_sizes[i] bytes = input bytes "
                                      f"[i*{step}, i*{step} + raw_sizes[i])",
                            "lz4_comp_sizes": "nvCOMP LZ4 BitstreamKind.RAW block sizes of the same 16 chunks "
                                              "(ratio reference only; the LZ4 blocks are not exported)",
                            "compression_ratio": ratio, "timing_median_ms": medians,
                            "timing_clock": "host wall time between CuPy device synchronizations"})
    record = {"status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
              "api": "nvidia.nvcomp.Codec(Snappy, BitstreamKind.RAW) batched encode/decode + "
                     "Codec(LZ4, BitstreamKind.RAW) batched encode (size reference)",
              "backend": "nvCOMP default decompress backend = CUDA SM kernels",
              "config": cfg, "environment": nc.environment(gpu), "inputs": nc.input_hashes([name]), "rows": [row],
              "phases_ms": ph.phases}
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} {name} ratio Snappy {ratio['Snappy']} LZ4 {ratio['LZ4']} medians {medians} "
          f"checks {checks} {row['oracle_errors'] or ''}")
    print(run_dir)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
