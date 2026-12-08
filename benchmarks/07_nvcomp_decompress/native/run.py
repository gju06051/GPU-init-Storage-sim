#!/usr/bin/env python3
"""07 native: nvCOMP batched LZ4 (raw chunks) encode/decode; exports chunks for the BaM decoder."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import bam_reference as ref  # noqa: E402
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
ALIGN = 16  # compressed chunks start 16 B aligned in the exported storage blob


def run_input(name, cfg, ph, args, cp, nvcomp):
    data = np.frombuffer(nc.load_input(name), np.uint8)
    step = cfg["chunk_bytes"]
    with ph.phase(f"{name}:h2d"):
        chunks = [cp.asarray(data[i:i + step]) for i in range(0, data.size, step)]
    codec = nvcomp.Codec(algorithm=cfg["codec"], bitstream_kind=nvcomp.BitstreamKind.RAW, uncomp_chunk_size=step)
    arrays = [nvcomp.as_array(c) for c in chunks]
    encoded = codec.encode(arrays)
    timings = {"encode": ph.repeat(f"{name}:encode", lambda: codec.encode(arrays), args.warmup, args.repeats),
               "decode": ph.repeat(f"{name}:decode", lambda: codec.decode(encoded), args.warmup, args.repeats)}
    with ph.phase(f"{name}:d2h"):
        compressed = [cp.asarray(e).get().tobytes() for e in encoded]
        decoded = b"".join(cp.asarray(d).view(cp.uint8).get().tobytes() for d in codec.decode(encoded))
    cpu = b"".join(ref.lz4_block_decode(c, step) for c in compressed)
    sizes = np.array([len(c) for c in compressed], np.int64)
    offsets = np.zeros(len(sizes), np.int64)
    blob = bytearray()
    for i, c in enumerate(compressed):
        blob += bytes(-len(blob) % ALIGN)
        offsets[i] = len(blob)
        blob += c
    raw_sizes = np.array([c.size for c in chunks], np.int64)
    checks = {"gpu_decode_equal": decoded == data.tobytes(), "cpu_lz4_block_decode_equal": cpu == data.tobytes()}
    stem = Path(name).stem
    arrays_out = {f"{stem}_comp_offsets": offsets, f"{stem}_comp_sizes": sizes, f"{stem}_raw_sizes": raw_sizes}
    blobs = {f"{stem}.lz4chunks": bytes(blob)}
    row = {"input": name, "input_sha256": nc.sha256_bytes(data), "chunks": len(chunks),
           "uncompressed_bytes": int(data.size), "compressed_bytes": int(sizes.sum()),
           "compression_ratio": round(data.size / sizes.sum(), 4), "blob_bytes": len(blob),
           "max_chunk_compressed_bytes": int(sizes.max()), "oracle": checks, "timing": timings,
           "decode_throughput_gbps": round(data.size / timings["decode"]["median"] / 1e6, 4)}
    return all(checks.values()), row, arrays_out, blobs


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
    ph = nc.Phases()
    passed, rows, arrays, blobs = True, [], {}, {}
    for name in cfg["inputs"]:
        ok, row, a, b = run_input(name, cfg, ph, args, cp, nvcomp)
        passed &= ok
        rows.append(row)
        arrays.update(a)
        blobs.update(b)
    nc.export_derived(CASE, arrays, blobs,
                      meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(cfg["inputs"]),
                            "layout": f"<input>.lz4chunks: raw LZ4 blocks, each starting {ALIGN} B aligned at "
                                      "<input>_comp_offsets; chunk i decodes to <input>_raw_sizes[i] bytes"})
    record = {"status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
              "api": "nvidia.nvcomp.Codec(LZ4, BitstreamKind.RAW) batched encode/decode", "config": cfg,
              "environment": nc.environment(gpu), "inputs": nc.input_hashes(cfg["inputs"]), "rows": rows,
              "phases_ms": ph.phases}
    run_dir = nc.write_record(CASE, "native", record)
    for row in rows:
        print(f"{record['status']} {CASE} {row['input']} ratio {row['compression_ratio']} decode "
              f"{row['timing']['decode']['median']} ms")
    print(run_dir)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
