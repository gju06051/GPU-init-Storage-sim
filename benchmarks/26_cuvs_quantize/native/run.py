#!/usr/bin/env python3
"""26 native: cuVS scalar (int8) and binary (bit-pack) quantization; bit-exact NumPy emulation of both device ops.

The emulation follows cpp/src/preprocessing/quantize/detail/{scalar,binary}.cuh. Whether the device contracts
scale * x + offset into one double FMA is decided by the fixture when the two variants disagree on it, otherwise by
the installed libcuvs SASS (cuobjdump) of the quantize_op<float, int8_t, double> map kernels.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402

CASE = CASE_DIR.name
INPUTS = ["vectors.npy"]
QMIN, QMAX = -128, 127  # std::numeric_limits<int8_t>
# raft::linalg::detail::map_kernel<R, false, int8_t, int64_t, quantize_op<float, int8_t, double>, float>, R = 1, 2, 4
SQ_KERNELS = [f"_ZN4raft6linalg6detail10map_kernelILi{r}ELb0EalN4cuvs13preprocessing8quantize6detail11quantize_op"
              f"IfadEEJfEEEvPT1_T2_T3_DpPKT4_" for r in (1, 2, 4)]
FORMULAS = {
    "scalar_train": "quantile_min_max: element-wise sort of a row sample (every row when n_rows <= 1000000 / dim); "
                    "pos_max = ceil((0.5 + 0.5 * quantile) * size) - 1, pos_min = size - pos_max - 1; quantile is "
                    "the C float field (0.99f)",
    "scalar_host": "scale = 255.0 / ((double)max - (double)min) (1.0 if max <= min); offset = -128.0 - (double)min "
                   "* scale with the product and the difference each rounded to double (x86-64 mulsd, subsd)",
    "scalar_device_fma": "x <= min -> -128; x >= max -> 127; else (int8_t)lroundf((float)fma(scale, (double)x, "
                         "offset)): one rounding to double (DFMA), cvt.rn.f32.f64, lroundf rounds half away from zero",
    "scalar_device_no_fma": "as scalar_device_fma but (double)x * scale is rounded to double before + offset",
    "binary": "binary_codes[i, k] bit b (LSB first) = ((float)(x[i, 8k+b] - threshold[8k+b]) > 0); the zero kind "
              "skips the subtraction, equal to subtracting the all-zero threshold vector",
}


def quantile_minmax(values, quantile):
    """detail::quantile_min_max when every row is sampled: the two sorted positions of all elements."""
    flat = np.sort(values.ravel())
    pos_max = math.ceil((0.5 + 0.5 * quantile) * flat.size) - 1
    pos_min = flat.size - pos_max - 1
    return [pos_min, pos_max], [flat[pos_min], flat[pos_max]]


def scale_offset(lo, hi):
    """quantize_op constructor on the host (Python floats are IEEE doubles, one rounding per operation)."""
    lo, hi = float(lo), float(hi)
    scale = (float(QMAX) - float(QMIN)) / (hi - lo) if hi > lo else 1.0
    return scale, float(QMIN) - lo * scale


def scalar_emulate(x, lo, hi, fma, offset=None):
    """quantize_op<float, int8_t, double>::operator() on float32 x; fma: one rounding of scale * x + offset."""
    scale, host_offset = scale_offset(lo, hi)
    offset = host_offset if offset is None else offset
    out = np.where(~(x > lo), QMIN, QMAX).astype(np.int64)  # !(min < x) -> -128, else !(x < max) -> 127
    inside = (x > lo) & (x < hi)
    xs = x[inside].astype(np.float64)
    if fma:
        s, o = Fraction(scale), Fraction(offset)
        t = np.array([float(s * Fraction(v) + o) for v in xs.tolist()])  # exact value rounded to double once
    else:
        t = xs * scale + offset  # product rounded to double, then the sum
    f = t.astype(np.float32).astype(np.float64)  # cvt.rn.f32.f64
    out[inside] = np.sign(f) * np.floor(np.abs(f) + 0.5)  # lroundf; exact in float64 for |f| < 2^52
    return out.astype(np.int8)


def sass_ops(cc):
    """Double-precision op counts in the installed libcuvs SASS of the scalar quantize kernels (None without tools)."""
    import libcuvs
    tool = shutil.which("cuobjdump", path=os.environ.get("PATH", "") + os.pathsep + "/usr/local/cuda/bin")
    lib = Path(libcuvs.__file__).parent / "lib64/libcuvs.so"
    if tool is None or not lib.exists():
        return None
    sass = subprocess.run([tool, "-arch", f"sm_{cc}", "-sass", "-fun", ",".join(SQ_KERNELS), str(lib)],
                          capture_output=True, text=True, timeout=600).stdout
    return {"tool": tool, "library": str(lib), "arch": f"sm_{cc}", "kernels_found": sass.count("Function : "),
            **{op: sass.count(op) for op in ("DFMA", "DMUL", "DADD", "F2F.F64.F32", "F2F.F32.F64")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    import cupy as cp
    from cuvs.preprocessing.quantize import binary, scalar

    cfg = nc.load_config(CASE_DIR)
    ph = nc.Phases()
    with ph.phase("load_inputs_host"):
        vectors = nc.load_input("vectors.npy")
    n, dim = vectors.shape
    with ph.phase("h2d"):
        d_vectors = cp.asarray(vectors)

    qparams = scalar.QuantizerParams(quantile=cfg["scalar_quantile"])
    with ph.phase("first_scalar_train"):
        quantizer = scalar.train(qparams, d_vectors)
    with ph.phase("first_scalar_transform"):
        scalar.transform(quantizer, d_vectors)
    with ph.phase("first_binary_transform"):
        binary.transform(d_vectors)
    train_t = ph.repeat("scalar_train", lambda: scalar.train(qparams, d_vectors), args.warmup, args.repeats)
    sq_t = ph.repeat("scalar_transform", lambda: scalar.transform(quantizer, d_vectors), args.warmup, args.repeats)
    # The Python binary module exposes only transform(): cuvsBinaryQuantizerTransform trains a ZERO threshold
    bq_t = ph.repeat("binary_transform", lambda: binary.transform(d_vectors), args.warmup, args.repeats)
    sq_dev, bq_dev = scalar.transform(quantizer, d_vectors), binary.transform(d_vectors)
    with ph.phase("d2h"):
        sq_codes, bq_codes = cp.asarray(sq_dev).get(), cp.asarray(bq_dev).get()

    # Scalar: the C struct keeps min_/max_ as doubles copied from the float quantizer
    lo, hi = np.float32(quantizer.min), np.float32(quantizer.max)
    quantile = float(np.float32(qparams.quantile))
    positions, sorted_minmax = quantile_minmax(vectors, quantile)
    scale, offset = scale_offset(lo, hi)
    offset_fused = float(Fraction(QMIN) - Fraction(float(lo)) * Fraction(scale))  # if the offset were one DFMA
    emu = {"fma": scalar_emulate(vectors, lo, hi, True), "no_fma": scalar_emulate(vectors, lo, hi, False)}
    mism = {k: int((e != sq_codes).sum()) for k, e in emu.items()}
    differ = int((emu["fma"] != emu["no_fma"]).sum())
    sass = sass_ops(cp.cuda.Device().compute_capability)
    if differ:  # the fixture separates the two variants
        scalar_fma, basis = mism["fma"] < mism["no_fma"], "fixture"
    elif sass and sass["kernels_found"]:
        scalar_fma = sass["DFMA"] > 0 and sass["DMUL"] + sass["DADD"] == 0
        basis = "libcuvs SASS (fixture does not separate)"
    else:
        scalar_fma, basis = True, "assumed nvcc --fmad=true default (fixture does not separate, no SASS)"
    chosen = "fma" if scalar_fma else "no_fma"
    fused_offset_mism = int((scalar_emulate(vectors, lo, hi, scalar_fma, offset_fused) != sq_codes).sum())

    # Binary: bit b of byte k is element 8k+b, set when (x - threshold) in float32 is > 0
    threshold = np.zeros(dim, dtype=np.float32)
    bq_ref = np.packbits((vectors - threshold) > 0, axis=1, bitorder="little")
    bq_mism = int((bq_ref != bq_codes).sum())

    checks = {"scalar_minmax_exact_float32": float(lo) == quantizer.min and float(hi) == quantizer.max,
              "output_shapes_dtypes": sq_codes.shape == (n, dim) and sq_codes.dtype == np.int8
              and bq_codes.shape == (n, -(-dim // 8)) and bq_codes.dtype == np.uint8,
              f"scalar_{chosen}_emulation_bit_exact": mism[chosen] == 0,
              "binary_emulation_bit_exact": bq_mism == 0}
    passed = all(checks.values())
    timings = {"unit": "ms", "statistic": f"median of {args.repeats} after {args.warmup} warmup",
               "scalar_train": train_t["median"], "scalar_transform": sq_t["median"],
               "binary_transform": bq_t["median"]}
    threshold_info = {"requested": cfg["binary_threshold"], "used": "zero",
                      "python_binary_api": sorted(binary.__all__),
                      "reason": "cuvs Python binary module exposes only transform(); it calls "
                                "cuvsBinaryQuantizerTransform, which trains a ZERO-threshold quantizer "
                                "(c/src/preprocessing/quantize/binary.cpp). MEAN is reachable only through the C API "
                                "(cuvsBinaryQuantizerTrain + cuvsBinaryQuantizerTransformWithParams)"}
    layout = {"scalar_minmax": "[2] float32: quantizer min, max (exact)",
              "scalar_codes": "[n, dim] int8, row-major, same element order as vectors.npy",
              "binary_threshold": "[dim] float32 threshold actually used (all zero: zero kind)",
              "binary_codes": "[n, ceil(dim/8)] uint8; byte k bit b (LSB = bit 0) is element 8k+b"}
    nc.export_derived(
        CASE,
        {"scalar_minmax": np.array([lo, hi], dtype=np.float32), "scalar_codes": sq_codes,
         "binary_threshold": threshold, "binary_codes": bq_codes},
        meta={"source": f"{CASE} native run.py", "inputs": nc.input_hashes(INPUTS), "quantile": cfg["scalar_quantile"],
              "quantile_as_used": quantile, "scalar_fma": scalar_fma, "scalar_fma_basis": basis,
              "scalar_scale_double_hex": scale.hex(), "scalar_offset_double_hex": offset.hex(),
              "formulas": FORMULAS, "threshold_kind": "zero", "binary_threshold": threshold_info,
              "timings": timings, "layout": layout})
    x = vectors.ravel()
    record = {
        "status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
        "api": "cuvs.preprocessing.quantize.scalar.train / transform; cuvs.preprocessing.quantize.binary.transform",
        "config": cfg, "environment": nc.environment(gpu), "inputs": nc.input_hashes(INPUTS),
        "scalar": {"min": float(lo), "max": float(hi), "quantile_as_used": quantile,
                   "sorted_positions_min_max": positions,
                   "train_minmax_equals_sorted_positions": [float(v) for v in sorted_minmax] == [float(lo), float(hi)],
                   "scale_double_hex": scale.hex(), "offset_double_hex": offset.hex(),
                   "offset_if_fused_double_hex": offset_fused.hex(),
                   "clamped_low": int((~(x > lo)).sum()), "clamped_high": int((x >= hi).sum()),
                   "code_min_max": [int(sq_codes.min()), int(sq_codes.max())]},
        "oracle": {"scalar_mismatches": mism, "elements_where_fma_and_no_fma_differ": differ,
                   "scalar_fma": scalar_fma, "scalar_fma_basis": basis, "sass": sass,
                   f"{chosen}_with_fused_offset_mismatches": fused_offset_mism,
                   "binary_threshold": threshold_info, "binary_mismatched_bytes": bq_mism,
                   "binary_set_bits": int(np.unpackbits(bq_codes).sum()),
                   "checks": checks, "failed_checks": [k for k, ok in checks.items() if not ok]},
        "phases_ms": ph.phases,
        "timing": {"scalar_train": train_t, "scalar_transform": sq_t, "binary_transform": bq_t},
        "outputs": {"scalar_codes_sha256": nc.sha256_array(sq_codes), "binary_codes_sha256": nc.sha256_array(bq_codes)},
    }
    run_dir = nc.write_record(CASE, "native", record)
    print(f"{record['status']} {CASE} scalar train {timings['scalar_train']} ms transform "
          f"{timings['scalar_transform']} ms, binary {timings['binary_transform']} ms; scalar mismatches {mism} "
          f"(scalar_fma {scalar_fma}: {basis}), "
          f"binary {bq_mism}; failed {record['oracle']['failed_checks']}; {run_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
