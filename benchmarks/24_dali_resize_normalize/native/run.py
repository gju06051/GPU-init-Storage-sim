#!/usr/bin/env python3
"""24 native: DALI GPU resize (linear, no antialias, uint8) -> crop_mirror_normalize (center crop, float CHW) on seeded
gradient+noise images vs a NumPy bilinear reference; exports the images and both DALI outputs for the BaM port."""
import argparse
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CASE_DIR.parent / "scripts"))
import native_common as nc  # noqa: E402  (NumPy-only helpers; the dali profile has no CuPy)

CASE = CASE_DIR.name
F32 = np.float32
RESIZE_RULE = ("half-pixel centres: src = (dst + 0.5) * in/out - 0.5 clamped to [0, in-1], neighbours floor(src) and "
               "floor(src)+1 clamped to the edge, float64 bilinear, rounded half to even (np.rint, as DALI's GPU "
               "__float2int_rn) and saturated to 0..255")
EMU_RESIZE = ("DALI bilinear_impl.cuh in float32: x (width) pass first, then y pass (DALI's cost model order for this "
              "shape); per pass scale = float(in)/out, s = fmaf(dst, scale, fmaf(scale, 0.5, -0.5)), i = floor(s), "
              "q = s - i, v = fmaf(p[clamp(i+1)] - p[clamp(i)], q, p[clamp(i)]) with clamp to [0, in-1]; float32 "
              "intermediate; output __float2int_rn (half even) saturated to uint8")
EMU_NORM = "fmaf(v, inv, add) with inv = float(1 / double(float(std))), add = float(-float(mean) * inv)"


def make_images(cfg):
    """Per image and channel a linear 2-D gradient in a seeded direction stretched to 0..255, plus seeded uniform
    noise in [-20, 20], rounded to nearest and clipped to uint8. Draw order: directions, then noise."""
    rng = np.random.default_rng(cfg["seed"])
    n, h, w = cfg["images"], cfg["height"], cfg["width"]
    theta = rng.uniform(0.0, 2 * np.pi, (n, 1, 1, 3))
    yy, xx = np.mgrid[0:h, 0:w]
    t = np.cos(theta) * (xx / (w - 1))[None, :, :, None] + np.sin(theta) * (yy / (h - 1))[None, :, :, None]
    t = (t - t.min(axis=(1, 2), keepdims=True)) / np.ptp(t, axis=(1, 2), keepdims=True)
    noise = rng.uniform(-20.0, 20.0, (n, h, w, 3))
    return np.clip(np.rint(255.0 * t + noise), 0, 255).astype(np.uint8)


def bilinear(img, oh, ow):
    """NumPy float64 reference for fn.resize(INTERP_LINEAR, antialias=False), before rounding (RESIZE_RULE)."""
    def axis(o, i):
        s = np.clip((np.arange(o) + 0.5) * (i / o) - 0.5, 0, i - 1)
        f = np.floor(s)
        return f.astype(int), np.minimum(f + 1, i - 1).astype(int), s - f
    (y0, y1, qy), (x0, x1, qx) = axis(oh, img.shape[0]), axis(ow, img.shape[1])
    im = img.astype(np.float64)
    rows = im[y0] * (1 - qy)[:, None, None] + im[y1] * qy[:, None, None]
    return rows[:, x0] * (1 - qx)[None, :, None] + rows[:, x1] * qx[None, :, None]


def crop_normalize(resized, y0, x0, ch, cw, mean, std):
    """(v - mean[c]) / std[c] of the crop window at (y0, x0), float64, NCHW."""
    crop = resized[:, y0:y0 + ch, x0:x0 + cw].astype(np.float64)
    return ((crop - mean) / std).transpose(0, 3, 1, 2)


def fma32(a, b, c):
    """fmaf on float32 operands: float64 product (exact) and sum, then one rounding to float32."""
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(F32)


def emulate_resize(img, oh, ow):
    """Float32 emulation of DALI's GPU linear resize (EMU_RESIZE); informational, not the pass criterion."""
    t = img
    for ax, out in ((1, ow), (0, oh)):
        n = t.shape[ax]
        scale = F32(F32(n) / F32(out))
        s = fma32(np.arange(out, dtype=F32), scale, fma32(scale, F32(0.5), F32(-0.5)))
        i = np.floor(s).astype(np.int64)
        q = (s - i.astype(F32)).reshape([out if d == ax else 1 for d in range(3)])
        a = np.take(t, np.clip(i, 0, n - 1), axis=ax).astype(F32)
        b = np.take(t, np.clip(i + 1, 0, n - 1), axis=ax).astype(F32)
        t = fma32(b - a, q, a)
    return np.clip(np.rint(t), 0, 255).astype(np.uint8)


def emulate_normalize(resized, y0, x0, ch, cw, mean, std):
    """Float32 emulation of DALI's GPU crop_mirror_normalize (EMU_NORM); informational."""
    inv = (1.0 / np.asarray(std, F32).astype(np.float64)).astype(F32)
    add = (-np.asarray(mean, F32) * inv).astype(F32)
    return fma32(resized[:, y0:y0 + ch, x0:x0 + cw], inv, add).transpose(0, 3, 1, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    gpu = nc.select_gpu(args.gpu)
    from nvidia.dali import fn, pipeline_def, types

    cfg = nc.load_config(CASE_DIR)
    n, (rh, rw), (ch, cw) = cfg["images"], cfg["resize"], cfg["crop"]  # resize/crop given as [height, width]
    mean, std = np.array(cfg["mean"]), np.array(cfg["std"])
    images = make_images(cfg)
    samples = [np.ascontiguousarray(im) for im in images]
    ph = nc.Phases(sync=lambda: None)  # no CuPy here; pipe.run() without cuda_stream returns host-synchronous outputs

    @pipeline_def(batch_size=n, num_threads=2, device_id=0, prefetch_queue_depth=1, seed=cfg["seed"])
    def pipe():
        img = fn.external_source(source=lambda: samples, batch=True, layout="HWC", dtype=types.UINT8)
        resized = fn.resize(img.gpu(), device="gpu", resize_x=rw, resize_y=rh, interp_type=types.INTERP_LINEAR,
                            antialias=False)
        out = fn.crop_mirror_normalize(resized, device="gpu", crop=(ch, cw), crop_pos_x=0.5, crop_pos_y=0.5,
                                       mean=cfg["mean"], std=cfg["std"], dtype=types.FLOAT, output_layout="CHW")
        return resized, out

    pl = pipe()
    with ph.phase("build"):
        pl.build()
    timing = ph.repeat("pipe_run", pl.run, args.warmup, args.repeats)
    with ph.phase("run_and_d2h"):
        res_tl, out_tl = (t.as_cpu() for t in pl.run())
        resized = np.stack([np.array(res_tl.at(i)) for i in range(n)])
        out = np.stack([np.array(out_tl.at(i)) for i in range(n)])

    ref_val = np.stack([bilinear(im, rh, rw) for im in images])
    ref = np.clip(np.rint(ref_val), 0, 255).astype(np.uint8)
    diff = np.abs(resized.astype(np.int16) - ref.astype(np.int16))
    tie = np.abs(ref_val - np.floor(ref_val) - 0.5) < 1e-9  # exact .5 in rational arithmetic
    values, counts = np.unique(diff, return_counts=True)
    # DALI CropAttr: anchor = round-half-away(double(float32(crop_pos)) * (in - crop)); then find it by search
    half = float(F32(0.5))
    rule = (int(np.floor(half * (rh - ch) + 0.5)), int(np.floor(half * (rw - cw) + 0.5)))
    errs = {(y, x): float(np.abs(crop_normalize(resized, y, x, ch, cw, mean, std) - out).max())
            for y in range(rh - ch + 1) for x in range(rw - cw + 1)} if out.shape == (n, 3, ch, cw) else {}
    ranked = sorted(errs.items(), key=lambda kv: kv[1])
    (y0, x0), cmn_err = ranked[0] if ranked else ((None, None), float("inf"))
    emu_res = np.stack([emulate_resize(im, rh, rw) for im in images])
    emu_out = emulate_normalize(resized, y0, x0, ch, cw, cfg["mean"], cfg["std"]) if ranked else None
    checks = {"shapes_dtypes": resized.shape == (n, rh, rw, 3) and resized.dtype == np.uint8
              and out.shape == (n, 3, ch, cw) and out.dtype == np.float32,
              "resize_max_abs_diff_le_1": int(diff.max()) <= 1,
              "crop_anchor_equals_dali_rule": (y0, x0) == rule,
              "normalize_max_abs_err_le_1e-5": cmn_err <= 1e-5}
    metrics = {"resize_max_abs_diff": int(diff.max()), "resize_diff_count": int((diff > 0).sum()),
               "resize_values": int(diff.size),
               "resize_diff_histogram": {int(v): int(c) for v, c in zip(values, counts)},
               "resize_half_tie_values": int(tie.sum()), "resize_diffs_at_half_ties": int(((diff > 0) & tie).sum()),
               "crop_y0": y0, "crop_x0": x0, "crop_rule_y0_x0": list(rule), "normalize_max_abs_err": cmn_err,
               "second_best_crop_err": ranked[1][1] if len(ranked) > 1 else None,
               "float32_emulation": {"resize_rule": EMU_RESIZE, "resize_mismatches": int((emu_res != resized).sum()),
                                     "normalize_rule": EMU_NORM,
                                     "normalize_bit_mismatches": int((emu_out != out).sum()) if ranked else None}}
    passed = all(checks.values())
    nc.export_derived(CASE, {"images": images, "dali_resized": resized, "dali_out": out},
                      meta={"source": f"{CASE} native run.py", "status": "PASS" if passed else "FAIL",
                            "seed": cfg["seed"], "images_generator": make_images.__doc__.replace("\n    ", " "),
                            "layout": f"images [N,H,W,C] uint8 HWC; dali_resized [N,{rh},{rw},3] uint8 HWC (DALI "
                                      f"fn.resize); dali_out [N,3,{ch},{cw}] float32 CHW = (dali_resized[n, crop_y0+i, "
                                      "crop_x0+j, c] - mean[c]) / std[c] (DALI fn.crop_mirror_normalize, no mirror)",
                            "crop_x0": x0, "crop_y0": y0, "mean": cfg["mean"], "std": cfg["std"],
                            "resize_max_abs_diff_vs_numpy": metrics["resize_max_abs_diff"],
                            "resize_diff_count_vs_numpy": metrics["resize_diff_count"],
                            "resize_diffs_at_half_ties": metrics["resize_diffs_at_half_ties"],
                            "resize_numpy_reference_convention": RESIZE_RULE,
                            "normalize_max_abs_err_vs_numpy": cmn_err,
                            "float32_emulation": metrics["float32_emulation"], "pipe_run_median_ms": timing["median"]})
    env = nc.environment(gpu)
    env["gpu"]["compute_capability"] = nc._run(["nvidia-smi", "-i", gpu["uuid"], "--query-gpu=compute_cap",
                                                "--format=csv,noheader"])
    record = {"status": "PASS" if passed else "FAIL", "evidence_class": "native_framework_correctness_fixture",
              "api": "nvidia.dali fn.external_source -> fn.resize(gpu, INTERP_LINEAR, antialias=False, uint8) -> "
                     f"fn.crop_mirror_normalize(gpu, crop {ch}x{cw}, crop_pos 0.5/0.5, FLOAT, CHW)",
              "config": cfg, "environment": env,
              "inputs": {"images": "generated in-script (seed)", "images_sha256": nc.sha256_array(images)},
              "outputs": {"dali_resized_sha256": nc.sha256_array(resized), "dali_out_sha256": nc.sha256_array(out)},
              "oracle": {"resize": f"NumPy reference: {RESIZE_RULE}; pass if max |dali - ref| <= 1",
                         "crop_normalize": "crop of DALI's own resized output at the anchor found by search over "
                                           "all windows (must equal DALI's CropAttr rounding rule), (v - mean) / std "
                                           "in float64; pass if max abs err <= 1e-5"},
              "checks": checks, "metrics": metrics,
              "shapes": {k: [list(v.shape), str(v.dtype)] for k, v in
                         (("images", images), ("dali_resized", resized), ("dali_out", out))},
              "timing": timing,
              "timing_note": "host wall time of pipe.run() (batch 4, prefetch_queue_depth 1); no extra device sync "
                             "(the dali profile has no CuPy): pipe.run() without cuda_stream returns host-synchronous "
                             "outputs. Includes external_source H2D, resize and crop_mirror_normalize; excludes the "
                             "output copy to host.", "phases_ms": ph.phases}
    run_dir = nc.write_record(CASE, "native", record)
    emu = metrics["float32_emulation"]
    print(f"{record['status']} {CASE} resize diff max {metrics['resize_max_abs_diff']} count "
          f"{metrics['resize_diff_count']}/{diff.size} (at .5 ties {metrics['resize_diffs_at_half_ties']}) "
          f"crop (y0, x0) ({y0}, {x0}) rule {rule} cmn err {cmn_err:.3g} float32 emulation mismatches "
          f"{emu['resize_mismatches']}/{emu['normalize_bit_mismatches']} pipe.run median {timing['median']} ms "
          f"checks {checks}")
    print(run_dir)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
