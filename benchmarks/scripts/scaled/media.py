"""Compression and image cases at the scaled tiers: the fixture's 16 text chunks repeated (07 text, 23, 31), so
that their blobs, decoded bytes, LZ4 blocks and CRCs repeat with them; 24 seeded gradient + noise images of the
fixture's shape, resized and normalized with DALI's float32 arithmetic (fmaf, as k_media).

Also the helpers spatial.py and ml.py use: writer() (positional writes into the .npy of an Out memmap) and
pool_map() (chunks on NUMBA_NUM_THREADS threads)."""
import contextlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

from . import Out, case, chunk_rng, chunks, fit, skip, test
from .common import BENCH, DERIVED, GENERATED

TEXT = GENERATED / "compression_text.bin"  # 07, 23, 31: 1 MiB of text, 16 chunks of 64 KiB
BATCH = 64 << 20                          # bytes per write of a repeated block


# ------------------------------------------------------------------ helpers (also spatial.py, ml.py)
def pool_map(fn, items):
    """fn over items on NUMBA_NUM_THREADS threads, results in item order. numpy's generators and the nogil
    kernels release the GIL; chunk_rng(index) keeps the output independent of the thread count."""
    with ThreadPoolExecutor(numba.config.NUMBA_NUM_THREADS) as pool:
        return list(pool.map(fn, items))


class _Pwrite:
    def __init__(self, mm):
        self.fd, self.base, self.dtype = os.open(mm.filename, os.O_WRONLY), mm.offset, mm.dtype
        self.row = mm.itemsize * int(np.prod(mm.shape[1:], dtype=np.int64))

    def bytes(self, pos, data):
        buf = memoryview(np.ascontiguousarray(data).reshape(-1).view(np.uint8))
        pos += self.base
        while len(buf):
            done = os.pwrite(self.fd, buf, pos)
            buf, pos = buf[done:], pos + done

    def rows(self, first, values):
        """values at rows first.. along the first axis (C order)."""
        self.bytes(first * self.row, np.ascontiguousarray(values, self.dtype))


@contextlib.contextmanager
def writer(target):
    """Writes into the .npy of an Out.der_memmap / gen_memmap context with os.pwrite: no page of the file is
    mapped into this process (a memmap's written pages count in its RSS: GiBs at xlarge) and threads may write
    disjoint rows at once. Unwritten bytes stay zero."""
    with target as mm:
        w = _Pwrite(mm)
        try:
            yield w
        finally:
            os.close(w.fd)


def repeat_words(out, name, block, copies):
    """derived/<case>/<name>.npy: the bytes of `block` repeated `copies` times as little-endian uint64 words,
    zero padded (the builders' text_blob layout). Returns the byte count."""
    block = np.frombuffer(bytes(block), np.uint8)
    per = max(1, BATCH // block.size)
    batch = np.tile(block, min(per, copies))
    with writer(out.der_memmap(name, ((copies * block.size + 7) // 8,), np.uint64)) as w:
        for c in range(0, copies, per):
            w.bytes(c * block.size, batch[:min(per, copies - c) * block.size])
    return copies * block.size


def repeat_rows(out, name, block, copies):
    """derived/<case>/<name>.npy: `block` repeated `copies` times along the first axis."""
    block = np.ascontiguousarray(block)
    per = max(1, BATCH // max(1, block.nbytes))
    batch = np.concatenate([block] * min(per, copies))
    with writer(out.der_memmap(name, (copies * len(block), *block.shape[1:]), block.dtype)) as w:
        for c in range(0, copies, per):
            w.rows(c * len(block), batch[:min(per, copies - c) * len(block)])


def copies_plan(size, unit):
    copies, note = size
    return {"copies": copies, "storage_bytes": copies * unit, "note": note}


def _ld(root, tier, case_name, name):
    return np.load(root / tier / "derived" / case_name / name, mmap_mode="r")


def _chunk_bytes(words, offsets, sizes):
    data = words.view(np.uint8)
    return [data[o:o + n].tobytes() for o, n in zip(offsets.tolist(), sizes.tolist())]


# ------------------------------------------------------------------ 07 LZ4 decode (text)
skip("07_nvcomp_decompress/fixture", "the fixture input is 1 MiB of a repeated 0..255 run (16:1); its decoded "
     "output would be 16x the storage")


def fixture_07():
    d = DERIVED / "07_nvcomp_decompress"
    blob = (d / "compression_text.lz4chunks").read_bytes()
    offs, comp, raw = (np.load(d / f"compression_text_{n}.npy") for n in ("comp_offsets", "comp_sizes", "raw_sizes"))
    return blob, offs, comp, raw


def size_07(tier):
    blob, offs, _, raw = fixture_07()
    # storage: the 16 chunks' LZ4 blob (2.9:1); GPU: its staging copy, the decoded chunks, and per chunk
    # comp_offsets, comp_sizes, raw_sizes, raw_offsets (8 B) and status (4 B)
    return fit(tier, len(blob), gpu_per_unit=len(blob) + int(raw.sum()) + 36 * len(offs))


@case("07_nvcomp_decompress", plan=lambda tier: copies_plan(size_07(tier), len(fixture_07()[0])))
def nvcomp_decompress(out: Out, tier):
    """The text variant: the fixture's LZ4 blob repeated (16 B aligned, so every chunk keeps its alignment)."""
    blob, offs, comp, raw = fixture_07()
    copies, note = size_07(tier)
    text = np.fromfile(TEXT, np.uint8)
    assert len(blob) % 16 == 0 and int(raw.sum()) == text.size
    n_bytes = repeat_words(out, "compression_text_lz4_words", blob, copies)
    out.der("compression_text_comp_offsets", (offs + len(blob) * np.arange(copies, dtype=np.int64)[:, None]).ravel())
    out.der("compression_text_comp_sizes", np.tile(comp, copies))
    out.der("compression_text_raw_sizes", np.tile(raw, copies))
    repeat_rows(out, "expected_decoded", text, copies)
    out.lock({"oracle": "the fixture's compression_text.bin repeated (each copy of the blob decodes to it)",
              "copies_of_fixture": copies, "n_chunks": copies * len(offs), "n_bytes": n_bytes,
              "compression_text_lz4_words": "the fixture's .lz4chunks repeated, as little-endian uint64 words"})
    return {"copies": copies, "chunks": copies * len(offs), "storage_bytes": n_bytes,
            "decoded_bytes": copies * text.size, "note": note}


@test("07_nvcomp_decompress")
def check_07(root, tier):
    import bam_reference as ref
    d = lambda n: _ld(root, tier, "07_nvcomp_decompress", n + ".npy")  # noqa: E731
    offs, comp, raw = (d(f"compression_text_{n}") for n in ("comp_offsets", "comp_sizes", "raw_sizes"))
    words = d("compression_text_lz4_words")
    decoded = b"".join(ref.lz4_block_decode(z, n) for z, n in zip(_chunk_bytes(words, offs, comp), raw.tolist()))
    return {"decoded": decoded == d("expected_decoded").tobytes(), "aligned": not (np.asarray(offs) % 16).any(),
            "padding": not words.view(np.uint8)[int(offs[-1] + comp[-1]):].any()}


# ------------------------------------------------------------------ 23 Snappy decode, LZ4 encode
def fixture_23():
    d = DERIVED / "23_nvcomp_codecs"
    blob = (d / "compression_text.snappychunks").read_bytes()
    blob += bytes(-len(blob) % 16)  # copies start 16 B aligned, as the fixture's chunks
    offs, comp, raw = (np.load(d / f"{n}.npy") for n in ("snappy_comp_offsets", "snappy_comp_sizes", "raw_sizes"))
    return blob, offs, comp, raw


def size_23(tier, variant):
    blob, offs, _, raw = fixture_23()
    n, total = len(raw), int(raw.sum())
    if variant == "snappy_decode":  # as 07: the blob (3.2:1), its staging copy, the decoded chunks, 36 B a chunk
        return fit(tier, len(blob), gpu_per_unit=len(blob) + total + 36 * n)
    # lz4_encode: storage: the raw chunks; GPU: their staging copy, per chunk a 4096-entry int32 hash table, an
    # output slot of largest + largest / 255 + 16 bytes, raw_sizes, raw_offsets and out_sizes (8 B each)
    largest = int(raw.max())
    return fit(tier, total, gpu_per_unit=total + n * ((4 << 12) + largest + largest // 255 + 16 + 24), fixed=8)


def plan_23(tier):
    sn, lz = size_23(tier, "snappy_decode"), size_23(tier, "lz4_encode")
    return {"snappy_copies": sn[0], "lz4_copies": lz[0],
            "storage_bytes": {"snappy_decode": sn[0] * len(fixture_23()[0]), "lz4_encode": lz[0] * TEXT.stat().st_size},
            "note": "; ".join(f"{v}: {n}" for v, n in (("snappy_decode", sn[1]), ("lz4_encode", lz[1])) if n) or None}


@case("23_nvcomp_codecs", plan=plan_23)
def nvcomp_codecs(out: Out, tier):
    """snappy_decode: the fixture's Snappy blob repeated. lz4_encode: the raw chunks repeated; the kernel's greedy
    encoder (ref_wave2.lz4_compress) on each fixture chunk once, its blocks repeated with the chunks."""
    import bam_reference as ref
    import ref_wave2 as rw
    blob, offs, comp, raw = fixture_23()
    text = np.fromfile(TEXT, np.uint8)
    cs, note_s = size_23(tier, "snappy_decode")
    cl, note_l = size_23(tier, "lz4_encode")
    repeat_words(out, "snappy_words", blob, cs)
    out.der("snappy_comp_offsets", (offs + len(blob) * np.arange(cs, dtype=np.int64)[:, None]).ravel())
    out.der("snappy_comp_sizes", np.tile(comp, cs))
    out.der("snappy_raw_sizes", np.tile(raw, cs))
    repeat_rows(out, "expected_decoded", text, cs)
    starts = np.concatenate([[0], np.cumsum(raw)[:-1]]).tolist()
    pieces = [text[s:s + n].tobytes() for s, n in zip(starts, raw.tolist())]
    blocks = [rw.lz4_compress(p) for p in pieces]
    if any(ref.lz4_block_decode(z, len(p)) != p for z, p in zip(blocks, pieces)):
        raise RuntimeError("reference LZ4 encoder does not round-trip")
    repeat_words(out, "raw_words", text, cl)
    out.der("raw_sizes", np.tile(raw, cl))
    repeat_rows(out, "expected_compressed", np.frombuffer(b"".join(blocks), np.uint8), cl)
    out.der("expected_compressed_sizes", np.tile(np.array([len(z) for z in blocks], np.int64), cl))
    out.lock({"snappy_decode": {"copies_of_fixture": cs, "n_chunks": cs * len(raw),
                                "snappy_words": "the fixture's .snappychunks padded to 16 B, repeated, as uint64 words",
                                "oracle": "compression_text.bin repeated"},
              "lz4_encode": {"copies_of_fixture": cl, "n_chunks": cl * len(raw),
                             "raw_words": "compression_text.bin repeated, as uint64 words",
                             "oracle": "ref_wave2.lz4_compress of each fixture chunk (k_media lz4_encode's greedy "
                                       "encoder), repeated"}})
    note = "; ".join(f"{v}: {n}" for v, n in (("snappy_decode", note_s), ("lz4_encode", note_l)) if n) or None
    return {"snappy_copies": cs, "lz4_copies": cl,
            "storage_bytes": {"snappy_decode": cs * len(blob), "lz4_encode": cl * text.size}, "note": note}


@test("23_nvcomp_codecs")
def check_23(root, tier):
    import bam_reference as ref
    import ref_wave2 as rw
    d = lambda n: _ld(root, tier, "23_nvcomp_codecs", n + ".npy")  # noqa: E731
    offs, comp, raw = d("snappy_comp_offsets"), d("snappy_comp_sizes"), d("snappy_raw_sizes")
    blobs = _chunk_bytes(d("snappy_words"), offs, comp)
    decoded = b"".join(ref.snappy_raw_decode(z, n) for z, n in zip(blobs, raw.tolist()))
    res = {"snappy decoded": decoded == d("expected_decoded").tobytes()}
    sizes, got_sizes = d("raw_sizes"), d("expected_compressed_sizes")
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    pieces = _chunk_bytes(d("raw_words"), starts, sizes)
    first = [rw.lz4_compress(p) for p in pieces[:16]]  # one copy of the fixture's chunks; the rest repeat it
    blocks = first * (len(pieces) // 16)
    res["lz4 repeats"] = len(pieces) % 16 == 0 and all(p == pieces[i % 16] for i, p in enumerate(pieces))
    res["lz4 compressed"] = b"".join(blocks) == d("expected_compressed").tobytes()
    res["lz4 sizes"] = np.array_equal(got_sizes, [len(z) for z in blocks])
    res["lz4 round trip"] = all(ref.lz4_block_decode(z, len(p)) == p for z, p in zip(first, pieces))
    return res


# ------------------------------------------------------------------ 31 CRC32
def size_31(tier):
    raw = np.load(DERIVED / "31_nvcomp_crc32/raw_sizes.npy")
    # storage: the raw chunks; GPU: offsets and sizes (8 B each) and the crc (4 B) per chunk, the two tables
    return fit(tier, int(raw.sum()), gpu_per_unit=20 * len(raw), fixed=(256 + 32) * 4)


@case("31_nvcomp_crc32", plan=lambda tier: copies_plan(size_31(tier), TEXT.stat().st_size))
def nvcomp_crc32(out: Out, tier):
    import ref_wave3 as r3
    raw = np.load(DERIVED / "31_nvcomp_crc32/raw_sizes.npy")
    text = np.fromfile(TEXT, np.uint8)
    copies, note = size_31(tier)
    starts = np.concatenate([[0], np.cumsum(raw)[:-1]]).tolist()
    n_bytes = repeat_words(out, "raw_words", text, copies)
    out.der("raw_sizes", np.tile(raw, copies))
    for variant, poly in (("crc32", r3.CRC32_POLY), ("crc32c", r3.CRC32C_POLY)):
        crc = np.array([r3.crc32(text[s:s + n].tobytes(), poly) for s, n in zip(starts, raw.tolist())], np.uint32)
        if not np.array_equal(crc, np.load(DERIVED / f"31_nvcomp_crc32/{variant}.npy")):
            raise RuntimeError(f"31 {variant} reference differs from nvCOMP's")
        out.der(f"expected_crc_{variant}", np.tile(crc, copies))
    out.lock({"oracle": "ref_wave3.crc32 of each fixture chunk (equal to nvCOMP's), repeated",
              "copies_of_fixture": copies, "n_chunks": copies * len(raw), "n_bytes": n_bytes,
              "raw_words": "compression_text.bin repeated, as little-endian uint64 words"})
    return {"copies": copies, "chunks": copies * len(raw), "storage_bytes": n_bytes, "note": note}


@test("31_nvcomp_crc32")
def check_31(root, tier):
    import ref_wave3 as r3
    d = lambda n: _ld(root, tier, "31_nvcomp_crc32", n + ".npy")  # noqa: E731
    sizes = d("raw_sizes")
    pieces = _chunk_bytes(d("raw_words"), np.concatenate([[0], np.cumsum(sizes)[:-1]]), sizes)
    return {v: np.array_equal(d(f"expected_crc_{v}"), [r3.crc32(p, poly) for p in pieces])
            for v, poly in (("crc32", r3.CRC32_POLY), ("crc32c", r3.CRC32C_POLY))}


# ------------------------------------------------------------------ 24 resize, crop, normalize
IMAGES_PER_CHUNK = 64


@intrinsic
def fmaf(typingctx, a, b, c):
    """llvm.fma.f32: a * b + c rounded once (the GPU's __fmaf_rn, k_media fma_exact; ref_wave2.fma32)."""
    def codegen(context, builder, signature, args):
        fnty = ir.FunctionType(ir.FloatType(), [ir.FloatType()] * 3)
        return builder.call(cgutils.get_or_insert_function(builder.module, fnty, "llvm.fma.f32"), args)
    return types.float32(types.float32, types.float32, types.float32), codegen


@njit(nogil=True)
def _gradient_images(dirs, noise, img):
    """Per image and channel the linear gradient dx * x / (w - 1) + dy * y / (h - 1) stretched to 0..255, plus
    the noise, rounded half to even and clipped: the native runner's images, with a direction vector instead of
    cos / sin of an angle (no libm in the generated bytes)."""
    n, h, w, _ = img.shape
    for i in range(n):
        for c in range(3):
            dx, dy = dirs[i, c, 0], dirs[i, c, 1]
            lo, hi = np.inf, -np.inf
            for y in range(h):
                for x in range(w):
                    t = dx * (x / (w - 1)) + dy * (y / (h - 1))
                    lo, hi = min(lo, t), max(hi, t)
            span = hi - lo
            for y in range(h):
                for x in range(w):
                    t = dx * (x / (w - 1)) + dy * (y / (h - 1))
                    v = 255.0 * ((t - lo) / span if span > 0.0 else 0.0) + noise[i, y, x, c]
                    img[i, y, x, c] = np.uint8(min(max(np.rint(v), 0.0), 255.0))


@njit(nogil=True)
def _resize_normalize(img, xi0, xi1, qx, yi0, yi1, qy, cy0, cx0, inv_std, shift, resized, normalized):
    """k_media resize_bilinear (x pass on rows y0 and y1, then the y pass, fmaf each) and crop_normalize."""
    n, oh, ow, _ = resized.shape
    ch, cw = normalized.shape[2], normalized.shape[3]
    for i in range(n):
        for oy in range(oh):
            y0, y1, fy = yi0[oy], yi1[oy], qy[oy]
            for ox in range(ow):
                x0, x1, fx = xi0[ox], xi1[ox], qx[ox]
                for c in range(3):
                    a0, b0 = np.float32(img[i, y0, x0, c]), np.float32(img[i, y0, x1, c])
                    a1, b1 = np.float32(img[i, y1, x0, c]), np.float32(img[i, y1, x1, c])
                    r0, r1 = fmaf(b0 - a0, fx, a0), fmaf(b1 - a1, fx, a1)
                    v = np.rint(fmaf(r1 - r0, fy, r0))
                    resized[i, oy, ox, c] = np.uint8(min(max(v, np.float32(0.0)), np.float32(255.0)))
        for c in range(3):
            for y in range(ch):
                for x in range(cw):
                    normalized[i, c, y, x] = fmaf(np.float32(resized[i, cy0 + y, cx0 + x, c]), inv_std[c], shift[c])


def config_24():
    return json.loads((BENCH / "24_dali_resize_normalize/config.json").read_text())


def size_24(tier):
    cfg = config_24()
    (oh, ow), (ch, cw) = cfg["resize"], cfg["crop"]
    # storage: an h x w x 3 uint8 image; GPU: its resized image (uint8) and its normalized crop (3 float32 planes)
    return fit(tier, cfg["height"] * cfg["width"] * 3, gpu_per_unit=oh * ow * 3 + 3 * ch * cw * 4)


@case("24_dali_resize_normalize", plan=lambda tier: {
    "images": size_24(tier)[0], "storage_bytes": size_24(tier)[0] * config_24()["height"] * config_24()["width"] * 3,
    "note": size_24(tier)[1]})
def dali_resize(out: Out, tier):
    """The fixture's shapes (128 x 160 -> 96 x 96 -> 80 x 80 center crop) with more images."""
    import ref_wave2 as rw
    name = "24_dali_resize_normalize"
    cfg = config_24()
    h, w, (oh, ow), (ch, cw) = cfg["height"], cfg["width"], cfg["resize"], cfg["crop"]
    n, note = size_24(tier)
    cy0, cx0 = (oh - ch) // 2, (ow - cw) // 2
    fixture = json.loads((DERIVED / name / "export.lock.json").read_text())
    assert (cy0, cx0) == (int(fixture["crop_y0"]), int(fixture["crop_x0"]))
    xi0, xi1, qx = rw._linear_coords(ow, w)  # the source columns, rows and weights of every output pixel
    yi0, yi1, qy = rw._linear_coords(oh, h)
    inv_std, shift = rw.dali_norm_params(cfg["mean"], cfg["std"])
    with writer(out.der_memmap("images", (n, h, w, 3), np.uint8)) as wi, \
            writer(out.der_memmap("expected_resized", (n, oh, ow, 3), np.uint8)) as wr, \
            writer(out.der_memmap("expected_normalized", (n, 3, ch, cw), np.float32)) as wn:
        def work(item):
            i, (a, b) = item
            rng = chunk_rng(name, tier, 0, i)
            dirs, noise = rng.uniform(-1.0, 1.0, (b - a, 3, 2)), rng.uniform(-20.0, 20.0, (b - a, h, w, 3))
            img = np.empty((b - a, h, w, 3), np.uint8)
            _gradient_images(dirs, noise, img)
            res, nrm = np.empty((b - a, oh, ow, 3), np.uint8), np.empty((b - a, 3, ch, cw), np.float32)
            _resize_normalize(img, xi0, xi1, qx, yi0, yi1, qy, cy0, cx0, inv_std, shift, res, nrm)
            wi.rows(a, img), wr.rows(a, res), wn.rows(a, nrm)
        pool_map(work, list(enumerate(chunks(n, IMAGES_PER_CHUNK))))
    out.lock({"crop_y0": cy0, "crop_x0": cx0, "images": n,
              "images_generator": "per image and channel a linear gradient (direction uniform in [-1, 1]^2) "
                                  "stretched to 0..255, plus uniform noise in [-20, 20], rounded half to even, clipped",
              "oracle": "k_media resize_bilinear + crop_normalize with fmaf (llvm.fma.f32), equal to "
                        "ref_wave2.resize_normalize"})
    return {"images": n, "storage_bytes": n * h * w * 3, "note": note}


@test("24_dali_resize_normalize")
def check_24(root, tier):
    import ref_wave2 as rw
    d = lambda n: np.asarray(_ld(root, tier, "24_dali_resize_normalize", n + ".npy"))  # noqa: E731
    cfg = config_24()
    meta = json.loads((root / tier / "derived/24_dali_resize_normalize/export.lock.json").read_text())
    (oh, ow), (ch, cw) = cfg["resize"], cfg["crop"]
    inv_std, shift = rw.dali_norm_params(cfg["mean"], cfg["std"])
    resized, normalized = rw.resize_normalize(d("images"), oh, ow, ch, cw, meta["crop_y0"], meta["crop_x0"],
                                              inv_std, shift)
    return {"resized": np.array_equal(d("expected_resized"), resized),
            "normalized": np.array_equal(d("expected_normalized").view(np.uint32), normalized.view(np.uint32))}
