"""A BaM row's plan: its BaM arguments, payload mode and SSD image (the
simulator's derive_ssd_image rule), the GPU (and host) memory it needs, and
whether it can run here."""
import os

from .inputs import EMOGI_HEADER, RW_PATTERN_BYTES, generated

GIB = 1 << 30
LONG = {  # short -> long, the flags this module needs to read
    "f": "input", "l": "loffset", "w": "woffset", "a": "input_a", "A": "aoffset", "b": "input_b", "B": "boffset",
    "o": "access_type", "p": "pages", "P": "page_size", "t": "threads", "M": "maxPCSize", "e": "num_elems",
    "s": "n_elems", "k": "n_ctrls", "q": "num_queues", "n": "reqs",
}
GRAPHS = ("bfs", "cc", "sssp", "sssp_float", "pagerank")
ARRAYS = ("pattern", "reduction", "scan", "vectoradd")
DATA_DEPENDENT = set(GRAPHS) | set(ARRAYS) | {"readwrite"}


def parse_args(bench, argv):
    """Long name -> value for BaM's getopt_long forms of the flags above."""
    vals, i = {}, 0
    graph_family = bench in GRAPHS or bench in ARRAYS
    while i < len(argv):
        a = argv[i]
        key = val = None
        if a.startswith("--"):
            key, eq, val = a[2:].partition("=")
            if not eq:
                val = argv[i + 1] if i + 1 < len(argv) else ""
                i += 1
        elif a.startswith("-") and len(a) >= 2:
            short = a[1]
            key = LONG.get(short, short)
            if graph_family and short == "p":
                key = "page_size"
            if graph_family and short == "P":
                key = "STRIDE"
            if graph_family and short == "s":
                key = "n_elems" if bench in ARRAYS else "src"
            if bench in ("cache", "array", "block", "iodepth-block", "readwrite") and short == "e":
                key = "num_blks" if bench in ("block", "iodepth-block", "readwrite") else "num_elems"
            val = a[2:] if len(a) > 2 else (argv[i + 1] if i + 1 < len(argv) else "")
            if len(a) == 2:
                i += 1
        vals[key] = val
        i += 1
    return vals


def with_arg(argv, flag, value):
    """ARGV with the value of FLAG (-f x, --input x or --input=x) replaced."""
    out, i = list(argv), 0
    while i < len(out):
        a = out[i]
        if a == flag and i + 1 < len(out):
            out[i + 1] = value
            return out
        if a.startswith(flag + "="):
            out[i] = f"{flag}={value}"
            return out
        i += 1
    raise KeyError(f"{flag} not in {argv}")


def num(v, default=0):
    return int(str(v), 0) if v not in (None, "") else default


def derive_image(bench, vals):
    """[(device offset, file or None, skip or zero-region bytes)]: the
    simulator's SSD image rule, plus writable regions for outputs."""
    segs = []
    pairs = {"bfs": [("input", "loffset")], "cc": [("input", "loffset")], "pagerank": [("input", "loffset")],
             "sssp": [("input", "loffset"), ("input", "woffset")],
             "sssp_float": [("input", "loffset"), ("input", "woffset")],
             "pattern": [("input_a", "aoffset")], "reduction": [("input_a", "aoffset")], "scan": [("input_a", "aoffset")],
             "vectoradd": [("input_a", "aoffset"), ("input_b", "boffset")]}.get(bench, [])
    defaults = {"woffset": 34359738368}
    for path_flag, off_flag in pairs:
        path = vals.get(path_flag)
        if not path:
            return None
        f = path + (".val" if off_flag == "woffset" else ".dst")
        segs.append((num(vals.get(off_flag), defaults.get(off_flag, 0)), f, EMOGI_HEADER))
    if bench == "vectoradd":  # array C at 720 GiB (the patched literal), n_elems words
        segs.append((720 * GIB, None, num(vals.get("n_elems"), 1048576) * 8 + 65536))
    if bench == "readwrite":
        path, read = vals.get("input"), num(vals.get("access_type")) == 0
        size = os.path.getsize(path) if path and os.path.exists(path) else RW_PATTERN_BYTES
        segs.append((num(vals.get("loffset")), path if read else None, 0 if read else size))
    return segs


def image_spec(segs):
    return ";".join(f"{off}={f}:{extra}" if f else f"{off}=zero:{extra}" for off, f, extra in segs)


def image_bytes(segs):
    total = 0
    for off, f, extra in segs or []:
        size = (os.path.getsize(f) - extra) if f and os.path.exists(f) else (extra if not f else 0)
        total += (size + 0xffff) & ~0xffff
    return total


def plan(row, backing="gpu"):
    """Payload mode, image, memory needs and missing inputs of a row. With
    backing=host the image lives in pinned host memory: it leaves the GPU
    estimate and becomes host_bytes."""
    bench, vals = row["bench"], parse_args(row["bench"], row["args"])
    segs, data = None, "pattern"
    if bench in DATA_DEPENDENT and not (row["group"] == "artifact" and bench == "pattern"):
        segs, data = derive_image(bench, vals), "copy"
    page_size = num(vals.get("page_size"), 4096)
    if bench in ("cache", "array", "block", "iodepth-block", "readwrite"):
        need = num(vals.get("pages"), 1024) * page_size * 1.05
    else:
        need = num(vals.get("maxPCSize"), 8 * GIB) * 1.05
    if bench == "cache":
        need += num(vals.get("num_elems"), 2147483648) * 8 // 4096 * 32
    elif bench == "array":
        need += num(vals.get("num_elems"), 2147483648) * 8 // page_size * 32
    if bench in ARRAYS:
        need += num(vals.get("n_elems"), 1048576) * 8 // page_size * 32 * (2 if bench == "vectoradd" else 1)
    if bench in GRAPHS:
        col, dst = vals.get("input", "") + ".col", vals.get("input", "") + ".dst"
        if os.path.exists(col):
            need += os.path.getsize(col) * 4
        if os.path.exists(dst):
            need += (os.path.getsize(dst) - EMOGI_HEADER) // page_size * 32
    # copy mode owns one independent image per controller.
    img = image_bytes(segs) * max(1, num(vals.get("n_ctrls"), 1)) if segs else 0
    need += (img if backing == "gpu" else 0) + (512 << 20)  # emulator, queues, CUDA context
    # Files BaM opens itself (graph offsets; the -a/-b inputs even with pattern
    # payload), besides the SSD image's.
    opened = [vals.get("input", "") + ".col"] if bench in GRAPHS else []
    if bench in ARRAYS:
        opened += [vals[k] + ".dst" for k in ("input_a", "input_b") if vals.get(k)]
    if bench == "readwrite" and vals.get("input"):
        opened.append(vals["input"])
    files = list(dict.fromkeys([f for _, f, _ in (segs or []) if f] + opened))
    absent = [f for f in files if not os.path.exists(f)]
    return {"data": data, "segs": segs, "need_bytes": int(need), "image_bytes": img,
            "host_bytes": img if backing == "host" else 0, "backing": backing, "vals": vals, "files": files,
            "missing": [f for f in absent if not generated(f)], "pending": [f for f in absent if generated(f)]}


def host_available():
    """MemAvailable of /proc/meminfo in bytes (None if unknown)."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) << 10
    except (OSError, ValueError, IndexError):
        pass
    return None


def infeasible(p, gpu_free, host_free):
    """Why a planned row cannot run here ('' if it can). None for unknown memory skips that check."""
    if p["missing"]:
        return f"missing input {p['missing']}"
    if gpu_free is not None and p["need_bytes"] > gpu_free:
        return (f"needs ~{p['need_bytes'] / GIB:.1f} GiB of GPU memory"
                + (f" ({p['image_bytes'] / GIB:.1f} GiB of it the SSD image; --backing host keeps it in host memory)"
                   if p["backing"] == "gpu" and p["image_bytes"] else "")
                + f", GPU has {gpu_free / GIB:.1f} GiB free")
    if p["host_bytes"] and host_free is not None and p["host_bytes"] > 0.9 * host_free:
        return (f"needs {p['host_bytes'] / GIB:.1f} GiB of pinned host memory for the SSD image, "
                f"{host_free / GIB:.1f} GiB available")
    return ""
