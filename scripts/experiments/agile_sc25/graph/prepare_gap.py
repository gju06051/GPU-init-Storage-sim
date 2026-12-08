"""Prepare miniature GAP Uniform and Kronecker inputs for the Figure 11 experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

GAP_REV = "b5e3e19c2845f22fb338f4a4bc4b1ccee861d026"  # AGILE tools/gapbs gitlink


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gapbs", type=Path, required=True, help="pinned GAPBS checkout with built converter")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=int, default=7)
    ap.add_argument("--degree", type=int, default=8)
    args = ap.parse_args()
    source = args.gapbs.resolve()
    rev = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if rev != GAP_REV:
        ap.error(f"AGILE pins GAPBS at {GAP_REV}, found {rev}")
    if args.scale <= 0 or args.degree <= 0:
        ap.error("scale and degree must be positive")
    for name, option in (("uniform", "-u"), ("kronecker", "-g")):
        out = args.out.resolve() / name
        out.mkdir(parents=True, exist_ok=False)
        edges = out / "edges.el"
        cmd = [source / "converter", option, str(args.scale), "-k", str(args.degree), "-e", edges]
        subprocess.run(cmd, check=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        nodes = 1 << args.scale
        incoming = [[] for _ in range(nodes)]
        degrees = [0] * nodes
        for line in edges.read_text().splitlines():
            src, dst = map(int, line.split())
            incoming[dst].append(src)
            degrees[src] += 1
        offsets, cols = [0], []
        for row in incoming:
            cols.extend(sorted(row))
            offsets.append(len(cols))
        weights = [1.0 / degrees[src] for src in cols]
        hashes = {}
        for fname, fmt, values in (("rows.bin", "I", offsets), ("cols.bin", "I", cols),
                                   ("vals.bin", "f", weights)):
            data = struct.pack(f"<{len(values)}{fmt}", *values)
            (out / fname).write_bytes(data)
            hashes[fname] = hashlib.sha256(data).hexdigest()
        manifest = {"gapbs_commit": rev, "scale": args.scale, "degree_option": args.degree,
                    "generator": name, "seed": 27491095, "vertices": nodes, "arcs": len(cols),
                    "max_row_degree": max(map(len, incoming)), "input_sha256": hashes}
        (out / "input.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(name, nodes, len(cols))


if __name__ == "__main__":
    main()
