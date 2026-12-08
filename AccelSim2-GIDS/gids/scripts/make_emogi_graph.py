#!/usr/bin/env python3
"""Deterministic EMOGI-format graph inputs for the BaM graph benchmarks.

Generator (same algorithm as ``gids_bam_api_workloads.cu``, so the topology
hash matches that workload for equal seed/vertices/degree): a seeded
xorshift64 stream shuffles a ring inside each half of the vertex range,
guaranteeing exactly two connected components, then adds ``degree - 1``
random fanout edges per vertex inside the half. Edges are symmetrized, self
loops dropped, adjacency lists sorted and deduplicated into a CSR.

File layout, verified against ``third_party/bam/benchmarks/bfs/main.cu`` (and
sssp/cc/pagerank, which share the loader):

* ``<stem>.bel.col``: u64 ``vertex_count + 1`` (the loader reads this and
  does ``vertex_count--``), u64 element size (8), then ``vertex_count + 1``
  little-endian u64 CSR offsets.
* ``<stem>.bel.dst``: u64 ``edge_count``, u64 element size (8), then
  ``edge_count`` u64 destination vertex ids.
* ``<stem>.bel.val``: u64 ``edge_count``, u64 element size (4), then
  ``edge_count`` u32 (``--weights u32``, sssp) or f32 (``--weights f32``,
  sssp_float) weights; weights are symmetric per undirected edge and integral,
  so both encodings share one exact reference.

BaM's 4096-byte "padding" (``edge_size += 4096 - (edge_size & 0xFFF)``) is an
in-memory allocation size, not a file property: real EMOGI files carry
exactly header + payload, and BaM's UVM_DIRECT path checks that ``fread``
returns exactly ``edge_count + 2`` words, which a padded file would break.
Files are therefore unpadded by default; ``--pad`` appends BaM's rounding as
zero bytes for shims that upload whole pages.

The SSD image convention follows ``scripts/write_emogi_graph_nvme.sh``:
the payload after the 16-byte header is placed at the ``-l`` (``.dst``) and
``-w`` (``.val``) byte offsets, hence ``<offset>=<file>:16`` segments in
``GIDS_BAM_SSD_IMAGE``. ``--print-ssd-image-spec`` prints that string.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import heapq
import json
from pathlib import Path
import struct
import sys

HEADER_BYTES = 16
WORD_MASK = (1 << 64) - 1
DEFAULT_SEED_STATE = 0x9E3779B97F4A7C15
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
BFS_UNREACHABLE = 0xFFFFFFFF     # bfs/main.cu MYINFINITY (u32 label)
SSSP_UNREACHABLE_U32 = 0xFFFFFFFF  # sssp/main.cu memsets costs to 0xFF bytes
SSSP_UNREACHABLE_F32 = 1000000000.0  # sssp_float/main.cu initialises costs to 1e9f
PAGE_ROUNDING = 4096
WEIGHT_FORMATS = {"u32": ("<I", 4), "f32": ("<f", 4)}


def xorshift64(state: int) -> int:
    """``random_next`` from gids_bam_api_workloads.cu on a 64-bit word."""
    state ^= (state << 13) & WORD_MASK
    state ^= state >> 7
    state ^= (state << 17) & WORD_MASK
    return state


def fnv1a_word(hash_value: int, value: int) -> int:
    for byte in range(8):
        hash_value ^= (value >> (byte * 8)) & 255
        hash_value = (hash_value * FNV_PRIME) & WORD_MASK
    return hash_value


def fnv1a_words(values, hash_value: int = FNV_OFFSET) -> int:
    for value in values:
        hash_value = fnv1a_word(hash_value, int(value) & WORD_MASK)
    return hash_value


def make_graph(vertices: int, degree: int, seed: int) -> tuple[list[int], list[int], int]:
    """Return (rows, columns, topology_hash) exactly as the C++ ``make_graph``."""
    if vertices < 2:
        raise ValueError("vertices must be at least 2 (two nonempty components)")
    if degree < 1:
        raise ValueError("degree must be at least 1 (the ring edge)")
    adjacency: list[list[int]] = [[] for _ in range(vertices)]
    rng = seed if seed else DEFAULT_SEED_STATE
    split = vertices // 2
    for component in range(2):
        begin, end = (split, vertices) if component else (0, split)
        count = end - begin
        order = list(range(begin, end))
        for i in range(count - 1, 0, -1):
            rng = xorshift64(rng)
            j = rng % (i + 1)
            order[i], order[j] = order[j], order[i]
        for i in range(count):
            for fanout in range(degree):
                if fanout:
                    rng = xorshift64(rng)
                    target = rng % count
                else:
                    target = (i + 1) % count
                a, b = order[i], order[target]
                if a != b:
                    adjacency[a].append(b)
                    adjacency[b].append(a)
    rows = [0]
    columns: list[int] = []
    for neighbors in adjacency:
        unique = sorted(set(neighbors))
        columns.extend(unique)
        rows.append(len(columns))
    topology_hash = fnv1a_word(fnv1a_words(rows), vertices)
    for column in columns:
        topology_hash = fnv1a_word(topology_hash, column)
    return rows, columns, topology_hash


def edge_weight(source: int, destination: int, seed: int, max_weight: int) -> int:
    """Symmetric integral weight in [1, max_weight] derived from the unordered pair and seed."""
    low, high = min(source, destination), max(source, destination)
    mixed = fnv1a_words((seed, low, high))
    return 1 + mixed % max_weight


def make_weights(rows: list[int], columns: list[int], seed: int, max_weight: int) -> list[int]:
    if max_weight < 1:
        raise ValueError("max-weight must be at least 1")
    weights: list[int] = []
    for vertex in range(len(rows) - 1):
        for edge in range(rows[vertex], rows[vertex + 1]):
            weights.append(edge_weight(vertex, columns[edge], seed, max_weight))
    return weights


def bam_padded_size(payload_bytes: int) -> int:
    """``size + (4096 - (size & 0xFFF))``: always adds 1..4096 bytes, even when aligned."""
    return payload_bytes + (PAGE_ROUNDING - (payload_bytes & (PAGE_ROUNDING - 1)))


def encode_col(rows: list[int], pad: bool = False) -> bytes:
    payload = struct.pack(f"<{len(rows)}Q", *rows)
    data = struct.pack("<QQ", len(rows), 8) + payload
    return data + bytes(bam_padded_size(len(payload)) - len(payload)) if pad else data


def encode_dst(columns: list[int], pad: bool = False) -> bytes:
    payload = struct.pack(f"<{len(columns)}Q", *columns)
    data = struct.pack("<QQ", len(columns), 8) + payload
    return data + bytes(bam_padded_size(len(payload)) - len(payload)) if pad else data


def encode_val(weights: list[int], weight_format: str, pad: bool = False) -> bytes:
    code, size = WEIGHT_FORMATS[weight_format]
    if weight_format == "u32" and any(not 0 <= weight <= 0xFFFFFFFF for weight in weights):
        raise ValueError("u32 weights out of range")
    if weight_format == "f32" and any(weight >= (1 << 24) for weight in weights):
        raise ValueError("f32 weights must stay below 2**24 to remain exact")
    payload = b"".join(struct.pack(code, weight) for weight in weights)
    data = struct.pack("<QQ", len(weights), size) + payload
    return data + bytes(bam_padded_size(len(payload)) - len(payload)) if pad else data


def decode_header(data: bytes) -> tuple[int, int]:
    return struct.unpack("<QQ", data[:HEADER_BYTES])


def bfs_distances(rows: list[int], columns: list[int], source: int) -> list[int | None]:
    vertices = len(rows) - 1
    distances: list[int | None] = [None] * vertices
    distances[source] = 0
    queue = deque([source])
    while queue:
        vertex = queue.popleft()
        for edge in range(rows[vertex], rows[vertex + 1]):
            neighbor = columns[edge]
            if distances[neighbor] is None:
                distances[neighbor] = distances[vertex] + 1
                queue.append(neighbor)
    return distances


def cc_labels(rows: list[int], columns: list[int]) -> list[int]:
    """Minimum vertex id per component, the fixpoint of BaM cc's atomicMin label propagation."""
    vertices = len(rows) - 1
    labels = [-1] * vertices
    for root in range(vertices):
        if labels[root] != -1:
            continue
        labels[root] = root
        stack = [root]
        while stack:
            vertex = stack.pop()
            for edge in range(rows[vertex], rows[vertex + 1]):
                neighbor = columns[edge]
                if labels[neighbor] == -1:
                    labels[neighbor] = root
                    stack.append(neighbor)
    return labels


def sssp_distances(rows: list[int], columns: list[int], weights: list[int], source: int) -> list[int | None]:
    vertices = len(rows) - 1
    distances: list[int | None] = [None] * vertices
    distances[source] = 0
    heap = [(0, source)]
    while heap:
        distance, vertex = heapq.heappop(heap)
        if distance != distances[vertex]:
            continue
        for edge in range(rows[vertex], rows[vertex + 1]):
            neighbor, candidate = columns[edge], distance + weights[edge]
            if distances[neighbor] is None or candidate < distances[neighbor]:
                distances[neighbor] = candidate
                heapq.heappush(heap, (candidate, neighbor))
    return distances


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reference(rows: list[int], columns: list[int], weights: list[int], source: int, topology_hash: int,
              generator: dict[str, object], files: dict[str, dict[str, object]]) -> dict[str, object]:
    vertices = len(rows) - 1
    if not 0 <= source < vertices:
        raise ValueError("source out of range")
    bfs = bfs_distances(rows, columns, source)
    labels = cc_labels(rows, columns)
    sssp = sssp_distances(rows, columns, weights, source)
    encoded_bfs = [BFS_UNREACHABLE if value is None else value for value in bfs]
    encoded_sssp = [SSSP_UNREACHABLE_U32 if value is None else value for value in sssp]
    return {
        "schema_version": 1,
        "format": "emogi_bel",
        "generator": generator,
        "vertex_count": vertices,
        "edge_count": len(columns),
        "topology_hash": f"{topology_hash:016x}",
        "files": files,
        "bfs": {"source": source, "unreachable": BFS_UNREACHABLE, "distances": encoded_bfs,
                "reachable": sum(value is not None for value in bfs),
                "levels": max(value for value in bfs if value is not None),
                "hash": f"{fnv1a_words(encoded_bfs):016x}"},
        "cc": {"labels": labels, "component_count": len(set(labels)),
               "hash": f"{fnv1a_words(labels):016x}"},
        "sssp": {"source": source, "unreachable_u32": SSSP_UNREACHABLE_U32,
                 "unreachable_f32": SSSP_UNREACHABLE_F32,
                 "distances": encoded_sssp, "hash": f"{fnv1a_words(encoded_sssp):016x}"},
    }


def ssd_image_spec(stem: Path, dst_offset: int, val_offset: int | None = None, page_size: int = 4096,
                   dst_payload_bytes: int | None = None) -> str:
    """``GIDS_BAM_SSD_IMAGE`` for ``-l dst_offset [-w val_offset]`` with the 16-byte header skipped."""
    if page_size <= 0:
        raise ValueError("page size must be positive")
    for name, offset in (("dst", dst_offset), ("val", val_offset)):
        if offset is None:
            continue
        if offset < 0 or offset % page_size:
            raise ValueError(f"{name} offset {offset} must be a nonnegative multiple of the page size {page_size}: "
                             "BaM rounds the range start up to the next page")
    stem = stem.expanduser().resolve(strict=False)
    segments = [f"{dst_offset}={stem}.bel.dst:{HEADER_BYTES}"]
    if val_offset is not None:
        if dst_payload_bytes is not None and dst_offset <= val_offset < dst_offset + bam_padded_size(dst_payload_bytes):
            raise ValueError("val offset overlaps the padded dst payload; BaM would read weights as edges")
        if val_offset == dst_offset:
            raise ValueError("val and dst offsets coincide")
        segments.append(f"{val_offset}={stem}.bel.val:{HEADER_BYTES}")
    return ";".join(segments)


def write_graph(stem: Path, vertices: int, degree: int, seed: int, weight_format: str, source: int,
                max_weight: int, pad: bool) -> dict[str, object]:
    rows, columns, topology_hash = make_graph(vertices, degree, seed)
    weights = make_weights(rows, columns, seed, max_weight)
    encoded = {"col": encode_col(rows, pad), "dst": encode_dst(columns, pad),
               "val": encode_val(weights, weight_format, pad)}
    stem.parent.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}
    for suffix, data in encoded.items():
        path = stem.with_name(stem.name + f".bel.{suffix}")
        path.write_bytes(data)
        count, element_size = decode_header(data)
        files[suffix] = {"path": str(path.resolve()), "bytes": len(data), "header_count": count,
                         "header_element_size": element_size, "payload_bytes": count * element_size,
                         "sha256": sha256_hex(data)}
    generator = {"algorithm": "shuffled_ring_per_half_plus_fanout_symmetrized_dedup_sorted_csr",
                 "seed": seed, "vertices": vertices, "degree": degree, "weights": weight_format,
                 "max_weight": max_weight, "padded": pad, "bam_input_argument": str(stem.resolve()) + ".bel"}
    result = reference(rows, columns, weights, source, topology_hash, generator, files)
    reference_path = stem.with_name(stem.name + ".ref.json")
    reference_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["reference_path"] = str(reference_path.resolve())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True,
                        help="Output stem; writes <stem>.bel.col/.dst/.val and <stem>.ref.json (BaM: -f <stem>.bel)")
    parser.add_argument("--vertices", type=int, default=256)
    parser.add_argument("--degree", type=int, default=4, help="Fanout per vertex before symmetrization/dedup")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--weights", choices=sorted(WEIGHT_FORMATS), default="u32",
                        help="u32 for sssp (WeightT=uint32_t), f32 for sssp_float (WeightT=float)")
    parser.add_argument("--max-weight", type=int, default=255)
    parser.add_argument("--source", type=int, default=0, help="BFS/SSSP reference source vertex")
    parser.add_argument("--pad", action="store_true",
                        help="Append BaM's 4096-byte in-memory rounding as zero bytes after each payload")
    parser.add_argument("--print-ssd-image-spec", action="store_true",
                        help="Print GIDS_BAM_SSD_IMAGE for --dst-offset/--val-offset instead of writing files")
    parser.add_argument("--dst-offset", type=int, default=0, help="BaM -l/--loffset byte offset of the .dst payload")
    parser.add_argument("--val-offset", type=int, default=None, help="BaM -w/--woffset byte offset of the .val payload")
    parser.add_argument("--page-size", type=int, default=4096, help="BaM -p page size the offsets must align to")
    args = parser.parse_args(argv)
    try:
        if args.print_ssd_image_spec:
            dst_path = args.out.with_name(args.out.name + ".bel.dst")
            payload = None
            if dst_path.is_file():
                count, element_size = decode_header(dst_path.read_bytes()[:HEADER_BYTES])
                payload = count * element_size
            print(ssd_image_spec(args.out, args.dst_offset, args.val_offset, args.page_size, payload))
            return 0
        result = write_graph(args.out, args.vertices, args.degree, args.seed, args.weights, args.source,
                             args.max_weight, args.pad)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({key: result[key] for key in ("vertex_count", "edge_count", "topology_hash", "files",
                                                    "reference_path")}
                     | {"bam_input_argument": result["generator"]["bam_input_argument"],
                        "bfs_levels": result["bfs"]["levels"], "cc_components": result["cc"]["component_count"]},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
