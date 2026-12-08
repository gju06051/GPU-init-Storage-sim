#!/usr/bin/env python3
"""Map the executed BaM kernels from the frozen A100 campaign to request trace points.

The original PTX is not recompiled. Source locations come from the instruction-identical
line-info module. The kernel set is taken from the corresponding effective archived run.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from ptx_lineinfo_map import Mapper

BASE = Path(__file__).resolve().parents[1] / "results" / "bam_hw_20261122"
PROGRAMS = (
    "array",
    "bfs",
    "cc",
    "sssp",
    "sssp_float",
    "pagerank",
    "cache",
    "pattern",
    "reduction",
    "scan",
    "vectoradd",
)
# Payloads of operator[] are lvalue loads/stores in main.cu; simple global
# register-indirect operations at these checked source sites consume the result.
PTR_SITES = {
    "cache": {106},
    "pattern": {256},
    "reduction": {177, 182},
    "scan": {157, 162},
    "vectoradd": {178, 179},
}
# Number of static access sites in the launched kernel, including alternate
# branches selected by CLI options. Compare against the emitted machine sites.
READS = {
    "array": 0,
    "cache": 2,
    "pattern": 1,
    "reduction": 2,
    "scan": 2,
    "vectoradd": 2,
    "bfs": 1,
    "cc": 1,
    "sssp": 2,
    "sssp_float": 2,
    "pagerank": 1,
}


# .loc source line and instruction pattern in the staged page_cache.h.
# Some source expressions generate more than one instruction. The first
# read_data argument is cache.n_blocks_per_page; unrelated operand loads at
# that source line must not open a second I/O window.
CACHE_SITES = {
    1135: ("lookup", r"atom\.add\.acquire\."),
    1146: ("fill_owner", r"ld\.u64 %rd\d+, \[%rd\d+\];$"),
    1164: ("io_begin", r"ld\.u64 %rd\d+, \[%rd\d+\+328\];$"),
    1166: ("io_done", r"ld\.u64 %rd\d+, \[%rd\d+(?:\+\d+)?\];$"),
    1176: ("publish", r"atom\.xor\.release\."),
    1193: ("hit", r"ld\.u32 "),
    1217: ("fill_wait", r"nanosleep\."),
    1222: ("wait_lookup", r"ld\.acquire\."),
    1569: ("payload", r"ld\.(?:u32|u64|f32) "),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(program, base, lineinfo):
    effective = (
        base / "diagnostics/sssp_float_fixed" if program == "sssp_float" else base
    )
    record = json.loads(
        (effective / "4k-1ssd/fixture" / program / "record.json").read_text()
    )
    lineinfo = lineinfo or effective / "lineinfo"
    kernels = {name for item in record["kernels"] for name in item["kernel"].split()}
    binary = next(
        p for p in lineinfo.glob(f"{program}.*.sm_90.ptx") if ".entry " in p.read_text()
    )
    twin = lineinfo / f"{program}.twin.main.ptx"
    mapper = Mapper([(binary, twin)])
    if mapper.mismatches()[binary.name]:
        raise ValueError(
            f"{program}: lineinfo twin instructions disagree with the executable"
        )
    saved_ptx = effective / "4k-1ssd/fixture" / program / binary.name
    if digest(saved_ptx) != digest(binary):
        raise ValueError(
            f"{program}: lineinfo original differs from the archived runtime PTX"
        )
    points = []
    for func, instructions in mapper.sim[binary.name].funcs.items():
        if func not in kernels or "array_d_t" not in func:
            continue
        sequence = []
        for line, op, _ in instructions:
            _, _, source, ln, ancestors = mapper.resolve_chain(binary.name, line)
            caller = [(Path(f).name, n) for _, f, n in ancestors if f]
            sequence.append((line, op, Path(source or "").name, ln, caller))
        points.extend(map_kernel(program, sequence))
    census = Counter(label for _, label in points)
    if census["payload"] != READS[program] or census["request"] + census[
        "request_ptr"
    ] != READS[program] + (program == "array"):
        raise ValueError(f"{program}: unaccounted read sites, found {census}")
    if (
        census["payload_store"] != int(program == "vectoradd")
        or census["request_store"] != census["payload_store"]
    ):
        raise ValueError(f"{program}: unaccounted store sites: {census}")
    # These anchors occur exactly once per static instantiation of acquire_page.
    if not (
        census["lookup"]
        == census["fill_owner"]
        == census["io_begin"]
        == census["io_done"]
        == census["publish"]
        == census["hit"]
        == census["fill_wait"]
        == census["wait_lookup"]
    ):
        raise ValueError(f"{program}: inconsistent acquire_page anchors: {census}")
    # Each acquire copy contains a primary and secondary read plus two
    # possible dirty-write branches (replicated or single-device).
    if (
        census["sq_store"] != 4 * census["lookup"]
        or census["evict_begin"] != census["evict_done"]
        or census["evict_begin"] != 2 * census["lookup"]
    ):
        raise ValueError(f"{program}: missing or duplicated NVMe markers: {census}")
    points = sorted(set(points))
    if program == "array" and census["metadata_return"] != 1:
        raise ValueError("Expected one surviving cache slot reassembly for array")
    map_text = "ptx_file\tptx_line\tevent\n" + "".join(
        f"{binary.name}\t{line}\t{event}\n" for line, event in points
    )
    return map_text, dict(
        workload=program,
        status="ready",
        endpoint=("metadata_return" if program == "array" else "payload_ready"),
        reason="The unused payload load was optimized out. The reconstructed slot register marks metadata return."
        if program == "array"
        else "",
        workload_sha256=record["workload_sha256"],
        ptx_file=binary.name,
        ptx_sha256=digest(binary),
        twin_sha256=digest(twin),
        runtime_kernels=sorted(kernels),
        events=dict(Counter(e for _, e in points)),
        scope="GPU demand load register-ready; application stores and standalone flush have separate endpoints",
    )


def map_kernel(program, insts):
    points = []
    bounds = []
    ptr_acquire = []
    for i, (line, op, src, ln, calls) in enumerate(insts):
        event = None
        if src == "nvm_util.h" and "%laneid" in op and calls:
            if calls[0] == ("page_cache.h", 1545):
                event = "request"
            elif calls[0] == ("page_cache.h", 1477):
                ptr_acquire.append(line)
        if src == "page_cache.h":
            if (
                program == "array"
                and ln == 1368
                and re.fullmatch(r"mov\.b64 %rd\d+, \{%r\d+,%r\d+\};", op)
            ):
                event = "metadata_return"
            if (
                ln == 479
                and op.startswith("setp.")
                and (i == 0 or insts[i - 1][2:4] != (src, ln))
            ):
                bounds.append(line)
            if ln in CACHE_SITES:
                label, opcode = CACHE_SITES[ln]
                if re.match(opcode, op):
                    event = label
        if src == "nvm_parallel_queue.h":
            if (
                ln == 41
                and op.startswith("atom.add.relaxed.")
                and ("page_cache.h", 2070) in calls
            ):
                event = "evict_begin"
            if (
                ln == 56
                and op.startswith("st.release.")
                and ("page_cache.h", 2097) in calls
            ):
                event = "evict_done"
            if ln == 254 and re.match(r"st\.[\w.]+\s+\[%rd\d+\],", op):
                event = "sq_store"
        if src == "main.cu" and ln in PTR_SITES.get(program, ()):
            if re.fullmatch(r"ld\.u64 %rd\d+, \[%rd\d+\];", op):
                event = "payload"
            elif (
                program == "vectoradd"
                and ln == 179
                and re.fullmatch(r"st\.u64 \[%rd\d+\], %rd\d+;", op)
            ):
                event = "payload_store"
        if event:
            points.append((line, event))
    if program in ("reduction", "scan") and ptr_acquire:
        # The first pointer is statically empty: nvcc removes its bounds
        # test, and enters acquire_page directly. Second access retains it.
        bounds.append(min(ptr_acquire))
    for n in sorted(bounds):
        label = (
            "request_store"
            if program == "vectoradd" and n == max(bounds)
            else "request_ptr"
        )
        points.append((n, label))
    return points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--program", required=True, choices=PROGRAMS)
    p.add_argument("--archive", type=Path, default=BASE)
    p.add_argument("--lineinfo", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    content, meta = build(a.program, a.archive, a.lineinfo)
    a.out.mkdir(exist_ok=True, parents=True)
    for name, data in [
        ("warp_points.tsv", content),
        ("metadata.json", json.dumps(meta, indent=2) + "\n"),
    ]:
        tmp = a.out / (name + ".tmp")
        tmp.write_text(data)
        tmp.replace(a.out / name)


if __name__ == "__main__":
    main()
