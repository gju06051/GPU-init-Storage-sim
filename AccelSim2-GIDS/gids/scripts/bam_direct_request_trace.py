#!/usr/bin/env python3
"""Measure directly submitted NVMe commands in BaM programs that bypass the page cache."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from ptx_lineinfo_map import Mapper

RAW = ("block", "iodepth-block", "readwrite")
ENDPOINT = "sq_entry_store_to_cq_post"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_map(program, lineinfo, out):
    pairs = json.loads((lineinfo / "pairs.json").read_text())
    pairs = [
        (lineinfo / s, lineinfo / t)
        for s, t in pairs.items()
        if s.startswith(program + ".")
    ]
    mapper = Mapper(pairs)
    require(
        pairs and not any(mapper.mismatches().values()),
        f"Unmatched PTX twin for {program}",
    )
    sites = []
    header_lines = {}
    for module in mapper.sim.values():
        for instructions in module.funcs.values():
            for line, op, _ in instructions:
                if not re.match(r"st\.[\w.]+\s+\[%rd\d+\],", op):
                    continue
                _, _, source, lineno, _ = mapper.resolve_chain(module.path.name, line)
                if not source or Path(source).name != "nvm_parallel_queue.h":
                    continue
                if source not in header_lines:
                    header_lines[source] = Path(source).read_text().splitlines()
                if (
                    header_lines[source][lineno - 1].strip()
                    == "queue_loc[i] = cmd_[i];"
                ):
                    sites.append((module.path.name, line, "sq_store"))
    require(sites, f"No base SQ-entry store for {program}")
    out.mkdir(exist_ok=True, parents=True)
    (out / "warp_points.tsv").write_text(
        "ptx_file\tptx_line\tevent\n"
        + "".join(f"{m}\t{l}\t{e}\n" for m, l, e in sorted(sites))
    )
    (out / "map.json").write_text(
        json.dumps(
            dict(
                program=program,
                endpoint=ENDPOINT,
                points=len(sites),
                modules={
                    s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s, _ in pairs
                },
                page_cache="bypassed",
            ),
            indent=2,
        )
        + "\n"
    )


def read_trace(directory, name):
    path = directory / name
    if path.is_file() and not path.is_fifo():
        stream = path.open()
    else:
        stream = gzip.open(path.with_suffix(".tsv.gz"), "rt")
    with stream:
        yield from csv.DictReader(stream, delimiter="\t")


def analyze(args):
    trace, out = args.trace, args.out
    stores = defaultdict(list)
    for r in read_trace(trace, "warp_events.tsv"):
        require(r["event"] == "sq_store", "Unexpected raw trace event")
        lanes = {
            int(lane): int(addr, 0)
            for lane, addr in (s.split(":") for s in r["lane_addresses"].split(","))
        }
        require(
            sum(1 << i for i in lanes) == int(r["lane_mask"], 0),
            "Missing SQ store lane addresses",
        )
        for lane, addr in lanes.items():
            stores[addr].append(
                (int(r["cycle"]), r["kernel_uid"], r["sm"], r["dynamic_warp"], lane)
            )
    commands = defaultdict(list)
    keys = set()
    for r in read_trace(trace, "nvme.tsv"):
        key = tuple(int(r[k]) for k in ("controller", "qid", "sq_seq"))
        require(key not in keys, "Duplicate physical command")
        keys.add(key)
        commands[int(r["sqe_addr"])].append(
            (int(r["doorbell_cycle"]), key, int(r["post_cycle"]))
        )
    require(keys and commands.keys() == stores.keys(), "Physical SQ allocations differ")
    elapsed, stack, storage = [], 0, 0
    for addr, events in commands.items():
        writes = sorted(stores[addr])
        events.sort()
        require(len(writes) == len(events), f"Unmatched writes to SQ entry {addr:#x}")
        previous_publication = None
        for (issue, *_), (published, key, posted) in zip(writes, events):
            require(
                issue <= published <= posted,
                f"Invalid command visibility order at {key}",
            )
            require(
                previous_publication is None or previous_publication < issue,
                f"Ambiguous reuse of SQ entry {addr:#x} at {key}",
            )
            previous_publication = published
            stack += published - issue
            storage += posted - published
            elapsed.append(posted - issue)
    elapsed.sort()
    n = len(elapsed)
    row = dict(
        program=args.program,
        page_bytes=args.page_bytes,
        ssds=args.ssds,
        path="direct_nvme",
        endpoint=ENDPOINT,
        count=n,
        lane_count=n,
        mean_total_cycles=sum(elapsed) / n,
        mean_dram_cache_cycles=None,
        mean_gpu_io_stack_cycles=stack / n,
        mean_storage_wait_cycles=storage / n,
        p50_total_cycles=elapsed[math.ceil(0.5 * n) - 1],
        p95_total_cycles=elapsed[math.ceil(0.95 * n) - 1],
    )
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "path_summary.csv"
    with summary.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, row.keys())
        writer.writeheader()
        writer.writerow(row)
    summary.with_suffix(".tmp").replace(summary)
    summary = out / "request_latency.json"
    summary.with_suffix(".tmp").write_text(
        json.dumps(
            dict(
                program=args.program,
                page_bytes=args.page_bytes,
                ssds=args.ssds,
                status="validated",
                paths={"direct_nvme": row},
                coverage={
                    "physical_commands": n,
                    "sq_stores": n,
                    "matched_commands": n,
                    "demand_read_endpoint": "unavailable",
                    "cache_path": "bypassed",
                },
                notes="GPU-side time covers the tail of command submission from SQ entry word 0 until doorbell publication. Storage ends at CQ post.",
            ),
            indent=2,
        )
        + "\n"
    )
    summary.with_suffix(".tmp").replace(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="op", required=True)
    a = subs.add_parser("map")
    a.add_argument("--lineinfo", type=Path, required=True)
    b = subs.add_parser("analyze")
    b.add_argument("trace", type=Path)
    b.add_argument("--page-bytes", type=int, required=True)
    b.add_argument("--ssds", type=int, required=True)
    for sub in (a, b):
        sub.add_argument("--program", choices=RAW, required=True)
        sub.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.op == "map":
        make_map(args.program, args.lineinfo, args.out)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
