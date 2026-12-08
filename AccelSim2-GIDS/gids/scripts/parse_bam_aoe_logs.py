#!/usr/bin/env python3
"""Parse the BaM ASPLOS'23 artifact-evaluation logs into reference rows.

The logs under gids/calibration/artifact_logs/bam_asplosaoe/ are byte-identical
copies of https://github.com/ZaidQureshi/bam/tree/master/asplosaoe (the three
nvm_block_bench logs are also vendored under third_party/bam/asplosaoe/). Each log
is one BaM benchmark invocation on the artifact machine: the command line, the
page-cache statistics BaM prints (`#READ IOs`, `#Accesses`, `#Misses`, `#Hits`,
`CLSize`), and per-iteration elapsed times / throughputs.

Two hosts appear in the logs, identified by the GPU PCI id BaM prints:
`0000:6E:00.0` carries the Intel Optane SSD (`-S 1` / `--ssd=1` or the
block/array `_intel` logs, plus nvm_cache_bench and nvm_pattern_bench), and
`0000:BA:00.0` the Samsung 980 Pro SSDs. The GPU model is not printed; the
BaM paper's platform is an NVIDIA A100, which the calibration assumes.

Usage:
    parse_bam_aoe_logs.py [--logs DIR] [--out FILE.json] [--markdown]

The JSON keeps every number as printed (strings for exact reproduction,
floats alongside) and records the upstream commit and each file's sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

GIDS = Path(__file__).resolve().parent.parent
DEFAULT_LOGS = GIDS / "calibration/artifact_logs/bam_asplosaoe"
UPSTREAM = "https://github.com/ZaidQureshi/bam/tree/{commit}/asplosaoe"

HOSTS = {"0000:6E:00.0": "optane_host", "0000:BA:00.0": "samsung_host"}
COMMAND_RE = re.compile(r"^(?:sudo )?\./bin/(?P<binary>nvm-[a-z-]+bench)\s+(?P<args>.*)$", re.M)
STATS_RE = re.compile(r"#READ IOs: (?P<read_ios>\d+)\s+#Accesses:(?P<accesses>\d+)\s+#Misses:(?P<misses>\d+)\s+"
                      r"Miss Rate:(?P<miss_rate>[0-9.e+-]+|inf|nan)\s+#Hits: (?P<hits>\d+)\s+Hit Rate:(?P<hit_rate>[0-9.e+-]+|inf|nan)"
                      r"\s+CLSize:(?P<clsize>\d+)")
ELAPSED_RE = re.compile(r"(?:Itr:(?P<itr>\d+) type: (?P<type>\d+) )?Elapsed Time: (?P<elapsed_us>[0-9.e+-]+)\s+Number of (?:Read )?Ops: "
                        r"(?P<ops>\d+)\s+Data Size \(bytes\): (?P<bytes>\d+)\s*(?:Read )?Ops/sec: (?P<ops_per_sec>[0-9.e+-]+)\s+"
                        r"Effective Bandwidth\(GB/S\): (?P<gb_per_s>[0-9.e+-]+)")
PATTERN_RE = re.compile(r"P:(?P<p>\d+) Impl: (?P<impl>\d+)\s+SSD: (?P<ssd>\d+)\s+n_warps:(?P<n_warps>\d+)\s+n_pages_per_warp: (?P<ppw>\d+)\s+"
                        r"n_elems_per_page:(?P<epp>\d+)\s+ios: (?P<ios>\d+)\s+IOPs: (?P<iops>[0-9.e+-]+|inf)\s+data:(?P<bytes>\d+)\s+"
                        r"bandwidth: (?P<gbps>[0-9.e+-]+|inf) GBps")
CACHE_ID_RE = re.compile(r"ID:(?P<id>\d+)\s+type:(?P<type>\d+)\s+n_warps:(?P<n_warps>\d+)\s+n_pages_per_warp: (?P<ppw>\d+)\s+"
                         r"n_elems_per_page:(?P<epp>\d+)\s+ios: (?P<ios>\d+)\s+IOPs: (?P<iops>[0-9.e+-]+)\s+data:(?P<bytes>\d+)\s+"
                         r"bandwidth: (?P<gbps>[0-9.e+-]+) GBps\s+time: (?P<time_us>[0-9.e+-]+)")
BFS_RUN_RE = re.compile(r"run\s+(?P<run>\d+): src\s+(?P<src>\d+), iteration\s+(?P<iterations>\d+), time (?P<ms>[0-9.]+) ms")
GRAPH_RE = re.compile(r"Vertex: (?P<vertices>\d+), Edge: (?P<edges>\d+)")
CC_RE = re.compile(r"(?:total cc iterations: (?P<iters>\d+))|(?:total components: (?P<components>\d+))|"
                   r"(?:run\s+(?P<run>\d+): .*?time (?P<ms>[0-9.]+) ms)")
PCI_RE = re.compile(r"(?:^|GPUID: )(0000:[0-9A-F]{2}:00\.0)\s*$", re.M)
QPS_RE = re.compile(r"SQs: (\d+)\s+CQs: (\d+)\s+n_qps: (\d+)")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args_list(text: str) -> dict[str, str]:
    """BaM's getopt_long line: --key=value, --key value, -k value, -S 1 …"""
    tokens = shlex.split(text.replace("$((1024*1024*128))", "134217728").replace("$((1024*1024))", "1048576")
                         .replace("$((8*1024*1024*1024))", "8589934592"))
    options: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--"):
            key, separator, value = token[2:].partition("=")
            if not separator:
                value = tokens[index + 1] if index + 1 < len(tokens) and not tokens[index + 1].startswith("-") else "true"
                index += 0 if value == "true" else 1
            options[key] = value
        elif token.startswith("-") and len(token) == 2:
            value = tokens[index + 1] if index + 1 < len(tokens) and not tokens[index + 1].startswith("-") else "true"
            options[token[1:]] = value
            index += 0 if value == "true" else 1
        index += 1
    return options


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    command = COMMAND_RE.search(text)
    record: dict = {"file": path.name, "sha256": sha256(path), "bytes": len(text.encode())}
    if not command:
        record["binary"] = None
        return record
    record["binary"] = command.group("binary")
    record["command"] = command.group(0).strip()
    record["options"] = parse_args_list(command.group("args"))
    pci = PCI_RE.findall(text)
    record["gpu_pci_ids"] = sorted(set(pci))
    record["host"] = HOSTS.get(pci[0], "unknown") if pci else "unknown"
    qps = QPS_RE.findall(text)
    record["controllers"] = [{"sqs": int(a), "cqs": int(b), "n_qps": int(c)} for a, b, c in qps]
    record["page_cache_stats"] = [{k: (int(v) if v.isdigit() else v) for k, v in m.groupdict().items()}
                                  for m in STATS_RE.finditer(text)]
    record["elapsed"] = [{k: (int(v) if v is not None and v.isdigit() else v) for k, v in m.groupdict().items()}
                         for m in ELAPSED_RE.finditer(text)]
    record["pattern_rows"] = [m.groupdict() for m in PATTERN_RE.finditer(text)]
    record["cache_rows"] = [m.groupdict() for m in CACHE_ID_RE.finditer(text)]
    record["bfs_runs"] = [m.groupdict() for m in BFS_RUN_RE.finditer(text)]
    graph = GRAPH_RE.search(text)
    record["graph"] = {k: int(v) for k, v in graph.groupdict().items()} if graph else None
    if record["binary"] == "nvm-cc-bench":
        record["cc_lines"] = [{k: v for k, v in m.groupdict().items() if v is not None} for m in CC_RE.finditer(text)]
    return record


def reproducibility(record: dict) -> dict:
    """What the bam_compat shim can run of this row, and at what scale."""
    binary = record.get("binary")
    if binary == "nvm-block-bench":
        return {"shim": "blocked", "why": "raw NVMe queue API (read_data/write_data); GIDS maps it to direct-IO mode, "
                                          "already compared through the standalone envelope and the scaling smokes"}
    if binary in ("nvm-bfs-bench", "nvm-cc-bench"):
        return {"shim": "runs_but_dataset_missing", "why": "MOLIERE_2016 / GAP-kron .bel datasets are not obtainable; "
                                                            "the log's per-run times and access counts are recorded only"}
    if binary == "nvm-array-bench":
        threads = int(record["options"].get("threads", "0"))
        return {"shim": "runs", "scale": "full" if threads <= 2**20 else "reduced", "threads": threads,
                "why": "unmodified array benchmark through the shim; the 128M-thread Samsung rows need a reduced "
                       "thread count (throughput comparison), the 1M-thread Optane rows fit a full-scale run"}
    if binary == "nvm-cache-bench":
        return {"shim": "runs", "scale": "reduced", "threads": int(record["options"].get("t", "0")),
                "why": "Itr1 (all hits) anchors the hit-path control cost; the 1M-thread run is reduced with the "
                       "resident-wave structure kept (64 threads per CTA, __launch_bounds__(64,32))"}
    if binary == "nvm-pattern-bench":
        return {"shim": "runs", "scale": "reduced", "threads": int(record["options"].get("threads", "0")),
                "why": "P1..P10 (all hits, warp-per-page impl_type 3) anchor the hit path; P0 (all misses) anchors "
                       "the miss path against Optane 4 KiB; the GAP-kron payload is replaced by a synthetic .dst "
                       "(contents do not affect timing)"}
    return {"shim": "unknown", "why": "unrecognised binary"}


def markdown(rows: list[dict]) -> str:
    lines = ["| log | binary | host | key options | stats (READ IOs / accesses / misses / hits) | elapsed us | ops/s |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if not r.get("binary"):
            continue
        opts = r["options"]
        keys = [k for k in ("threads", "t", "page_size", "P", "pages", "p", "n_ctrls", "k", "num_queues", "q",
                            "queue_depth", "d", "impl_type", "memalloc", "random", "reqs") if k in opts]
        opt_text = " ".join(f"{k}={opts[k]}" for k in keys)
        stats = r["page_cache_stats"][-1] if r["page_cache_stats"] else {}
        stat_text = (f"{stats.get('read_ios')} / {stats.get('accesses')} / {stats.get('misses')} / {stats.get('hits')}"
                     if stats else "")
        elapsed = r["elapsed"][-1] if r["elapsed"] else {}
        lines.append(f"| {r['file']} | {r['binary']} | {r['host']} | {opt_text} | {stat_text} | "
                     f"{elapsed.get('elapsed_us', '')} | {elapsed.get('ops_per_sec', '')} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args(argv)
    commit_file = args.logs / "UPSTREAM_COMMIT.txt"
    commit = commit_file.read_text().strip() if commit_file.is_file() else "unknown"
    rows = [parse_log(path) for path in sorted(args.logs.glob("*.log"))]
    for row in rows:
        row["reproducibility"] = reproducibility(row)
    document = {"schema_version": 1, "upstream": UPSTREAM.format(commit=commit), "upstream_commit": commit,
                "gpu_model_assumption": "NVIDIA A100 (the BaM paper's platform; the logs print only PCI ids)",
                "hosts": HOSTS, "rows": rows}
    if args.out:
        args.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    if args.markdown or not args.out:
        print(markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
