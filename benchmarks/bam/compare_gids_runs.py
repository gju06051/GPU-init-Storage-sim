#!/usr/bin/env python3
"""Compare two sets of GIDS stage results row by row (case, variant, mode).

BASE and NEW are each either a directory of slim <case>/gids/result.json files (for example
results/_snapshots/gids_current_bench_sim_5eca991) or a run label: every
results/<case>/gids/<stamp>_<label>/result.json. Per row: status, bit-exact verification,
simulator errors (the launcher's exit/drain/conservation gates), request/completion
conservation, the I/O counters (storage reads and write-backs, cache accesses, hits, misses,
transactions) and the cycle ratio NEW/BASE, whole run and per pass. Writes JSON and Markdown
next to --out.
"""
import argparse
import json
from pathlib import Path

import bundle

IO = ("gids_total_accesses", "gids_total_misses", "gids_total_storage_read_requests",
      "gids_total_storage_read_completions", "gids_total_storage_writeback_requests",
      "gids_total_storage_writeback_completions", "gids_total_transactions_completed")
# Hits are accesses that found their page resident; an access to a page still being filled
# waits instead (busy wait). The split moves with timing, so it is reported, not gated.
TIMING_SPLIT = "gids_total_hits"


def load(spec):
    path = Path(spec)
    files = (sorted(path.glob("*/gids/result.json")) if path.is_dir()
             else sorted(bundle.BENCH.glob(f"results/*/gids/*_{spec}/result.json")))
    rows, meta = {}, {}
    for f in files:
        record = json.loads(f.read_text())
        meta[record["case"]] = {"run_id": record.get("run_id"), "simulator": record.get("simulator_revision", "")[:7],
                                "binary": record.get("build", {}).get("binary_sha256", "")[:12],
                                "config": Path(record.get("options", {}).get("gpgpusim_config", "")).name}
        for r in record["rows"]:
            rows[(record["case"], r["variant"], r["mode"])] = r
    return rows, meta


def verified(r):
    checks = (r.get("verification") or {}).get("checks", {})
    flat = [v for p in checks.values() for v in (p.values() if isinstance(p, dict) else [p])]
    return bool(flat) and all(v is True for v in flat)


def num(r, key):
    try:
        return int((r.get("summary") or {}).get(key))
    except (TypeError, ValueError):
        return None


def ratio(a, b):
    return round(a / b, 4) if a and b else None


def compare(base, new):
    out = []
    for key in sorted(set(base) | set(new)):
        b, n = base.get(key), new.get(key)
        row = {"case": key[0], "variant": key[1], "mode": key[2],
               "base_status": b and b["status"], "new_status": n and n["status"]}
        if n:
            row["new_verified"] = verified(n)
            row["new_errors"] = n.get("simulator_errors") or []
            reads, done = num(n, "gids_total_storage_read_requests"), num(n, "gids_total_storage_read_completions")
            wb, wbd = (num(n, "gids_total_storage_writeback_requests"),
                       num(n, "gids_total_storage_writeback_completions"))
            row["new_conserved"] = reads == done and wb == wbd
        if b and n:
            row["io_equal"] = all(num(b, k) == num(n, k) for k in IO)
            row["io_diff"] = {k: [num(b, k), num(n, k)] for k in IO if num(b, k) != num(n, k)}
            row["hits"] = [num(b, TIMING_SPLIT), num(n, TIMING_SPLIT)]
            row["cycles"] = [num(b, "tot_sim_cycles"), num(n, "tot_sim_cycles")]
            row["cycle_ratio"] = ratio(num(n, "tot_sim_cycles"), num(b, "tot_sim_cycles"))
            bp, np_ = b.get("pass_cycles") or [], n.get("pass_cycles") or []
            row["pass_ratio"] = [ratio(x, y) for x, y in zip(np_, bp)] if len(bp) == len(np_) else None
            row["wall_s"] = [b.get("wall_s"), n.get("wall_s")]
        out.append(row)
    return out


def markdown(rows, base_meta, new_meta, base_name, new_name):
    lines = [f"# GIDS stage: {new_name} vs {base_name}", "",
             "I/O: cache accesses, misses, storage reads and write-backs (requests, completions), transactions. "
             "Hits are listed apart: an access to a page still being filled waits instead of hitting, so the split "
             "follows timing.", "",
             "| Case | Variant | Mode | Base | New | Bit-exact | Drain/gates | I/O equal | Hits base → new | Cycles new/base | Pass 0, 1 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- |"]
    for r in rows:
        gates = "ok" if r.get("new_status") and not r.get("new_errors") and r.get("new_conserved") else \
            ", ".join(r.get("new_errors", [])[:2]) or "-"
        lines.append(f"| {r['case'][:2]} | {r['variant']} | {r['mode']} | {r['base_status'] or '-'} | "
                     f"{r['new_status'] or '-'} | {'yes' if r.get('new_verified') else 'no'} | {gates} | "
                     f"{'yes' if r.get('io_equal') else ('no' if 'io_equal' in r else '-')} | "
                     f"{'%s → %s' % tuple(r['hits']) if r.get('hits') and r['hits'][0] != r['hits'][1] else 'same'} | "
                     f"{r.get('cycle_ratio') or '-'} | {r.get('pass_ratio') or '-'} |")
    lines += ["", "| Case | Base run (simulator, binary, config) | New run |", "| --- | --- | --- |"]
    for case in sorted(set(base_meta) | set(new_meta)):
        f = lambda m: (f"{m['run_id']} ({m['simulator']}, {m['binary']}, {m['config']})" if m else "-")
        lines.append(f"| {case} | {f(base_meta.get(case))} | {f(new_meta.get(case))} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--out", type=Path, required=True, help="output stem (writes .json and .md)")
    a = p.parse_args()
    base, base_meta = load(a.base)
    new, new_meta = load(a.new)
    rows = compare(base, new)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({"base": a.base, "new": a.new, "base_runs": base_meta,
                                                      "new_runs": new_meta, "rows": rows}, indent=2) + "\n")
    a.out.with_suffix(".md").write_text(markdown(rows, base_meta, new_meta, a.base, a.new))
    both = [r for r in rows if r["base_status"] and r["new_status"]]
    print(f"rows {len(rows)}: new PASS {sum(r['new_status'] == 'PASS' for r in rows)}, "
          f"bit-exact {sum(bool(r.get('new_verified')) for r in rows)}, "
          f"I/O equal {sum(bool(r.get('io_equal')) for r in both)}/{len(both)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
