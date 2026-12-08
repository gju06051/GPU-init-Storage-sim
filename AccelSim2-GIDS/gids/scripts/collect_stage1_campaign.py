#!/usr/bin/env python3
"""Collect disjoint campaign shards without rewriting raw logs or provenance.

Collection is not acceptance. Incomplete and scaled rows remain incomplete
and scaled; the acceptance checker must be run separately. Symbolic links
preserve original content-addressed artifact locations for subsequent audits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from check_stage1_acceptance import read_csv
from run_stage1_ssd_scaling_matrix import write_csv


def collect(shards: list[Path], out: Path) -> dict:
    plans, results, links = [], [], {}
    for shard in shards:
        shard = shard.resolve()
        plan = read_csv(shard / "plan.csv")
        result = read_csv(shard / "aggregate_summary.csv")
        plan_ids = {row["row_id"] for row in plan}
        result_ids = {row["row_id"] for row in result}
        if len(plan_ids) != len(plan) or len(result_ids) != len(result):
            raise ValueError(f"duplicate rows within {shard}")
        if not result_ids <= plan_ids:
            raise ValueError(f"results outside the plan in {shard}")
        for row in plan:
            row_id = row["row_id"]
            if not row_id or Path(row_id).name != row_id or row_id in {".", ".."}:
                raise ValueError(f"invalid row ID: {row_id}")
            if row_id in links:
                raise ValueError(f"overlapping shards: {row_id}")
            links[row_id] = shard / "rows" / row_id
        plans.extend(plan)
        results.extend(result)
    out = out.resolve()
    row_root = out / "rows"
    # Validate every existing target before changing any link or report.
    # Metadata must belong to this collection. Following an existing output
    # symlink here could otherwise overwrite a shard's original log or CSV.
    for path in (out / "plan.csv", out / "aggregate_summary.csv", out / "collection.json"):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"refusing to replace indirect or non-file collection metadata: {path}")
    if row_root.is_symlink():
        raise ValueError(f"refusing to write through a linked collection row directory: {row_root}")
    for row_id, target in links.items():
        link = row_root / row_id
        if link.exists() or link.is_symlink():
            if not link.is_symlink() or link.resolve() != target.resolve():
                raise ValueError(f"refusing to replace existing evidence: {link}")
    if (out / "plan.csv").exists():
        old_ids = {row["row_id"] for row in read_csv(out / "plan.csv")}
        if not old_ids <= set(links):
            raise ValueError("refusing to silently remove previously collected rows")
    row_root.mkdir(parents=True, exist_ok=True)
    for row_id, target in links.items():
        link = row_root / row_id
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
    write_csv(out / "plan.csv", sorted(plans, key=lambda row: row["row_id"]))
    write_csv(out / "aggregate_summary.csv", sorted(results, key=lambda row: row["row_id"]))
    report = {"status": "COLLECTED_NOT_ACCEPTED", "planned_rows": len(plans),
              "result_rows": len(results), "shards": [str(path.resolve()) for path in shards],
              "policy": "Original raw evidence and provenance are linked, never re-labeled as current or full-size."}
    (out / "collection.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = collect(args.shards, args.out_dir)
    except (AssertionError, OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"COLLECTED_NOT_ACCEPTED: {report['result_rows']}/{report['planned_rows']} rows; {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
