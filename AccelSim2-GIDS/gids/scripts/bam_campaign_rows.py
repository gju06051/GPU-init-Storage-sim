"""Expand the A100 campaign's original BaM workloads for one hardware setting."""
import json
from pathlib import Path


def render_bam_rows(plan_path: Path, *, page: int, ssds: int, queues: int,
                    qdepth: int, ssd_env: dict) -> list:
    plan = json.loads(plan_path.read_text())
    if str(page) not in plan["page_parameters"]:
        raise ValueError(f"{plan_path}: no original BaM fixture parameters for {page}-byte pages")
    params = dict(plan["page_parameters"][str(page)], page=page, ssds=ssds, queues=queues,
                  qdepth=qdepth, INPUTS="{INPUTS}", RUN_DIR="{RUN_DIR}")
    rows = []
    for row in plan["rows"]:
        argv = [token.format_map(params) for token in row["argv"]]
        env = {**plan["environment"], **row["env"], **ssd_env}
        rows.append((row["name"], row["program"], argv, env, row.get("prepare", [])))
    return rows
