#!/usr/bin/env python3
"""Fetch immutable upstream commits without changing the parent repository."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def main():
    rows = []
    for spec in json.loads((ROOT / "sources.json").read_text())["sources"]:
        dest = ROOT / "upstream" / spec["name"]
        if dest.exists():
            if git(dest, "rev-parse", "HEAD") != spec["commit"]:
                raise RuntimeError(f"Refusing to replace different source at {dest}")
            if git(dest, "status", "--porcelain"):
                raise RuntimeError(f"Source has local changes: {dest}")
        else:
            staging = dest.with_name(dest.name + ".partial")
            if staging.exists():
                raise RuntimeError(f"Inspect unfinished download before retrying: {staging}")
            staging.mkdir(parents=True)
            git(staging, "init", "--quiet")
            git(staging, "remote", "add", "origin", spec["repository"])
            git(staging, "fetch", "--depth=1", "--filter=blob:none", "origin", spec["commit"])
            if spec.get("sparse_paths"):
                git(staging, "sparse-checkout", "init", "--cone")
                git(staging, "sparse-checkout", "set", *spec["sparse_paths"])
            git(staging, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            if git(staging, "rev-parse", "HEAD") != spec["commit"]:
                raise RuntimeError(f"Commit mismatch for {spec['name']}")
            staging.rename(dest)
        rows.append({**spec, "path": str(dest.relative_to(ROOT)), "verified_commit": git(dest, "rev-parse", "HEAD"),
                     "submodules_fetched": False, "fetched_at": datetime.now(timezone.utc).isoformat()})
        (ROOT / "sources.lock.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"READY {spec['name']} {spec['commit']}", flush=True)


if __name__ == "__main__":
    main()
