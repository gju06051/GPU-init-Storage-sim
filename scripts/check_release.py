#!/usr/bin/env python3
"""Offline source-distribution checks; no GPU or full simulation campaign."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ("README.md", "LICENSE.md", "THIRD_PARTY_NOTICES.md", "CONTRIBUTING.md",
          "docs/README.md", "docs/getting-started/README.md", "docs/architecture/README.md",
          "docs/validation/README.md", "docs/archive/README.md", "artifacts/README.md",
          "third_party/README.md", "benchmarks/README.md", "gpu_emulator/README.md",
          "docs/architecture/io_model.md", "docs/architecture/gpu_io_software.md",
          "docs/validation/device_code_baseline_20261022.md", "docs/validation/launch_latency_20261026.md",
          "docs/validation/core_probes_20261027.md", "docs/validation/group_fence_20261102.md",
          "docs/validation/atomic_units_20261103.md",
          "docs/readme_calibration.md", "docs/timing_model.md", "docs/programming_api.md",
          "docs/gids_code_map.md", "docs/bam_device_code_20261011.md",
          "benchmarks/PORTING.md", "benchmarks/bam/README.md", "AccelSim2-GIDS/gids/README.md",
          "AccelSim2-GIDS/gids/docs/README.md", "AccelSim2-GIDS/gids/configs/CONFIG_MATRIX.md")


def static_checks():
    failures = []
    manifest = json.loads((ROOT / "artifacts/data_manifest.json").read_text())
    evidence = {r["path"] for r in manifest["files"]}
    for doc in PUBLIC:
        source = ROOT / doc
        text = re.sub(r"```.*?```", "", source.read_text(), flags=re.S)
        for url in re.findall(r"\]\(([^\s)]+)\)", text):
            path = urllib.parse.unquote(url.split("#", 1)[0])
            if not path or re.match(r"[a-zA-Z][\w+.-]*:", path):
                continue
            target = (source.parent / path).resolve()
            if not target.is_relative_to(ROOT):
                failures.append(f"{doc}: link leaves source tree: {url}")
                continue
            name = target.relative_to(ROOT).as_posix()
            if not target.exists() and name not in evidence and not any(e.startswith(name + "/") for e in evidence):
                failures.append(f"{doc}: missing link: {url}")
    for row in (ROOT / "third_party/bam.SHA256").read_text().splitlines():
        digest, name = row.split("  ", 1)
        path = ROOT / "third_party/bam" / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            failures.append("vendored BaM changed: " + name)
    # Enumerate tracked paths in a checkout; archives contain only packaged paths.
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    paths = [ROOT / p.decode() for p in result.stdout.split(b"\0") if p] if result.returncode == 0 else ROOT.rglob("*")
    for path in paths:
        if path.is_symlink() and (not path.exists() or not path.resolve().is_relative_to(ROOT)):
            failures.append("broken or external symlink: " + str(path.relative_to(ROOT)))
    if failures:
        raise SystemExit("\n".join(failures))
    print("PASS: public file links, BaM source hashes and packaged symlinks", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--static-only", action="store_true", help="check links, vendor and bundled evidence without pytest/matplotlib")
    a = p.parse_args()
    static_checks()
    commands = [[sys.executable, "scripts/fetch_artifacts.py", "--check", "--bundled"]]
    if not a.static_only:
        commands += [[sys.executable, "docs/scripts/render_figures.py", "--check"],
                     [sys.executable, "docs/scripts/render_readme_comparison.py", "--check"],
                     [sys.executable, "-m", "pytest", "docs/scripts", "gpu_emulator/tests", "scripts/tests",
                      "-q", "-p", "no:cacheprovider"]]
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
