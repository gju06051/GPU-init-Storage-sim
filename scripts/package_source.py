#!/usr/bin/env python3
"""Package a committed revision; local data, builds and private notes are excluded."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision", default="HEAD")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("output already exists: " + str(a.out))
    commit = subprocess.check_output(["git", "rev-parse", "--verify", a.revision + "^{commit}"], cwd=ROOT, text=True).strip()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "archive", "--format=tar.gz", "--prefix=GPU-init-Storage-sim/",
                    "--output=" + str(a.out.resolve()), commit], cwd=ROOT, check=True)
    print(f"Packaged {commit}: {a.out}")


if __name__ == "__main__":
    main()
