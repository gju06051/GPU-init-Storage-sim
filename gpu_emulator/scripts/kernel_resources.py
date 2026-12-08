#!/usr/bin/env python3
"""Registers and stack of every kernel in a binary, per architecture.

    scripts/kernel_resources.py build/queue_bench
    scripts/kernel_resources.py OLD NEW [--match REGEX]   # compare two builds

A benchmark's own instrumentation can change what it measures through the
kernels' register allocation: more registers mean fewer resident CTAs, spills
mean local-memory traffic. Compare the build
before and after changing a kernel; the comparison exits 1 when any kernel's
registers or stack changed.
"""
import argparse
import re
import subprocess
import sys


def resources(binary):
    """{(arch, kernel): (registers, stack bytes)} from cuobjdump."""
    out = subprocess.run(["cuobjdump", "--dump-resource-usage", binary], capture_output=True, text=True,
                         check=True).stdout
    arch = fn = None
    res = {}
    for line in out.splitlines():
        m = re.search(r"arch = (sm_\d+)", line)
        if m:
            arch = m.group(1)
            continue
        m = re.search(r"Function (\S+):", line)
        if m:
            fn = m.group(1)
            continue
        m = re.search(r"REG:(\d+) STACK:(\d+)", line)
        if m and fn:
            res[(arch, demangle(fn))] = (int(m.group(1)), int(m.group(2)))
    return res


def demangle(name):
    """Kernel name without its parameters, return type or anonymous namespace
    (whose mangled form differs from build to build)."""
    try:
        out = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
    except OSError:
        return name
    out = out.replace("(anonymous namespace)::", "")
    if out.startswith("void "):
        out = out[len("void "):]
    return out.split("(")[0] or name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binaries", nargs="+", help="one binary, or two to compare")
    ap.add_argument("--match", default="", help="only kernels whose name matches this regex")
    args = ap.parse_args()
    if len(args.binaries) > 2:
        sys.exit("give one or two binaries")
    tables = [resources(b) for b in args.binaries]
    keys = sorted(set().union(*tables))
    changed = False
    for key in keys:
        if args.match and not re.search(args.match, key[1]):
            continue
        cells = [t.get(key) for t in tables]
        text = ["-" if c is None else f"{c[0]} reg, {c[1]} B stack" for c in cells]
        mark = ""
        if len(cells) == 2 and cells[0] != cells[1]:
            changed = True
            mark = "  <- changed"
        print(f"{key[0]}  {key[1][:60]:60s}  " + "  |  ".join(text) + mark)
    sys.exit(1 if changed else 0)


if __name__ == "__main__":
    main()
