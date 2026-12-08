#!/usr/bin/env python3
"""How far ahead ptxas issues loads: per function of a `cuobjdump -sass` listing, the most loads (and the 32-bit
registers their results take) issued and not yet read by a later instruction, within straight code (a branch, a
barrier or a warp synchronization ends the count). The simulator's -gpgpu_ptx_hoist_regs is that register count.

  cuobjdump -sass workloads_sm80.cubin > workloads_sm80.sass
  python3 a100/sass_load_window.py workloads_sm80.sass [--match SUBSTRING ...]

A load is LDG, LD, LDS, LDL or a returning ATOM/ATOMG/ATOMS (RED returns nothing); its result registers are its
first operand and, for .64 / .128, the next one or three. An instruction reads a register when the register appears
among its sources (every operand of a store, the operands after the first of anything else).
"""
import argparse
import collections
import re

LOAD = re.compile(r"^(LDG|LD|LDS|LDL|ATOMG|ATOM|ATOMS)\b")
STORE = re.compile(r"^(STG|ST|STS|STL|RED)\b")
END = re.compile(r"^(BRA|BRX|JMP|EXIT|RET|CALL|BAR|BSYNC|BSSY|WARPSYNC|YIELD)\b")


def functions(path):
    funcs, name, body = {}, None, []
    for line in open(path):
        m = re.search(r"Function : (\S+)", line)
        if m:
            if name:
                funcs[name] = body
            name, body = m.group(1), []
            continue
        m = re.match(r"\s+/\*[0-9a-f]{4}\*/\s+(.*?)\s*;?\s*/\*", line)
        if m and name:
            body.append(m.group(1))
    if name:
        funcs[name] = body
    return funcs


def window(body):
    """(most loads pending, most result registers pending)."""
    pending = {}  # register -> (load number, its registers)
    most_loads = most_words = 0
    n = 0
    for ins in body:
        ins = re.sub(r"^@!?U?P\w+\s+", "", ins)
        op, _, rest = ins.partition(" ")
        ops = [o.strip() for o in rest.rstrip(" ;").split(",")] if rest else []
        srcs = ops if STORE.match(op) else ops[1:]
        read = {pending[r][0] for s in srcs for r in re.findall(r"\bR\d+\b", s) if r in pending}
        for r in [r for r, v in pending.items() if v[0] in read]:
            del pending[r]
        if END.match(op):
            pending.clear()
        if LOAD.match(op) and ops and re.match(r"R\d+$", ops[0]):
            width = 4 if ".128" in op else 2 if ".64" in op else 1
            n += 1
            base = int(ops[0][1:])
            for i in range(width):
                pending[f"R{base + i}"] = (n, width)
        loads = {v[0]: v[1] for v in pending.values()}
        most_loads = max(most_loads, len(loads))
        most_words = max(most_words, sum(loads.values()))
    return most_loads, most_words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sass")
    ap.add_argument("--match", nargs="*", default=[], help="only functions whose name contains one of these")
    a = ap.parse_args()
    loads_hist, words_hist = collections.Counter(), collections.Counter()
    for name, body in functions(a.sass).items():
        if a.match and not any(m in name for m in a.match):
            continue
        loads, words = window(body)
        loads_hist[loads] += 1
        words_hist[words] += 1
        print(f"{loads:3d} loads {words:3d} registers  {name}")
    print("functions by most loads pending:", sorted(loads_hist.items()))
    print("functions by most result registers pending:", sorted(words_hist.items()))


if __name__ == "__main__":
    main()
