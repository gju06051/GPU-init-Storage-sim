"""Per kernel of a cuobjdump -sass listing (plain or .gz): the memory instructions inside its largest loop (a backward
branch and its target).  usage: sass_loops.py [listing=../gpu2/local_probe.sass.gz]"""
import collections, gzip, re, sys
from pathlib import Path
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "gpu2/local_probe.sass.gz"
txt = gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text()
for part in re.split(r"(?=\t\tFunction : )", txt):
    m = re.match(r"\t\tFunction : (\S+)", part)
    if not m: continue
    ins = [(int(x.group(1), 16), " ".join(x.group(2).split())) for l in part.splitlines()
           for x in [re.match(r"\s*/\*([0-9a-f]{4,6})\*/\s+(.*?);\s*/\*", l)] if x]
    loops = [(int(b.group(1), 16), a) for a, t in ins for b in [re.search(r"\bBRA (0x[0-9a-f]+)", t)] if b and int(b.group(1), 16) < a]
    if not loops: continue
    lo, hi = max(loops, key=lambda x: x[1] - x[0])
    ops = collections.Counter(); n = 0
    for a, t in ins:
        if lo <= a <= hi:
            n += 1; op = t.split()[1] if t.startswith("@") else t.split()[0]
            if op.split(".")[0] in ("LDL", "STL", "LD", "LDG", "ST", "STG", "ATOM", "ATOMG", "CCTL", "MEMBAR", "YIELD"): ops[op] += 1
    tag = re.search(r"local_passILi(\d+)ELi(\d+)ELi(\d+)E", m.group(1))
    name = f"kind {tag.group(1)} acq {tag.group(2)} lanes {tag.group(3):>2}" if tag else m.group(1)[:48]
    print(f"{name:28s} loop of {n:3d} instructions: {dict(ops)}")
