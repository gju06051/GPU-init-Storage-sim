"""Slot-search attempts: time per attempt of one lane against the number of lanes of its warp searching at the same
time (time-averaged over its own search). GPU 2 diagnostic runs vs the simulator's diagnostic run."""
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[4])
import csv, collections, statistics as st, sys

def load(run, scale=1.0):
    T = {}
    for r in csv.DictReader(open(f"{run}/slot_times.csv")):
        if float(r["slot_exit"]) > 0:
            T[int(r["tid"])] = (float(r["slot_enter"]) * scale, float(r["slot_exit"]) * scale)
    A = {int(r["tid"]): r for r in csv.DictReader(open(f"{run}/slot_reasons.csv"))}
    return T, A

def overlap(a0, a1, b0, b1): return max(0.0, min(a1, b1) - max(a0, b0))
names = ["1", "2", "3-4", "5-8", "9-16", "17-24", "25+"]
def kb(k): return 0 if k < 1.5 else 1 if k < 2.5 else 2 if k < 4.5 else 3 if k < 8.5 else 4 if k < 16.5 else 5 if k < 24.5 else 6

def table(label, runs):
    per, rate, lk = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for run, scale in runs:
        T, A = load(run, scale)
        byw = collections.defaultdict(list)
        for tid, v in T.items(): byw[tid // 32].append((tid, v))
        for tid, (a0, a1) in T.items():
            n = int(A[tid]["attempts"])
            if n < 5 or a1 <= a0: continue
            k = sum(overlap(a0, a1, b0, b1) for t2, (b0, b1) in byw[tid // 32]) / (a1 - a0)     # includes itself
            per[kb(k)].append((a1 - a0) / n / 1000)
            rate[kb(k)].append(k / ((a1 - a0) / n / 1000))       # attempts per us of the whole warp, if all alike
            lk[kb(k)].append(int(A[tid]["locked"]) / n)
    print(f"--- {label}  (searching lanes in the warp, itself included: {' | '.join(names)})")
    print("  owners            : " + " ".join(f"{len(per[k]):7d}" for k in range(7)))
    print("  us per attempt    : " + " ".join(f"{st.mean(per[k]):7.2f}" if per[k] else "      -" for k in range(7)))
    print("  warp attempts / us: " + " ".join(f"{st.mean(rate[k]):7.2f}" if rate[k] else "      -" for k in range(7)))
    print("  share 'slot locked': " + " ".join(f"{st.mean(lk[k]):7.2f}" if lk[k] else "      -" for k in range(7)))

HW = ROOT + "/AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/hw/runs/4"
SIM = ROOT + "/AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/sim"
for ssds in ("1", "4"):
    table(f"GPU2 ssd{ssds} (reps 02 05 08)", [(f"{HW}/{ssds}/{r}", 1.0) for r in ("02", "05", "08")])
    table(f"sim base ssd{ssds}", [(f"{SIM}/base/{ssds}", 1.0)])
