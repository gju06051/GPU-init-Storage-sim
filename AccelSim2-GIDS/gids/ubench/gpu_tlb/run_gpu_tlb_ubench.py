#!/usr/bin/env python3
"""Run the GPU TLB microbenchmarks on one real GPU and summarise them.

Answers, for the GPU it runs on, the open questions of
docs/address_translation/hw_profile.md section 4 (method and a recorded run:
docs/address_translation/hw_ubench.md):

* L1 TLB reach and page size (l1alias), and which SMs share an L1 TLB
  (l1share);
* how many pages one page walk installs, and in which levels (subfill,
  l3fill);
* whether kernel launches flush the TLBs (flush), and which SMs share each
  level (flush with kernel 2 on every SM).

All latencies are SM cycles. "+N" values are extra cycles over an L1 TLB hit
of the same line on the same SM.

Usage: run_gpu_tlb_ubench.py --gpu 5 --out results.json [--md summary.md]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = HERE / "gpu_tlb_ubench"
LINE = re.compile(r"^UBENCH (.*)$")


def run(gpu: int, *args: str, timeout: int = 1800) -> list[dict]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    out = subprocess.run([str(BIN), *args], env=env, capture_output=True, text=True,
                         timeout=timeout)
    if out.returncode:
        sys.exit(f"{' '.join(args)} failed ({out.returncode}): {out.stderr.strip()}")
    rows = []
    for line in out.stdout.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        row = {}
        for kv in re.findall(r'(\w+)=("[^"]*"|\S+)', m.group(1)):
            k, v = kv
            v = v.strip('"')
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
            row[k] = v
        rows.append(row)
    return rows


def only(rows, **match):
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


LEVELS = (5.0, 40.0, 250.0)  # GA102 (RTX 3090); --levels for other GPUs


def level(extra: float) -> str:
    """Level that served a translation, from its extra cycles over an L1 hit."""
    if extra < LEVELS[0]:
        return "L1"
    if extra < LEVELS[1]:
        return "GPC"
    if extra < LEVELS[2]:
        return "L3"
    return "walk"


def environment(gpu: int) -> dict:
    q = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=name,driver_version,"
                        "clocks.max.sm,clocks.max.mem,pci.bus_id", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    nvcc_bin = os.environ.get("NVCC", "/usr/local/cuda-12.3/bin/nvcc")
    try:
        nvcc = subprocess.run([nvcc_bin, "--version"], capture_output=True,
                              text=True).stdout.strip().splitlines()[-1]
    except (OSError, IndexError):
        nvcc = f"unknown ({nvcc_bin})"
    return {"nvidia_smi": q, "nvcc": nvcc,
            "binary_sha256": hashlib.sha256(BIN.read_bytes()).hexdigest(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S %z")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, required=True, help="CUDA device index (nvidia-smi)")
    ap.add_argument("--out", type=Path, required=True, help="results JSON")
    ap.add_argument("--md", type=Path, help="markdown summary")
    ap.add_argument("--share-sms", default="0,1,10,41,81",
                    help="SMs whose L1 TLB partner is searched (l1share)")
    ap.add_argument("--l3-sms", default="0,1,14,2,8,12",
                    help="SMs of kernel 2 in l3fill (default: GA102's TPC partner, GPC and other GPCs of SM 0)")
    ap.add_argument("--levels", default="5,40,250",
                    help="extra cycles separating L1/GPC/L3/walk (default GA102's; the A100's GPC step is ~+33)")
    ap.add_argument("--reach2m", action="store_true",
                    help="also run reach2m: TLB capacity per level at 2 MiB pages (VA aliases of one page)")
    args = ap.parse_args(argv)
    global LEVELS
    LEVELS = tuple(float(x) for x in args.levels.split(","))
    if not BIN.exists():
        sys.exit(f"build {BIN} first (make -C {HERE})")
    busy = subprocess.run(["nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if busy:
        sys.exit(f"GPU {args.gpu} runs other processes ({busy}); pick an idle GPU")

    res: dict = {"env": environment(args.gpu)}
    head = run(args.gpu, "l1alias", "--reps", "1", "--rounds", "10")[0]
    res["device"] = head
    sms = int(head["sms"])

    # ---- L1 TLB reach and page size: same physical lines, 1 vs N virtual pages
    rows = run(args.gpu, "l1alias", "--reps", "5")
    reach = []
    for n in sorted({r["lines"] for r in only(rows, test="l1alias")}):
        one = only(rows, test="l1alias", lines=n, layout="one")[0]["cycles_per_access"]
        spread = only(rows, test="l1alias", lines=n, layout="spread")[0]["cycles_per_access"]
        reach.append({"pages": n, "one_page": one, "n_pages": spread, "extra": round(spread - one, 1)})
    fits = [r["pages"] for r in reach if r["extra"] < 2]
    miss = [r["extra"] for r in reach if r["extra"] >= 2]
    ghz = [r["sm_ghz"] for r in only(rows, test="l1alias") if r.get("sm_ghz")]
    res["sm_ghz"] = statistics.median(ghz) if ghz else None
    res["l1_reach"] = {"rows": reach, "entries": max(fits) if fits else None,
                       "miss_penalty": statistics.median(miss) if miss else None,
                       "two_mib_pages": all(r["extra"] >= 2 for r in reach if r["pages"] > 16)}

    # ---- L1 TLB sharing: which SM slows a 12-page chase on SM A down
    share = []
    for a in (int(x) for x in args.share_sms.split(",")):
        rows = run(args.gpu, "l1share", "--sm", str(a), "--reps", "3")
        alone = only(rows, test="l1share", sm_b="none")[0]["cycles_per_access"]
        pairs = [r for r in only(rows, test="l1share") if r["sm_b"] != "none"]
        slow = [r for r in pairs if r["cycles_per_access"] - alone > 5]
        rest = [r["cycles_per_access"] - alone for r in pairs if r not in slow]
        share.append({"sm_a": a, "alone": alone,
                      "partners": [{"sm": r["sm_b"], "extra": round(r["cycles_per_access"] - alone, 1)}
                                   for r in slow],
                      "others_extra_max": round(max(rest), 1) if rest else None,
                      "all_placed": all(r["placed_b"] == r["sm_b"] for r in pairs)})
    res["l1_share"] = share

    # ---- pages installed by one walk
    sub = {}
    for order in ("fwd", "mid"):
        rows = only(run(args.gpu, "subfill", "--order", order, "--reps", "7"), test="subfill")
        first = {r["access"][7:]: r["median"] for r in rows if r["access"].startswith("first_")}
        second = {r["access"][8:]: r["median"] for r in rows if r["access"].startswith("second_")}
        walk = only(rows, access="walkref_r1p0")[0]["median"]
        pages = [{"page": p, "first": first[p], "second": second[p],
                  "extra": first[p] - second[p]} for p in first]
        sub[order] = {"walked_first": pages[0]["page"], "walk_ref": walk,
                      "first_walk": pages[0]["first"], "pages": pages,
                      "others_level": sorted({level(x["extra"]) for x in pages[1:]})}
    res["subfill"] = sub
    l3 = []
    for b in (int(x) for x in args.l3_sms.split(",")):
        rows = only(run(args.gpu, "l3fill", "--sm", "0", "--sm2", str(b), "--reps", "7"),
                    test="l3fill")
        get = {r["access"]: r["median"] for r in rows}
        extra = get["first_p5"] - get["hitref_p5"]
        l3.append({"sm_1": rows[0]["sm_1"], "sm_2": rows[0]["sm_2"], "extra": extra,
                   "level": level(extra), "walk_extra": get["walkref_r1p0"] - get["hitref_p5"]})
    res["l3fill"] = l3

    # ---- flushes between launches
    flush = []
    for gap in ("inkernel", "none", "sync", "sleep10", "sleep100", "sleep1000", "malloc",
                "vmmmap", "vmmunmap"):
        reps = "10" if gap == "sleep1000" else "25"
        rows = only(run(args.gpu, "flush", "--gap", gap, "--sm", "0", "--reps", reps),
                    test="flush")
        get = {r["access"]: r["median"] for r in rows if "access" in r}
        walked = [r for r in rows if "again_walked" in r]
        flush.append({"gap": gap, "reps": int(reps),
                      "again_extra": get["again_p0"] - get["hitref_p0"],
                      "walk_extra": get["walkref_r1p0"] - get["hitref_p0"],
                      "walked": walked[0]["again_walked"] if walked else None})
    res["flush"] = flush

    # ---- kernel 2 on every SM: the level still holding kernel 1's translation
    sweep = []
    for b in range(sms):
        rows = only(run(args.gpu, "flush", "--gap", "sync", "--sm", "0", "--sm2", str(b),
                        "--reps", "5"), test="flush")
        get = {r["access"]: r["median"] for r in rows if "access" in r}
        extra = get["again_p0"] - get["hitref_p0"]
        sweep.append({"sm_2": b, "placed": rows[-1]["sm_2"], "extra": extra, "level": level(extra),
                      "walk_extra": get["walkref_r1p0"] - get["hitref_p0"]})
    res["sweep"] = sweep
    res["sharing_of_sm0"] = {lv: [s["sm_2"] for s in sweep if s["level"] == lv]
                             for lv in ("L1", "GPC", "L3", "walk")}
    res["levels"] = list(LEVELS)

    # ---- TLB capacity per level at 2 MiB pages (one page per 32 MiB range)
    if args.reach2m:
        rows = only(run(args.gpu, "reach2m", "--sm", "0", "--reps", "3", timeout=7200), test="reach2m")
        pts = []
        for n in sorted({r["ranges"] for r in rows}):
            one = only(rows, ranges=n, layout="one")[0]["cycles_per_access"]
            spread = only(rows, ranges=n, layout="spread")[0]["cycles_per_access"]
            pts.append({"ranges": n, "one_page": one, "n_ranges": spread, "extra": round(spread - one, 1)})
        res["reach2m"] = pts

    args.out.write_text(json.dumps(res, indent=1) + "\n")
    if args.md:
        args.md.write_text(markdown(res))
    print(markdown(res))
    return 0


def markdown(res: dict) -> str:
    o = [f"GPU: {res['env']['nvidia_smi']}; {res['env']['nvcc']}; "
         f"binary sha256 {res['env']['binary_sha256'][:16]}...; {res['env']['date']}; "
         f"SM clock during the reach test {res['sm_ghz']:.3f} GHz", ""]
    r = res["l1_reach"]
    o += [f"**L1 TLB reach:** {r['entries']} pages; a miss costs {r['miss_penalty']} cycles; "
          f"2 MiB pages: {r['two_mib_pages']}", "",
          "| pages | 1 virtual page | N virtual pages | extra |", "| ---: | ---: | ---: | ---: |"]
    o += [f"| {x['pages']} | {x['one_page']} | {x['n_pages']} | {x['extra']:+.1f} |" for x in r["rows"]]
    o += ["", "**L1 TLB sharing:**", "", "| SM A | alone | partners (+cycles) | others, max extra |",
          "| ---: | ---: | --- | ---: |"]
    for s in res["l1_share"]:
        p = ", ".join(f"SM {x['sm']} ({x['extra']:+.1f})" for x in s["partners"])
        o.append(f"| {s['sm_a']} | {s['alone']} | {p} | {s['others_extra_max']:+.1f} |")
    for order, s in res["subfill"].items():
        o += ["", f"**One walk, order {order}:** page {s['walked_first']} walks "
              f"({s['first_walk']:.0f} cycles; walk reference {s['walk_ref']:.0f}); "
              f"the other pages' first touch: {', '.join(s['others_level'])}", "",
              "| page | first touch | second touch | extra |", "| ---: | ---: | ---: | ---: |"]
        o += [f"| {x['page']} | {x['first']:.0f} | {x['second']:.0f} | {x['extra']:+.0f} |"
              for x in s["pages"]]
    o += ["", "**Range fill seen from other SMs** (kernel 1 walks page 0 on SM 0; kernel 2 "
          "touches page 5):", "", "| SM 2 | extra | level | walk, extra |", "| ---: | ---: | --- | ---: |"]
    o += [f"| {x['sm_2']} | {x['extra']:+.0f} | {x['level']} | {x['walk_extra']:+.0f} |"
          for x in res["l3fill"]]
    o += ["", "**Launch flush** (kernel 1 and 2 on SM 0):", "",
          "| gap | kernel 2's first access, extra | walk, extra | reps that walked |",
          "| --- | ---: | ---: | ---: |"]
    o += [f"| {x['gap']} | {x['again_extra']:+.0f} | {x['walk_extra']:+.0f} | "
          f"{x['walked'] if x['walked'] is not None else '-'}/{x['reps']} |" for x in res["flush"]]
    sh = res["sharing_of_sm0"]
    o += ["", f"**Kernel 2 on every SM** (gap sync): level holding kernel 1's translation "
          f"(levels split at {res.get('levels')} extra cycles)", ""]
    o += [f"- {lv}: {len(v)} SMs {v if len(v) <= 16 else ''}" for lv, v in sh.items()]
    if res.get("reach2m"):
        o += ["", "**TLB capacity at 2 MiB pages** (one page per 32 MiB range; extra cycles per access over the "
              "same lines through one page):", "", "| ranges | one page | N ranges | extra |", "| ---: | ---: | ---: | ---: |"]
        o += [f"| {x['ranges']} | {x['one_page']} | {x['n_ranges']} | {x['extra']:+.1f} |" for x in res["reach2m"]]
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    sys.exit(main())
