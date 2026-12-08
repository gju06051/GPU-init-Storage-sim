"""Compare the same owner, physical-slot and NVMe markers in 4x BaM array runs."""
import csv
import gzip
import json
import os
import statistics as st
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[2]
R = ROOT / "AccelSim2-GIDS/gids/results" / DOC.name
SIZES = DOC.parent / "bam_array_sizes_20261124"
SEGMENTS = {
    "search": ("slot_enter", "slot_exit", "슬롯 탐색"),
    "prepare": ("slot_exit", "publication", "슬롯 확보 → SQ 도어벨"),
    "discover": ("publication", "primary_fetch", "SQ 도어벨 → 명령 fetch"),
    "service": ("primary_fetch", "primary_post", "명령 fetch → CQ 완료 게시"),
    "poll": ("primary_post", "primary_poll_return", "CQ 게시 → poll 반환"),
    "dequeue": ("primary_poll_return", "primary_dequeue_return", "poll 반환 → dequeue 반환"),
    "ordering": ("primary_dequeue_return", "enqueue_second_return", "dequeue 반환 → 순서 보장 처리 반환"),
    "mark_valid": ("enqueue_second_return", "valid", "순서 보장 처리 반환 → VALID"),
    "release": ("valid", "last_ref_sub", "VALID → 마지막 참조 해제"),
    "post_valid": ("primary_post", "valid", "CQ 게시 → VALID"),
    "held": ("slot_exit", "last_ref_sub", "슬롯 확보 → 마지막 참조 해제"),
}
COMPONENTS = ("prepare","discover","service","poll","dequeue","ordering","mark_valid","release")
LABELS = {**{k:v[2] for k,v in SEGMENTS.items()},
          "reuse":"마지막 참조 해제 → 같은 슬롯의 다음 확보",
          "db_width":"도어벨 계측 상·하한 폭"}
WARM = set(range(2, 11))
TRAIN = {2, 4, 6, 8, 10}
HOLDOUT = WARM - TRAIN


def csv_rows(path):
    if not path.exists():
        return []
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as src:
        return list(csv.DictReader(src))


def save_csv(name, rows):
    if not rows:
        return
    p = DOC / name
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def num(s):
    try:
        return int(s)
    except ValueError:
        return float(s)


def per_page(row):
    # Keep the 64-bit CUDA epoch integral; its float ULP can be larger than the MMIO bracket.
    origin = num(row["slot_exit"])
    columns = {v for bounds in SEGMENTS.values() for v in bounds[:2]} - {"publication"}
    t = {k:num(row[k])-origin for k in columns}
    lo = num(row["pub_pre"]) - origin
    hi = num(row["pub_post"]) - origin
    assert 0 <= lo <= hi
    t["publication"] = (lo + hi)/2
    out = {k:(t[b]-t[a])/1000 for k,(a,b,_) in SEGMENTS.items()}
    out["db_width"] = (hi-lo)/1000
    out["reuse"] = num(row["reuse_from_last_release_ns"])/1000 if row["reuse_from_last_release_ns"] else None
    assert abs(sum(out[k] for k in COMPONENTS) - out["held"]) < 1e-6
    return out


def contention(pages):
    """Return observed slot occupancy during searches and CQ predecessor-marker overlap."""
    slots=defaultdict(list)
    queues=defaultdict(list)
    for r in pages:
        slots[int(r["slot"])].append((num(r["slot_exit"]),num(r["last_ref_sub"])))
        queues[int(r["dev"]),int(r["qid"])].append(r)
    events=defaultdict(int)
    for intervals in slots.values():
        merged=[]
        for start,stop in sorted(intervals):
            if merged and start<=merged[-1][1]:
                merged[-1]=(merged[-1][0], max(merged[-1][1],stop))
            else:
                merged.append((start,stop))
        for start,stop in merged:
            events[start]+=1
            events[stop]-=1
    ticks=sorted(events)
    elapsed=[];counts=[];total=count=0
    for i,t in enumerate(ticks):
        if i and count==64:
            total+=t-ticks[i-1]
        elapsed.append(total)
        count+=events[t]
        assert 0<=count<=64
        counts.append(count)
    def full_time(t):
        i=bisect_right(ticks,t)-1
        if i<0:
            return 0
        return elapsed[i]+(t-ticks[i] if counts[i]==64 else 0)
    occupied=search=0
    for r in pages:
        if not int(r["initial_free"]):
            a,b=num(r["slot_enter"]),num(r["slot_exit"])
            occupied+=full_time(b)-full_time(a)
            search+=b-a
    waits=defaultdict(list)
    for holders in queues.values():
        prior=[]
        for r in sorted(holders,key=lambda r:int(r["ticket"])):
            a,b=num(r["primary_poll_return"]),num(r["primary_dequeue_return"])
            waits[any(finish>a for finish in prior)].append((b-a)/1000)
            prior.append(b)
    return dict(search_us=search/1000,full_held_search_us=occupied/1000,full_held_search_pct=100*occupied/search,
                prior_dequeue_overlap_pages=len(waits[True]),prior_dequeue_clear_pages=len(waits[False]),
                overlap_dequeue_p50_us=st.median(waits[True]) if waits[True] else None,
                clear_dequeue_p50_us=st.median(waits[False]) if waits[False] else None,
                overlap_dequeue_mean_us=st.mean(waits[True]) if waits[True] else None,
                clear_dequeue_mean_us=st.mean(waits[False]) if waits[False] else None)


def run_summary(pages, arm, n, rep, kept):
    assert len(pages) == len({int(x["page"]) for x in pages}) == 1024
    assert sum(int(x["initial_free"]) for x in pages) == 64
    assert {int(x["slot"]) for x in pages} == set(range(64))
    assert sum(bool(x["reuse_from_last_release_ns"]) for x in pages) == 960
    matrices=defaultdict(lambda:defaultdict(list))
    for row in pages:
        part = "free" if int(row["initial_free"]) else "replacement"
        for seg,duration in per_page(row).items():
            if duration is not None:
                matrices["all"][seg].append(duration)
                matrices[part][seg].append(duration)
    out=[]
    for cohort, metrics in matrices.items():
        for seg, xs in metrics.items():
            out.append(dict(arm=arm, ssds=n, rep=rep, kept=kept, cohort=cohort, segment=seg,
                            pages=len(xs), negative=sum(x<0 for x in xs), mean_us=st.mean(xs),
                            p50_us=st.median(xs), p90_us=st.quantiles(xs,n=10,method="inclusive")[8]))
    return out


def matching_diagnostics():
    arms=json.loads((R/"sim/arms.json").read_text())
    expected=arms["base"]["program_sha256"]
    return {name for name,spec in arms.items()
            if spec["diagnostic"] and spec["program_sha256"]==expected}


def page_runs():
    out, queue_stats, hw = [], [], defaultdict(list)
    def collect(pages,arm,n,rep,kept):
        out.extend(run_summary(pages,arm,n,rep,kept))
        queue_stats.append(dict(arm=arm,ssds=n,rep=rep,kept=kept,**contention(pages)))
    for r in csv_rows(DOC / "native/owners.csv.gz"):
        if r["stage"]=="measured":
            hw[int(r["ssds"]), int(r["rep"])].append(r)
    for (n,rep), pages in sorted(hw.items()):
        keep={x["kept"] for x in pages}
        assert len(keep)==1
        collect(pages,"gpu2",n,rep,keep.pop()=="1")
    comparable=matching_diagnostics()
    for p in sorted((R / "sim").glob("*/*/verified.json")):
        arm,n=p.parts[-3],p.parts[-2]
        if not n.isdigit() or arm not in comparable:
            continue
        f=p.parent/"pages.csv"
        if not f.exists():
            f=f.with_suffix(".csv.gz")
        if f.exists():
            collect(csv_rows(f),arm,int(n),0,True)
    save_csv("contention.csv",queue_stats)
    return out


def phase_tables(runs):
    grouped=defaultdict(list)
    for r in runs:
        if r["arm"] == "gpu2":
            splits=["train"] if r["rep"] in TRAIN else ["heldout"]
            if r["kept"]:
                splits.append("retained")
            splits.append("all")
        else:
            splits=["model"]
        for split in splits:
            grouped[r["arm"],r["ssds"],split,r["cohort"],r["segment"]].append(r)
    summary=[]
    for (arm,n,split,cohort,seg), rs in sorted(grouped.items()):
        pages=sum(r["pages"] for r in rs)
        if not pages:
            continue
        summary.append(dict(arm=arm,ssds=n,split=split,cohort=cohort,segment=seg,
                            repeats=len(rs),pages=pages,negative=sum(r["negative"] for r in rs),
                            mean_us=sum(r["pages"]*r["mean_us"] for r in rs)/pages,
                            p50_us=st.median(r["p50_us"] for r in rs),
                            p90_us=st.median(r["p90_us"] for r in rs)))
    return summary


def differences(summary):
    models={(r["arm"], r["ssds"], r["cohort"], r["segment"]):r for r in summary if r["split"]=="model"}
    out=[]
    for hw in summary:
        if hw["arm"] != "gpu2":
            continue
        for arm in sorted({k[0] for k in models}):
            sim=models.get((arm,hw["ssds"],hw["cohort"],hw["segment"]))
            if sim:
                out.append(dict(arm=arm,ssds=hw["ssds"],split=hw["split"],cohort=hw["cohort"],segment=hw["segment"],
                                gpu_repeats=hw["repeats"],gpu_pages=hw["pages"],sim_pages=sim["pages"],
                                gpu_mean_us=hw["mean_us"],sim_mean_us=sim["mean_us"],
                                gpu_minus_sim_mean_us=hw["mean_us"]-sim["mean_us"],
                                gpu_p50_us=hw["p50_us"],sim_p50_us=sim["p50_us"],
                                gpu_minus_sim_p50_us=hw["p50_us"]-sim["p50_us"]))
    return out


def stock_table():
    targets={int(r["ssds"]):r for r in csv_rows(SIZES/"comparison.csv") if r["scale"]=="4"}
    candidates={}
    for p in (R/"sim").glob("*_stock/*/verified.json"):
        arm=p.parts[-3][:-6]
        n=int(p.parts[-2])
        v=json.loads(p.read_text())
        candidates[arm,n] = (int(v["kernel_cycles"] if "kernel_cycles" in v else v["cycles"]),v.get("slot_attempts"))
    out=[]
    for n, t in sorted(targets.items()):
        baseline=(int(t["model_cycles"]),float(t["model_slot_attempts"]))
        for arm,(cycles,attempts) in [("base",baseline)]+[(k[0],v) for k,v in sorted(candidates.items()) if k[1]==n]:
            gpu=float(t["gpu_median_us"]); model=cycles/1410
            out.append(dict(arm=arm,ssds=n,gpu_kept=int(t["retained"]),gpu_us=gpu,model_cycles=cycles,model_us=model,
                            signed_error_pct=100*(model/gpu-1),
                            abs_error_improvement_pp=abs(float(t["error_pct"]))-abs(100*(model/gpu-1)),
                            gpu_slot_attempts=float(t["gpu_slot_attempts"]),model_slot_attempts=attempts))
    return out


def main():
    run=page_runs()
    tables=phase_tables(run)
    gaps=differences(tables)
    stocks=stock_table()
    for name,data in [("phase_runs.csv",run),("phase_summary.csv",tables),
                      ("phase_differences.csv",gaps),("stock_validation.csv",stocks)]:
        save_csv(name,data)
    return tables,gaps,stocks


if __name__=="__main__":
    main()
