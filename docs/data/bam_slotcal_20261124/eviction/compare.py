"""Stratify the matched owner timestamps for the 64-slot array fixture."""
import csv
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from lifetimes import CURRENT, analyze, attach_command_markers, rows, write

STAGES = {
    "owner_search": ("enter", "alloc"),
    "alloc_to_fetch": ("alloc", "fetch"),
    "fetch_to_cqe": ("fetch", "post"),
    "cqe_to_valid": ("post", "valid"),
    "valid_to_last_release": ("valid", "last_sub"),
    "alloc_to_last_release": ("alloc", "last_sub"),
    "owner_enter_to_last_release": ("enter", "last_sub"),
    "reuse_gap": ("previous_last_release", "alloc"),
}
REASONS = ("locked", "free_cas_failed", "assigned_cas_failed", "ref_and_busy", "ref_only",
           "busy_only", "lost_busy_claim", "ref_after_claim")


def p90(xs):
    return st.quantiles(xs, n=10, method="inclusive")[8] if len(xs) > 1 else xs[0]


def intersect_occupancy(pages, slots):
    # Per-slot union avoids counting overlapping marker intervals twice.
    # Subtract the GPU timer origin before arithmetic involving fractional values.
    origin=min(p["enter"] for p in pages)
    events=Counter()
    for group in slots.values():
        merged=[]
        for start,stop in sorted((p["alloc"]-origin,p["last_sub"]-origin) for p in group):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1],stop)
            else: merged.append([start,stop])
        for start,stop in merged:
            events[start]+=1
            events[stop]-=1
    timeline=[]
    previous=0
    held=0
    for time,delta in sorted(events.items()):
        if previous<time: timeline.append((previous,time,held))
        held+=delta
        assert 0<=held<=64
        previous=time
    assert held==0
    for p in pages:
        enter,alloc=p["enter"]-origin,p["alloc"]-origin
        spans=[(max(0,min(alloc,stop)-max(enter,start)),count) for start,stop,count in timeline]
        assert abs(sum(t for t,_ in spans)-(alloc-enter))<0.001
        p["all_held_ns"]=sum(t for t,k in spans if k==64)
        p["at_least_60_held_ns"]=sum(t for t,k in spans if k>=60)
        p["unheld_slot_ns"]=sum(t*(64-k) for t,k in spans)


def run(folder, n, platform, rep, keep):
    _, pages = analyze(folder / "slot_times.csv", n, 64)
    attach_command_markers(pages, folder / ("ring.csv" if platform == "GPU2" else "nvme.tsv"))
    counters = {int(r["address"]): {k: int(v) for k, v in r.items()}
                for r in rows(folder / "slot_reasons.csv")}
    assert len(counters) == 256
    groups = defaultdict(list)
    for p in pages:
        c = counters[p["page"]]
        assert c["slot"] == p["slot"] and c["tid"] == p["tid"] and c["free_success"] in (0, 1)
        p["first"] = c["free_success"]
        p["ref_and_busy"] = c["has_both"]
        p["ref_only"] = c["has_ref"] - c["has_both"]
        p["busy_only"] = c["has_busy"] - c["has_both"]
        for key in REASONS:
            if key in c: p[key] = c[key]
        assert sum(p[k] for k in REASONS) + 1 == p["attempts"]
        groups[p["slot"]].append(p)
    for slot in groups.values():
        seq = sorted(slot, key=lambda p:p["alloc"])
        assert [p["first"] for p in seq] == [1] + [0] * (len(seq) - 1)
        for a, b in zip(seq, seq[1:]):
            b["previous_last_release"] = a["last_sub"]
    assert sum(p["first"] for p in pages) == 64
    intersect_occupancy(pages, groups)
    # Include all ties. Select by the primary CQE only, independent of slot owner timings.
    last_threshold = sorted(p["post"] for p in pages)[-math.ceil(len(pages)/10)]
    last = [p for p in pages if p["post"] >= last_threshold]
    cohorts = dict(first_free=[p for p in pages if p["first"]],
                   replacement=[p for p in pages if not p["first"]], last_cqe_decile=last)
    base = min(p["enter"] for p in pages)
    stage_rows, failure_rows = [], []
    for label, ps in cohorts.items():
        hdr = dict(platform=platform, ssds=n, rep=rep, kept=int(keep), cohort=label, pages=len(ps))
        metrics = dict(first_free_count=sum(p["first"] for p in ps),
                       replacement_count=sum(not p["first"] for p in ps), attempts=sum(p["attempts"] for p in ps),
                       attempts_per_page=st.mean(p["attempts"] for p in ps),
                       owner_enter_offset_us50=st.median((p["enter"]-base)/1000 for p in ps),
                       alloc_offset_us50=st.median((p["alloc"]-base)/1000 for p in ps),
                       last_release_offset_us50=st.median((p["last_sub"]-base)/1000 for p in ps),
                       cqe_offset_us50=st.median((p["post"]-base)/1000 for p in ps))
        search_ns = sum(p["alloc"]-p["enter"] for p in ps)
        metrics.update(aggregate_search_us=search_ns/1000,
                       search_pct_all64_marked_held=sum(p["all_held_ns"] for p in ps)*100/search_ns,
                       search_pct_at_least60_marked_held=sum(p["at_least_60_held_ns"] for p in ps)*100/search_ns,
                       mean_unheld_slots_during_search=sum(p["unheld_slot_ns"] for p in ps)/search_ns)
        for label_stage,(a,b) in STAGES.items():
            vals=[(p[b]-p[a])/1000 for p in ps if a in p]
            if label_stage == "reuse_gap":
                metrics["reuse_pairs"] = len(vals)
                metrics["negative_reuse_gap_count"] = sum(v < 0 for v in vals)
            for tag,f in [("us_mean",st.mean),("us50",st.median),("us90",p90)]:
                metrics[label_stage+"_"+tag]=f(vals) if vals else None
        stage_rows.append(dict(**hdr, **metrics))
        failed=sum(p["attempts"]-1 for p in ps)
        reasons={k:sum(p[k] for p in ps) for k in REASONS}
        assert sum(reasons.values()) == failed
        failure_rows.append(dict(**hdr,failed=failed, failures_per_page=failed/len(ps),**reasons,
                                 **{k+"_pct_failed":v*100/failed if failed else None for k,v in reasons.items()}))
    return stage_rows, failure_rows


def summarize(source):
    keys=("platform","ssds","cohort")
    rep_groups=defaultdict(list)
    for r in source:
        if r["kept"]: rep_groups[tuple(r[k] for k in keys)].append(r)
    summary=[]
    for key,rs in sorted(rep_groups.items()):
        head=dict(zip(keys,key));head.update(repeats=len(rs),kept_ids="|".join(str(r["rep"]) for r in rs),
                                              page_observations=sum(r["pages"] for r in rs))
        head.update({k:st.median(r[k] for r in rs if r[k] is not None)
                     if any(r[k] is not None for r in rs) else None for k in rs[0] if k not in (*keys,"rep","kept")})
        summary.append(head)
    return summary


def main():
    stages, failures = [], []
    for n in (1,4):
        cohort=[]
        for f in sorted((CURRENT/f"hw/runs/64/{n}/times").glob("*/success")):
            info=json.loads((f.parent/"run.json").read_text())
            if info["split"]=="warmup": continue
            ks=[r for r in rows(f.parent/"kernel_activity.csv") if "random_access_kernel" in r["name"]]
            assert len(ks)==1
            cohort.append((f.parent,(int(ks[0]["end_ns"])-int(ks[0]["start_ns"]))/1000))
        assert len(cohort)>=2
        q1,_,q3=st.quantiles([t for _,t in cohort],n=4,method="inclusive")
        sources=[(p,"GPU2",int(p.name),q1-1.5*(q3-q1)<=t<=q3+1.5*(q3-q1)) for p,t in cohort]
        sim=CURRENT/f"control/passive/times/{n}"
        verified=json.loads((sim/"verified.json").read_text())
        assert json.loads(Path(verified["baseline"]).read_text())["kernel_cycles"]==verified["cycles"]
        sources.append((sim,"GPU-init-Storage-sim",0,True))
        for p,platform,rep,kept in sources:
            timing,reasons=run(p,n,platform,rep,kept)
            stages.extend(timing);failures.extend(reasons)
    write(OUT/"stages_runs.csv",stages)
    write(OUT/"failures_runs.csv",failures)
    write(OUT/"stages.csv",summarize(stages))
    write(OUT/"failures.csv",summarize(failures))


if __name__ == "__main__":
    main()
