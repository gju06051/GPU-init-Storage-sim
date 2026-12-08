"""Contrast rank and ownership inside the hardware-observed page/queue protocol."""
from collections import defaultdict
from statistics import mean, median

from analyze import COMPONENTS, DOC, R, csv_rows, matching_diagnostics, per_page, save_csv


def summarize():
    groups=defaultdict(lambda:defaultdict(list))
    def add(r,arm):
        t=per_page(r)
        n=int(r["ssds"])
        writer=int(r["publisher_tid"]);owner=int(r["owner_tid"])
        by_writer="owner" if writer==owner else ("same_warp" if writer//32==owner//32 else "other_warp")
        size=int(r["pub_tail_end"])-int(r["pub_tail_begin"])
        labels=(("publisher",by_writer),("batch","single" if size==1 else "multiple"),
                ("secondary","issued" if r["aux_fetch"] not in ("",None) else "none"),
                ("allocation","first" if int(r["initial_free"]) else "replacement"))
        for field,group in labels:
            cols=groups[arm,n,field,group]
            for k in (*COMPONENTS,"held"):
                cols[k].append(t[k])
    for r in csv_rows(DOC/"native/owners.csv.gz"):
        if r["stage"]=="measured" and r["kept"]=="1":
            add(r,"gpu2")
    comparable=matching_diagnostics()
    for f in (R/"sim").glob("*/*/verified.json"):
        p=f.parent/"pages.csv"
        if f.parts[-3] in comparable and p.is_file():
            for r in csv_rows(p):
                add(r,f.parts[-3])
    records=[]
    for (arm,n,category,name),stages in sorted(groups.items()):
        for k,x in stages.items():
            records.append(dict(arm=arm,ssds=n,category=category,group=name,segment=k,
                                pages=len(x),mean_us=mean(x),pooled_p50_us=median(x)))
    save_csv("protocol_groups.csv",records)


if __name__=="__main__":
    summarize()
