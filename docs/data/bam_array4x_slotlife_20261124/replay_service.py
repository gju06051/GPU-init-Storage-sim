"""Evaluate controller proposals with all doorbells fixed to their observed publication times."""
import csv
import importlib.util
import json
import statistics as st
from collections import defaultdict

from analyze import DOC, R, csv_rows, save_csv


def load():
    src=R.parent/"bam_slotcal_20261124/sequential/replay.py"
    spec=importlib.util.spec_from_file_location("published_doorbell_replay",src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commands(path, marker):
    metadata=[json.loads(line)["emu"] for line in (path/"emulator.jsonl").read_text().splitlines() if line]
    assert all((m["lat_model"],m["latency_ns"],m["ps_per_cmd"],m["ps_per_byte"],m["data"])
               ==("max",11000,196078,163,"pattern") for m in metadata)
    tickets={}
    for r in csv_rows(path/"slot_publish.csv"):
        b,e=int(r["tail_begin"]),int(r["tail_end"])
        assert 0<e-b<=1024
        for k in range(b,e):
            key=(int(r["sq_db"]),k)
            assert key not in tickets
            tickets[key]=int(r["pre_ns"]),int(r["post_ns"])
    origin=min(x[0] for x in tickets.values())
    modulus=1<<32
    out=[]
    for r in csv_rows(path/"ring.csv"):
        assert r["cid"]==r["cq_cid"] and int(r["opcode"])==2
        lo,hi=tickets.pop((int(r["sq_db"]),int(r["ticket"])))
        pub={"pre":(lo-origin)*1000,"midpoint":(lo+hi-2*origin)*500,"post":(hi-origin)*1000}[marker]
        f=(int(r["fetch_lo"])-origin)%modulus
        p=(int(r["post_lo"])-origin)%modulus
        assert 0<=f<=p<modulus//2
        out.append(dict(q=(int(r["dev"]),int(r["qid"])),k=int(r["ticket"]),slba=int(r["slba"]),
                        size=int(r["nlb"])*512,pub=pub,f=f*1000,p=p*1000))
    assert not tickets and sum(x["size"]==4096 for x in out)==1024
    return out


def main():
    module=load()
    rows=[]
    for r in csv_rows(DOC/"native/runs.csv"):
        if r["stage"]!="measured":
            continue
        n,rep=int(r["ssds"]),int(r["rep"])
        cell=R/"hw"/r["raw_dir"]
        for side in ("pre","midpoint","post"):
            obs=commands(cell,side)
            for arm,mode in [("base","current"),("worker130","copy")]:
                result,clamps=module.replay(obs,mode,copy=False)
                summary=module.summary(result)
                assert clamps==0
                rows.append(dict(ssds=n,rep=rep,kept=int(r["kept"]),marker=side,arm=arm,**summary))
    save_csv("fixed_doorbell_runs.csv",rows)
    groups=defaultdict(list)
    for r in rows:
        if r["kept"] and r["marker"]=="midpoint":
            groups[r["ssds"],r["arm"]].append(r)
    summary=[]
    for (n,arm),rs in sorted(groups.items()):
        data={k:st.median(r[k] for r in rs) for k in ("db_fetch_real50_us","db_fetch_pred50_us",
              "fetch_MAE_us","post_MAE_us","real_window_us","pred_window_us")}
        summary.append(dict(ssds=n,arm=arm,kept_repeats=len(rs),primary_observations=1024*len(rs),**data))
    save_csv("fixed_doorbell.csv",summary)
    checks=[]
    for arm,mode in (("base","current"),("worker130","copy")):
        for n in (1,4):
            q=(R/"sim"/(arm+"_stock")/str(n)) if arm!="base" else R.parent/"bam_array_sizes_20261124/sim/4"/str(n)
            if not (q/"result.json").exists():
                continue
            cmd=module.nvp(q/"nvme.tsv")
            reco,_=module.replay(cmd,mode,copy=False)
            checks.append(dict(arm=arm,ssds=n,commands=len(cmd),
                               sim_fetch_MAE_ns=st.mean(abs(x["predf"]-x["f"]) for x in reco)/1000,
                               sim_post_MAE_ns=st.mean(abs(x["predp"]-x["p"]) for x in reco)/1000))
    save_csv("fixed_doorbell_selfcheck.csv",checks)


if __name__=="__main__":
    main()
