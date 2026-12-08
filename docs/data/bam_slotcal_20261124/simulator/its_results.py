"""Aggregate isolated scheduler controls. Invoke from any repository directory."""
import csv, hashlib, json, re, statistics, sys
from collections import defaultdict
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[3]
results = root / "AccelSim2-GIDS/gids/results"
old = results / "bam_array_issue_20261123"
here = results / "bam_slotcal_20261124/sim"
evidence = root / "docs/data/bam_array_issue_20261123"
models = ("normal", "yield_load", "head_yield", "keep_outer", "rem32")

def csvrows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def save(name, rows):
    if not rows:
        return
    with (out / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def command_stats(path):
    if not path.exists():
        return {}
    all_cmd = csvrows(path)
    reads = [r for r in all_cmd if int(r["nlb"]) == 8]
    assert len(reads) == len({r["lba"] for r in reads}) == 256
    per_warp = defaultdict(set)
    for r in reads:
        per_warp[(r["block"],r["warp"])].add(int(r["ticket_cycle"]))
    gaps = [(b-a)/1410 for arrivals in per_warp.values()
            for a,b in zip(sorted(arrivals), sorted(arrivals)[1:])]
    delays = [(int(r["doorbell_cycle"])-int(r["ticket_cycle"]))/1410 for r in reads]
    return {"primary_queues":len({(r["controller"],r["qid"]) for r in reads}),
            "primary_owner_warps":len(per_warp), "auxiliary_commands":len(all_cmd)-len(reads),
            "primary_same_warp_intervals":len(gaps),
            "median_primary_same_warp_ticket_gap_us":statistics.median(gaps) if gaps else None,
            "median_primary_ticket_to_doorbell_us":statistics.median(delays)}

native = csvrows(evidence/"command_intervals_medians.csv")
counters = csvrows(evidence/"slot_attempts.csv")
rows=[]
for device in (1,4):
    for slots in (64,128,256):
        arm = {64:"ring_postonly",128:None,256:"capacity256_postonly"}[slots]
        hw = next((r for r in native if r["platform"]=="A100" and r["variant"]==arm and int(r["ssds"])==device),None)
        lit = [int(r["slot_attempts"]) for r in counters if r["platform"]=="A100" and r["variant"]==arm and int(r["ssds"])==device]
        for model in models:
            d = here/model/str(slots)/str(device)
            if model=="normal" and slots!=128:
                d = old/("sim/active_model/"+str(device) if slots==64 else "control/active_all_slots/"+str(device)+"/sim")
            gstats = d/"gpgpu_inst_stats.txt"
            if not gstats.is_file() or not (d/"stdout.log").is_file():
                continue
            log = (d/"stdout.log").read_text()
            metrics=dict(re.findall(r'(group_switches|yields|barrier_releases|sync_waits|forced|fence_holds)=(\d+)',log))
            if "exit detected" not in log or not metrics or (model!="normal" and not (d/"record.json").is_file()):
                continue
            if (d/"record.json").is_file():
                cycles=json.loads((d/"record.json").read_text())["cycles"]
            elif (d/"verified.json").is_file():
                cycles=json.loads((d/"verified.json").read_text())["cycles"]
            else:
                r=json.loads((d/"result.json").read_text());assert not r["errors"];cycles=r["kernels"][0]["cycles"]
            attempts=int(re.search(r'^array\.1\.sm_90\.ptx 4309 : (\d+)',gstats.read_text(),re.M)[1])
            cmd=command_stats(d/"commands.csv")
            rows.append(dict(variant=model,ssds=device,slots=slots,kernel_cycles=cycles,model_us=cycles/1410,
                    stock_postonly_gpu2_median_us=float(hw["kernel_us"]) if hw else None,
                    gpu2_retained=hw["kept"] if hw else None,
                    error_pct=100*(cycles/1410/float(hw["kernel_us"])-1) if hw else None,
                    attempts=attempts,attempts_per_fill=attempts/256,
                    gpu2_postonly_median_attempts=statistics.median(lit) if lit else None,
                    **{k:cmd.get(k) for k in ["primary_queues","primary_owner_warps","auxiliary_commands","primary_same_warp_intervals","median_primary_same_warp_ticket_gap_us","median_primary_ticket_to_doorbell_us"]},
                    **metrics,source=str(d.relative_to(root))))
save("its_sensitivity.csv", rows)
sys.path.insert(0,str(root/"AccelSim2-GIDS/gids/ubench/its"))
from analyze_its import parse,summary
cols={"gpu2":summary(parse([root/"gpu_emulator/results/its_20261011/its_a100.txt"]))}
for model in models:
    paths=sorted(p.parent/"stdout.log" for p in (here/model/"independent").glob("*/passed"))
    if paths:
        cols[model]=summary(parse(paths))
small=[dict(metric=k,**{model:data.get(k) for model,data in cols.items()}) for k in cols["gpu2"] if k.startswith(("release ","scan ")) and any(k in v for n,v in cols.items() if n!="gpu2")]
save("its_independent.csv",small)
sys.path.insert(0,str(evidence/"simulator"))
from slot_retry_reasons import simulator_counts
outcomes=[]
for r in rows:
    if r["slots"]!=64:
        continue
    d=root/r["source"]
    breakdown=simulator_counts(d)
    assert breakdown["slot_attempts"]==r["attempts"]
    outcomes.append(dict(variant=r["variant"],ssds=r["ssds"],slots=r["slots"],**breakdown))
save("its_retry_reasons.csv",outcomes)
ops=[]
for arm,path in (("GPU2",root/"gpu_emulator/results/gap3_20261013/a100/inst_lat.out"),("normal",here/"normal/op_probe/stdout.log"),("rem32",here/"rem32/op_probe/stdout.log")):
    if not path.is_file():
        continue
    txt=path.read_text()
    if arm!="GPU2" and "exit detected" not in txt:
        continue
    for op,lat,rate in re.findall(r"^INST_LAT op=(div_u32|rem_u32) lat_cyc=([\d.]+) tp_wops_per_cyc=([\d.]+)",txt,re.M):
        ops.append(dict(platform=arm,operation=op,dependent_step_cycles=lat,throughput_warp_ops_per_cycle=rate,source=str(path.relative_to(root))))
save("integer_op_controls.csv",ops)
rems=[]
for r in rows:
    d=root/r["source"]
    ptx=(d/"array.1.sm_90.ptx").read_text().splitlines()
    c={int(i):int(count) for i,count in re.findall(r"^array\.1\.sm_90\.ptx (\d+) : (\d+) ",(d/"gpgpu_inst_stats.txt").read_text(),re.M)}
    by={i:x for i,x in c.items() if re.search(r"\brem\.u32\b",ptx[i-1]) and x}
    assert by.get(4323)==r["attempts"]
    tot=sum(by.values())
    rems.append(dict(variant=r["variant"],ssds=r["ssds"],slots=r["slots"],dynamic_scalar_rem_u32=tot,
              slot_index_rem_u32=by[4323],other_rem_u32=tot-by[4323],slot_index_share_pct=100*by[4323]/tot,
              line_and_scalar_count="|".join(f"{i}={x}" for i,x in sorted(by.items()))))
save("integer_op_sites.csv",rems)
