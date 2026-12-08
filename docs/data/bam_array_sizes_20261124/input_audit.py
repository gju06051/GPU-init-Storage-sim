"""Refresh independent assignment/command checks and same-count CQE intervals.

--require-complete exits nonzero until all ten GPU/model comparisons verify.
The default accepts missing data; discrepancies on files marked complete fail.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import statistics
import struct
import tempfile
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[2]
D24 = DOC.parent / "bam_array24x_20261124"
RESULTS = ROOT / "AccelSim2-GIDS/gids/results"
EXPERIMENT = RESULTS / DOC.name
R24 = RESULTS / D24.name
R1 = RESULTS / "bam_array_issue_20261123"
R_SLOT = RESULTS / "bam_slotcal_20261124"
SCALES = (1, 4, 8, 12, 24)


def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


# Reuse the independent recurrence and the command decoder from the original
# 24x audit. The ring helper's sample path can be absolute on either campaign.
import sys
sys.path.insert(0, str(D24))
base = module("prior_array_assignment", D24 / "input_audit.py")
milestone24 = module("prior_array_intervals", D24 / "io_milestones.py")
sys.path.pop(0)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def store(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def section(path, name):
    data = path.read_bytes()
    assert data[:6] == b"\x7fELF\x02\x01"
    offset, = struct.unpack_from("<Q", data, 40)
    stride, count, index = struct.unpack_from("<HHH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, offset+i*stride) for i in range(count)]
    def payload(s):
        return data[s[4]:s[4]+s[5]]
    names = payload(sections[index])
    s, = [s for s in sections if names[s[0]:].split(b"\x00",1)[0] == name.encode()]
    return sha(payload(s))


def one_x_binaries():
    binaries = [ROOT/f"gpu_emulator/build/bam_a100_gpu2_{label}_20261123/simbam/array"
                for label in ("ref", "islip")]
    hashes = {name:[section(p,name) for p in binaries] for name in (".text",".nv_fatbin")}
    assert all(a==b for a,b in hashes.values())
    return {"scope": "Archived 1x H2D capture uses ref. Canonical stock trace uses islip. Host .text and embedded kernels match.",
            "files": [str(p.relative_to(ROOT)) for p in binaries], "sha256":[sha(p.read_bytes()) for p in binaries],
            "matching_section_sha256": {k:v[0] for k,v in hashes.items()}}


def model_folder(scale,n):
    if scale==1:
        return R_SLOT/f"control/passive/stock/{n}"
    if scale==24:
        return R24/f"sim/{n}"
    return EXPERIMENT/f"sim/{scale}/{n}"


def model_cell(scale,n,encoded,fixture):
    folder = model_folder(scale,n)
    capture = R1/f"control/input/{n}/h2d-32768-0.bin" if scale==1 else folder/"assignment-0.bin"
    evidence = dict(folder=str(folder.relative_to(ROOT)), dump=str(capture.relative_to(ROOT)), capture_match=False,
                    trace_state="not_started", verified=False)
    if capture.is_file() and capture.stat().st_size>=len(encoded):
        assert capture.read_bytes()==encoded, capture
        evidence["capture_match"]=True
    if scale==1:
        replay=read_json(folder/"verified.json")
        baseline=read_json(Path(replay["baseline"]))
        assert replay["cycles"]==baseline["kernel_cycles"] and baseline["status"]=="RAN"
        assert replay["cycles"]=={1:958087,4:777403}[n]
        result={"status":"verified","cycles":replay["cycles"]}
    else:
        result_path=folder/"result.json"
        result=read_json(result_path) if result_path.is_file() else None
    running=(folder/"start.json").is_file()
    raw=folder/"nvme.tsv"
    data=raw.read_bytes() if raw.exists() else b""
    # A live ofstream can end midway through a row.
    stream=data[:data.rfind(b"\n")+1].decode().splitlines()
    posts=[int(r["post_ps"]) for r in csv.DictReader(stream,delimiter="\t") if int(r["nlb"])==8]
    assert posts==sorted(posts)
    evidence.update(trace_state="partial" if running else "not_started", observed_primary_posts=len(posts))
    if result is not None:
        assert result["status"]=="verified" and evidence["capture_match"]
        if scale!=1:
            assert read_json(folder/"exit.json")["returncode"]==0
        log=(folder/"stdout.log").read_text(errors="replace")
        assert "GPGPU-Sim: *** exit detected ***" in log
        launch=re.findall(r"pushing kernel '[^']*random_access_kernel[^']*'.*gridDim=\s*\((\d+),1,1\) blockDim\s*=\s*\((\d+),1,1\)",log)
        assert launch==[(str(fixture["grid_ctas"]),"64")]
        # Draining and unregistering can print the same controller several times.
        final={m[1]:dict(re.findall(r"(\w+)=([^\s]+)",m[2]))
               for m in re.finditer(r"^gids_nvme_device\[(\d+)\] (.*)$",log,re.M)}
        controllers=list(final.values())
        assert len(controllers)==n and all(int(c["writes"])==0 and int(c["reads"])==int(c["completed"]) for c in controllers)
        detail=base.audit_commands(raw,fixture,n,sum(int(c["completed"]) for c in controllers),
                                    sum(int(c["bytes"]) for c in controllers))
        assert len(posts)==detail["primary_4k"] and detail["fully_captured"]
        evidence.update(trace_state="full", verified=True, io=detail)
    return evidence,posts


def native_cell(scale,n,encoded,fixture):
    source_data=(R24 if scale in (1,24) else EXPERIMENT)/f"hw/runs/{scale}/{n}"
    source_summary=(D24 if scale in (1,24) else DOC)/"native/runs.csv"
    matched_early=[]
    # A capture can arrive before run.json/success has synchronized.
    for p in sorted(source_data.glob("*/assignment.bin")):
        if p.stat().st_size>=len(encoded):
            assert p.read_bytes()==encoded, p
            matched_early.append(int(p.parent.name))
    audits=[]
    finished=sorted(source_data.glob("*/success"))
    for success in finished:
        path=success.parent
        rep=int(path.name)
        m=read_json(path/"run.json")
        assert m["scale"]==scale and m["ssd"]==n and m["rep"]==rep and rep in matched_early
        args=dict(zip(m["argv"][1::2],m["argv"][2::2]))
        assert args=={"--threads":str(fixture["threads"]),"--blk_size":"64","--reqs":"1","--pages":"64",
                      "--num_elems":str(fixture["u64_elements"]),"--queue_depth":"1024","--page_size":"4096",
                      "--gpu":"0","--n_ctrls":str(n),"--num_queues":"16","--random":"true"}
        kernel,=[k for k in read_csv(path/"kernel_activity.csv") if "random_access_kernel" in k["name"]]
        assert int(kernel["grid_x"])==fixture["grid_ctas"] and int(kernel["threads"])==64
        emu=json.loads((path/"emulator.jsonl").read_text().splitlines()[-1])["emu"]
        assert emu["lba_bytes"]==512 and emu["write_commands"]==0 and emu["data"]=="pattern"
        assert emu["backing"]=="gpu" and emu["capacity_bytes"]>=fixture["domain_bytes"]
        audits.append(dict(rep=rep,kernel_us=(int(kernel["end_ns"])-int(kernel["start_ns"]))/1000,
                           **base.audit_commands(path/"ring.csv",fixture,n,emu["completed"],emu["bytes"])))
    summary=[r for r in read_csv(source_summary) if int(r["scale"])==scale and int(r["ssds"])==n and r["stage"]=="measured"] if source_summary.exists() else []
    measured={a["rep"]:a for a in audits if a["rep"]>=2}
    final=set(measured)==set(range(2,11)) and {int(r["rep"]) for r in summary}==set(measured)
    native=[]
    kept=[]
    if final:
        q1,_,q3=statistics.quantiles([a["kernel_us"] for a in measured.values()],n=4,method="inclusive")
        kept=sorted(rep for rep,a in measured.items() if q1-1.5*(q3-q1)<=a["kernel_us"]<=q3+1.5*(q3-q1))
        assert kept==sorted(int(r["rep"]) for r in summary if milestone24.measured(r))
        for r in summary:
            rep=int(r["rep"]); a=measured[rep]
            assert abs(float(r["kernel_us"])-a["kernel_us"])<1e-5
            assert int(r["completed"])==a["total_commands"] and int(r["primary"])==a["primary_4k"]
        if all(measured[i]["fully_captured"] for i in kept):
            for r in summary:
                if int(r["rep"]) in kept:
                    native.append(milestone24.native_completions({**r,"raw_dir":str(source_data/f"{int(r['rep']):02}")}))
    return dict(folder=str(source_data.relative_to(ROOT)), capture_reps=matched_early,
                completed_reps=[a["rep"] for a in audits], measured_count=len(measured),
                kept_reps=kept, timing_final=final, verified=final and set(range(11))=={a["rep"] for a in audits},
                complete_retained_rings=bool(native), runs=audits), native


def report_intervals(scale,n,fixture,model,mposts,hw,hposts):
    rows=[]
    # Include the fixture page count even when not a power of two.
    milestones=sorted({fixture["unique_pages"],*(k for k in (128,256,512,1024,2048,4096) if k<=fixture["unique_pages"])})
    for k in milestones:
        status="matched"
        if not hw["timing_final"]:status="native_pending"
        elif not hposts:status="native_ring_incomplete"
        elif not all(len(p)>=k for p in hposts):status="native_milestone_unreached"
        elif len(mposts)<k:status="model_milestone_pending"
        gpu=pred=error=None
        if status=="matched":
            gpu=statistics.median((p[k-1]-p[0])/1000 for p in hposts)
            pred=(mposts[k-1]-mposts[0])/1e6
            assert gpu>0
            error=100*(pred/gpu-1)
        rows.append(dict(scale=scale,ssds=n,primary_completion=k,status=status,model_trace=model["trace_state"],
                         observed_model_primary=len(mposts),native_measured=hw["measured_count"],native_kept=len(hw["kept_reps"]),
                         native_kept_reps="|".join(str(i) for i in hw["kept_reps"]),gpu_us=gpu,model_us=pred,error_pct=error))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args()
    fixtures={s:base.reconstruct(s) for s in SCALES}
    assert fixtures[1][1]["sha256"]==base.HISTORICAL_SHA and fixtures[24][1]["sha256"]=="9caa6b44af3aa36efef0e7f6c12eea29079dfbdf758a7350d0acc775298aaa43"
    audit=dict(generator="glibc default seed 1; little-endian uint64 assignment",
               native_capture="host buffer immediately before H2D", model_capture="H2D host API argument",
               io_interval="time from first to Nth primary 4KiB CQE; not kernel execution time",
               old_model=one_x_binaries(), fixtures={s:m for s,(_,m) in fixtures.items()}, cells=[])
    result=[]
    for scale,(encoded,meta) in fixtures.items():
        for n in (1,4):
            sim,s=model_cell(scale,n,encoded,meta)
            native,h=native_cell(scale,n,encoded,meta)
            audit["cells"].append(dict(scale=scale,ssds=n,model=sim,native=native))
            result.extend(report_intervals(scale,n,meta,sim,s,native,h))
    done=sum(c["model"]["verified"] and c["native"]["verified"] for c in audit["cells"])
    audit["complete_cells"]=done
    audit["required_cells"]=10
    store(DOC/"input_audit.json",(json.dumps(audit,indent=2)+"\n").encode())
    output=io.StringIO(newline="")
    w=csv.DictWriter(output,fieldnames=list(result[0]))
    w.writeheader();w.writerows(result)
    store(DOC/"io_milestones.csv",output.getvalue().encode())
    print(f"{done}/10 fully verified, {sum(r['status']=='matched' for r in result)} matched CQ completion milestones")
    if args.require_complete and done!=10:
        raise SystemExit("Incomplete A100/model cell or missing final inputs/results")


if __name__=="__main__":
    main()
