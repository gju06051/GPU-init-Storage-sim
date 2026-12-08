"""Recreate BaM array's host assignment and compare actual uint64 H2D captures.

Run without arguments to refresh input_audit.json. Extra captures can be checked
with --dump SCALE PATH; --commands checks a complete simulator stream or native
ring against final controller counts (a wrapped ring only describes a suffix).
"""
import argparse
import csv
import hashlib
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RESULTS = ROOT / "AccelSim2-GIDS/gids/results"
HERE = RESULTS / "bam_array24x_20261124"
BASE = RESULTS / "bam_array_issue_20261123"
HISTORICAL_SHA = "da4a3c6131e03aab816f96d6e3724839a843652f718866b1acefeb2b40ebe578"
U64 = struct.Struct("<Q")


def glibc_rand(count):
    # glibc TYPE_3, degree 31, separation 3. BaM makes no srand() call,
    # so a new process starts at seed one. Retain the historical captured hash
    # as a check independent of the reconstructed generator.
    state = [1]
    for _ in range(30):
        state.append((16807 * state[-1]) % 2147483647)
    state.extend(state[:3])
    for i in range(34, 344 + count):
        state.append((state[i - 31] + state[i - 3]) & 0xFFFFFFFF)
    return (value >> 1 for value in state[344:])


def reconstruct(scale):
    n = 4096 * scale
    elements = 131072 * scale
    indices = [x % elements for x in glibc_rand(n)]
    encoded = b"".join(U64.pack(x) for x in indices)
    pages = [i // 512 for i in indices]
    counts = Counter(pages)
    groups = len({(i // 32, p) for i, p in enumerate(pages)})
    return encoded, {
        "threads": n, "u64_elements": elements, "domain_bytes": elements*8,
        "grid_ctas": n//64, "threads_per_cta": 64, "warps": n//32, "requests_per_thread": 1,
        "logical_reads": n, "data_pages": elements//512, "unique_pages": len(counts),
        "index_bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest(),
        "unique_element_indices": len(set(indices)), "warp_page_groups": groups,
        "min_requested_lanes_per_page": min(counts.values()), "max_requested_lanes_per_page": max(counts.values()),
        "cache_slots": 64, "cache_bytes": 262144, "cache_coverage_fraction": 64/len(counts),
        "first_indices": indices[:8], "last_indices": indices[-8:],
    }


def audit_commands(path, meta, nssd, total, total_bytes):
    assert total > 0 and total_bytes % 512 == 0
    primary, remainder = divmod(total_bytes//512-total, 7)
    secondary = total-primary
    assert remainder==0 and meta["unique_pages"]<=primary<=meta["logical_reads"]
    assert 0<=secondary<=primary
    hw = path.suffix == ".csv"
    pages, devices, counts = set(), Counter(), Counter()
    tickets = defaultdict(set)
    with path.open() as f:
        for r in csv.DictReader(f, delimiter="," if hw else "\t"):
            blocks, lba, qid = map(int,(r["nlb"],r["slba"],r["qid"]))
            controller = int(r["dev"] if hw else r["controller"])
            assert 0 <= (controller if hw else controller-1) < nssd
            assert 1<=qid<=16 and int(r["opcode"])==2 and blocks in (1,8)
            assert lba%8==0 and 0<=lba<meta["data_pages"]*8
            seq=int(r["ticket"] if hw else r["sq_seq"])
            if hw: assert r["cid"]==r["cq_cid"] and int(r["phase"])==(1^((seq//1024)&1))
            assert seq not in tickets[controller,qid]
            tickets[controller,qid].add(seq)
            counts[blocks]+=1
            if blocks==8: pages.add(lba//8); devices[controller]+=1
    observed=sum(counts.values())
    assert observed<=total and counts[8]<=primary and counts[1]<=secondary
    complete=(observed==total)
    if hw and (path.parent/"queue_stats.csv").exists():
        with (path.parent/"queue_stats.csv").open() as f:
            queues=list(csv.DictReader(f))
        assert len(queues)==16*nssd and sum(int(q["completed"]) for q in queues)==total
        assert sum(int(q["bytes"]) for q in queues)==total_bytes
        for q in queues:
            device,zero_based=divmod(int(q["queue"]),16)
            finished=int(q["completed"])
            assert sorted(tickets[device,zero_based+1])==list(range(max(0,finished-1024),finished))
    if not hw: assert complete
    if complete:
        assert counts[8]==primary and len(pages)==meta["unique_pages"]
        assert len(devices)==nssd and max(devices.values())-min(devices.values())<=1
        assert all(sorted(v)==list(range(len(v))) for v in tickets.values())
    return dict(total_commands=total,total_bytes=total_bytes,primary_4k=primary,secondary_512=secondary,
                observed=observed,observed_primary=counts[8],observed_secondary=counts[1],
                fully_captured=complete,observed_unique_pages=len(pages),
                observed_primary_by_controller=dict(sorted(devices.items())))


def input_paths(extra):
    for n in (1,4):
        yield 1, "model_H2D", BASE/f"control/input/{n}/h2d-32768-0.bin"
        native=RESULTS/f"bam_slotcal_20261124/hw/runs/64/{n}/stock/02/assignment.bin"
        yield 1, "native_host_buffer_before_H2D", native
        for p in (HERE/f"sim/{n}").glob("assignment-*.bin"):
            yield 24,"model_H2D",p
    for p in sorted((HERE/"hw").rglob("assignment.bin")):
        m=p.parent/"run.json"
        if m.exists() and (p.parent/"success").exists():
            argv=json.loads(m.read_text())["argv"]
            n=int(argv[argv.index("--threads")+1])
            assert n in (4096,98304)
            yield n//4096,"native_host_buffer_before_H2D",p
    for scale,path in extra: yield int(scale),"explicit_capture",Path(path)


def completed_runs(fixtures, by_cell):
    audits=[]
    for success in sorted((HERE/"hw/runs").glob("*/*/*/success")):
        run=success.parent
        info=json.loads((run/"run.json").read_text())
        scale,n,rep=info["scale"],info["ssd"],info["rep"]
        assert info["argv"][1:]==by_cell[scale,n]["argv"]
        measurements=[json.loads(l) for l in (run/"emulator.jsonl").read_text().splitlines()]
        e=measurements[-1]["emu"]
        assert e["lba_bytes"]==512 and e["write_commands"]==0 and e["data"]=="pattern" and e["backing"]=="gpu"
        assert e["capacity_bytes"]>=fixtures[scale][1]["domain_bytes"]
        with (run/"kernel_activity.csv").open() as f:
            launch, = [k for k in csv.DictReader(f) if "random_access_kernel" in k["name"]]
        assert int(launch["grid_x"])==fixtures[scale][1]["grid_ctas"] and int(launch["threads"])==64
        audits.append(dict(platform="GPU2",scale=scale,ssds=n,rep=rep,
                           **audit_commands(run/"ring.csv", fixtures[scale][1],n,e["completed"],e["bytes"])))
    for n in (1,4):
        run=HERE/f"sim/{n}"
        if not (run/"exit.json").exists(): continue
        assert json.loads((run/"exit.json").read_text())["returncode"]==0
        assert json.loads((run/"start.json").read_text())["argv"][1:]==by_cell[24,n]["argv"]
        log=(run/"stdout.log").read_text(errors="replace")
        assert "GPGPU-Sim: *** exit detected ***" in log
        assert len(re.findall(r"pushing kernel '[^']*random_access_kernel[^']*'.*gridDim=\s*\(1536,1,1\) blockDim\s*=\s*\(64,1,1\)",log))==1
        ctrls={m[1]:dict(re.findall(r"(\w+)=([^\s]+)",m[2]))
               for m in re.finditer(r"^gids_nvme_device\[(\d+)\] (.*)$",log,re.M)}.values()
        assert len(ctrls)==n and all(int(c["writes"])==0 and int(c["reads"])==int(c["completed"]) for c in ctrls)
        audits.append(dict(platform="GPU-init-Storage-sim",scale=24,ssds=n,rep=0,
                           **audit_commands(run/"nvme.tsv",fixtures[24][1],n,sum(int(c["completed"]) for c in ctrls),
                                            sum(int(c["bytes"]) for c in ctrls))))
    return audits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump",nargs=2,action="append",default=[],metavar=("SCALE","PATH"))
    parser.add_argument("--commands",nargs=5,metavar=("SCALE","SSDS","FINISHED_COMMANDS","BYTES","TRACE"))
    args=parser.parse_args()
    fixtures={s:reconstruct(s) for s in (1,24)}
    assert fixtures[1][1]["sha256"]==HISTORICAL_SHA
    assert fixtures[1][1]["warp_page_groups"]==3847
    protocol=json.loads((OUT/"protocol.json").read_text())
    by_cell={(r["scale"],r["ssds"]):r for r in protocol["fixtures"]}
    for r in protocol["fixtures"]:
        scale=r["scale"]; s=fixtures[scale][1]
        expected={"--threads":s["threads"],"--blk_size":64,"--reqs":1,"--pages":64,
                  "--num_elems":s["u64_elements"],"--queue_depth":1024,"--page_size":4096,
                  "--gpu":0,"--n_ctrls":r["ssds"],"--num_queues":16,"--random":"true"}
        assert dict(zip(r["argv"][::2],r["argv"][1::2]))=={k:str(v) for k,v in expected.items()}
        assert r["controller_environment"]=={"GPU_UBENCH_SSD_BACKING":"gpu","GPU_UBENCH_SSD_DATA":"pattern",
                                            "GPU_UBENCH_SSD_PROFILE":"optane","GPU_UBENCH_SSD_QUEUES":"1024"}
    captures=[]
    for scale,kind,path in input_paths(args.dump):
        actual=path.read_bytes()
        assert actual==fixtures[scale][0], f"assignment mismatch: {path}"
        captures.append(dict(scale=scale,capture=kind,path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                             bytes=len(actual),sha256=hashlib.sha256(actual).hexdigest()))
    output=dict(generator="Unseeded BaM rand() modulo element count, glibc seed 1 reproduced independently",
                encoding="little-endian uint64", implementation="random_access_kernel, uint64 array operator[]",
                captured_native_sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in (HERE/"hw/src/postonly/main.cu",HERE/"hw/headers/page_cache.h")},
                range=dict(count=1,element_offset=0,backing_page_offset=0,subpage_offset=0,
                           distribution="REPLICATE. A fill takes one round-robin controller; page LBA = 8 * page index."),
                data="Emulated pattern returns its uint64 word offset; no input SSD image. Host assignment is a separate array.",
                verification="Source updates a local pointer, not an exported sum. No original numerical payload result.",
                fixture_argv_environment_file="protocol.json",
                fixtures={s:m for s,(_,m) in fixtures.items()},captures=captures)
    if args.commands:
        s,n,total,b,path=args.commands
        print(json.dumps(audit_commands(Path(path),fixtures[int(s)][1],int(n),int(total),int(b)),indent=2))
    if not args.commands and not args.dump:
        output["completed_run_audits"]=completed_runs(fixtures,by_cell)
        (OUT/"input_audit.json").write_text(json.dumps(output,indent=2)+"\n")
    print("Validated",len(captures),"assignment dumps")


if __name__=="__main__":
    main()
