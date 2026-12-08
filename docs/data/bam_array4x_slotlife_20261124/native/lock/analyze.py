import csv,gzip,hashlib,io,json,shutil
from collections import defaultdict,Counter
from pathlib import Path
R=Path(__file__).resolve().parent;D=R.parents[5]/'docs/data/bam_array4x_slotlife_20261124/native/lock'
def analyze():
    if not (R/'complete').exists():return
    D.mkdir(exist_ok=True,parents=True)
    assert 'PASS validated all winner ranks, masks and private controls' in (R/'stderr.log').read_text()
    assert not (R/'released_pids.txt').read_text().strip() and not (R/'before_pids.txt').read_text().strip()
    groups=defaultdict(list)
    with (R/'trace.csv').open() as f:
        for x in csv.DictReader(f):
            key=int(x['trial']),x['op'],x['layout'],int(x['warps']),int(x['mask'],16),int(x['cta'])
            groups[key].append((int(x['warp']),int(x['lane']),int(x['success_round']),int(x['attempts'])))
    assert len(groups)==4*3*2*2*5*32
    summary=defaultdict(Counter);first=defaultdict(Counter)
    for (tr,op,layout,w,mask,cta),v in groups.items():
        lanes=[x for x in range(32) if mask>>x&1];active=w*len(lanes)
        assert len(v)==active and {(a,b) for a,b,c,d in v}=={(a,b) for a in range(w) for b in lanes}
        assert all(c==d and 1<=c<=active for a,b,c,d in v)
        shared=layout=='shared'
        assert sorted(c for a,b,c,d in v)==(list(range(1,active+1)) if shared else [1]*active)
        k=op,layout,w,mask;m=summary[k];m['groups']+=1;m['active_rows']+=active
        if shared:
            winner=next((a,b) for a,b,c,d in v if c==1);first[k][winner]+=1
            m['winner_min_lane']+=int(winner[1]==min(lanes))
            for a in range(w):
                ranks=[c for aa,b,c,d in sorted(v) if aa==a];m['warp_orders']+=1
                m['ascending_lane_order']+=int(ranks==sorted(ranks));m['descending_lane_order']+=int(ranks==sorted(ranks,reverse=True))
    def save(path,rows):
        with path.open('w') as f:
            z=csv.DictWriter(f,fieldnames=rows[0]);z.writeheader();z.writerows(rows)
    vs=[];ww=[]
    for k,m in sorted(summary.items()):
        op,layout,w,mask=k;base=dict(op=op,layout=layout,warps=w,mask=f'{mask:08x}')
        vs.append(dict(**base,groups=m['groups'],active_rows=m['active_rows'],winner_min_lane=m['winner_min_lane'] if layout=='shared' else None,
                       warp_orders=m['warp_orders'] if layout=='shared' else None,ascending_lane_order=m['ascending_lane_order'] if layout=='shared' else None,
                       descending_lane_order=m['descending_lane_order'] if layout=='shared' else None))
        for (a,b),cnt in sorted(first[k].items()):ww.append(dict(**base,winner_warp=a,winner_lane=b,count=cnt))
    save(D/'summary.csv',vs);save(D/'winner_histogram.csv',ww)
    (D/'trace.csv.gz').write_bytes(gzip.compress((R/'trace.csv').read_bytes(),compresslevel=6,mtime=0))
    for name in ('hash.txt','probe.cu','stderr.log','before.csv','before_pids.txt','released.csv','released_pids.txt'):shutil.copyfile(R/name,D/name)
    (D/'protocol.json').write_text(json.dumps(dict(physical_gpu=2,emulator_controllers=0,blocks=32,trials=4,operations=['32-bit OR acquire GPU scope','32-bit OR relaxed GPU scope','32-bit CAS (0→1) acquire GPU scope'],reset='ST.release.gpu.u32, CTA barrier before and after each competition round',
        layouts='Same word per CTA or separate word per active thread. 1/4 warps per CTA. Rank1 chosen by returned old=0. A lane stops contending after success; private controls all rank1. No cross-CTA lock conflict.',payload='success_round and attempts for every active lane; native host also checks inactive lanes zero, complete permutation no duplicate winner or missing round in shared mode.',active_rows=sum(m['active_rows'] for m in summary.values()),groups=len(groups),source_sha256=hashlib.sha256((R/'probe.cu').read_bytes()).hexdigest()),indent=2)+'\n')
    print(len(groups),sum(m['active_rows'] for m in summary.values()))
if __name__=='__main__':analyze()
