"""Rebuild observed controller intervals from GPU CQ snapshots and GPU-init-Storage-sim event logs."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[2]
RESULTS = ROOT / 'AccelSim2-GIDS/gids/results'
RUN = RESULTS / 'bam_array_issue_20261123'
OLD = RESULTS / 'bam14_warmcal_20261123'
MOD = 2**32

def read(path, sep=','):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter=sep))

def unwrap(values):
    points = sorted(set(values))
    # Each command window is far shorter than a half wrap of the CQ's 32-bit ns clock.
    boundary = max(range(len(points)), key=lambda i: (points[i] - points[i-1]) % MOD)
    base = points[boundary]
    assert max((p - base) % MOD for p in points) < MOD // 2
    return lambda x: (x-base) % MOD

def hardware(path):
    rows=read(path)
    tick=unwrap(int(r[k]) for r in rows for k in ('fetch_lo','post_lo'))
    for r in rows:
        assert int(r['opcode'])==2 and r['cid']==r['cq_cid'] and int(r['phase'])==1
        yield int(r['dev']),int(r['qid']),int(r['ticket']),int(r['slba']),int(r['nlb']),tick(int(r['fetch_lo'])),tick(int(r['post_lo']))

def model(path):
    for r in read(path,'\t'):
        assert int(r['opcode'])==2
        yield int(r['controller'])-1,int(r['qid']),int(r['sq_seq']),int(r['slba']),int(r['nlb']),float(r['fetch_ps'])/1000,float(r['post_ps'])/1000

def describe(iterator):
    commands=list(iterator)
    if not commands: raise ValueError('empty trace')
    by_queue=defaultdict(list)
    events=Counter()
    changes=defaultdict(Counter)
    primary=Counter()
    residence=[]
    totals=Counter()
    per_worker=Counter()
    for dev,q,ticket,lba,nlb,a,b in commands:
        assert a < b and nlb in (1,8) and lba % 8==0
        by_queue[dev,q].append(ticket)
        if nlb==8: primary[lba]+=1
        # Queue IDs start at 1 in SQ descriptors. A worker handles queue indices 0,16,... .
        per_worker[(q-1)%16]+=1
        events[a]+=1;events[b]-=1
        changes[a][nlb]+=1;changes[b][nlb]-=1
        totals[nlb]+=1;residence.append(b-a)
    assert all(sorted(v)==list(range(len(v))) for v in by_queue.values())
    assert set(primary)==set(range(0,2048,8)) and totals[8]>=256
    depth=0; area=busy=0; last=min(events); span=max(events)-last; max_depth=0; islands=0
    depth_by_type=Counter();time_by_type=Counter()
    for stamp,delta in sorted(events.items()):
        mask=(bool(depth_by_type[8]),bool(depth_by_type[1]))
        time_by_type[mask]+=stamp-last
        depth_by_type.update(changes[stamp])
        if depth:busy+=stamp-last
        area+=depth*(stamp-last)
        if depth==0 and delta>0:islands+=1
        depth+=delta
        assert depth>=0
        max_depth=max(depth,max_depth);last=stamp
    assert depth==0 and abs(area-sum(residence)) < 1e-3
    fills=sorted(cmd[-2] for cmd in commands if cmd[4]==8)
    quartiles=[min(events),fills[63],fills[127],fills[191],fills[255],max(events)]
    wave_us=[(b-a)/1000 for a,b in zip(quartiles,quartiles[1:])]
    stamps=sorted({cmd[-2] for cmd in commands})
    gaps=[b-a for a,b in zip(stamps,stamps[1:])]
    return dict(commands=len(commands),primary_4KiB=totals[8],secondary_512B=totals[1],unique_primary_pages=len(primary),queues=len(by_queue),workers=len(per_worker),primary_reads_issued_by_odd_smid=sum(1 for _,q,_,_,b,_,_ in commands if b==8 and (q-1)%2),
                span_us=span/1000,any_inflight_us=busy/1000,zero_inflight_us=(span-busy)/1000,
                only_primary_us=time_by_type[True,False]/1000,only_secondary_us=time_by_type[False,True]/1000,both_types_us=time_by_type[True,True]/1000,
                busy_islands=islands,max_depth=max_depth,mean_depth=area/span,mean_depth_when_busy=area/busy,
                mean_residence_us=statistics.mean(residence)/1000,median_residence_us=statistics.median(residence)/1000,
                p90_residence_us=quantile(residence,.90)/1000,fetch_epochs=len(stamps),largest_fetch_gap_us=max(gaps)/1000,
                p90_fetch_gap_us=quantile(gaps,.90)/1000,
                through_primary_64_us=wave_us[0],primary_64_to_128_us=wave_us[1],primary_128_to_192_us=wave_us[2],
                primary_192_to_256_us=wave_us[3],after_primary_256_us=wave_us[4])

def quantile(xs,p):
    a=sorted(xs); x=(len(a)-1)*p; lo=int(x)
    return a[lo]+(a[min(lo+1,len(a)-1)]-a[lo])*(x-lo)

def csvout(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    rows=[]
    for p in sorted((RUN/'hw/runs').glob('*/*/array/*/ring.csv')):
        if not (p.parent/'success').exists():continue
        rep,n,arm=p.parent.name,p.parents[2].name,p.parents[3].name
        kern=[r for r in read(p.parent/'kernel_activity.csv') if 'random_access_kernel' in r['name']]
        assert len(kern)==1
        row=dict(platform='A100',variant=arm,ssds=int(n),rep=int(rep),stage='warmup' if json.loads((p.parent/'run.json').read_text())['split']=='warmup' else 'measured',kept=False,kernel_us=(int(kern[0]['end_ns'])-int(kern[0]['start_ns']))/1000)
        rows.append({**row,**describe(hardware(p))})
    for n in (1,4):
        candidates={'production': OLD/'model/array_trace_emu_resident_only'/str(n)}
        for name in ['fair','lane','lane_fair','fair_timing','replay_timing','active_model']:
            candidates[name]=RUN/'sim'/name/str(n)
        for variant,p in candidates.items():
            if not (p/'verified.json').exists():continue
            z=json.loads((p/'verified.json').read_text()); observations=describe(model(p/'nvme.tsv'))
            assert z['completed']==observations['commands']
            row=dict(platform='GPU-init-Storage-sim',variant=variant,ssds=n,rep=0,stage='deterministic',kept=True,kernel_us=z['cycles']/1410)
            rows.append({**row,**observations})
    groups=defaultdict(list)
    for row in rows:
        if row['stage']!='warmup':groups[row['platform'],row['variant'],row['ssds']].append(row)
    Summary=[]
    for (platform,arm,n),group in groups.items():
        if platform=='A100':
            ts=[r['kernel_us'] for r in group]; q1,q3=quantile(ts,.25),quantile(ts,.75);iqr=q3-q1
            for r in group:r['kept']=q1-1.5*iqr<=r['kernel_us']<=q3+1.5*iqr
        kept=[r for r in group if r['kept']]
        Summary.append(dict(platform=platform,variant=arm,ssds=n,measured=len(group),kept=len(kept),reps='|'.join(str(r['rep']) for r in kept),
                            **{k:statistics.median(r[k] for r in kept) for k in list(group[0])[6:]}))
    csvout(DEST/'command_intervals.csv',rows)
    csvout(DEST/'command_intervals_medians.csv',Summary)

if __name__=='__main__':main()
