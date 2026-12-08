"""Summarize CPU-simulated and GPU2 independent release/lock controls from saved raw files."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,median
import csv,hashlib,json,math,re,subprocess
D=Path(__file__).resolve().parent
repo=D.parents[3];R=repo/'AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124'
M=R/'model'
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def table(p,rows):
 if not rows:return
 tmp=p.with_suffix('.tmp')
 with tmp.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 tmp.replace(p)
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def handoff():
 rows=[]
 source=[]
 for arm in ('base','release'):source += [(arm,p) for p in sorted((M/'handoff'/arm).glob('*/samples.csv'))]
 for arm in ('handoff','handoff_fine'):
  source += [(arm,p) for p in sorted((R/'hw'/arm/'runs').glob('*/trace.csv')) if (p.parent/'success').exists()]
 for arm,path in source:
  native=arm in ('handoff','handoff_fine')
  data=[s for s in read(path) if s['warm']=='0' and (not native or s['trial']!='0')]
  assert data and all(s['value']==s['expected'] for s in data)
  for same in sorted({s['producer_sm']==s['consumer_sm'] for s in data}):
   r=[s for s in data if (s['producer_sm']==s['consumer_sm'])==same]
   v=r[0];n=int(v['pairs'])
   group=dict(source=arm,placement=v['placement'],pairs=n,mode=v['mode'],actual_same_sm=int(same),
      records=len(r),trials=len({s['trial'] for s in r}),payload_mismatches=0)
   stamps={int(s[k]) for s in r for k in ('pre','post','seen','ackpre','ackpost','ackseen')}
   group['timer_grid_gcd_ns']=math.gcd(*[b-a for a,b in zip(sorted(stamps),sorted(stamps)[1:])])
   for name,a,b in [('forward_upper_ns','seen','pre'),('forward_lower_ns','seen','post'),('sender_bracket_ns','post','pre'),
         ('ack_upper_ns','ackseen','ackpre'),('ack_lower_ns','ackseen','ackpost'),('rtt_ns','ackseen','pre'),('forward_polls','forward_polls',None),('ack_polls','ack_polls',None)]:
    t=[int(s[a])-(int(s[b]) if b else 0) for s in r];group[name+'_mean']=mean(t);group[name+'_p50']=median(t)
   group['raw_sha256']=hashfile(path);rows.append(group)
 table(D/'handoff.csv',rows)
def winners():
 rows=[]; sources=[]
 for a in ('base','lock'):
  sources += [(a,p) for p in sorted((M/'lock'/a).glob('*/raw.csv')) if (p.parent/'stderr.log').exists() and 'PASS' in (p.parent/'stderr.log').read_text()]
 p=R/'hw/lock/trace.csv'
 if p.exists() and (p.parent/'stderr.log').exists() and 'PASS' in (p.parent/'stderr.log').read_text():sources.append(('gpu2',p))
 for a,p in sources:
  buckets=defaultdict(lambda:defaultdict(list))
  for x in read(p):
   k=x['op'],x['layout'],int(x['warps']),x['mask']
   buckets[k][int(x['trial']),int(x['cta'])].append((int(x['warp']),int(x['lane']),int(x['success_round']),int(x['attempts'])))
  for (op,layout,n,mask),cases in buckets.items():
   lanes=[i for i in range(32) if int(mask,16)&(1<<i)]; pairs_low=pairs_total=0; low=high=0;firstw=[]; low_attempt=[]; high_attempt=[]
   for ev in cases.values():
    assert len(ev)==len(lanes)*n and all(t==q for _,_,t,q in ev)
    if layout=='private':assert all(t==1 for _,_,t,_ in ev);continue
    assert sorted(t for _,_,t,_ in ev)==list(range(1,1+len(ev)))
    winner=next(e for e in ev if e[2]==1);firstw.append(winner[0]);low+=winner[1]==lanes[0];high+=winner[1]==lanes[-1]
    for w in range(n):
     by_lane=sorted((l,t) for ww,l,t,_ in ev if ww==w)
     low_attempt.append(by_lane[0][1]);high_attempt.append(by_lane[-1][1])
     for i,(_,rank) in enumerate(by_lane):
      for _,after in by_lane[i+1:]:
       pairs_total+=1;pairs_low+=rank<after
   rows.append(dict(source=a,op=op,layout=layout,warps=n,mask=mask,groups=len(cases),rows=sum(map(len,cases.values())),eligible_lanes_per_warp=len(lanes),
      first_low_lane=low if firstw else '',first_high_lane=high if firstw else '',first_warp_histogram='|'.join(str(firstw.count(i)) for i in range(n)) if firstw else '',
      per_warp_lane_pairs=pairs_total if firstw else '',lower_lane_won_first=pairs_low if firstw else '',
      low_lane_mean_attempts=mean(low_attempt) if firstw else '',high_lane_mean_attempts=mean(high_attempt) if firstw else '',
      private_one_attempt=(sum(map(len,cases.values())) if layout=='private' else '')))
 table(D/'lock_order.csv',rows)
if __name__=='__main__':handoff();winners()
