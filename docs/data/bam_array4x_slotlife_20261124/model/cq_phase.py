"""Separate primary post→poll by prior primary CQ-marker overlap. Auxiliary commands have no GPU consumer markers."""
import csv,gzip,sys
from collections import defaultdict
from pathlib import Path
from statistics import mean,median
d=Path(__file__).resolve().parent;par=d.parent;r=par.parents[2]/'AccelSim2-GIDS/gids/results'/par.name
sys.path.insert(0,str(par));from analyze import num,per_page
def read(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f))
def save(p,rows):
 if not rows:return
 t=p.with_suffix('.tmp')
 with t.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 t.replace(p)
def scores(name,n,rep,rows):
 assert len(rows)==1024
 buckets=defaultdict(list);qp=defaultdict(list)
 for x in rows:qp[int(x['dev']),int(x['qid'])].append(x)
 for q,rr in qp.items():
  rr.sort(key=lambda z:int(z['ticket']))
  for i,x in enumerate(rr):
   stamp=num(x['primary_post'])
   # Previous primary on this SQ that posted no later and has not returned from poll/dequeue.
   earlier=[z for z in rr[:i] if num(z['primary_post'])<=stamp]
   for marker in ['primary_poll_return','primary_dequeue_return']:
    outstanding=sum(num(z[marker])>stamp for z in earlier)
    buckets[marker,'none' if outstanding==0 else 'one_or_more'].append(per_page(x)['poll'])
 result=[]
 for (marker,levels),xs in buckets.items():
  result.append(dict(source=name,ssds=n,rep=rep,predecessor_unreturned=marker,stratum=levels,requests=len(xs),mean_us=mean(xs),p50_us=median(xs),share_pct=100*len(xs)/1024))
 return result
records=defaultdict(list)
for x in read(par/'native/owners.csv.gz'):
 if x['stage']=='measured' and x['kept'] in ('1','True','true'):records[int(x['ssds']),int(x['rep'])].append(x)
rr=[]
for (n,rep),rows in records.items():rr.extend(scores('gpu2',n,rep,rows))
for arm in ('base','atomicor'):
 for n in (1,4):
  p=r/'sim'/arm/str(n)/'pages.csv'
  if p.exists() and (p.parent/'result.json').exists():rr.extend(scores(arm,n,0,read(p)))
save(d/'cq_phase_runs.csv',rr)
agg=defaultdict(list)
for x in rr:agg[x['source'],x['ssds'],x['predecessor_unreturned'],x['stratum']].append(x)
rows=[]
for (arm,n,marker,level),group in sorted(agg.items()):
 rows.append(dict(source=arm,ssds=n,earlier_primary_marker=marker,at_self_cq_post=level,repeats=len(group),pages_per_run=1024,
     requests_pooled=sum(x['requests'] for x in group),requests_per_run_median=median(x['requests'] for x in group),share_pct_median=median(x['share_pct'] for x in group),
     median_run_mean_us=median(x['mean_us'] for x in group),median_run_p50_us=median(x['p50_us'] for x in group)))
save(d/'cq_phase.csv',rows)
