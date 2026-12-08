"""Bound the number of slots in a successful primary CQ scan from completed dequeues."""
from collections import defaultdict
import csv,gzip
from pathlib import Path
from statistics import mean,median
d=Path(__file__).resolve().parent;par=d.parent;base=par.parents[2]/'AccelSim2-GIDS/gids/results'/par.name
def lines(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f))
def timer(x):
 try:return int(x)
 except ValueError:return float(x)
def calc(rows,src,n,rep):
 assert len(rows)==1024
 qs=defaultdict(list)
 for z in rows:qs[(z['dev'],z['qid'])].append(z)
 buckets=defaultdict(list)
 for q in qs.values():
  q.sort(key=lambda x:int(x['ticket']))
  for i,self in enumerate(q):
   ticket=int(self['ticket']);entry=timer(self['enqueue_return_poll_enter'])
   # A returned dequeue passed its own CQ slot. Only primary returns were
   # instrumented. With no queue wrap and FIFO completions, the largest known
   # consumed primary ticket is a conservative lower bound on the head.
   known=max((int(z['ticket']) for z in q[:i] if timer(z['primary_dequeue_return'])<entry),default=-1)
   limit=ticket-known
   assert 1<=limit<=1024
   bucket='one' if limit==1 else 'two_to_four' if limit<=4 else 'five_plus'
   buckets[bucket].append((float(self['post_and_enter_to_poll_return'])/1000,limit))
 return [dict(source=src,ssds=n,rep=rep,upper_scan_slots=k,requests=len(v),post_and_enter_to_poll_return_mean_us=mean(x for x,_ in v),p50_us=median(x for x,_ in v)) for k,v in sorted(buckets.items())]
groups=defaultdict(list)
for z in lines(par/'native/sqstage/owners.csv.gz'):
 if z['kept']=='1':groups[int(z['ssds']),int(z['rep'])].append(z)
out=[]
for (n,rep),rs in groups.items():
 qraw=base/'hw/sqstage/runs/4'/str(n)/f'{rep:02}'/'ring.csv'
 if not qraw.exists():qraw=base/'hw/sqstage/runs'/str(n)/f'{rep:02}'/'ring.csv'
 qmaps=defaultdict(list)
 for z in lines(qraw):qmaps[z['dev'],z['qid']].append((int(z['ticket']),int(z['post_lo'])))
 for q in qmaps.values():
  q.sort();assert len(q)<=1024 and [t for t,_ in q]==list(range(len(q)))
  assert all(((b-a)&0xffffffff)<(1<<31) for (_,a),(_,b) in zip(q,q[1:]))
 out+=calc(rs,'gpu2',n,rep)
for n in [1,4]:
 p=base/'sim/sqstages'/str(n)
 if (p/'result.json').exists():out+=calc(lines(p/'pages.csv'),'sim',n,0)
if out:
 with (d/'cq_position.csv').open('w')as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
