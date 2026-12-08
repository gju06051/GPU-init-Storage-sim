"""Bound producer work after its timestamp and before issuing the CQ phase store.

In a worker's serial post loop, each batch timestamps once and issues all
its phase stores before it visits the next batch. The sum of elapsed batch
intervals is at most the queue's total timed CQ work. The largest observed
primary multiplicity sharing (queue, post timer) bounds every individual
batch, even if multiple batches happened to use the same timer value.
This does not bound memory visibility after a store instruction is issued.
"""
import csv
from pathlib import Path
from collections import defaultdict,Counter
d=Path(__file__).resolve().parent;docs=d.parent;r=docs.parents[2]/'AccelSim2-GIDS/gids/results'/docs.name
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
rows=[]
for tag,stats,raw in [('owners',docs/'native',r/'hw'),('stages',docs/'native/sqstage',r/'hw/sqstage')]:
 for run in read(stats/'runs.csv'):
  if run['kept']!='1':continue
  n=int(run['ssds']);rep=int(run['rep']);base=raw/'runs/4'/str(n)/f'{rep:02}'
  if not (base/'queue_stats.csv').exists():base=raw/'runs'/str(n)/f'{rep:02}'
  ring=read(base/'ring.csv');qs=read(base/'queue_stats.csv'); per_ctrl=len(qs)//n
  assert per_ctrl*n==len(qs)
  tallies=defaultdict(Counter);allcmd=Counter()
  for op in ring:
   key=int(op['dev'])*per_ctrl+int(op['qid'])-1;allcmd[key]+=1
   if int(op['nlb'])==8:tallies[key][op['post_lo']]+=1
  assert sum(sum(x.values()) for x in tallies.values())==1024
  maximum=work=bound=0
  for q in qs:
   i=int(q['queue']);assert allcmd[i]==int(q['completed'])
   cost=int(q['t_cqe_ns']);work+=cost
   k=max(tallies[i].values(),default=0);maximum=max(maximum,k)
   bound+=k*cost
  rows.append(dict(diagnostic=tag,ssds=n,rep=rep,primaries=1024,all_commands=len(ring),producer_cqe_work_ns=work,
       maximum_timestamp_primary_batch=maximum,upper_mean_post_to_phase_store_issue_us=bound/(1024*1000)))
p=d/'post_bound.csv'
with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
