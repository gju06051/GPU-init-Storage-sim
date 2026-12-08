"""Check modeled PATTERN worker charges against every completed command."""
from collections import defaultdict
from pathlib import Path
import csv,json,re
d=Path(__file__).resolve().parent;root=d.parents[3]/'AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/sim'
rows=[]
for res in sorted(root.glob('worker130*/*/result.json')):
 p=res.parent; opts=(p/'gpgpusim.config').read_text()
 assert re.search(r'^-gpgpu_nvme_emu_payload_ps_per_byte\s+130$',opts,re.M)
 text=(p/'stdout.log').read_text();stats=dict(re.findall(r'gids_nvme_emu\[(\d+)\].*?payload_work_ps=(\d+)',text))
 totals=defaultdict(lambda:[0,0,0])
 with (p/'nvme.tsv').open() as f:
  for r in csv.DictReader(f,delimiter='\t'):
   b=int(r['nlb'])*512; t=totals[r['controller']];assert b in (512,4096)
   t[0]+=b==4096;t[1]+=b==512;t[2]+=b
 assert totals.keys()==stats.keys()
 for ctrl,(primary,aux,payload) in sorted(totals.items()):
  assert int(stats[ctrl])==payload*130
  rows.append(dict(arm=p.parent.name,ssds=p.name,controller=ctrl,primary=primary,auxiliary=aux,payload_bytes=payload,charged_ps=stats[ctrl],ps_per_byte=130))
if rows:
 t=d/'worker_work.tmp'
 with t.open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 t.replace(d/'worker_work.csv')
