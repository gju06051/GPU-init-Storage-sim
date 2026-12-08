"""Attribute periodic warp-PC samples to the inlined primary read_data call sites."""
import csv,json,os,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
d=Path(__file__).resolve().parent;repo=d.parents[3];r=repo/'AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124'
sys.path.insert(0,str(repo/'AccelSim2-GIDS/gids/scripts'))
import ptx_lineinfo_map as li
if '--rebuild-twin' in sys.argv:
 build=json.loads((r/'sim/build/build_command.json').read_text())
 first=build.index('-gencode'); macros=build.index('-DGPU_UBENCH_SIM_DEVICE')
 source=build.index(str(r/'hw/src/array/main.cu'))
 command=[*build[:first],'-arch=compute_90','-ptx','-lineinfo',*build[macros:source+1],'-o',str(r/'model/array_lineinfo.ptx')]
 subprocess.run(command,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
def tbl(p,rows):
 if not rows:return
 t=p.with_suffix('.tmp')
 with t.open('w')as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 t.replace(p)
def phase(ln):
 if ln==2080:return 'get_cid'
 if 2084<=ln<=2091:return 'build_command'
 if ln==2092:return 'sq_enqueue'
 if ln==2097:return 'cq_poll'
 if ln==2102:return 'cq_tail_add_before_dequeue'
 if ln==2103:return 'pc_q_head_read'
 if ln==2104:return 'shared_pc_q_tail_add'
 if ln==2106:return 'cq_dequeue'
 return ''
allrows=[];sums=[]
for arm in ('base','atomicor'):
 for n in (1,4):
  cell=r/'sim'/arm/str(n)
  if not (cell/'result.json').exists():continue
  f=cell/'array.1.sm_90.ptx';t=r/'model/array_lineinfo.ptx'
  mapper=li.Mapper([(f,t)])
  assert not li.check(mapper.sim[f.name],mapper.twin[f.name])
  mp={int(x['pc']):x for x in csv.DictReader((cell/'gids_pc_samples.tsv.map').open(),delimiter='\t') if x['ptx_file']==f.name}
  leaf=defaultdict(Counter);counts=Counter();total=0
  with (cell/'gids_pc_samples.tsv').open() as raw:
   src=csv.DictReader((l for l in raw if not l.startswith('#')),delimiter='\t')
   by_pc=defaultdict(list)
   for x in src:
    assert x['kernel_uid']=='1';total+=int(x['samples']);by_pc[int(x['pc'])].append(x)
  for pc,rec in by_pc.items():
   if pc not in mp:continue
   m=mp[pc];ln=int(m['ptx_line'])
   _,func,file,line,callers=mapper.resolve_chain(f,ln,max_depth=12,callers=7)
   frames=[(func,file,line),*callers]
   st=next((phase(l) for _,f1,l in frames if f1 and Path(f1).name=='page_cache.h' and phase(l)),'')
   if not st:continue
   project=next(((Path(h).name,l) for _,h,l in frames if h and Path(h).name in ('nvm_parallel_queue.h','page_cache.h')),('unknown',0))
   for x in rec:
    samples=int(x['samples']);counts[st]+=samples;leaf[st,project[0],project[1],x['state']][pc]+=samples
  for (st,fn,ln,state),c in sorted(leaf.items()):
   v=sum(c.values());allrows.append(dict(arm=arm,ssds=n,phase=st,header=fn,line=ln,state=state,samples=v,phase_samples=counts[st],pc_samples_total=total,dominant_pc=c.most_common(1)[0][0],phase_pct=100*v/counts[st]))
  for st,v in sorted(counts.items()):sums.append(dict(arm=arm,ssds=n,phase=st,samples=v,all_sample_denominator=total))
tbl(d/'pc_phases.csv',allrows);tbl(d/'pc_phase_totals.csv',sums)
