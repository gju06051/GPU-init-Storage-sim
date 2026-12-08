"""Join the candidate's dynamic eligible lock instructions to frozen 4x PTX."""
import csv,re,sys
from itertools import product
from pathlib import Path
d=Path(__file__).resolve().parent;repo=d.parents[3];r=repo/'AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124'
sys.path.insert(0,str(repo/'AccelSim2-GIDS/gids/scripts'));import ptx_lineinfo_map as li
rows=[]
for arm,n in product(('atomicor','atomicor_stock'),(1,4)):
 p=r/'sim'/arm/str(n)
 if not (p/'result.json').exists():continue
 f=p/'array.1.sm_90.ptx';t=(r/'model/array_lineinfo.ptx') if arm=='atomicor' else (r.parent/'bam_a100_gpu2_islip_20261123/lineinfo/array.twin.main.ptx');mp=li.Mapper([(f,t)])
 assert not li.check(mp.sim[f.name],mp.twin[f.name]);sim=mp.sim[f.name]
 mapped={int(x['pc']):int(x['ptx_line']) for x in csv.DictReader((p/'gids_pc_samples.tsv.map').open(),delimiter='\t') if x['ptx_file']==f.name}
 ordinals={tr[0]:tr[1] for fun in sim.funcs.values() for tr in fun}
 def returning_or(text):return 'atom' in text and '.or.' in text and '.b32' in text and ('.acquire.' in text or '.relaxed.' in text)
 counts={int(line):int(count) for line,count in re.findall(re.escape(f.name)+r' (\d+) : (\d+) ',(p/'gpgpu_inst_stats.txt').read_text())}
 stats=re.findall(r'gd_lock_or pc=(\d+) issued=(\d+) lanes=(\d+) accelerated=(\d+) accelerated_lanes=(\d+)',(p/'stderr.log').read_text())
 assert stats
 direct={int(pc):mapped[int(pc)] for pc,*_ in stats if int(pc) in mapped}
 trust_counts=bool(direct) and all(counts.get(direct[int(pc)])==int(lanes) for pc,_,lanes,_,_ in stats if int(pc) in direct)
 for pc,issued,lanes,count,eligible_lanes in stats:
  line=direct.get(int(pc));match='sampled_pc'
  if line is None:
   candidates=[k for k,txt in ordinals.items() if returning_or(txt) and k not in direct.values() and counts.get(k)==int(lanes)]
   if trust_counts and len(candidates)==1:line=candidates[0];match='unique opcode and dynamic lane count'
  if line is None:line=0;code='';match='unresolved'
  else:code=ordinals[line];assert returning_or(code)
  _,func,file,ln,callers=mp.resolve_chain(f,line,callers=7) if line else (None,None,None,0,[])
  frames=[(func,file,ln),*callers]
  leaf=next(((Path(f1).name,l) for _,f1,l in frames if f1 and Path(f1).name in ('nvm_parallel_queue.h','page_cache.h')),('',0))
  rows.append(dict(arm=arm,ssds=n,pc=pc,ptx_line=line or None,source_match=match,ptx=code,leaf_header=leaf[0],leaf_line=leaf[1],inline_function=func,
    issued_multi_or_single=issued,participating_lanes=lanes,eligible_same_word_multi=count,eligible_lanes=eligible_lanes))
if rows:
 fn=d/'lock_sites.csv';tmp=fn.with_suffix('.tmp')
 with tmp.open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 tmp.replace(fn)
