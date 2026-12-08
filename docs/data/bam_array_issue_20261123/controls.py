"""Match each array intervention to its own GPU 2 reference and audit the simulated I/O."""
import csv
from pathlib import Path
import json
import re
import sys
from intervals import ROOT, RUN, DEST, OLD, csvout, read

def result(profile,n):
    if profile=='production': p=OLD/f'production/{n}/array/sim/result.json'
    elif profile=='active_model':p=RUN/f'control/normal/current/{n}/array/sim/result.json'
    else:p=RUN/f'control/{profile}/{n}/sim/result.json'
    if not p.is_file():return
    z=json.loads(p.read_text())
    if z['status']!='RAN':return
    assert z['returncode']==0 and not z['errors'] and len(z['controllers'])==n and z['bam_range_statistics']=='off'
    c=list(z['controllers'].values()); done=sum(int(r['completed']) for r in c); size=sum(int(r['bytes']) for r in c)
    assert sum(int(r['reads']) for r in c)==done and sum(int(r['writes']) for r in c)==0
    primary, rem=divmod(size-512*done,4096-512);assert rem==0 and primary==256
    return dict(cycles=z['kernel_cycles'],primary=primary,secondary=done-primary,bytes=size,sha256=z['runtime_sha256'])

def traced(d,n):
    p=d/'verified.json'
    if not p.exists() or not (d/'nvme.tsv').exists():return
    data=read(d/'nvme.tsv','\t');counts=[int(r['nlb']) for r in data]
    if len(counts)<256:return
    assert set(counts)<={1,8} and counts.count(8)==256 and len({r['slba'] for r in data if r['nlb']=='8'})==256
    z=json.loads(p.read_text())
    return dict(cycles=z['cycles'],primary=256,secondary=counts.count(1),bytes=sum(counts)*512,sha256='')
def main():
    measures=read(DEST/'command_intervals_medians.csv')
    comparisons=[]
    hist=read(DEST.parent/'bam14_warmcal_20261123/gpu_summary.csv')
    for n in [1,4]:
        oldgpu=float(next(r for r in hist if r['program']=='array' and int(r['ssds'])==n and r['partition']=='validation')['filtered_median_us'])
        profiles={'production':'ring','hoist_off':'ring','no_second_read':'nosecond','all_slots':'capacity256','stride1':'ring','fullrate':'ring','fair':'ring','lane_fair':'ring','fair_timing':'ring','active_model':'ring','active_no_second_read':'nosecond','active_all_slots':'capacity256'}
        for profile,arm in profiles.items():
            matched=next((r for r in measures if int(r['ssds'])==n and r['variant']==arm),{})
            m=result(profile,n) if profile in ['production','hoist_off','no_second_read','all_slots','active_model','active_no_second_read','active_all_slots'] else traced(RUN/f'sim/{profile}/{n}',n)
            if m is None: continue
            us=m['cycles']/1410;gpu=float(matched['kernel_us']) if matched else None
            comparisons.append(dict(ssds=n,model=profile,reference_arm=arm,measured=matched.get('measured',''),retained=matched.get('kept',''),
                gpu_us=gpu if gpu is not None else '',sim_us=us,error_pct=(us/gpu-1)*100 if gpu else '',
                previous_reference_us=oldgpu if arm=='ring' else '',error_vs_previous_reference_pct=(us/oldgpu-1)*100 if arm=='ring' else '',**m))
    csvout(DEST/'array_comparisons.csv',comparisons)
    retained={ (r['variant'],int(r['ssds']),int(i)) for r in measures if r['platform']=='A100' for i in r['reps'].split('|')}
    stats=[]
    for p in RUN.glob('hw/runs/*/*/array/*/slot_ticket.csv'):
        arm,n,rep=p.parents[3].name,int(p.parents[2].name),int(p.parent.name)
        if (arm,n,rep) not in retained:continue
        raw=read(p)[0]; count=int(raw['attempts'])
        assert (int(raw['after'])-int(raw['before']))%2**32==count
        stats.append(dict(platform='A100',variant=arm,ssds=n,rep=rep,slot_attempts=count,attempts_per_primary=count/256))
    sys.path.insert(0,str(ROOT/'AccelSim2-GIDS/gids/scripts'))
    import ptx_lineinfo_map as mapping
    twin=RUN/'control/array.twin.ptx'
    checks=[]
    for n in [1,4]:
        for arm,sim_dir,reader in [
                ('ring',OLD/f'production/{n}/array/sim', RUN/f'control/slot_probe/64/{n}'),
                ('capacity256',RUN/f'control/all_slots/{n}/sim',RUN/f'control/slot_probe/256/{n}'),
                ('fair',RUN/f'sim/fair/{n}',None),('active_model',RUN/f'control/normal/current/{n}/array/sim',None),
                ('active_all_slots',RUN/f'control/active_all_slots/{n}/sim',None)]:
            ptx=sim_dir/'array.1.sm_90.ptx'; hist=sim_dir/'gpgpu_inst_stats.txt'
            verification=sim_dir/'result.json'
            if not hist.is_file() or (verification.exists() and json.loads(verification.read_text())['status']!='RAN'):continue
            assert not mapping.check(mapping.parse(ptx),mapping.parse(twin))
            mapper=mapping.Mapper([(ptx,twin)])
            # Each participating PTX thread increments the instruction counter (cuda-sim.cc).
            def from_hist(path):
                lane_counts={int(k):int(v) for k,v in re.findall(r'^array\.1\.sm_90\.ptx (\d+) : (\d+)',path.read_text(),re.M)}
                lines=[i for i,line in enumerate(ptx.read_text().splitlines(),1) if line.strip().startswith('atom.add.relaxed.gpu.u32') and mapper.resolve_chain(ptx,i)[3]==1807]
                return sum(lane_counts.get(i,0) for i in lines)
            count=from_hist(hist)
            assert count>=256
            stats.append(dict(platform='GPU-init-Storage-sim',variant=arm,ssds=n,rep=0,slot_attempts=count,attempts_per_primary=count/256))
            if reader is not None and (reader/'counts.json').exists():
                z=json.loads((reader/'counts.json').read_text())
                matched=from_hist(reader/'sim/gpgpu_inst_stats.txt')
                assert z['ptx_match'] and matched==z['attempts']
                checks.append(dict(ssds=n,slots=z['slots'],host_before=z['before'],host_after=z['after'],readback_attempts=matched,original_attempts=count,readback_cycles=z['cycles'],original_cycles=result('production' if arm=='ring' else 'all_slots',n)['cycles']))
    if checks:csvout(DEST/'slot_counter_crosscheck.csv',checks)
    if stats:csvout(DEST/'slot_attempts.csv',stats)
if __name__=='__main__':main()
