from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import csv,gzip,hashlib,io,json,math,shutil
R=Path(__file__).resolve().parent
D=R.parents[5]/'docs/data/bam_array4x_slotlife_20261124/native/handoff_fine'
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def quant(v,p):
    a=sorted(v);i=(len(a)-1)*p;j=int(i);return a[j] if i==j else a[j]+(i-j)*(a[j+1]-a[j])
def save(p,vs):
    t=p.with_suffix('.tmp')
    with t.open('w') as f:w=csv.DictWriter(f,fieldnames=vs[0]);w.writeheader();w.writerows(vs)
    t.replace(p)
def calc():
    D.mkdir(exist_ok=True,parents=True)
    results=[];aggregates=[];fail=[]; sample_total=0; valid=[]; by_trial=[]
    for run in sorted((R/'runs').glob('*')):
        if not (run/'run.json').exists():continue
        meta=json.loads((run/'run.json').read_text());args=meta['argv'];n,mode,placement=int(args[1]),args[2],args[3]
        if meta['rc']:fail.append(dict(placement=placement,pairs=n,mode=mode,rc=meta['rc'],diagnostic=(run/'stderr.log').read_text().splitlines()[-1]));continue
        rs=rows(run/'trace.csv');warm,meas,trials=map(int,args[4:]);assert len(rs)==n*(warm+meas)*trials
        activities=rows(run/'kernel_activity.csv')
        assert len([v for v in activities if 'control_handoff' in v['name']])==trials
        seen=set(); kept=[]; sm=set(); matching=[];pairs=defaultdict(list)
        for row in rs:
            x={k:(v if k in ('placement','mode') else int(v)) for k,v in row.items()};tr=x['trial'];pair=x['pair'];seq=x['seq'];key=tr,pair,seq
            assert key not in seen and x['forward_polls']>0 and x['ack_polls']>0
            seen.add(key);same=x['producer_sm']==x['consumer_sm'];sm.add((tr,pair,x['producer_sm'],x['consumer_sm']))
            if placement=='same':assert same
            x['same_sm']=same;x['kept']=bool(tr>0 and seq>warm)
            x['fwd_low_ns']=x['seen']-x['post'];x['fwd_high_ns']=x['seen']-x['pre'];x['release_store_ns']=x['post']-x['pre']
            x['ack_low_ns']=x['ackseen']-x['ackpost'];x['ack_high_ns']=x['ackseen']-x['ackpre'];x['roundtrip_ns']=x['ackseen']-x['pre']
            x['payload_mismatch']=x['value']!=x['expected']
            if mode=='acquire':assert not x['payload_mismatch']
            assert x['fwd_high_ns']>=0 and x['release_store_ns']>=0 and x['fwd_high_ns']>=x['fwd_low_ns']
            results.append(x)
            if x['kept']:kept.append(x);pairs[tr,pair].append(x)
        assert len(sm)==n*trials and len(kept)==n*meas*(trials-1)
        sample_total+=len(kept);valid.append(run.name)
        for (tr,pair),v in pairs.items():
            assert len(v)==meas
            by_trial.append(dict(placement=placement,pairs=n,mode=mode,trial=tr,pair=pair,producer_sm=v[0]['producer_sm'],consumer_sm=v[0]['consumer_sm'],
                     fwd_low_median_ns=median(k['fwd_low_ns'] for k in v),fwd_high_median_ns=median(k['fwd_high_ns'] for k in v),
                     ack_low_median_ns=median(k['ack_low_ns'] for k in v),rtt_median_ns=median(k['roundtrip_ns'] for k in v)))
        for same in sorted({x['same_sm'] for x in kept}):
            xs=[x for x in kept if x['same_sm']==same]
            ticks=sorted({x[k] for x in xs for k in ('pre','post','seen','ackpre','ackpost','ackseen')}); tick_gcd=0
            for aa,bb in zip(ticks,ticks[1:]):tick_gcd=math.gcd(tick_gcd,bb-aa)
            a=dict(placement=placement,pairs=n,mode=mode,same_sm=int(same),n=len(xs),observed_timer_gcd_ns=tick_gcd,trials=len({x['trial'] for x in xs}),
                   pair_trials=len({(x['pair'],x['trial']) for x in xs}),sm_pairs=len({(x['producer_sm'],x['consumer_sm']) for x in xs}),
                   payload_mismatches=sum(x['payload_mismatch'] for x in xs),negative_fwd_lower=sum(x['fwd_low_ns']<0 for x in xs))
            for k in ('fwd_low_ns','fwd_high_ns','release_store_ns','ack_low_ns','ack_high_ns','roundtrip_ns','forward_polls','ack_polls'):
                vs=[x[k] for x in xs];a[k+'_mean']=sum(vs)/len(vs);a[k+'_p50']=median(vs);a[k+'_p95']=quant(vs,.95)
            aggregates.append(a)
    if aggregates:save(D/'summary.csv',aggregates);save(D/'pair_trials.csv',by_trial)
    if fail:save(D/'failures.csv',fail)
    if not (R/'complete').exists():return
    assert not (R/'released_pids.txt').read_text().strip() and len(valid)+len(fail)==12
    path=D/'samples.csv.gz'
    with path.open('wb') as out,gzip.GzipFile(fileobj=out,mode='wb',mtime=0) as z,io.TextIOWrapper(z,encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    for name in ('probe.cu','resources.txt','hash.txt','released.csv','released_pids.txt','before.csv','same_device_code.json'):shutil.copyfile(R/name,D/name)
    (D/'protocol.json').write_text(json.dumps(dict(physical_gpu=2,probe_variant="host-only CUPTI concurrent-kernel activity enabled; device machine code same as bare",emulator_controllers=0,independent=True,source='probe.cu',complete_cells=valid,failed_cells=fail,
        accepted=sample_total,all_sample_count=len(results),clock='ns, %globaltimer, no frequency multiplier',scopes='release.gpu.global ordinary store; receiver ld.acquire.gpu.global or ld.relaxed.gpu.global; ACK release→acquire',
        threads_per_block=32,participant_lanes=1,field_spacing_bytes=128,pair_stride_bytes=512,warm='discard entire first kernel trial; in other 4 trials discard first 16 sequences per pair and retain next 64',timing='source pre/post around st.release brackets observed instruction, receiver seen after successfully observing seq. Lower/upper = seen−post/seen−pre. This measures producer issue to receiver observation with polling and scheduling, not isolated memory visibility latency.',timer_granularity='Observed per-cell GCD of distinct physical timestamps is recorded. Zero differences at that resolution include sub-tick latency.',pci='0000:05:00.0',run_root='AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124/hw/handoff_fine/runs'),indent=2)+'\n')
    print(len(valid),len(fail),sample_total)
if __name__=='__main__':calc()
