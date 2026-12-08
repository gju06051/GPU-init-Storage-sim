"""Verify the rebuilt profile, exact inputs, application outputs and prior calibration reference."""
import json
import re
from intervals import DEST, ROOT, RUN, OLD, read, csvout

rows=[]
gpu=read(DEST.parent/'bam14_warmcal_20261123/gpu_summary.csv')
stable=json.loads((RUN/'control/model_frozen.json').read_text())
for p in sorted((RUN/'control/normal').glob('*/*/*/sim/result.json')):
    z=json.loads(p.read_text())
    if z['status']=='RUNNING':continue
    mode,n,app=p.parts[-5:-2];n=int(n)
    assert z['status']=='RAN' and z['returncode']==0 and z['runtime_sha256']==stable['final_runtime'] and z['bam_range_statistics']=='off'
    before=json.loads((OLD/f'production/{n}/{app}/sim/result.json').read_text())
    assert [k['kernel'] for k in before['kernels']]==[k['kernel'] for k in z['kernels']]
    ref=next(x for x in gpu if x['ssds']==str(n) and x['program']==app and x['partition']=='validation')
    c=list(z['controllers'].values());reads=sum(int(r['reads']) for r in c);writes=sum(int(r['writes']) for r in c);done=sum(int(r['completed']) for r in c);io_bytes=sum(int(r['bytes']) for r in c)
    assert len(c)==n and reads+writes==done
    check='controller drain'
    if app=='array':
        assert (io_bytes-512*done)==256*(4096-512) and writes==0
        check='256 full-page reads; controller drain'
    if app in ('reduction','scan'):
        got=[int(t) for t in re.findall(r'total in gpu:\s*(\d+)',(p.parent/'stdout.log').read_text())]
        assert len(got)==(2 if app=='scan' else 1) and set(got)=={2147450880}
        check='sum=2147450880 (all outputs)'
    if app in ('bfs','readwrite'):
        q=p.parent.parent/'check.json'
        if not q.exists():continue
        proof=json.loads(q.read_text());assert proof['status']=='verified';check=proof['detail']
    hw=float(ref['filtered_median_us']);old_us=before['kernel_cycles']/1410;new_us=z['kernel_cycles']/1410
    rows.append(dict(workload=app,ssds=n,model=mode,historical_hw_retained=ref['kept'],historical_hw_us=hw,
                     previous_us=old_us,current_us=new_us,previous_error_pct=(old_us/hw-1)*100,current_error_pct=(new_us/hw-1)*100,
                     current_cycles=z['kernel_cycles'],launches=len(z['kernels']),completed=done,io_bytes=io_bytes,check=check))
if rows:csvout(DEST/'normal_summary.csv',rows)
