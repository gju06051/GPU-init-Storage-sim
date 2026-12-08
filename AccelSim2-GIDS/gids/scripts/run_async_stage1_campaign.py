#!/usr/bin/env python3
"""Gated new-runtime Stage-1 campaign: integrated three-way plus BaM raw async.

No wall timeout, no reuse of old results, no hardware accuracy claim. Run under
launch_stage1_campaign.py. Full work starts only after both pilot families pass.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import run_async_api_validation as api
import run_bam_benchmark as bam
import run_stage1_remediation as remediation
import run_stage1_v2_native_validation as native
from launch_stage1_campaign import atomic_json, utc_now

SCRIPT=Path(__file__).resolve()
PROFILES=('bam_a100_pcie4','h100_pcie5')
PRODUCTS={'bam_optane_512b_read':(1,2,4,8),'bam_samsung_4kb_read':(1,2)}


def snapshot():
    paths={SCRIPT,api.BENCHMARK,bam.BIN_DIR/'bam_iodepth-block',bam.DEVICE_MANIFEST,bam.SCALING_MANIFEST}
    for directory in (native.GIDS/'include',SCRIPT.parent):
        paths.update(p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.h','.hpp','.py'))
    return dict(native=native.capture_inputs(), extras=[native.scaling.file_record(p) for p in sorted(paths)])


def verify_gate(path):
    value=json.loads(path.read_text())
    if value.get('status')!='PASS': raise ValueError('prerequisite not PASS: '+str(path))
    inputs=json.loads((path.parent/'inputs.json').read_text())
    current=native.capture_inputs()
    # Native fixtures use a flat capture; async fixtures wrap it under native.
    captured=inputs.get('native',inputs)
    if captured.get('digest')!=current['digest']: raise ValueError('gate runtime/source identity changed: '+str(path))
    def verify_records(value):
        if isinstance(value,dict):
            if isinstance(value.get('path'),str) and 'sha256' in value:
                if native.scaling.file_record(Path(value['path']))['sha256']!=value['sha256']:
                    raise ValueError('gate input changed: '+value['path'])
            else:
                for child in value.values(): verify_records(child)
        elif isinstance(value,list):
            for child in value: verify_records(child)
    verify_records(inputs)
    return native.scaling.file_record(path)


def async_rows(root, pilot=False):
    rows=[]
    for profile,product in itertools.product(PROFILES,PRODUCTS):
        counts=(1,) if pilot else PRODUCTS[product]
        for ssds,qp,depth in itertools.product(counts,(64,128,256),(1,4)):
            producers=256 if pilot else 262144
            key=f'{profile}__{product}__ssd{ssds}__qp{qp}__iodepth{depth}__n{producers}'
            rows.append(dict(kind='raw_async',id=key,profile=profile,product=product,ssds=ssds,
                             qp=qp,depth=depth,producers=producers,out_dir=str(root/key)))
    return rows


def async_command(row):
    device=bam.load_device_profile(row['profile']+':'+row['product'])
    command=[sys.executable,str(bam.SCRIPT),'iodepth-block','--out-dir',row['out_dir'],
             '--device-profile',row['profile']+':'+row['product'],'--profile','native_l2_v2',
             '--timeout','0','--max-cycle','20000000000']
    env={'GIDS_STORAGE_DEVICE_MODEL':'per_device','GIDS_STORAGE_CONTROLLERS_PER_SSD':'1',
         'GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH':'1024','GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD':'0',
         'GIDS_METADATA_ATOMIC_TRAFFIC':'read_write','GIDS_CONTROL_LAYOUT_RESERVE_DEPTH':'4096',
         'GIDS_PROGRESS_DETAIL':'compact','GIDS_PROGRESS_DETAIL_EVERY':'60','GIDS_ASYNC_TRACE_LIMIT':'0'}
    for key,value in env.items(): command+=['--gids-env',key+'='+value]
    command+=['--','-t',str(row['producers']),'-b','32','-n',str(row['depth']),
              '-e',str(row['producers']),'-p',str(row['producers']),'-P',str(device.request_bytes),
              '-d','1024','-q',str(row['qp']//row['ssds']),'-k',str(row['ssds'])]
    return command


def run_async(row):
    command=async_command(row); out=Path(row['out_dir']); out.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    environment={k:v for k,v in os.environ.items() if not k.startswith('GIDS_')}
    with out.with_suffix('.log').open('w') as log:
        proc=subprocess.run(['/usr/bin/time','-f','wall_seconds=%e\nmax_rss_kib=%M','-o',str(out.with_suffix('.time')),*command],
            cwd=native.GIDS,env=environment,stdout=log,stderr=subprocess.STDOUT)
    result=dict(row,status='FAIL',errors=[],wall_seconds=time.monotonic()-started,runner_exit=proc.returncode)
    try:
        verdict=json.loads((out/'verdict.json').read_text())
        if verdict['status']!='PASS': result['errors']+=verdict['errors']
        summary=native.read_row(out/'raw/summary.csv'); text=Path(summary['stdout']).read_text()
        snapshots=re.findall(r'^GIDS async API: (.*)$',text,re.M)
        if not snapshots: raise ValueError('missing_async_request_snapshot')
        fields=dict(t.split('=') for t in snapshots[-1].split())
        expected=row['producers']*row['depth']
        if int(fields['submitted'])!=expected: result['errors'].append('wrong_request_count')
        result.update(counters=fields,cycles=int(summary['tot_sim_cycles']),
                      kernel_miops=expected*bam.load_device_profile(row['profile']+':'+row['product']).core_clock_mhz/int(summary['tot_sim_cycles']),
                      expected_requests=expected,hardware_mse=None)
        hist=re.findall(r'^GIDS async histogram: phase=(\w+) bins_log2=([0-9,]+)$',text,re.M)
        if len(hist)!=7 or {name for name,_ in hist}!={'prepare','dma','admission','device','cq','ready','total'}:
            result['errors'].append('missing_histograms')
        result['histograms_log2']={name:list(map(int,bins.split(','))) for name,bins in hist}
        if any(sum(bins)!=expected for bins in result['histograms_log2'].values()): result['errors'].append('histogram_conservation')
        result['artifacts']=[native.scaling.file_record(Path(p)) for p in (out/'verdict.json',out/'raw/summary.csv',summary['stdout'],summary['stderr'])]
    except (OSError,ValueError,KeyError,IndexError) as exc: result['errors'].append(str(exc))
    if proc.returncode: result['errors'].append('runner_exit')
    if not result['errors']: result['status']='PASS'
    atomic_json(out.with_suffix('.result.json'),result)
    return result


def execute(row):
    if row['kind']=='raw_async': return run_async(row)
    result=remediation.execute(row['item']); result.update(id=row['id'],kind='integrated',plan_row=row['item']['plan_row'])
    return result


def available_bytes():
    fields=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(fields['MemAvailable'].split()[0])*1024


def run_integrated_pilot(out, jobs):
    # The reused runner installs its own cancellation handlers. Restore the
    # outer campaign handler before async/full phases, including on errors.
    previous={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        return remediation.run(out,jobs)
    finally:
        for sig,handler in previous.items(): signal.signal(sig,handler)


def run_rows(root, rows, jobs, frozen, stopping):
    report=dict(status='RUNNING',jobs=jobs,expected_rows=len(rows),results=[],running=[],
                queued_rows=len(rows),hardware_mse=None,updated_utc=utc_now())
    pending=list(rows); active={}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while pending or active:
            if snapshot()!=frozen:
                report['status']='BLOCKED_INPUT_CHANGED'; pending.clear()
            if stopping: report['status']='CANCELLED'; pending.clear()
            if any(r['status']!='PASS' for r in report['results']):
                report['status']='FAIL'; pending.clear()
            while pending and len(active)<jobs and available_bytes()>32*1024**3:
                row=pending.pop(0); active[pool.submit(execute,row)]=row
            report.update(running=[r['id'] for r in active.values()],queued_rows=len(pending),updated_utc=utc_now(),
                          memory_available_bytes=available_bytes(),memory_admission_paused=bool(pending and len(active)<jobs))
            atomic_json(root/'report.json',report)
            if active:
                done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for task in done:
                    row=active.pop(task)
                    try: result=task.result()
                    except Exception as exc: result=dict(id=row['id'],status='FAIL',errors=[repr(exc)])
                    report['results'].append(result); print(result['status'],row['id'],flush=True)
            elif pending: time.sleep(5)
    if report['status']=='RUNNING': report['status']='PASS' if len(report['results'])==len(rows) and all(r['status']=='PASS' for r in report['results']) else 'FAIL'
    report.update(running=[],queued_rows=len(rows)-len(report['results']),finished_utc=utc_now())
    atomic_json(root/'report.json',report)
    return report


def analysis(report):
    groups={}
    for row in report['results']:
        if row.get('kind')=='raw_async' and row['status']=='PASS':
            key=(row['profile'],row['product'],row['qp'],row['depth'])
            groups.setdefault(key,[]).append(row)
    contrasts=[]
    for key,rows in sorted(groups.items()):
        rows.sort(key=lambda r:r['ssds']); base=rows[0]
        for row in rows:
            contrasts.append(dict(profile=key[0],product=key[1],qp=key[2],iodepth=key[3],ssds=row['ssds'],
                kernel_miops=row['kernel_miops'],speedup_vs_smallest=row['kernel_miops']/base['kernel_miops'],
                busy_polls=int(row['counters']['busy']),cycles=row['cycles'],
                retire_latency_core_cycle_bounds={str(q):quantile_bounds(row['histograms_log2']['total'],q) for q in (0.5,0.95,0.99)}))
    integrated=[]; threeway={}; relief=[]
    for row in report['results']:
        if row.get('kind')!='integrated' or row['status']!='PASS': continue
        plan=row['plan_row']; summary=row['summary']; cycles=int(summary['tot_sim_cycles'])
        data=dict(id=row['id'],profile=plan['profile'],product=plan['product'],ssds=plan['ssd_count'],
                  mode=plan['mode'],feature=row['feature'],variation=plan['variation'],cycles=cycles,
                  logical_miops=plan['logical_requests']*plan['core_clock_mhz']/cycles,
                  pressure={k:v for k,v in summary.items() if k.startswith('gids_') and any(s in k for s in ('wait_cycles','occupancy','admission_blocks','memory_full'))})
        integrated.append(data)
        if plan['variation']=='baseline' and row['feature']=='native_full':
            threeway.setdefault((plan['profile'],plan['product'],plan['ssd_count']),{})[plan['mode']]=data
    for row in integrated:
        if row['variation']=='baseline': continue
        baseline=threeway.get((row['profile'],row['product'],row['ssds']),{}).get(row['mode'])
        if baseline:
            relief.append(dict(id=row['id'],reference=baseline['id'],variation=row['variation'],
                               cycle_speedup=baseline['cycles']/row['cycles'],pressure_before=baseline['pressure'],pressure_after=row['pressure']))
    groups3=[dict(profile=key[0],product=key[1],ssds=key[2],complete=set(modes)=={'direct_raw','cache_api_only','full_cold_storage'},
                  modes={mode:dict(id=r['id'],cycles=r['cycles'],logical_miops=r['logical_miops']) for mode,r in modes.items()})
             for key,modes in sorted(threeway.items())]
    return dict(status='DESCRIPTIVE_NOT_HARDWARE_CALIBRATION',hardware_mse=None,async_scaling=contrasts,
        integrated_rows=integrated,three_way=groups3,resource_relief=relief,
        note='Compare within product/request size only. QP256 is BaM API sensitivity, not a SwarmIO artifact claim. Integrated relief remains separately labeled.')


def quantile_bounds(bins, quantile):
    if len(bins)!=64 or not 0<quantile<=1 or any(type(n) is not int or n<0 for n in bins):
        raise ValueError('invalid histogram or quantile')
    total=sum(bins)
    if not total: return None
    target=math.ceil(quantile*total); cumulative=0
    for i,count in enumerate(bins):
        cumulative+=count
        if cumulative>=target: return [0 if i==0 else 1<<i,(1<<(i+1))-1]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=len(os.sched_getaffinity(0)))
    p.add_argument('--gate',type=Path,action='append',required=True)
    args=p.parse_args()
    if not 1<=args.jobs<=len(os.sched_getaffinity(0)): p.error('jobs must fit CPU affinity')
    if len(set(path.resolve() for path in args.gate))<4: p.error('supply distinct API, hardening, read-only and native-writeback gates')
    gates=[verify_gate(path.resolve()) for path in args.gate]
    root=args.out_dir.resolve(); root.mkdir(parents=True,exist_ok=False)
    frozen=snapshot(); atomic_json(root/'inputs.json',frozen)
    atomic_json(root/'launch_contract.json',dict(jobs=args.jobs,cpu_affinity=sorted(os.sched_getaffinity(0)),
        gates=gates,wall_timeout=0,full_producers=262144,hardware_mse=None))
    stopping=[]
    signal.signal(signal.SIGTERM,lambda sig,frame:stopping.append(sig))
    signal.signal(signal.SIGINT,lambda sig,frame:stopping.append(sig))
    # Exercise the actual runtime configuration before expanding the fan-out.
    # A dry-run only validates launcher syntax, not simulator environment rules.
    preflight=root/'async_preflight'; preflight.mkdir()
    rows=async_rows(preflight/'runs',True)[:1]
    atomic_json(preflight/'plan.json',dict(rows=rows))
    if run_rows(preflight,rows,1,frozen,stopping)['status']!='PASS': return 1
    ap=root/'async_pilot'; ap.mkdir(); rows=async_rows(ap/'runs',True)
    atomic_json(ap/'plan.json',dict(rows=rows))
    if stopping or run_rows(ap,rows,args.jobs,frozen,stopping)['status']!='PASS': return 1
    # Existing integrated gate retains its exact pairwise equivalence checks.
    pilot=root/'integrated_pilot'; remediation.prepare(pilot,'smoke',1024)
    if stopping or run_integrated_pilot(pilot,args.jobs): return 1
    full=root/'full'; full.mkdir()
    integrated=remediation.prepare(full/'integrated','full',262144,pilot/'report.json')
    old=[dict(kind='integrated',id=r['review_id'],item=r) for r in integrated['rows']]
    new=async_rows(full/'raw_async')
    # Interleave families so 64 workers cover both without separate CPU pools.
    rows=[row for pair in itertools.zip_longest(old,new) for row in pair if row is not None]
    atomic_json(full/'plan.json',dict(rows=rows,jobs=args.jobs,timeout_seconds=0,hardware_mse=None))
    report=run_rows(full,rows,args.jobs,frozen,stopping)
    atomic_json(full/'analysis.json',analysis(report))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__': raise SystemExit(main())
