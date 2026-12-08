#!/usr/bin/env python3
"""Bounded pressure, cancellation, leak and concurrent dirty-DMA gates."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import run_async_api_validation as api
import run_stage1_v2_native_validation as native

CASES = {
    'pressure': dict(submitted=32, consumed=32),
    'leak': dict(submitted=1, consumed=0, leaks=1, reaped=1),
    'cancel': dict(submitted=1, consumed=0, cancelled=1),
    'conflict': dict(submitted=1, consumed=1, conflicts=1, invalid=1),
    'concurrent_write': dict(submitted=128, consumed=128),
}


def validate(row, text, name):
    errors = []
    counters = {}
    expected = dict(leaks=0, reaped=0, cancelled=0, conflicts=0, invalid=0,
                    live=0, pending=0, **{})
    expected.update(CASES[name])
    expected.update(completed=expected['submitted'], dma_issued_bytes=expected['submitted']*512,
                    dma_completed_bytes=expected['submitted']*512)
    try:
        if row.get('status') != 'OK': errors.append('not_ok')
        for key in ('final_sim_stats_present','backend_runtime_stats_present','gids_runtime_stats_present'):
            if native.integer(row.get(key),key)!=1: errors.append('missing_final:'+key)
        if native.integer(row.get('tot_sim_cycles'),'tot_sim_cycles')<=0: errors.append('zero_cycles')
        for key in (*native.ZERO_FIELDS, 'exit_code', 'timed_out', 'max_cycle_hit',
                    'gids_completion_drain_limit_hit', 'summary_recovered_from_logs'):
            if native.integer(row.get(key), key): errors.append('not_drained:'+key)
        snapshots = re.findall(r'^GIDS async API: (.*)$', text, re.M)
        if len(snapshots) != 1: raise ValueError('missing_or_duplicate_async_snapshot')
        counters = dict(x.split('=') for x in snapshots[0].split())
        for key, value in expected.items():
            if native.integer(counters.get(key), key) != value: errors.append('counter:'+key)
        if name in ('pressure', 'concurrent_write') and not int(counters['busy']): errors.append('no_backpressure')
        if not re.search(r'async_probe mode=\d+ work=0 errors=0 independent=0', text): errors.append('payload_oracle')
        hist = re.findall(r'^GIDS async histogram: phase=(\w+) bins_log2=([0-9,]+)$', text, re.M)
        if len(hist) != 7 or {phase for phase,_ in hist}!={'prepare','dma','admission','device','cq','ready','total'} or any(len(bins.split(',')) != 64 or sum(map(int,bins.split(','))) != expected['submitted'] for _,bins in hist):
            errors.append('histogram_conservation')
        if len(re.findall(r'^GIDS async event:', text, re.M)) > 64: errors.append('trace_not_bounded')
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    return dict(status='FAIL' if errors else 'PASS', errors=errors, counters=counters,
                cycles=row.get('tot_sim_cycles'), negative_fixture=name in ('leak','conflict'))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out-dir',type=Path,required=True)
    args=p.parse_args(); root=args.out_dir.resolve(); root.mkdir(parents=True,exist_ok=False)
    capture=lambda: dict(native=native.capture_inputs(), extra=[native.scaling.file_record(p) for p in
        (Path(__file__),api.MANIFEST,api.BENCHMARK,native.GIDS/'include/gids/async.hpp')])
    inputs=capture(); native.scaling.write_json(root/'inputs.json',inputs)
    results=[]
    for name in CASES:
        out=root/name; out.mkdir()
        case=native.Case(name,'gids_async_'+name,0,0,0,65536)
        command=native.command_for(case,out,{**native.PROFILE_FLAGS['native_l2_v2'],
            'GIDS_DIRECT_IO_REQUEST_BYTES':'512','GIDS_ASYNC_TRACE_LIMIT':'64',
            'GIDS_PROGRESS_DETAIL':'compact','GIDS_PROGRESS_INTERVAL_CYCLES':'65536'})
        command+=['--gids-storage-api','explicit','--gids-direct-io-mode','1']
        for key,value in [('manifest',str(api.MANIFEST)),('gids-num-queues','2'),
                          ('gids-sq-depth','2'),('gids-cq-depth','2'),('gids-cid-count','2'),('max-cycle','10000000')]:
            command[command.index('--'+key)+1]=value
        pos=command.index('--gids-storage-window-file'); del command[pos:pos+2]
        env={k:v for k,v in os.environ.items() if not k.startswith('GIDS_')}
        with (out/'runner.log').open('w') as log:
            run=subprocess.run(command,cwd=native.GIDS,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            row=native.read_row(out/'summary.csv'); text=Path(row['stdout']).read_text()
            result=validate(row,text,name)
            result['artifacts']=[native.scaling.file_record(Path(p)) for p in (out/'summary.csv',row['stdout'],row['stderr'])]
        except (OSError,ValueError,KeyError) as exc: result=dict(status='FAIL',errors=[str(exc)])
        if run.returncode: result.update(status='FAIL'); result['errors'].append('runner_exit:'+str(run.returncode))
        result.update(case=name,command=command); results.append(result)
        print(name,result['status'],result['errors'],flush=True)
    unchanged=inputs==capture()
    passed=unchanged and all(r['status']=='PASS' for r in results)
    native.scaling.write_json(root/'report.json',dict(status='PASS' if passed else 'FAIL',inputs_unchanged=unchanged,
        results=results,hardware_mse=None,evidence_class='BOUNDED_ASYNC_HARDENING_NOT_HARDWARE_CALIBRATION'))
    return 0 if passed else 1


if __name__=='__main__': raise SystemExit(main())
