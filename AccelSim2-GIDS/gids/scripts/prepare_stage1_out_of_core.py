#!/usr/bin/env python3
"""Prepare (never launch) fixed-1-GiB-cache, genuinely larger working sets.

Keep 262144 logical producers and QP128/QD1024. Increase reads per producer,
not a tiny cache. Only the existing deterministic permutation is claimed;
sequential/skewed distributions require separate implementation/validation.
"""
import argparse
import copy
from pathlib import Path

import run_stage1_v2_review as review
from launch_stage1_campaign import atomic_json
from run_stage1_remediation import CONTRACT


def geometry(request_bytes, ratio, producers=262144, cache_bytes=1 << 30, ssds=2):
    if ratio not in (2, 4) or request_bytes not in (512, 4096):
        raise ValueError('supported ratios 2/4 and 512/4096-byte records only')
    dataset_bytes = ratio * cache_bytes
    pages = dataset_bytes // request_bytes
    assert pages % producers == 0 and pages % ssds == 0
    assert (producers * (pages // producers) * request_bytes) > cache_bytes
    return dict(cache_bytes=cache_bytes, dataset_bytes=dataset_bytes, ratio=ratio,
                producers=producers, reads_per_thread=pages // producers,
                passes=2, requests_per_pass=pages, total_requests=pages * 2,
                pages_per_ssd=pages // ssds, total_pages=pages, ssds=ssds)


def replace_env(command, name, value):
    positions=[i for i,t in enumerate(command) if t.startswith(name+'=')]
    if len(positions)>1: raise ValueError('ambiguous environment: '+name)
    if positions: command[positions[0]]=name+'='+str(value)
    else: command.extend(('--extra-env',name+'='+str(value)))


def prepare(out):
    if out.exists(): raise ValueError('choose a new output directory')
    spec,parent,base=review.load_inputs()
    originals=review.build_plan(spec,parent,base,out,suite='scaling',full=True,counts={2})
    rows=[]
    for original in originals:
        if original['plan_row']['mode']!='full_cold_storage': continue
        for ratio in (2,4):
            row=copy.deepcopy(original)
            g=geometry(row['plan_row']['request_bytes'],ratio)
            key=f"{row['plan_row']['profile']}__{row['plan_row']['product']}__working_set_{ratio}x"
            row['out_dir']=str(out/'rows'/key)
            row['feature_environment'].update(CONTRACT,GIDS_PROGRESS_DETAIL='compact')
            manifest=review.derived_manifest(spec,parent,base,row['plan_row']['product'],2)
            path=Path(row['manifest'])
            if not path.exists():
                review.v2.write_immutable(path,manifest)
                review.v2.write_immutable(path.with_suffix('.lock.json'),{'schema_version':1,'manifest_digest':review.v2.digest(manifest)})
            command,_=review.command_for(row,manifest)
            for name,value in {'GIDS_SCADA_THREADS':g['producers'],
                               'GIDS_SCADA_READS_PER_THREAD':g['reads_per_thread'],
                               'GIDS_SCADA_PASSES':g['passes'],
                               'GIDS_SCADA_LOCALITY_PAGES':g['pages_per_ssd'],
                               'GIDS_STORAGE_PAGES_PER_SSD':g['pages_per_ssd']}.items():
                replace_env(command,name,value)
            for option in ('--max-cycle','--gids-completion-drain-max-extra-cycle'):
                command[command.index(option)+1]='0'
            rows.append(dict(row_id=key,profile=row['plan_row']['profile'],product=row['plan_row']['product'],
                             geometry=g,command=command,access_pattern='existing_deterministic_coprime_permutation',
                             required_gates=['exact_logical_completion','functional_checksum',
                                             'observed_unique_first_pass_bytes_exceed_cache',
                                             'positive_evictions','zero_pending_and_ordering_errors',
                                             'per_pass_hit_miss_eviction_and_origin_traffic'],
                             readiness='PREPARED_NOT_VALIDATED_NOT_LAUNCHED'))
    result=dict(schema_version=1,status='PREPARED_NOT_LAUNCHED',rows=rows,hardware_mse=None,
                prerequisites=['remediation smoke PASS','host-cost and timing-equivalence review',
                               'multi-pass exact-work/unique-footprint collector implementation'],
                caveats=['Commands are workload preparation, not acceptance-ready automation.',
                         'An all-HBM-only reference must fit cache and is not the same out-of-core workload.',
                         'Do not apply the cold-only one-SSD-read-per-logical-request gate to repeated/cache-hit workloads.',
                         'Large functional CUDA backing and initialization may consume substantial host memory/time.',
                         'Sequential and skewed workload distributions are not yet implemented here.'])
    atomic_json(out/'plan.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',required=True,type=Path)
    args=parser.parse_args()
    plan=prepare(args.out_dir.resolve())
    print(plan['status'],len(plan['rows']),args.out_dir/'plan.json')
