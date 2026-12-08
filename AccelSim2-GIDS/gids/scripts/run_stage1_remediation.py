#!/usr/bin/env python3
"""New-only, staged remediation runs. Never amend the September 18 campaign.

Smoke compares atomic traffic contracts, native control/SM issue accounting,
and host-only wakeup/observation changes. Full runs require a matching smoke
gate; new full results must be compared to their own new baselines.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import run_stage1_v2_review as review
import run_stage1_atomic_campaign as atomic
from launch_stage1_campaign import atomic_json, utc_now

STAGES = ("mechanism", "control", "host")
CONTRACT = {"GIDS_METADATA_ATOMIC_TRAFFIC": "read_write",
            "GIDS_CONTROL_HIERARCHY": "sidecar",
            "GIDS_CONTROL_ISSUE_ACCOUNTING": "none",
            "GIDS_CONTROL_RESPONSE_WAKEUP": "0"}
VARIANTS = {
    "legacy": ("mechanism", {"GIDS_METADATA_ATOMIC_TRAFFIC": "legacy"}),
    "read_write": ("mechanism", {}),
    "gate_off": ("mechanism", {"GIDS_METADATA_ATOMIC_SERIALIZATION": "0"}),
    "single": ("mechanism", {"GIDS_METADATA_ATOMIC_TRAFFIC": "single"}),
    "native_control": ("control", {"GIDS_CONTROL_HIERARCHY": "native_l2_icnt"}),
    "issue_slots": ("control", {"GIDS_CONTROL_ISSUE_ACCOUNTING": "steal_slots"}),
    "native_control_issue": ("control", {"GIDS_CONTROL_HIERARCHY": "native_l2_icnt",
                                         "GIDS_CONTROL_ISSUE_ACCOUNTING": "steal_slots"}),
    "wakeup": ("host", {"GIDS_CONTROL_RESPONSE_WAKEUP": "1"}),
    "compact": ("host", {"GIDS_PROGRESS_DETAIL": "compact",
                           "GIDS_PROGRESS_INTERVAL_CYCLES": "4096"}),
    "full_progress": ("host", {"GIDS_PROGRESS_DETAIL": "full",
                                "GIDS_PROGRESS_INTERVAL_CYCLES": "4096"}),
}


def validate_reuse_inputs(previous, current, previous_root, current_root):
    for field in ('source_files', 'binary_files', 'inherited_environment'):
        if previous[field] != current[field]:
            raise ValueError('reuse source/binary/environment mismatch: '+field)
    def external_configs(value, root):
        # Generated manifests have new paths; their exact content digest is
        # checked per row. Shared GPU/base/lock configs must retain identity.
        return {r['path']:r['sha256'] for r in value['config_files']
                if not Path(r['path']).is_relative_to(root.resolve())}
    if external_configs(previous,previous_root) != external_configs(current,current_root):
        raise ValueError('reuse external configuration mismatch')


def inputs(rows):
    first = rows[0]
    result = review.capture_inputs(review.v2.read_frozen(Path(first['manifest'])), Path(first['manifest']))
    result['remediation_driver'] = review.scaling.file_record(Path(__file__).resolve())
    result['manifests'] = [review.scaling.file_record(Path(p)) for p in sorted({r['manifest'] for r in rows})]
    return result


def prepare(out, suite, requests, prerequisite=None, reuse_from=None):
    if out.exists():
        raise ValueError('output already exists; use a new directory')
    if requests <= 0 or 262144 % requests:
        raise ValueError('requests must divide 262144')
    spec, parent, base = review.load_inputs()
    out.mkdir(parents=True)
    base_rows = review.build_plan(spec, parent, base, out, suite='scaling', full=suite == 'full')
    rows = []
    if suite == 'full':
        if requests != 262144 or prerequisite is None:
            raise ValueError('full requires 262144 requests and a PASS smoke report')
        for suite_name in ('scaling', 'feature_ablation', 'relief'):
            for row in review.build_plan(spec, parent, base, out, suite=suite_name, full=True):
                row['feature_environment'].update(CONTRACT, GIDS_PROGRESS_DETAIL='compact')
                row['stage'] = 'full'
                rows.append(row)
    else:
        for original in base_rows:
            plan = original['plan_row']
            if plan['mode'] != 'full_cold_storage' or plan['ssd_count'] != spec['products'][plan['product']]['contrast_ssd_count']:
                continue
            for variant, (stage, flags) in VARIANTS.items():
                row = copy.deepcopy(original)
                row.update(feature=variant, stage=stage, requests=requests)
                row['review_id'] = f"{plan['profile']}__{plan['product']}__{variant}__n{requests}"
                row['out_dir'] = str(out / 'rows' / row['review_id'])
                row['feature_environment'].update(CONTRACT)
                row['feature_environment'].update(flags)
                rows.append(row)
    for row in rows:
        path = Path(row['manifest'])
        if not path.exists():
            manifest = review.derived_manifest(spec, parent, base, row['plan_row']['product'], row['plan_row']['ssd_count'])
            review.v2.write_immutable(path, manifest)
            review.v2.write_immutable(path.with_suffix('.lock.json'), {'schema_version': 1, 'manifest_digest': review.v2.digest(manifest)})
    captured = inputs(rows)
    prereq_record = None
    if prerequisite:
        previous = json.loads(prerequisite.read_text())
        if previous.get('status') != 'PASS' or previous.get('suite') != 'smoke' or previous.get('source_binary_digest') != review.v2.digest({k:v for k,v in captured.items() if k in ('source_files','binary_files','remediation_driver')}):
            raise ValueError('prerequisite must PASS on the identical source and runtime')
        prereq_record = review.scaling.file_record(prerequisite)
    plan = dict(schema_version=1, suite=suite, requests=requests, rows=rows,
                inputs=captured, prerequisite=prereq_record,
                source_binary_digest=review.v2.digest({k:v for k,v in captured.items() if k in ('source_files','binary_files','remediation_driver')}),
                evidence_class='MECHANISM_AND_HOST_COST_NOT_HARDWARE_CALIBRATION', hardware_mse=None)
    if reuse_from:
        old = json.loads((reuse_from/'plan.json').read_text())
        # A driver-only repair may reuse individually completed, revalidated
        # artifacts. No changed simulator/collector/benchmark source or binary.
        validate_reuse_inputs(old['inputs'],captured,reuse_from,out)
        old_rows={r['review_id']:r for r in old['rows']}
        reused={}
        for row in rows:
            previous=old_rows.get(row['review_id'])
            if previous is None: continue
            for field in ('requests','plan_row','workload_window','feature_environment','stage','feature','manifest_digest'):
                if previous[field] != row[field]: raise ValueError('reuse workload mismatch: '+field)
            result_path=Path(previous['out_dir'])/'result.json'
            if not result_path.exists() and row['review_id'] in old.get('reuse',{}):
                inherited=old['reuse'][row['review_id']]
                result_path=Path(inherited['path'])
                if review.scaling.file_record(result_path) != inherited:
                    raise ValueError('inherited reuse result hash mismatch')
            if not result_path.exists(): continue
            result=json.loads(result_path.read_text())
            if result['status'] != 'PASS': continue
            validate_reuse(row,result)
            reused[row['review_id']]=review.scaling.file_record(result_path)
        plan['reuse'] = reused
        plan['reuse_plan'] = review.scaling.file_record(reuse_from/'plan.json')
    atomic_json(out/'plan.json', plan)
    return plan


def validate_reuse(row, result):
    if result['status']!='PASS' or result['runner_exit'] or result['review_id']!=row['review_id']:
        raise ValueError('invalid reuse disposition')
    for artifact in result['artifacts'].values():
        if review.scaling.file_record(Path(artifact['path'])) != artifact:
            raise ValueError('reuse artifact hash mismatch')
    summary=review.scaling.read_first_csv_row(Path(result['artifacts']['summary']['path']))
    summary.update(review.scaling.extract_per_device_ssd_stats(summary))
    if summary != result['summary'] or review.semantic_errors(row,summary):
        raise ValueError('reuse semantic validation failed')
    text=Path(result['artifacts']['stdout']['path']).read_text(errors='replace')
    if atomic.final_counters(text) != result['counters']:
        raise ValueError('reuse counters differ from raw stdout')


def execute(row):
    out = Path(row['out_dir'])
    out.mkdir(parents=True, exist_ok=False)
    manifest = review.v2.read_frozen(Path(row['manifest']))
    command, _ = review.command_for(row, manifest)
    # Time the full runner process tree; it includes setup/collection, not just
    # simulator execution. Separate observer cost is printed by the runtime.
    command = ['/usr/bin/time', '-f', 'wall_seconds=%e\nuser_seconds=%U\nsystem_seconds=%S\nmax_rss_kib=%M',
               '-o', str(out/'host_time.txt'), *command]
    started = time.monotonic()
    environment = {k:v for k,v in os.environ.items() if not k.startswith('GIDS_')}
    with (out/'runner.log').open('w') as log:
        process = subprocess.run(command, cwd=review.scaling.INTEGRATION_ROOT, env=environment,
                                 stdout=log, stderr=subprocess.STDOUT)
    result = dict(review_id=row['review_id'], stage=row['stage'], feature=row['feature'],
                  profile=row['plan_row']['profile'], product=row['plan_row']['product'],
                  command=command, runner_exit=process.returncode, wall_seconds=time.monotonic()-started,
                  errors=[], status='FAIL')
    try:
        summary = review.scaling.read_first_csv_row(out/'summary.csv')
        summary.update(review.scaling.extract_per_device_ssd_stats(summary))
        result['errors'] = review.semantic_errors(row, summary)
        result['summary'] = summary
        text = Path(summary['stdout']).read_text(errors='replace')
        result['counters'] = atomic.final_counters(text)
        result['artifacts'] = {name: review.scaling.file_record(Path(path)) for name,path in
                               dict(summary=out/'summary.csv', stdout=summary['stdout'], stderr=summary['stderr'],
                                    config=summary['gpgpusim_config_run'], host_time=out/'host_time.txt').items()}
    except (ValueError, OSError, KeyError) as error:
        result['errors'].append(str(error))
    if process.returncode:
        result['errors'].append('runner_nonzero_exit')
    if not result['errors']:
        result['status'] = 'PASS'
    atomic_json(out/'result.json', result)
    return result


def compare_pair(left, right, contract=False):
    # Normalize only the explicit experimental host/contract switches. The
    # command, all architecture summary columns and native counters stay gated.
    import shlex
    normalized = []
    for result in (left, right):
        value = copy.deepcopy(result)
        # The raw matrix CSV does not promise a runner_command column. The
        # actual immutable launch argv is the authoritative configuration.
        command=value['summary'].get('runner_command')
        if command is None:
            command=shlex.join(value['command'][5:])
        tokens = shlex.split(command)
        allowed = {'GIDS_PROGRESS_DETAIL','GIDS_PROGRESS_INTERVAL_CYCLES'}
        if contract:
            allowed.add('GIDS_METADATA_ATOMIC_TRAFFIC')
        clean = []; i = 0
        while i < len(tokens):
            if tokens[i] == '--extra-env' and tokens[i+1].split('=',1)[0] in allowed:
                i += 2
            else:
                clean.append(tokens[i]); i += 1
        value['summary']['runner_command'] = shlex.join(clean)
        if contract:
            value['counters'] = {k:v for k,v in value['counters'].items() if not k.endswith('_metadata_atomic_traffic')}
        normalized.append(value)
    observation = left['feature'] != 'wakeup' and right['feature'] != 'wakeup'
    comparisons = {field: atomic.compare_values(normalized[0][field], normalized[1][field], observation=observation)
                   for field in ('summary','counters')}
    return dict(left=left['review_id'], right=right['review_id'],
                equal=all(v['equal'] for v in comparisons.values()), comparisons=comparisons,
                full_event_order_equivalence=False)


def _run(out, jobs):
    plan = json.loads((out/'plan.json').read_text())
    if (out/'report.json').exists():
        raise ValueError('run already attempted; no implicit resume')
    report = dict(suite=plan['suite'], status='RUNNING', results=[], comparisons=[],
                  expected_rows=len(plan['rows']), running=[], queued_rows=len(plan['rows']),
                  source_binary_digest=plan['source_binary_digest'], hardware_mse=None,
                  full_event_order_equivalence=False)
    stopping = []
    def cancel(signum, _frame):
        stopping.append(signum)
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    atomic_json(out/'report.json', report)
    stages = ('full',) if plan['suite']=='full' else STAGES
    for stage in stages:
        if inputs(plan['rows']) != plan['inputs']:
            report.update(status='BLOCKED_INPUT_CHANGED'); break
        selected = []
        for row in (r for r in plan['rows'] if r['stage']==stage):
            evidence=plan.get('reuse',{}).get(row['review_id'])
            if evidence:
                if review.scaling.file_record(Path(evidence['path'])) != evidence:
                    raise ValueError('reuse result hash mismatch')
                result=json.loads(Path(evidence['path']).read_text())
                validate_reuse(row,result)
                result['reused']=True
                report['results'].append(result)
            else: selected.append(row)
        # Refill as each row finishes: one slow Samsung condition must not
        # leave all other host cores idle. Stage barriers still apply.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            pending=list(selected); active={}
            while pending or active:
                if stopping:
                    report['status']='CANCELLED'; pending.clear()
                if pending and inputs(plan['rows']) != plan['inputs']:
                    report['status']='BLOCKED_INPUT_CHANGED'; pending.clear()
                while pending and len(active)<jobs:
                    row=pending.pop(0); active[pool.submit(execute,row)]=row
                report['running']=[r['review_id'] for r in active.values()]
                report['queued_rows']=len(plan['rows'])-len(report['results'])-len(active)
                atomic_json(out/'report.json',report)
                if not active: break
                done,_=wait(active,return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future)
                    result=future.result(); report['results'].append(result)
                    report['updated_utc']=utc_now(); atomic_json(out/'report.json',report)
                    print(result['status'],result['review_id'],flush=True)
                if stopping:
                    report['status']='CANCELLED'; pending.clear()
                elif any(r['status']!='PASS' for r in report['results']):
                    report['status']='FAIL'; pending.clear()
        if report['status']!='RUNNING': break
        if stage == 'mechanism':
            groups = {}
            for r in report['results']: groups.setdefault((r['profile'],r['product']),{})[r['feature']]=r
            for g in groups.values(): report['comparisons'].append(compare_pair(g['legacy'],g['read_write'],True))
            if not all(p['equal'] for p in report['comparisons']): report['status']='FAIL'; break
    if report['status']=='RUNNING' and plan['suite']=='smoke':
        groups={}
        for r in report['results']: groups.setdefault((r['profile'],r['product']),{})[r['feature']]=r
        for g in groups.values():
            for a,b in (('read_write','wakeup'),('full_progress','compact'),('read_write','full_progress')):
                report['comparisons'].append(compare_pair(g[a],g[b]))
    if inputs(plan['rows']) != plan['inputs']:
        report['status']='BLOCKED_INPUT_CHANGED'
    elif report['status']=='RUNNING':
        report['status']='PASS' if all(p['equal'] for p in report['comparisons']) else 'FAIL'
    report['expected_rows']=len(plan['rows'])
    report['running']=[]
    report['queued_rows']=len(plan['rows'])-len(report['results'])
    report['stop_signals']=stopping
    report['finished_utc']=utc_now()
    atomic_json(out/'report.json', report)
    print(report['status'],out/'report.json',flush=True)
    return 0 if report['status']=='PASS' else 1


def run(out, jobs):
    if (out/'report.json').exists():
        raise ValueError('run already attempted; no implicit resume')
    try:
        return _run(out,jobs)
    except Exception as error:
        path=out/'report.json'
        report=json.loads(path.read_text()) if path.exists() else {}
        report.update(status='DRIVER_ERROR', driver_error=repr(error), finished_utc=utc_now())
        atomic_json(path,report)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run'))
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--suite',choices=('smoke','full'),default='smoke')
    parser.add_argument('--requests',type=int,default=64)
    parser.add_argument('--jobs',type=int,choices=range(1,33),default=8)
    parser.add_argument('--prerequisite',type=Path)
    parser.add_argument('--reuse-from',type=Path,
                        help='explicitly revalidate completed rows after a driver-only repair')
    args=parser.parse_args(); out=args.out_dir.resolve()
    if args.action=='prepare':
        plan=prepare(out,args.suite,args.requests,args.prerequisite,args.reuse_from)
        print(json.dumps({'rows':len(plan['rows']),'plan':str(out/'plan.json')})); return 0
    return run(out,args.jobs)


if __name__=='__main__':
    raise SystemExit(main())
