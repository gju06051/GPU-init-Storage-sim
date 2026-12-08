#!/usr/bin/env python3
"""Bounded native dirty-writeback regressions; not hardware calibration."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import run_stage1_v2_native_validation as native

MANIFEST = native.MICRO_MANIFEST.with_name('gids_writeback_manifest.tsv')
BENCHMARK = native.BENCHMARK.with_name('gids_native_writeback_probe')
CASES = [('sector_evict', 1, 4096), ('line_evict', 4, 4096),
         ('sector_flush', 1, 16384), ('line_flush', 4, 16384)]


def validate(summary, text, sectors, capacity):
    errors = []
    totals = {}
    try:
        if summary.get('status') != 'OK':
            errors.append('incomplete_execution')
        for key in (*native.ZERO_FIELDS, 'exit_code', 'timed_out', 'max_cycle_hit',
                    'gids_completion_drain_limit_hit', 'summary_recovered_from_logs'):
            if native.integer(summary.get(key), key):
                errors.append('nonzero:' + key)
        for key in ('final_sim_stats_present', 'backend_runtime_stats_present', 'gids_runtime_stats_present'):
            if native.integer(summary.get(key), key) != 1:
                errors.append('missing:' + key)
        match = re.findall(r'writeback_probe sectors=(\d+) pages=(\d+) flush_scheduled=(\d+) errors=(\d+)', text)
        if len(match) != 1 or match[0] != (str(sectors), '3', '1' if capacity == 4096 else '3', '0'):
            errors.append('functional_or_flush_shape')
        starts = [m.start() for m in native.TRAFFIC_RE.finditer(text)
                  if m.group(1) == '0' and m.group(2) == 'traffic_accounting_version']
        if len(starts) != 3:
            raise ValueError('expected_three_kernel_snapshots')
        final_text = text[starts[-1]:]
        partitions = native.feature_partition_stats(final_text)
        if set(partitions) != set(range(native.integer(summary.get('backend_enabled_partitions'), 'partitions'))):
            errors.append('missing_native_partition')
        fields = ('dirty_l2_writeback_requests', 'dirty_l2_writeback_completions',
                  'dirty_l2_writeback_bytes', 'dirty_l2_writeback_completed_bytes',
                  'dirty_l2_writeback_pending', 'dirty_l2_writeback_wait_cycles',
                  'dirty_writeback_l2_drops')
        for match in native.TRAFFIC_RE.finditer(final_text):
            partition, key, value = match.groups()
            if key in fields:
                bucket = partitions[int(partition)]
                if key in bucket:
                    raise ValueError('duplicate_writeback_counter:' + key)
                bucket[key] = value
        totals = {key: sum(native.integer(p.get(key), key) for p in partitions.values()) for key in fields}
        # Three pages, at least one modified sector each; partial writes must
        # not be rounded up to the entire 4 KiB software-cache page.
        if totals['dirty_l2_writeback_requests'] != 3 or totals['dirty_l2_writeback_completions'] != 3:
            errors.append('native_writeback_request_conservation')
        if totals['dirty_l2_writeback_bytes'] != 3 * sectors * 32 or totals['dirty_l2_writeback_completed_bytes'] != 3 * sectors * 32:
            errors.append('modified_sector_byte_conservation')
        if totals['dirty_l2_writeback_pending'] or totals['dirty_writeback_l2_drops']:
            errors.append('pending_or_dropped_writeback')
        if not totals['dirty_l2_writeback_wait_cycles']:
            errors.append('native_completion_barrier_not_exercised')
        for origin in native.ORIGINS:
            for bucket in partitions.values():
                values = {key: native.integer(bucket.get('traffic_' + origin + '_' + key), key)
                          for key in native.LEDGER_FIELDS}
                if values['issued'] != values['completed'] or values['read_bytes'] + values['write_bytes'] != values['completed_bytes']:
                    errors.append('origin_conservation:' + origin)
        for key in ('gids_total_storage_writeback_requests', 'gids_total_storage_writeback_completions'):
            if native.integer(summary.get(key), key) != 3:
                errors.append('storage_writeback_shape:' + key)
    except (ValueError, TypeError, KeyError) as exc:
        errors.append(str(exc))
    return {'status': 'FAIL' if errors else 'PASS', 'errors': errors, 'counters': totals,
            'cycles': summary.get('tot_sim_cycles')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--config-overrides', default='', metavar='LINES',
                        help="Semicolon-separated gpgpusim.config lines forwarded to every fixture "
                             "(e.g. '-vm_mode full'); empty by default")
    parser.add_argument('--gpgpu-build', type=Path, default=None, metavar='DIR',
                        help='Simulator build dir holding libcudart.so (runner GIDS_GPGPU_BUILD); '
                             'default gpu-simulator/build/release/gpgpu-sim')
    args = parser.parse_args()
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    inputs = native.capture_inputs()
    inputs['writeback_fixture'] = [native.scaling.file_record(p) for p in
        (Path(__file__), MANIFEST, BENCHMARK)]
    native.scaling.write_json(root / 'inputs.json', inputs)
    results = []
    environment = {k: v for k, v in os.environ.items() if not k.startswith('GIDS_')}
    if args.gpgpu_build is not None:
        environment['GIDS_GPGPU_BUILD'] = str(args.gpgpu_build.resolve())
    for name, sectors, capacity in CASES:
        out = root / name
        out.mkdir()
        case = native.Case(name, 'gids_native_writeback_' + ('sector' if sectors == 1 else 'line'), 0, 0, 0, capacity)
        command = native.command_for(case, out, native.PROFILE_FLAGS['native_l2_v2'],
                                     config_overrides=args.config_overrides)
        command += ['--gids-storage-api', 'explicit']
        position = command.index('--gids-storage-window-file')
        del command[position:position + 2]
        command[command.index('--manifest') + 1] = str(MANIFEST)
        with (out / 'runner.log').open('w') as log:
            run = subprocess.run(command, cwd=native.GIDS, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            summary = native.read_row(out / 'summary.csv')
            text = Path(summary['stdout']).read_text()
            result = validate(summary, text, sectors, capacity)
            result['artifacts'] = [native.scaling.file_record(Path(p)) for p in
                                   (out / 'summary.csv', summary['stdout'], summary['stderr'])]
        except (OSError, ValueError, KeyError) as exc:
            result = {'status': 'FAIL', 'errors': [str(exc)]}
        if run.returncode:
            result['status'] = 'FAIL'
            result['errors'].append('runner_exit:' + str(run.returncode))
        result.update(case=name, command=command)
        results.append(result)
        print(name, result['status'], result['errors'], flush=True)
    unchanged = native.capture_inputs() == {k: v for k, v in inputs.items() if k != 'writeback_fixture'}
    unchanged &= inputs['writeback_fixture'] == [native.scaling.file_record(p) for p in (Path(__file__), MANIFEST, BENCHMARK)]
    report = {'status': 'PASS' if unchanged and all(r['status'] == 'PASS' for r in results) else 'FAIL',
              'results': results, 'inputs_unchanged': unchanged, 'hardware_mse': None,
              'config_overrides': args.config_overrides,
              'evidence_class': 'BOUNDED_NATIVE_WRITEBACK_NOT_HARDWARE_CALIBRATION'}
    native.scaling.write_json(root / 'report.json', report)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
