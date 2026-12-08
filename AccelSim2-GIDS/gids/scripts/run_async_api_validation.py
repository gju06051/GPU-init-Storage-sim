#!/usr/bin/env python3
"""Bounded raw-async API mechanism tests, never hardware calibration."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import run_stage1_v2_native_validation as native

CASES = [('readwrite', 5, 3), ('overlap', 5, 3), ('owner', 1, 1)]
MANIFEST = native.MICRO_MANIFEST.with_name('gids_async_manifest.tsv')
BENCHMARK = native.BENCHMARK.with_name('gids_async_probe')


def validate(summary, text, requests, invalid):
    errors = []
    fields = {}
    try:
        if summary.get('status') != 'OK': errors.append('execution_not_ok')
        for key in (*native.ZERO_FIELDS, 'exit_code', 'timed_out', 'max_cycle_hit',
                    'gids_completion_drain_limit_hit', 'summary_recovered_from_logs'):
            if native.integer(summary.get(key), key): errors.append('not_drained:' + key)
        for key in ('final_sim_stats_present', 'backend_runtime_stats_present', 'gids_runtime_stats_present'):
            if native.integer(summary.get(key), key) != 1: errors.append('missing:' + key)
        if not native.integer(summary.get('tot_sim_cycles'), 'tot_sim_cycles'): errors.append('zero_cycles')
        snapshots = re.findall(r'^GIDS async API: (.*)$', text, re.M)
        if len(snapshots) != 1: raise ValueError('expected_one_async_snapshot')
        fields = dict(token.split('=') for token in snapshots[0].split())
        expected = dict(submitted=requests, completed=requests, consumed=requests, live=0,
                        leaks=0, reaped=0, cancelled=0, conflicts=0,
                        pending=0, invalid=invalid, dma_issued_bytes=requests * 512,
                        dma_completed_bytes=requests * 512)
        for key, value in expected.items():
            if native.integer(fields.get(key), key) != value: errors.append('counter:' + key)
        if not native.integer(fields.get('pending_polls'), 'pending_polls'): errors.append('wait_not_exercised')
        if requests > 1 and (native.integer(fields.get('max_live'), 'max_live') < 3 or
                            native.integer(fields.get('busy'), 'busy') != 1): errors.append('finite_overlap_missing')
        matches = re.findall(r'async_probe mode=(\d+) work=(\d+) errors=(\d+) independent=(\d+)', text)
        if len(matches) != 1 or matches[0][2] != '0': errors.append('functional_oracle')
        elif int(matches[0][3]) != (0 if matches[0][0] == '1' else 7 + 3 * int(matches[0][1])):
            errors.append('independent_work_oracle')
        # API completion is not a shader-load scoreboard token. Native DMA
        # bytes must appear exactly once in the SSD_DMA origin ledger.
        if native.integer(summary.get('gids_total_shader_completion_tokens'), 'shader_completion_tokens'):
            errors.append('unexpected_shader_completion_tokens')
        for key, value in {'async_completion_tokens': requests,
                           'traffic_ssd_dma_completed_bytes': requests * 512}.items():
            samples = re.findall(r'^gids_native_sidecar\[\d+\]_' + key + r' = (\d+)$', text, re.M)
            if len(samples) != native.integer(summary.get('backend_enabled_partitions'), 'partitions'):
                errors.append('missing_partition_counter:' + key)
            elif sum(map(int, samples)) != value:
                errors.append('origin_counter:' + key)
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    return dict(status='FAIL' if errors else 'PASS', errors=errors, counters=fields,
                cycles=summary.get('tot_sim_cycles'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.out_dir.resolve(); root.mkdir(parents=True, exist_ok=False)
    capture = lambda: dict(native=native.capture_inputs(), async_files=[native.scaling.file_record(p) for p in
        (Path(__file__), MANIFEST, BENCHMARK, native.GIDS / 'include/gids/async.hpp', native.GIDS / 'include/gids/storage.hpp')])
    inputs = capture(); native.scaling.write_json(root / 'inputs.json', inputs)
    results = []
    environment = {k: v for k, v in os.environ.items() if not k.startswith('GIDS_')}
    for name, count, invalid in CASES:
        out = root / name; out.mkdir()
        case = native.Case(name, 'gids_async_' + name, 0, 0, 0, 65536)
        command = native.command_for(case, out, {**native.PROFILE_FLAGS['native_l2_v2'],
            'GIDS_DIRECT_IO_REQUEST_BYTES': '512'})
        command += ['--gids-storage-api', 'explicit', '--gids-direct-io-mode', '1']
        for key, value in [('manifest', str(MANIFEST)), ('gids-num-queues', '2'),
                           ('gids-sq-depth', '2'), ('gids-cq-depth', '2'), ('gids-cid-count', '2')]:
            command[command.index('--' + key) + 1] = value
        pos = command.index('--gids-storage-window-file'); del command[pos:pos + 2]
        with (out / 'runner.log').open('w') as log:
            process = subprocess.run(command, cwd=native.GIDS, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            summary = native.read_row(out / 'summary.csv')
            result = validate(summary, Path(summary['stdout']).read_text(), count, invalid)
            result['artifacts'] = [native.scaling.file_record(Path(p)) for p in
                                   (out / 'summary.csv', summary['stdout'], summary['stderr'])]
        except (OSError, ValueError, KeyError) as exc:
            result = dict(status='FAIL', errors=[str(exc)])
        if process.returncode:
            result['status'] = 'FAIL'; result['errors'].append('runner_exit:' + str(process.returncode))
        result.update(case=name, command=command); results.append(result)
        print(name, result['status'], result['errors'], flush=True)
    unchanged = inputs == capture()
    passed = unchanged and all(r['status'] == 'PASS' for r in results)
    native.scaling.write_json(root / 'report.json', dict(status='PASS' if passed else 'FAIL', results=results,
        inputs_unchanged=unchanged, hardware_mse=None, evidence_class='BOUNDED_ASYNC_API_NOT_HARDWARE_CALIBRATION'))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
