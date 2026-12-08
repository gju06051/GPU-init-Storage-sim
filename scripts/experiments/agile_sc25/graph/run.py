"""Build and run the scaled Figure 11 SpMV experiment, using pinned upstream kernels."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import signal
import sys
import threading
import time
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_simulator import inspect_log

EMU = ROOT / 'gpu_emulator'
DEPS = json.loads((ROOT / 'third_party/dependencies.json').read_text())['agile']
SPMV = {
    'agile': ('benchmarks/graph-pr/main.cu', 'pragerank_itr'),
    'bam': ('baseline/benchmarks/test_pr/main.cu', 'pagerank_itr'),
    'raw': ('demo/examples/pr-gpu/src/main.cu', 'pagerank_kernel_gpu'),
}
BFS = {
    'agile': ('benchmarks/graph-bfs/main.cu', 'bfs_kernel'),
    'bam': ('baseline/benchmarks/test_bfs/main.cu', 'kernel_baseline_pc'),
    'raw': ('demo/examples/bfs-gpu/src/main.cu', 'bfs_kernel_gpu'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(args, mode):
    work = args.dest / 'build' / mode
    work.mkdir(parents=True, exist_ok=True)
    path, func = (SPMV if args.kind == 'spmv' else BFS)[mode]
    original = subprocess.check_output(['git', '-C', args.agile, 'show', f'{DEPS["commit"]}:{path}'], text=True)
    # Extract a whole top-level kernel. This pin places its terminator at column zero.
    kernel = re.search(r'^__global__\s+void ' + func + r'\(.*?^\}', original,
                       re.MULTILINE | re.DOTALL).group()
    command = [str(args.nvcc), '-O3', '-std=c++17', '-ccbin', args.cxx,
               '-arch=compute_80', '-code=compute_80,sm_80', '--cudart', 'shared',
               '-I', str(work), '-I', str(ROOT / 'AccelSim2-GIDS/gids/include'),
               '-DGRAPH_' + mode.upper()]
    sources = [str(HERE / (args.kind + '.cu'))]
    if mode == 'agile':
        if args.kind == 'spmv' and args.agile_large_cta:
            command.append('-DSC25_AGILE_LARGE_CTA')
        elif args.kind == 'spmv' and args.thread_counts['agile'] > 32:
            command.append('-DSC25_AGILE_WIDE_CTA')
        # Run the selected upstream thread function under the two-role kernel.
        # Row indexing skips the one service CTA and preserves one thread per row.
        kernel = kernel.replace('__global__', '__device__', 1)
        assert kernel.count('blockIdx.x * blockDim.x') == 1
        kernel = kernel.replace('blockIdx.x * blockDim.x', '(blockIdx.x - 1) * blockDim.x')
        paths = ['include', 'benchmarks/common', 'driver/agile_gpu-linux-6.8.0/common',
                 'driver/agile_nvme_driver/common', 'LICENSE']
        archive = subprocess.check_output(['git', '-C', args.agile, 'archive', DEPS['commit'], *paths])
        subprocess.run(['tar', '-xf', '-', '-C', work], input=archive, check=True)
        patch = ROOT / DEPS['simulator_patch']
        if sha(patch) != DEPS['patch_sha256']:
            raise ValueError('AGILE simulator compatibility patch hash mismatch')
        subprocess.run(['patch', '--batch', '--fuzz=0', '-p1'], cwd=work,
                       input=patch.read_bytes(), check=True)
        command += ['-I', str(work / 'include'), '-I', str(work / 'benchmarks/common'),
                    '-I', str(EMU / 'agile')]
        sources.append(str(EMU / 'agile/sim_transport.cpp'))
    elif mode == 'bam':
        inc = args.bam_headers.resolve()
        if not (inc / 'provenance.h').is_file():
            raise FileNotFoundError('build the GPU-init-Storage-sim BaM io_software baseline first')
        command += ['-DGPU_UBENCH_SIM_DEVICE', '-I', str(inc), '-I', str(EMU / 'include')]
        sources.append(str(EMU / 'src/sim_device.cu'))
    generated = work / 'figure11_kernel.cuh'
    generated.write_text(kernel + '\n')
    binary = work / args.kind
    command += sources + ['-ldl', '-o', str(binary)]
    with (work / 'build.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    (work / 'build.json').write_text(json.dumps({
        'kernel_source': path, 'kernel_symbol': func, 'upstream': DEPS['commit'],
        'kernel_sha256': sha(generated), 'binary_sha256': sha(binary),
        'command': command}, indent=2) + '\n')
    return binary


def prepare_img(fixture, kind):
    parts = [(fixture / name).read_bytes() for name in ('cols.bin', 'vals.bin')]
    if len(parts[0]) != len(parts[1]) or not parts[0]:
        raise ValueError('invalid column and value lengths')
    image = fixture / ('ssd.img' if kind == 'spmv' else 'bfs.img')
    if kind == 'bfs':
        parts = parts[:1]
    payload = b''.join(part + bytes(-len(part) % 4096) for part in parts)
    # Concurrent sensitivity runs may use the same immutable CSR input.
    if not image.exists() or image.read_bytes() != payload:
        with tempfile.NamedTemporaryFile(dir=fixture, delete=False) as f:
            f.write(payload)
            tmp = Path(f.name)
        tmp.replace(image)
    return image


def launch_group(command, env, timeout, cancelled):
    if cancelled.is_set():
        raise InterruptedError('graph campaign interrupted')
    deadline = time.monotonic() + timeout
    with subprocess.Popen(command, env=env, start_new_session=True) as proc:
        try:
            while proc.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                if cancelled.wait(min(remaining, 0.25)):
                    raise InterruptedError('graph campaign interrupted')
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
        except BaseException:
            # run_sim_probe.sh is the group leader; its simulated CUDA process
            # is a child. Killing the shell alone leaves the simulator running.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise


def execute(args, mode, image, binary, cancelled):
    fixture = image.parent
    dest = args.dest / 'runs' / fixture.name / mode
    dest.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('GPU_UBENCH_SSD_', 'GIDS_'))}
    env.update(CUDA_VISIBLE_DEVICES='', GIDS_BACKEND='native', GIDS_ENABLE='0',
               GPU_UBENCH_SSD_PROFILE='optane', GPU_UBENCH_SSD_DATA='copy',
               GPU_UBENCH_SSD_QUEUES='1', GPU_UBENCH_SSD_CAPACITY=str(image.stat().st_size),
               GPU_UBENCH_SSD_BACKING='gpu', GPU_UBENCH_SSD_IMAGE=f'0={image}:0')
    cmd = ['bash', ROOT / 'AccelSim2-GIDS/gids/ubench/run_sim_probe.sh',
           args.sim, args.config, dest, '-o',
           '-gpgpu_nvme_fetch_ns 900;-gpgpu_nvme_post_ns 1700',
           '--', binary, fixture]
    if args.kind == 'spmv':
        cmd.append(str(args.thread_counts[mode]))
    launch_group(cmd, env, args.timeout, cancelled)
    return read_run(args, mode, image, binary, dest)


def read_run(args, mode, image, binary, dest):
    fixture = image.parent
    text = (dest / 'stdout.log').read_text()
    _, _, errors = inspect_log(text, 0, storage=mode != 'raw')
    if errors:
        raise ValueError(f'{dest}: incomplete simulator run: {", ".join(errors)}')
    # Each marker follows its last kernel's statistics. BFS has one kernel
    # per frontier level; sum those cycles for its full traversal.
    cycles, per_kernel, results, counters = [], [], [], []
    batch = []
    latest = None
    for line in text.splitlines():
        if m := re.match(r'^gpu_sim_cycle\s*=\s*(\d+)', line):
            batch.append(int(m.group(1)))
        elif re.match(r'^gids_nvme_device\[\d+\] name=', line):
            latest = {k: int(v) for k, v in re.findall(r'(reads|bytes|completed|writes)=(\d+)', line)}
        elif line.startswith('GDIO_GRAPH_RESULT '):
            results.append(json.loads(line.split(' ', 1)[1]))
            cycles.append(sum(batch))
            per_kernel.append(batch)
            batch = []
            counters.append(latest)
    expect_passes = 3 if args.kind == 'spmv' else 2
    if [r['pass'] for r in results] != list(range(expect_passes)) or batch:
        raise ValueError(f'{dest}: incomplete or unordered phase markers')
    if any(r['mode'] != mode for r in results) or any(r['mismatches'] or not r.get('norm_ok', True) for r in results):
        raise ValueError(f'{dest}: invalid workload output')
    if args.kind == 'spmv':
        expected = getattr(args, 'thread_counts', {}).get(mode, results[0].get('app_threads', 32))
        sizes = re.findall(r'GPGPU-Sim PTX: pushing kernel .*?blockDim = \((\d+),1,1\)', text)
        if [int(n) for n in sizes] != [expected] * expect_passes or any(
                r.get('app_threads', 32) != expected for r in results):
            raise ValueError(f'{dest}: unexpected SpMV CTA sizes {sizes}, expected {expected}')
    if any(len(ks) != r.get('levels', 1) for ks, r in zip(per_kernel, results)):
        raise ValueError(f'{dest}: missing per-level kernel time')
    if mode == 'raw' and any(counters):
        raise ValueError(f'{dest}: unexpected storage I/O')
    if mode != 'raw':
        if not counters[0] or any(c != counters[0] for c in counters):
            raise ValueError(f'{dest}: unexpected warm or probe NVMe reads {counters}')
        cold = counters[0]
        if cold['writes'] or cold['reads'] < results[0]['pages'] or cold['reads'] != cold['completed']:
            raise ValueError(f'{dest}: incomplete cold fills {cold}')
        primary = results[0]['pages']
        if cold['bytes'] != primary * 4096 + (cold['reads'] - primary) * 512:
            raise ValueError(f'{dest}: mismatch in primary vs auxiliary bytes {cold}')
    return {'dataset': fixture.name, 'mode': mode, 'kind': args.kind, 'cycles': cycles, 'kernel_cycles': per_kernel, 'validation': results,
            'cold_nvme': counters[0], 'warm_additional_nvme_reads': 0,
            'image_sha256': sha(image), 'binary_sha256': sha(binary),
            'runtime_sha256': sha(args.sim / 'libcudart.so'),
            'effective_config_sha256': sha(dest / 'gpgpusim.config')}


def write_breakdown(records, dest):
    rows = []
    for name in sorted({r['dataset'] for r in records}):
        modes = {r['mode']: r for r in records if r['dataset'] == name}
        if 'raw' not in modes:
            continue
        raw = modes['raw']['cycles'][0]
        for mode in ('bam', 'agile'):
            if mode not in modes:
                continue
            cold, warm = modes[mode]['cycles'][:2]
            rows.append({'dataset': name, 'mode': mode, 'raw_cycles': raw, 'warm_cycles': warm,
                         'cold_cycles': cold, 'kernel': 1.0,
                         'cache_increment': (warm - raw) / raw,
                         'io_increment': (cold - warm) / raw,
                         'warm_cumulative': warm / raw, 'total': cold / raw})
    if rows:
        with (dest / 'breakdown.csv').open('w') as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--agile', required=True, type=Path)
    p.add_argument('--nvcc', type=Path, default=Path('/usr/local/cuda-12.3/bin/nvcc'))
    p.add_argument('--cxx', default='/usr/bin/g++-11')
    p.add_argument('--sim', required=True, type=Path)
    p.add_argument('--config', type=Path, default=ROOT / 'AccelSim2-GIDS/gids/configs/accelsim/canonical/a100_hbm2e_full_40ch.gpgpusim.config')
    p.add_argument('--out', required=True, type=Path, help='input graph folders and output root')
    p.add_argument('--kind', choices=('spmv', 'bfs'), default='spmv')
    p.add_argument('--modes', nargs='+', choices=tuple(SPMV), default=list(SPMV))
    p.add_argument('--app-threads', action='append', default=[], metavar='MODE=N',
                   help='SpMV compute threads per block, e.g. bam=768; defaults to 32')
    p.add_argument('--agile-large-cta', action='store_true',
                   help='compile AGILE SpMV with a 1024-thread launch bound for controlled comparisons')
    p.add_argument('--tag', help='optional results subdirectory, e.g. range_stats')
    p.add_argument('--bam-headers', type=Path, default=EMU / 'build/io_software/sim_bam/bam_include')
    p.add_argument('--datasets', nargs='+', default=['uniform', 'kronecker'])
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--timeout', type=int, default=3600)
    args = p.parse_args()
    args.thread_counts = {mode: 32 for mode in SPMV}
    if args.kind != 'spmv' and (args.app_threads or args.agile_large_cta):
        p.error('custom CTA sizes apply to SpMV only')
    for setting in args.app_threads:
        mode, _, value = setting.partition('=')
        if mode not in args.modes or not value.isdecimal():
            p.error('expected selected MODE=N for --app-threads')
        threads = int(value)
        if threads < 32 or threads > 1024 or threads % 32:
            p.error('CTA size must be a warp multiple from 32 to 1024')
        args.thread_counts[mode] = threads
    if args.thread_counts['agile'] > 768:
        args.agile_large_cta = True
    args.out = args.out.resolve()
    args.dest = args.out / (args.tag or ('bfs' if args.kind == 'bfs' else ''))
    args.sim = args.sim.resolve()
    args.config = args.config.resolve()
    cancelled = threading.Event()

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {m: pool.submit(build, args, m) for m in args.modes}
        binaries = {m: job.result() for m, job in jobs.items()}
        images = [prepare_img(args.out / d, args.kind) for d in args.datasets]
        try:
            runs = [pool.submit(execute, args, m, image, binaries[m], cancelled)
                    for image in images for m in args.modes]
            for job in as_completed(runs):
                job.result()
            records = [job.result() for job in runs]
        finally:
            cancelled.set()
    (args.dest / 'summary.json').write_text(json.dumps(records, indent=2) + '\n')
    write_breakdown(records, args.dest)
    for r in records:
        print(r['dataset'], r['mode'], r['cycles'], r['cold_nvme'])


if __name__ == '__main__':
    main()
