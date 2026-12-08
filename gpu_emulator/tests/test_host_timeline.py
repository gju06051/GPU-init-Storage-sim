"""a100/nsys_host_timeline.py and a100/host_replay.py on a made-up Nsight Systems export: a BaM program's timed
run cut at its event pair (not at the emulator's own synchronization events), and the replay of that run."""
import importlib.util
import os
import sqlite3

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "a100", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tl = load("nsys_host_timeline")
hr = load("host_replay")

# (start, end, api, correlationId, thread): the program's thread 1, the emulator's launch on thread 2
CALLS = [
    (0, 100, "cudaMalloc_v3020", 1, 1),
    (1000, 1010, "cudaEventRecord_v3020", 2, 1),           # the run's start (event 1)
    (1100, 1110, "cudaLaunchKernel_v7000", 3, 1),          # k1
    (5300, 5310, "cudaEventCreateWithFlags_v3020", 4, 1),  # the emulator's cudaDeviceSynchronize: its event 3
    (5320, 5330, "cudaEventRecord_v3020", 5, 1),
    (5340, 5400, "cudaEventSynchronize_v3020", 6, 1),
    (5500, 5510, "cudaLaunchKernel_v7000", 7, 1),          # k2
    (6700, 6710, "cudaEventRecord_v3020", 8, 1),           # event 3 again, no new event
    (6720, 6800, "cudaEventSynchronize_v3020", 9, 1),
    (6900, 6910, "cudaEventRecord_v3020", 10, 1),          # the run's end (event 2)
    (6920, 7000, "cudaEventSynchronize_v3020", 11, 1),
    (7100, 7200, "cudaMemcpy_v3020", 12, 1),               # after the run: result copy and another device sync
    (7300, 7310, "cudaEventRecord_v3020", 13, 1),
    (7320, 7400, "cudaEventSynchronize_v3020", 14, 1),
    (50, 60, "cudaLaunchKernel_v7000", 15, 2),             # emulator_kernel
]
EVENTS = {2: 1, 5: 3, 8: 3, 10: 2, 13: 3}
KERNELS = [(1200, 5200, "k1", 3), (5600, 6600, "k2", 7), (100, 100000, "emulator_kernel", 15)]


@pytest.fixture()
def export(tmp_path):
    path = str(tmp_path / "nsys_prog.sqlite")
    c = sqlite3.connect(path)
    names = sorted({x[2] for x in CALLS} | {k[2] for k in KERNELS})
    ids = {n: i for i, n in enumerate(names)}
    c.execute("create table StringIds (id integer, value text)")
    c.executemany("insert into StringIds values (?, ?)", [(i, n) for n, i in ids.items()])
    c.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start integer, end integer, shortName integer, correlationId integer)")
    c.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?, ?)", [(a, b, ids[n], k) for a, b, n, k in KERNELS])
    c.execute("create table CUPTI_ACTIVITY_KIND_MEMCPY (start integer, end integer, bytes integer, copyKind integer, correlationId integer)")
    c.execute("insert into CUPTI_ACTIVITY_KIND_MEMCPY values (7120, 7180, 64, 2, 12)")
    c.execute("create table CUPTI_ACTIVITY_KIND_RUNTIME (start integer, end integer, nameId integer, correlationId integer, globalTid integer)")
    c.executemany("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, ?, ?, ?)", [(a, b, ids[n], k, t) for a, b, n, k, t in CALLS])
    c.execute("create table CUPTI_ACTIVITY_KIND_CUDA_EVENT (correlationId integer, eventId integer)")
    c.executemany("insert into CUPTI_ACTIVITY_KIND_CUDA_EVENT values (?, ?)", list(EVENTS.items()))
    c.commit()
    c.close()
    return path


def test_run_cut_at_the_programs_event_pair(export):
    recs = tl.analyse(export)
    assert [r["range"] for r in recs] == ["run 0"]
    r = recs[0]
    assert r["dur_ns"] == 7000 - 1000
    assert [e[0] for e in r["events"]][0] == "cudaEventRecord" and r["events"][-1][0] == "cudaEventSynchronize"
    assert len(r["events"]) == 10  # calls 2..11 of the program's thread, nothing of the emulator's
    assert hr.kernel_names(r) == ["k1", "k2"]
    k1 = r["events"][1][3]
    assert k1 == {"type": "kernel", "name": "k1", "gpu_ns": 4000, "lag_ns": 100}


def test_replay_of_the_run_follows_the_kernels(export):
    r = tl.analyse(export)[0]
    c = hr.constants([r])
    own = hr.replay(r, c, window="events")
    longer = hr.replay(r, c, [8000, 1000], window="events")
    # the run waits for k1 at the emulator's synchronization: 4 us more kernel, 4 us more run
    assert longer - own == pytest.approx(4000, abs=1)
    # the host's own time scaled down (the profiler's stretch) shortens the run, never lengthens it
    assert 0 < hr.replay(r, c, window="events", host_scale=0.5) <= own
