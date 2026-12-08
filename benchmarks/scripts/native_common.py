"""Shared helpers for the native GPU runners: GPU pinning, timing, inputs, records."""
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "data/generated"
DERIVED = ROOT / "data/derived"
RESULTS = ROOT / "results"
PACKAGES = ("cuvs-cu12", "libcuvs-cu12", "cudf-cu12", "pylibcudf-cu12", "libcudf-cu12", "cugraph-cu12",
            "pylibcugraph-cu12", "libcugraph-cu12", "nvidia-nvcomp-cu12", "nvidia-libnvcomp-cu12",
            "cuml-cu12", "libcuml-cu12", "cuspatial-cu12", "cudf-polars-cu12", "polars", "dask-cudf-cu12",
            "dask-cuda", "pyspark", "faiss-gpu", "nvidia-dali-cuda120", "cupy-cuda12x", "rmm-cu12", "numpy", "pandas")


def _run(argv):
    return subprocess.run(argv, text=True, capture_output=True, timeout=30).stdout.strip()


def select_gpu(gpu):
    """Pin this process to one idle GPU by UUID before any CUDA library is imported."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    uuid = _run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"])
    if not uuid.startswith("GPU-"):
        raise RuntimeError(f"Unknown GPU {gpu!r}")
    busy = _run(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
    if busy:
        raise RuntimeError(f"GPU {uuid} is running compute processes: {busy}")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    name, driver = _run(["nvidia-smi", "-i", uuid, "--query-gpu=name,driver_version",
                         "--format=csv,noheader"]).split(", ")
    return {"uuid": uuid, "name": name, "driver": driver}


def load_config(case_dir):
    return json.loads((Path(case_dir) / "config.json").read_text())


def _locked_inputs():
    return {e["file"]: e for e in json.loads((ROOT / "data/inputs.lock.json").read_text())["files"]}


def load_input(name):
    """Load a generated fixture after checking its recorded SHA-256."""
    entry = _locked_inputs()[name]
    data = (GENERATED / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"Input hash mismatch: {name}")
    if name.endswith(".npy"):
        return np.load(GENERATED / name, allow_pickle=False)
    return data


def input_hashes(names):
    locked = _locked_inputs()
    return {n: locked[n]["sha256"] for n in names}


def sha256_bytes(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def sha256_array(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(value.dtype.str.encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


class Phases:
    """Wall-clock phases bracketed by device synchronization, plus repeated GPU timings."""

    def __init__(self, sync=None):
        """sync: device-wide synchronization; default CuPy's, or none for libraries that return to the host
        only when their GPU work is done (Faiss search, DALI pipeline outputs)."""
        if sync is None:
            import cupy as cp
            sync = cp.cuda.runtime.deviceSynchronize
        self._sync = sync
        self.phases = {}
        self.repeats = {}

    @contextmanager
    def phase(self, name):
        self._sync()
        start = time.perf_counter()
        yield
        self._sync()
        self.phases[name] = round((time.perf_counter() - start) * 1e3, 4)

    def repeat(self, name, fn, warmup, repeats):
        """Host wall time of fn() between device-wide synchronizations.

        Library calls run on their own streams, so CUDA events on the default stream would not
        bracket them; this includes launch and Python overhead, which matter at fixture sizes.
        """
        sync = self._sync
        for _ in range(warmup):
            fn()
        samples = []
        for _ in range(repeats):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            samples.append((time.perf_counter() - start) * 1e3)
        self.repeats[name] = {"warmup": warmup, "repeats": repeats, "unit": "ms", "clock": "host_wall_synchronized",
                              "median": round(statistics.median(samples), 5), "min": round(min(samples), 5),
                              "max": round(max(samples), 5), "samples": [round(s, 5) for s in samples]}
        return self.repeats[name]


def environment(gpu, extra_packages=None):
    """Interpreter, GPU and package versions; CuPy details when the profile has CuPy."""
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    packages.update(extra_packages or {})
    record = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
              "gpu": dict(gpu), "packages": packages}
    try:
        import cupy as cp
    except ImportError:
        return record
    props = cp.cuda.runtime.getDeviceProperties(0)
    record["gpu"].update(sm_count=props["multiProcessorCount"], compute_capability=f"{props['major']}.{props['minor']}",
                         clock_rate_khz=props["clockRate"])
    record.update(cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cuda_driver_api=cp.cuda.runtime.driverGetVersion())
    return record


def export_derived(case, arrays, blobs=None, meta=None):
    """Write artifacts the BaM stages consume; refuse to silently replace different content."""
    out = DERIVED / case
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name, value in arrays.items():
        value = np.ascontiguousarray(value)
        path = out / f"{name}.npy"
        np.save(path, value, allow_pickle=False)
        files.append({"file": path.name, "shape": list(value.shape), "dtype": str(value.dtype),
                      "sha256": sha256_bytes(path.read_bytes())})
    for name, data in (blobs or {}).items():
        path = out / name
        path.write_bytes(bytes(data))
        files.append({"file": name, "bytes": len(data), "sha256": sha256_bytes(data)})
    lock = {"case": case, "written_at_utc": datetime.now(timezone.utc).isoformat(), "files": files, **(meta or {})}
    (out / "export.lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def write_record(case, stage, record):
    """Raw record under results/ (ignored) and the accepted summary next to the case."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RESULTS / case / stage / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {"case": case, "stage": stage, "run_id": stamp, **record}
    text = json.dumps(record, indent=2, default=_json_default) + "\n"
    (run_dir / "result.json").write_text(text)
    (ROOT / case / stage / "result.json").write_text(text)
    return run_dir


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def topk_match(ids_a, ids_b, dist_a, dist_b, rtol=1e-4, atol=1e-4):
    """IDs may differ only where distances tie; the sorted distance rows must agree."""
    ids_a, ids_b = np.asarray(ids_a), np.asarray(ids_b)
    dist_a, dist_b = np.asarray(dist_a, dtype=np.float64), np.asarray(dist_b, dtype=np.float64)
    distances_close = bool(np.allclose(dist_a, dist_b, rtol=rtol, atol=atol))
    exact_rows = int((ids_a == ids_b).all(axis=1).sum())
    same_sets = int(sum(set(a) == set(b) for a, b in zip(ids_a.tolist(), ids_b.tolist())))
    return {"rows": int(ids_a.shape[0]), "exact_id_rows": exact_rows, "same_id_set_rows": same_sets,
            "distances_close": distances_close,
            "max_abs_distance_error": float(np.abs(dist_a - dist_b).max()) if dist_a.size else 0.0}


def recall(found, truth):
    found, truth = np.asarray(found), np.asarray(truth)
    hits = sum(len(set(f) & set(t)) for f, t in zip(found.tolist(), truth.tolist()))
    return hits / truth.size
