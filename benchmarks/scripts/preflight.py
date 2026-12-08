#!/usr/bin/env python3
"""Check native dependencies and one CuPy GPU operation, not the seven workloads."""
import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(argv):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=15)
    return {"command": argv, "returncode": result.returncode,
            "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or GPU UUID")
    p.add_argument("--output", type=Path, default=ROOT / "env/preflight.json")
    args = p.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    identity = command(["nvidia-smi", "-i", args.gpu, "--query-gpu=uuid", "--format=csv,noheader"])
    if identity["returncode"]:
        raise RuntimeError(identity)
    gpu_uuid = identity["stdout"].strip()
    busy = command(["nvidia-smi", "-i", gpu_uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
    if busy["returncode"] or busy["stdout"]:
        raise RuntimeError(f"GPU process check failed or selected GPU is busy: {busy}")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "environment imports and CuPy kernel only; seven workload stages remain pending",
              "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "gpu_selection": gpu_uuid,
              "gpu": command(["nvidia-smi", "-i", gpu_uuid, "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv"]),
              "system_nvcc": command(["nvcc", "--version"]), "checks": []}
    checks = [
        ("cupy", "cupy", "arange"),
        ("cuvs refine", "cuvs.neighbors", "refine"),
        ("cuvs IVF-Flat", "cuvs.neighbors.ivf_flat", "search"),
        ("cuvs CAGRA", "cuvs.neighbors.cagra", "search"),
        ("cudf", "cudf", "DataFrame"),
        ("cugraph sampling", "cugraph", "homogeneous_neighbor_sample"),
        ("nvcomp", "nvidia.nvcomp", "Codec"),
    ]
    for label, module, attr in checks:
        try:
            mod = importlib.import_module(module)
            assert callable(getattr(mod, attr)), f"{module}.{attr} is not callable"
            row = {"name": label, "status": "PASS", "api": f"{module}.{attr}"}
        except Exception:
            row = {"name": label, "status": "FAIL", "error": traceback.format_exc()}
        report["checks"].append(row)
    try:
        import cupy as cp
        values = cp.arange(1024, dtype=cp.int64)
        assert int((values * 2).sum().get()) == 1047552
        cp.cuda.runtime.deviceSynchronize()
        report["checks"].append({"name": "CuPy GPU kernel", "status": "PASS",
                                 "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
                                 "driver_api_version": cp.cuda.runtime.driverGetVersion()})
    except Exception:
        report["checks"].append({"name": "CuPy GPU kernel", "status": "FAIL", "error": traceback.format_exc()})
    report["packages"] = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    report["status"] = "PASS" if all(c["status"] == "PASS" for c in report["checks"]) else "FAIL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "checks": report["checks"], "report": str(args.output)}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
