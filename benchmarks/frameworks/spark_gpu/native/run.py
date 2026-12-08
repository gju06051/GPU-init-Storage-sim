#!/usr/bin/env python3
"""Spark + NVIDIA cuDF plugin native smoke: parquet scan/filter/project and join/aggregate/sort on the GPU, checked
against Spark with GPU SQL disabled and a pure-Python oracle (the spark profile has no NumPy)."""
import argparse
import ast
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from array import array
from datetime import datetime, timezone
from pathlib import Path

FW_DIR = Path(__file__).resolve().parents[1]
ROOT = FW_DIR.parents[1]
CASE = f"frameworks/{FW_DIR.name}"
JAR = ROOT / "runtimes/rapids-4-spark_2.12-26.08.1.jar"
JAVA_HOME = ROOT / "runtimes/java"
INPUTS = ["fact_row_ids.npy", "fact_keys.npy", "fact_predicate.npy", "fact_payload.npy", "dimension_keys.npy",
          "dimension_values.npy"]
QUERIES = {
    "scan_filter_project": ("SELECT row_id, key, c0, c2 + c3 AS c23 FROM fact WHERE pred < 10",
                            ["GpuFilter", "GpuProject", r"Gpu\w*Scan parquet"]),
    "join_aggregate_sort": ("SELECT f.key, COUNT(*) AS n, SUM(f.c0) AS s0, MAX(f.c1) AS m1, SUM(d.value) AS sv "
                            "FROM fact f JOIN dim d ON f.key = d.key GROUP BY f.key ORDER BY f.key",
                            [r"Gpu\w*Join", "GpuHashAggregate", "GpuSort", r"Gpu\w*Scan parquet"]),
}
# Plan wrappers that are not compute operators (AQE stages, shuffle reads).
WRAPPERS = {"AdaptiveSparkPlan", "ShuffleQueryStage", "BroadcastQueryStage", "ResultQueryStage", "AQEShuffleRead",
            "TableCacheQueryStage", "InputAdapter", "WholeStageCodegen", "ReusedExchange"}


def run(argv):
    return subprocess.run(argv, text=True, capture_output=True, timeout=60)


def select_gpu(gpu):
    """Same policy as scripts/native_common.select_gpu (that module needs NumPy, absent in this profile)."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    uuid = run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"]).stdout.strip()
    if not uuid.startswith("GPU-"):
        raise RuntimeError(f"Unknown GPU {gpu!r}")
    busy = run(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader"]).stdout.strip()
    if busy:
        raise RuntimeError(f"GPU {uuid} is running compute processes: {busy}")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    name, driver, cc = run(["nvidia-smi", "-i", uuid, "--query-gpu=name,driver_version,compute_cap",
                            "--format=csv,noheader"]).stdout.strip().split(", ")
    return {"uuid": uuid, "name": name, "driver": driver, "compute_capability": cc}


def load_npy(name, locked):
    """Hash-checked .npy (v1-3, little-endian int32/int64, C order) -> (flat array.array, shape)."""
    data = (ROOT / "data/generated" / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != locked[name]:
        raise RuntimeError(f"Input hash mismatch: {name}")
    if data[:6] != b"\x93NUMPY":
        raise ValueError(f"{name}: not an .npy file")
    hlen_bytes = 2 if data[6] == 1 else 4
    start = 8 + hlen_bytes
    header = ast.literal_eval(data[start:start + int.from_bytes(data[8:start], "little")].decode("latin1"))
    if header["fortran_order"] or header["descr"] not in ("<i8", "<i4") or sys.byteorder != "little":
        raise ValueError(f"{name}: unsupported header {header}")
    values = array("q" if header["descr"] == "<i8" else "i")
    values.frombytes(data[start + int.from_bytes(data[8:start], "little"):])
    return values, header["shape"]


def oracle(t):
    """Pure-Python reference for both queries."""
    q1 = sorted((t["row_id"][i], t["key"][i], t["c0"][i], t["c2"][i] + t["c3"][i])
                for i in range(len(t["row_id"])) if t["pred"][i] < 10)
    dim = dict(zip(t["dim_key"], t["dim_value"]))
    groups = {}
    for i, k in enumerate(t["key"]):
        if k in dim:
            n, s0, m1, sv = groups.get(k, (0, 0, None, 0))
            groups[k] = (n + 1, s0 + t["c0"][i], t["c1"][i] if m1 is None else max(m1, t["c1"][i]), sv + dim[k])
    q2 = [(k, *groups[k]) for k in sorted(groups)]
    return {"scan_filter_project": q1, "join_aggregate_sort": q2}


def repeat(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return {"warmup": warmup, "repeats": repeats, "unit": "ms", "clock": "host_wall_collect",
            "median": round(statistics.median(samples), 3), "min": round(min(samples), 3),
            "max": round(max(samples), 3), "samples": [round(s, 3) for s in samples]}


def final_plan(df):
    plan = df._jdf.queryExecution().executedPlan().toString()
    return plan.split("== Initial Plan ==")[0]


def plan_nodes(plan):
    names = []
    for line in plan.splitlines():
        m = re.match(r"^[\s+\-:|]*(?:\*\(\d+\)\s*)?([A-Z][A-Za-z]+)", line)
        if m and not line.strip().startswith("=="):
            names.append(m.group(1))
    return names


def jar_versions():
    with zipfile.ZipFile(JAR) as z:
        out = {}
        for entry in ("rapids4spark-version-info.properties", "spark-rapids-jni-version-info.properties",
                      "cudf-java-version-info.properties"):
            props = dict(line.split("=", 1) for line in z.read(entry).decode().splitlines() if "=" in line)
            out[entry.split("-version")[0]] = {k: props.get(k) for k in ("version", "revision", "gpu_architectures")}
    return out


def write_record(record):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "results" / CASE / "native" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"case": CASE, "stage": "native", "run_id": stamp, **record}, indent=2) + "\n"
    (run_dir / "result.json").write_text(text)
    (FW_DIR / "native/result.json").write_text(text)
    return run_dir


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0", help="nvidia-smi index or UUID")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    gpu = select_gpu(args.gpu)
    locked = {e["file"]: e["sha256"] for e in json.loads((ROOT / "data/inputs.lock.json").read_text())["files"]}
    cols = {n: load_npy(n, locked) for n in INPUTS}
    payload, (rows, width) = cols["fact_payload.npy"]
    t = {"row_id": cols["fact_row_ids.npy"][0], "key": cols["fact_keys.npy"][0], "pred": cols["fact_predicate.npy"][0],
         **{f"c{j}": payload[j::width] for j in range(width)},
         "dim_key": cols["dimension_keys.npy"][0], "dim_value": cols["dimension_values.npy"][0]}
    expected = oracle(t)

    os.environ.update({"JAVA_HOME": str(JAVA_HOME), "PATH": f"{JAVA_HOME}/bin:{os.environ['PATH']}",
                       "PYSPARK_PYTHON": sys.executable, "SPARK_LOCAL_IP": "127.0.0.1"})
    java_version = run([str(JAVA_HOME / "bin/java"), "-version"]).stderr.splitlines()[0]
    tmp = Path(tempfile.mkdtemp(prefix="spark_gpu_native_"))
    discovery = tmp / "gpu_discovery.sh"  # Spark resource discovery: one GPU, address 0 of the pinned UUID
    discovery.write_text('#!/bin/sh\necho \'{"name": "gpu", "addresses": ["0"]}\'\n')
    discovery.chmod(0o755)
    conf = {"spark.jars": str(JAR), "spark.driver.extraClassPath": str(JAR),
            "spark.plugins": "com.nvidia.spark.SQLPlugin", "spark.rapids.sql.enabled": "true",
            "spark.driver.resource.gpu.amount": "1", "spark.driver.resource.gpu.discoveryScript": str(discovery),
            "spark.rapids.sql.concurrentGpuTasks": "1", "spark.rapids.sql.explain": "NOT_ON_GPU",
            "spark.rapids.memory.gpu.minAllocFraction": "0.05", "spark.rapids.memory.gpu.allocFraction": "0.1",
            "spark.sql.shuffle.partitions": "2", "spark.ui.enabled": "false", "spark.local.dir": str(tmp),
            "spark.driver.memory": "4g"}
    from pyspark import __version__ as pyspark_version
    from pyspark.sql import SparkSession

    builder = SparkSession.builder.master("local[1]").appName("spark_gpu_native")
    for k, v in conf.items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    runs, status = {}, "FAIL"
    try:
        spark.conf.set("spark.rapids.sql.enabled", "false")  # load fixtures on the CPU path
        fact_rows = list(zip(t["row_id"], t["key"], t["pred"], t["c0"], t["c1"], t["c2"], t["c3"]))
        spark.createDataFrame(fact_rows, "row_id long, key long, pred int, c0 long, c1 long, c2 long, c3 long") \
            .write.parquet(str(tmp / "fact.parquet"))
        spark.createDataFrame(list(zip(t["dim_key"], t["dim_value"])), "key long, value long") \
            .write.parquet(str(tmp / "dim.parquet"))
        spark.read.parquet(str(tmp / "fact.parquet")).createOrReplaceTempView("fact")
        spark.read.parquet(str(tmp / "dim.parquet")).createOrReplaceTempView("dim")
        jvm_pid = int(spark._jvm.java.lang.ProcessHandle.current().pid())
        for name, (sql, required) in QUERIES.items():
            try:
                canon = sorted if name == "scan_filter_project" else list  # query 2 has ORDER BY
                result = {}
                for mode, enabled in (("cpu", "false"), ("gpu", "true")):
                    spark.conf.set("spark.rapids.sql.enabled", enabled)
                    spark.conf.set("spark.rapids.sql.test.enabled", enabled)  # GPU: any CPU exec raises
                    timing = repeat(lambda: spark.sql(sql).collect(), args.warmup, args.repeats)
                    df = spark.sql(sql)
                    got = canon(tuple(r) for r in df.collect())
                    plan = final_plan(df)
                    result[mode] = {"rows": got, "plan": plan, "timing": timing, "nodes": plan_nodes(plan)}
                spark.conf.set("spark.rapids.sql.test.enabled", "false")
                gpu_nodes = [n for n in result["gpu"]["nodes"] if n.startswith("Gpu")]
                cpu_left = [n for n in result["gpu"]["nodes"] if not n.startswith("Gpu") and n not in WRAPPERS]
                checks = {"gpu_equals_oracle": result["gpu"]["rows"] == expected[name],
                          "cpu_equals_oracle": result["cpu"]["rows"] == expected[name],
                          "required_gpu_execs_in_final_plan": all(re.search(r, result["gpu"]["plan"]) for r in required),
                          "no_cpu_compute_execs_in_gpu_plan": not cpu_left,
                          "cpu_baseline_plan_has_no_gpu_execs": "Gpu" not in result["cpu"]["plan"]}
                runs[name] = {"status": "PASS" if all(checks.values()) else "FAIL", "sql": sql, "checks": checks,
                              "metrics": {"rows": len(expected[name]), "gpu_execs": sorted(set(gpu_nodes)),
                                          "non_gpu_nodes_in_gpu_plan": sorted(set(cpu_left)),
                                          "cpu_plan_nodes": sorted(set(result["cpu"]["nodes"]))},
                              "gpu_final_plan": result["gpu"]["plan"].splitlines()[:40],
                              "timing": {"gpu": result["gpu"]["timing"], "cpu_plugin_disabled": result["cpu"]["timing"]}}
            except Exception as exc:
                runs[name] = {"status": "ERROR", "error": f"{type(exc).__name__}: {str(exc)[:2000]}",
                              "traceback": traceback.format_exc()[-4000:]}
        apps = run(["nvidia-smi", "-i", gpu["uuid"], "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader"]).stdout.strip().splitlines()
        jvm_on_gpu = any(line.split(",")[0].strip() == str(jvm_pid) for line in apps)
        status = "PASS" if runs and jvm_on_gpu and all(r["status"] == "PASS" for r in runs.values()) else "FAIL"
        session = {"spark_version": spark.version, "jvm_pid": jvm_pid, "gpu5_compute_apps_during_run": apps,
                   "jvm_holds_context_on_pinned_gpu": jvm_on_gpu, "conf": conf}
    finally:
        spark.stop()
        shutil.rmtree(tmp, ignore_errors=True)
    operators = {"Filter / projection / join / aggregation / sort / scan": {
        "catalog_id": "spark_gpu_01", "status": status, "api": "Spark SQL on parquet, spark.plugins=com.nvidia.spark.SQLPlugin",
        "input": "fact fixture 65536 rows + dimension 4096 rows written to parquet by Spark (CPU path), read back",
        "oracle": "pure-Python filter/join/group-by over the same hash-checked .npy fixtures; Spark with "
                  "spark.rapids.sql.enabled=false (plugin loaded, GPU SQL off)",
        "tolerance": "exact row equality (integers only); query 1 compared after sort, query 2 in ORDER BY order",
        "gpu_enforcement": "spark.rapids.sql.test.enabled=true during GPU queries (plugin raises on any CPU exec)",
        "runs": runs}}
    record = {"status": status, "evidence_class": "native_framework_correctness_smoke", "framework": FW_DIR.name,
              "environment": {"python": sys.version.split()[0], "executable": sys.executable,
                              "platform": platform.platform(), "gpu": gpu, "java": java_version,
                              "packages": {"pyspark": pyspark_version}, "plugin_jar": JAR.name,
                              "plugin_versions": jar_versions(), "session": session},
              "inputs": {n: locked[n] for n in INPUTS}, "operators": operators,
              "timing_note": "host wall of spark.sql(...).collect() in local[1]: includes SQL planning, parquet scan "
                             "from local disk, JVM/Python row transfer; not a GPU kernel time"}
    run_dir = write_record(record)
    for name, r in runs.items():
        med = r.get("timing", {}).get("gpu", {}).get("median")
        print(f"{r['status']:5} {name:22} gpu median {med} ms {r.get('metrics', {}).get('gpu_execs', '')} "
              f"{r.get('error', '')[:300]}")
    print(f"{status} {CASE} jvm_on_gpu={session['jvm_holds_context_on_pinned_gpu']}; {run_dir}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
