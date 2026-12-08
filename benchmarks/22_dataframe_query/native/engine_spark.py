#!/usr/bin/env python3
"""22 engine (spark profile, no NumPy): the Q1-shaped query in Spark SQL + NVIDIA cuDF plugin on local[2]. GPU
execution is enforced (spark.rapids.sql.test.enabled) and the final plan is checked for Gpu* operators only.

Usage: engine_spark.py <job.json from run.py> <result.json>
"""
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
from array import array
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2]
JAR = BENCH / "runtimes/rapids-4-spark_2.12-26.08.1.jar"
JAVA_HOME = BENCH / "runtimes/java"
ENGINE = "spark_rapids"
SQL = ("SELECT l_returnflag, l_linestatus, SUM(l_quantity) AS sum_qty, SUM(l_extendedprice) AS sum_base_price, "
       "SUM(l_extendedprice * (100 - l_discount)) AS sum_disc_price, "
       "SUM(l_extendedprice * (100 - l_discount) * (100 + l_tax)) AS sum_charge, COUNT(*) AS count_order "
       "FROM lineitem WHERE l_shipdate <= {cutoff} GROUP BY l_returnflag, l_linestatus "
       "ORDER BY l_returnflag, l_linestatus")
REQUIRED = [r"Gpu\w*Scan parquet", "GpuFilter", "GpuHashAggregate", "GpuSort"]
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


def load_lineitem(job):
    """Hash-checked .npy (little-endian int64, C order, 2-D) -> list of columns as array('q')."""
    data = Path(job["lineitem"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != job["lineitem_sha256"]:
        raise RuntimeError("lineitem hash mismatch")
    if data[:6] != b"\x93NUMPY":
        raise ValueError("lineitem: not an .npy file")
    start = 8 + (2 if data[6] == 1 else 4)
    end = start + int.from_bytes(data[8:start], "little")
    header = ast.literal_eval(data[start:end].decode("latin1"))
    if header["fortran_order"] or header["descr"] != "<i8" or sys.byteorder != "little" or len(header["shape"]) != 2:
        raise ValueError(f"lineitem: unsupported header {header}")
    values = array("q")
    values.frombytes(data[end:])
    width = header["shape"][1]
    return [values[j::width] for j in range(width)], header["shape"]


def repeat(fn, warmup, repeats):
    """Same fields as native_common.Phases.repeat; collect() returns after the GPU work and row transfer."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return {"warmup": warmup, "repeats": repeats, "unit": "ms", "clock": "host_wall_collect",
            "median": round(statistics.median(samples), 5), "min": round(min(samples), 5),
            "max": round(max(samples), 5), "samples": [round(s, 5) for s in samples]}


def final_plan(df):
    return df._jdf.queryExecution().executedPlan().toString().split("== Initial Plan ==")[0]


def plan_nodes(plan):
    names = []
    for line in plan.splitlines():
        m = re.match(r"^[\s+\-:|]*(?:\*\(\d+\)\s*)?([A-Z][A-Za-z]+)", line)
        if m and not line.strip().startswith("=="):
            names.append(m.group(1))
    return names


def main():
    job, out_path = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    result = {"engine": ENGINE, "status": "ERROR", "input_sha256": job["lineitem_sha256"]}
    tmp = Path(tempfile.mkdtemp(prefix="spark_q1_"))
    spark = None
    try:
        gpu = select_gpu(job["gpu"])
        columns, shape = load_lineitem(job)
        os.environ.update({"JAVA_HOME": str(JAVA_HOME), "PATH": f"{JAVA_HOME}/bin:{os.environ['PATH']}",
                           "PYSPARK_PYTHON": sys.executable, "SPARK_LOCAL_IP": "127.0.0.1"})
        java_version = run([str(JAVA_HOME / "bin/java"), "-version"]).stderr.splitlines()[0]
        discovery = tmp / "gpu_discovery.sh"  # Spark resource discovery: one GPU, address 0 of the pinned UUID
        discovery.write_text('#!/bin/sh\necho \'{"name": "gpu", "addresses": ["0"]}\'\n')
        discovery.chmod(0o755)
        parts = str(job["spark_partitions"])
        conf = {"spark.jars": str(JAR), "spark.driver.extraClassPath": str(JAR),
                "spark.plugins": "com.nvidia.spark.SQLPlugin", "spark.rapids.sql.enabled": "true",
                "spark.driver.resource.gpu.amount": "1", "spark.driver.resource.gpu.discoveryScript": str(discovery),
                "spark.rapids.sql.concurrentGpuTasks": "2", "spark.rapids.sql.explain": "NOT_ON_GPU",
                "spark.rapids.memory.gpu.minAllocFraction": "0.05", "spark.rapids.memory.gpu.allocFraction": "0.1",
                "spark.sql.shuffle.partitions": parts, "spark.sql.files.minPartitionNum": parts,
                "spark.sql.adaptive.coalescePartitions.enabled": "false",  # keep the configured shuffle partitions
                "spark.ui.enabled": "false", "spark.local.dir": str(tmp), "spark.driver.memory": "4g"}
        from pyspark import __version__ as pyspark_version
        from pyspark.sql import SparkSession

        builder = SparkSession.builder.master("local[2]").appName("dataframe_query_q1")
        for k, v in conf.items():
            builder = builder.config(k, v)
        spark = builder.getOrCreate()
        spark.sparkContext.setLogLevel("WARN")
        names = job["lineitem_columns"]
        spark.conf.set("spark.rapids.sql.enabled", "false")  # write the parquet input on the CPU path
        spark.createDataFrame(list(zip(*columns)), ", ".join(f"{c} long" for c in names)) \
            .repartition(job["spark_partitions"]).write.parquet(str(tmp / "lineitem.parquet"))
        scan = spark.read.parquet(str(tmp / "lineitem.parquet"))
        scan_partitions = scan.rdd.getNumPartitions()
        scan.createOrReplaceTempView("lineitem")
        sql = SQL.format(cutoff=job["cutoff"])

        cpu_df = spark.sql(sql)  # CPU-path reference run of the same SQL (plugin loaded, GPU SQL off)
        cpu_rows = [list(r) for r in cpu_df.collect()]
        cpu_plan = final_plan(cpu_df)
        spark.conf.set("spark.rapids.sql.enabled", "true")
        spark.conf.set("spark.rapids.sql.test.enabled", "true")  # any CPU exec in a GPU query raises
        timing = repeat(lambda: spark.sql(sql).collect(), job["warmup"], job["repeats"])
        df = spark.sql(sql)
        rows = [list(r) for r in df.collect()]
        plan = final_plan(df)
        spark.conf.set("spark.rapids.sql.test.enabled", "false")
        jvm_pid = int(spark._jvm.java.lang.ProcessHandle.current().pid())
        apps = run(["nvidia-smi", "-i", gpu["uuid"], "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader"]).stdout.strip().splitlines()
        nodes = plan_nodes(plan)
        cpu_left = sorted({n for n in nodes if not n.startswith("Gpu") and n not in WRAPPERS})
        result.update(
            status="OK", columns=list(df.columns), rows=rows, dtypes=[t for _, t in df.dtypes], timing=timing,
            timing_scope="host wall of spark.sql(...).collect() in local[2]: SQL planning, parquet scan from the "
                         "local disk (page cache), GPU execution, JVM -> Python rows; not a kernel time",
            checks={"required_gpu_execs_in_final_plan": all(re.search(r, plan) for r in REQUIRED),
                    "no_cpu_compute_execs_in_gpu_plan": not cpu_left,
                    "cpu_path_plan_has_no_gpu_execs": "Gpu" not in cpu_plan,
                    "gpu_rows_equal_cpu_path_rows": rows == cpu_rows,
                    "jvm_holds_context_on_pinned_gpu": any(a.split(",")[0].strip() == str(jvm_pid) for a in apps)},
            details={"gpu_execs": sorted({n for n in nodes if n.startswith("Gpu")}), "non_gpu_nodes": cpu_left,
                     "required_patterns": REQUIRED, "scan_partitions": scan_partitions,
                     "gpu_final_plan": plan.splitlines()[:60], "jvm_pid": jvm_pid, "compute_apps_on_gpu": apps,
                     "conf": conf, "input_shape": list(shape)},
            environment={"python": sys.version.split()[0], "executable": sys.executable,
                         "platform": platform.platform(), "gpu": gpu, "java": java_version,
                         "packages": {"pyspark": pyspark_version, "spark": spark.version}, "plugin_jar": JAR.name})
    except Exception as exc:
        result.update(error=f"{type(exc).__name__}: {exc}"[:2000], traceback=traceback.format_exc()[-4000:])
    finally:
        if spark is not None:
            spark.stop()
        shutil.rmtree(tmp, ignore_errors=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['status']} {ENGINE} median {result.get('timing', {}).get('median')} ms {result.get('error', '')}")
    return 0 if result["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
