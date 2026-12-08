"""Collect the current A100 GPU2 copy-service model comparison from raw records."""
import csv
import json
import statistics
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
DATA = ROOT / "docs/data"
RUNS = ROOT / "AccelSim2-GIDS/gids/results/bam_slotcal_20261124/sequential"
OLD = DATA / "bam_array_issue_20261123"


def rows(path, delimiter=","):
    with path.open() as reader:
        return list(csv.DictReader(reader, delimiter=delimiter))


def save(name, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def key(row, app="program", n="ssds"):
    return row[app], int(row[n])


def read_runs():
    metrics = {}
    for entry in rows(OLD / "normal_summary.csv"):
        a, n = key(entry, "workload")
        if a not in ("reduction", "scan", "readwrite"):
            continue
        mode = {"current": "current", "current-copy-visit": "copy"}[entry["model"]]
        metrics[a, n, mode] = dict(cycles=int(entry["current_cycles"]), commands=int(entry["completed"]),
                                     bytes=int(entry["io_bytes"]), output=entry["check"])
    names = {"fair": "current", "fair_copy": "copy"}
    for row in rows(OLD / "sequential/summary.csv"):
        a, n = key(row)
        k = a, n, names.get(row["mode"])
        if k in metrics:
            metrics[k]["all_mean_due_post_us"] = row["sim_per_cmd_post_lag_us"]
    for row in rows(OLD / "sequential/primary_issue.csv"):
        a, n = key(row)
        k = a, n, names.get(row["arm"])
        if k in metrics:
            metrics[k].update(queues=int(row["active_queues"]), primary=int(row["primary"]),
                              primary_pub_fetch_us50=float(row["primary_publish_to_fetch_us50"]),
                              primary_pub_fetch_us90=float(row["primary_publish_to_fetch_us90"]))
    for path in sorted((RUNS / "runs").glob("*/*/*/record.json")):
        rec = json.loads(path.read_text())
        a, n = rec["program"], rec["ssds"]
        mode = rec["mode"]
        if mode == "disabled":
            assert metrics[a, n, "current"]["cycles"] == rec["cycles"]
            mode = "current"
        ctrl = list(rec["controllers"].values())
        nvme = rows(path.parent / "nvme.tsv", "\t")
        primary = [r for r in nvme if int(r["nlb"]) == 8]
        gaps = [(int(r["fetch_ps"]) - int(r["doorbell_ps"])) / 1e6 for r in primary]
        metrics[a,n,mode] = dict(
            cycles=rec["cycles"], commands=len(nvme), primary=len(primary),
            queues=len({(r["controller"],r["qid"]) for r in nvme}),
            primary_pub_fetch_us50=statistics.median(gaps) if gaps else None,
            primary_pub_fetch_us90=statistics.quantiles(gaps,n=10,method="inclusive")[8] if len(gaps)>1 else None,
            all_mean_due_post_us=sum(float(c["mean_post_lag_ns"])*int(c["completed"]) for c in ctrl)/len(nvme)/1000,
            bytes=sum(int(c["bytes"]) for c in ctrl), writes=sum(int(c["writes"]) for c in ctrl),
            output="; ".join(rec["checks"]))
    return metrics


def main():
    hist = {key(r):r for r in rows(DATA/"bam14_warmcal_20261123/gpu_summary.csv") if r["partition"]=="validation"}
    ring = {key(r,"case","nssd"):r for r in rows(OLD/"native/native_warm_summary.csv") if r["arm"]=="ring"}
    traced = {key(r,"case","nssd"):r for r in rows(OLD/"native/native_warm_summary.csv") if r["arm"]=="traced"}
    hw_lag = {key(r):r for r in rows(OLD/"sequential/summary.csv") if r["mode"]=="fair"}
    summary = []
    for (a,n,mode), v in read_runs().items():
        k = a,n
        ref = float(hist[k]["filtered_median_us"])
        duration = v["cycles"]/1410
        newest = float(ring[k]["kernel_us"]) if k in ring else None
        stage = traced.get(k) or {}
        sample = int(float(stage["primary"])) if stage.get("primary") else None
        row = dict(workload=a, ssds=n, model=mode, hardware_historical_us=ref,
                   historical_runs=int(hist[k]["kept"]), hardware_new_ring_us=newest,
                   ring_runs=ring[k]["retained_count"] if newest else None,
                   sim_us=duration, error_historical_pct=100*(duration/ref-1),
                   error_new_ring_pct=100*(duration/newest-1) if newest else None,
                   gpu_primary_pub_fetch_us50=float(stage["primary_publish_fetch_ns50"])/1000 if sample else None,
                   gpu_traced_runs=stage.get("retained_count"), gpu_traced_primary_per_run=sample,
                   gpu_historical_all_mean_due_post_us=hw_lag[k]["hardware_per_cmd_post_lag_us"] if k in hw_lag else None,
                   **v)
        summary.append(row)
    save("summary.csv", sorted(summary,key=lambda r:(r["workload"],r["ssds"],r["model"])))
    fixed = rows(RUNS/"fixed_doorbell_gpu.csv")
    agg = []
    for app in ("reduction","scan"):
        for mode in ("current","copy","duration_only","phase"):
            rs = [r for r in fixed if key(r)==(app,4) and r["mode"]==mode and r["retained"]=="1"]
            agg.append(dict(workload=app,model=mode,runs=len(rs),rep_ids="|".join(r["rep"] for r in rs),
                            primary_per_rep=int(rs[0]["primary"]),
                            **{k:statistics.median(float(r[k]) for r in rs) for k in
                               ("db_fetch_real50_us","db_fetch_pred50_us","db_fetch_real90_us","db_fetch_pred90_us","fetch_MAE_us","post_MAE_us")}))
    save("fixed_doorbell_summary.csv",agg)


if __name__ == "__main__":
    main()
