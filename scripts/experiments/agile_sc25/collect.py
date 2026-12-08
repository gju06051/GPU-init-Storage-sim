"""Assemble the report tables from verified runs and the digitized paper."""
import argparse
import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "docs/validation/agile_sc25_20261201"


def read_tsv(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(name, rows):
    with (DATA / name).open("w") as f:
        writer = csv.DictWriter(f, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return round(a / b, 5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    args = ap.parse_args()
    runs = args.runs
    paper = {(r["graph"], r["stack"]): r for r in read_tsv("paper_graph.tsv")}
    graph_rows = []
    runtime_hashes = set()
    for kind in ("bfs", "spmv"):
        path = runs / "graph" / ("release_" + kind) / "summary.json"
        records = json.loads(path.read_text())
        by_mode = {(r["dataset"], r["mode"]): r for r in records}
        for dataset, suffix in (("kronecker", "K"), ("uniform", "U")):
            name = ("BFS" if kind == "bfs" else "SpMV") + "-" + suffix
            raw, bam, agile = (by_mode[dataset, m] for m in ("raw", "bam", "agile"))
            for r in (raw, bam, agile):
                runtime_hashes.add(r["runtime_sha256"])
                if not r["validation"] or any(v["mismatches"] for v in r["validation"]):
                    raise ValueError(f"{name} {r['mode']}: graph output failed verification")
            if bam["warm_additional_nvme_reads"] or agile["warm_additional_nvme_reads"]:
                raise ValueError(f"{name}: warm run accessed the SSD")
            native = raw["cycles"][0]
            bc, bw = bam["cycles"][:2]
            ac, aw = agile["cycles"][:2]
            pb, pa = paper[name, "BaM"], paper[name, "AGILE"]
            graph_rows.append({
                "graph": name, "native_cycles": native, "bam_cold": bc, "bam_warm": bw,
                "agile_cold": ac, "agile_warm": aw, "paper_total": ratio(float(pb["total"]), float(pa["total"])),
                "sim_total": ratio(bc, ac),
                "paper_cache": ratio(float(pb["cache_increment"]), float(pa["cache_increment"])),
                "sim_cache": ratio(bw-native, aw-native),
                "paper_io": ratio(float(pb["io_increment"]), float(pa["io_increment"])),
                "sim_io": ratio(bc-bw, ac-aw), "bam_cold_reads": bam["cold_nvme"]["reads"],
                "agile_cold_reads": agile["cold_nvme"]["reads"],
            })

    batch_labels = {int(r["value"]): r for r in read_tsv("paper_dlrm.tsv") if r["figure"] == "8"}
    dlrm_rows = []
    dlrm = runs / "dlrm"
    roots = [dlrm]
    if (dlrm / "batch16/measurement.json").exists():
        roots.append(dlrm / "batch16")
    image_hashes = set()
    for root in roots:
        record = json.loads((root / "measurement.json").read_text())
        runtime_hashes.add(record["runtime_sha256"])
        image_hashes.add(record["image_sha256"])
        baselines = {r["batch"]: r for r in record["rows"] if r["mode"] == "bam"}
        for r in record["rows"]:
            if r["exit_code"] or r["width"] != 1024 or r["checked"] != 4096 * r["batch"]:
                raise ValueError(f"invalid full-width DLRM result in {root}: {r['mode']} batch {r['batch']}")
            if r["mode"] == "bam":
                continue
            base = baselines[r["batch"]]
            mode = r["mode"].removeprefix("agile_")
            dlrm_rows.append({
                "batch": r["batch"], "mode": mode, "bam_cycles": base["cycles"], "agile_cycles": r["cycles"],
                "paper_speedup": batch_labels[r["batch"]]["agile_" + mode + "_label"],
                "sim_speedup": ratio(base["cycles"], r["cycles"]), "checked_values": r["checked"],
                "bam_reads": base["reads"], "agile_reads": r["reads"], "bam_peak_inflight": base["max_inflight"],
                "agile_peak_inflight": r["max_inflight"],
            })
    expected = {(b, m) for b in (1, 2, 16) for m in ("sync", "async")}
    if len(dlrm_rows) != len(expected) or {(r["batch"], r["mode"]) for r in dlrm_rows} != expected:
        raise ValueError("expected one verified synchronous and asynchronous result for each batch 1, 2, 16")
    if len(image_hashes) != 1:
        raise ValueError("all DLRM runs must use the same FP32 image")
    dlrm_rows.sort(key=lambda r: (r["batch"], r["mode"] == "async"))
    capacity_rows = []
    for r in json.loads((runs / "capacity/summary.json").read_text()):
        runtime_hashes.add(r["runtime_sha256"])
        if r["checked_words"] != 512:
            raise ValueError("capacity control did not verify every output word")
        capacity_rows.append({"slots": r["cache_slots"], "variant": r["variant"], "cycles": r["cycles"],
                              "reads": r["reads"], "bytes": r["bytes"], "peak_inflight": r["peak_inflight"],
                              "speedup": round(r["speedup_over_bam"], 5)})
    cases = {(s, m) for s in (1, 2, 4, 8) for m in ("bam", "agile_sync", "agile_prefetch")}
    if len(capacity_rows) != len(cases) or {(r["slots"], r["variant"]) for r in capacity_rows} != cases:
        raise ValueError("incomplete cache capacity sweep")
    if len(runtime_hashes) != 1:
        raise ValueError(f"expected the same GPU-init-Storage-sim runtime in all batches, found {runtime_hashes}")
    write_tsv("graph_comparison.tsv", graph_rows)
    write_tsv("dlrm_comparison.tsv", dlrm_rows)
    write_tsv("capacity.tsv", capacity_rows)


if __name__ == "__main__":
    main()
