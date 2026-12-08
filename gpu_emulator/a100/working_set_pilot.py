#!/usr/bin/env python3
"""Tables of the 2026-10-28 working-set pilot (benchmarks/bam/working_set_20261026.md).

DATA holds one directory per pilot run (results/<run>/snapshot/{runs,working_set}, the working sets from
benchmarks/scripts/working_set.py); the campaign's runs.csv gives the untraced pass times. Writes DATA/TABLES.md.

    python3 gpu_emulator/a100/working_set_pilot.py gpu_emulator/docs/data/working_set_pilot_20261028
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

PAGE = 4096
MAIN = "wss3_mid_main_20261028"
CHECKS = ["wss3_mid_ref_20261028", "wss3_mid_low_20261028", "wss3_mid_rep_20261028", "wss3_mid_x8_20261028"]
FACTOR = {"wss3_mid_x8_20261028": 8}
NAME = {"wss3_mid_main_20261028": "main", "wss3_mid_ref_20261028": "기준", "wss3_mid_low_20261028": "낮은 R",
        "wss3_mid_rep_20261028": "반복", "wss3_mid_x8_20261028": "SSD x8", "wss3_tiny_r1_20261028": "tiny"}
CASES = {"01_cuvs_refine/refine": "01 refine", "04_cudf_filter_gather/filter_gather": "04 filter",
         "12_cudf_sort/sort_gather": "12 sort", "13_cudf_strings/strings_match": "13 strings",
         "15_cugraph_bfs/bfs": "15 BFS", "28_cugraph_triangle_jaccard/jaccard": "28 jaccard",
         "28_cugraph_triangle_jaccard/triangles": "28 triangles"}


def mib(pages):
    x = pages * PAGE / 2**20
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def get(m, path):
    for p in path.split("."):
        m = m[p]
    return m


def warm(r, path):
    return st.mean(get(m, path) for m in r["passes"][1:])


def working_sets(run_dir):
    out = {}
    for f in (run_dir / "working_set").glob("*/*.json"):
        for r in json.loads(f.read_text()):
            out[(f.parent.name, f"{f.stem}/{Path(r['run']).name.rsplit('_x', 1)[0]}")] = r
    return out


def pass_times(rows):
    """(tier, case/variant, factor) -> (cold ms, warm ms), medians over repetitions."""
    out = {}
    for k, v in rows.items():
        out[k] = (st.median(p[0] for p in v), st.median(st.median(p[1:]) for p in v))
    return out


def traced_times(run_dir):
    rows = {}
    for f in (run_dir / "runs").glob("*/*.json"):
        for r in json.loads(f.read_text()):
            if r.get("status") == "PASS" and r.get("mode") == "bam":
                rows.setdefault((r["tier"], f"{r['case']}/{r['variant']}", r["factor"]), []).append(r["pass_ms"])
    return pass_times(rows)


def campaign_times(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["mode"] == "bam":
                rows.setdefault((r["tier"], f"{r['case']}/{r['variant']}", int(r["factor"])), []).append(
                    [float(x) for x in r["pass_ms"].split(";")])
    return pass_times(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--campaign", type=Path, help="the campaign's runs.csv (default: ../scaled_tiers_20261026)")
    a = ap.parse_args()
    campaign = campaign_times(a.campaign or a.data.parent / "scaled_tiers_20261026" / "runs.csv")
    ws = {d.name: working_sets(d) for d in a.data.iterdir() if (d / "working_set").exists()}
    times = {d.name: traced_times(d) for d in a.data.iterdir() if (d / "runs").exists()}
    out = []
    w = out.append

    w("# Working-set pilot 2026-10-28: 표\n")
    w("`working_set_pilot.py`가 만든다. 단위 MiB, 값은 cold pass / warm pass(pass 1·2 평균)다.\n")
    for tier, run in (("middle", MAIN), ("tiny", "wss3_tiny_r1_20261028")):
        w(f"\n## {tier}, {NAME[run]} run\n")
        w("| case | R | F | W | WSS50 | WSS90 | WSS99 | hit 64 MiB | hit 4 GiB |")
        w("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for k, lab in CASES.items():
            r = ws[run].get((tier, k))
            if not r:
                continue
            p0 = r["passes"][0]
            cells = [f"{mib(get(p0, m))} / {mib(warm(r, m))}" for m in
                     ("footprint_pages", "W_pages", "wss50_pages", "wss90_pages", "wss99_pages")]
            cells += [f"{get(p0, 'lru_curve.' + c):.2f} / {warm(r, 'lru_curve.' + c):.2f}" for c in ("14", "20")]
            w(f"| {lab} | 1/{1 << r['trace']['bits']} | " + " | ".join(cells) + " |")

    w("\n## distance 구간별 reference 비율 (middle, main run, warm pass)\n")
    w("| case | 동시 (d < W) | W – 64 MiB | 64 MiB – 4 GiB | 4 GiB 초과 | cold |")
    w("| --- | --- | --- | --- | --- | --- |")
    for k, lab in CASES.items():
        r = ws[MAIN].get(("middle", k))
        if r:
            w(f"| {lab} | " + " | ".join(f"{warm(r, 'classes.' + n):.2f}" for n in
                                        ("concurrent", "to_64MiB", "to_4GiB", "beyond", "cold")) + " |")

    metrics = [("F", "footprint_pages"), ("W", "W_pages"), ("WSS50", "wss50_pages"), ("WSS90", "wss90_pages"),
               ("WSS95", "wss95_pages"), ("WSS99", "wss99_pages")]
    w("\n## main run 대비 차이 (middle, warm pass, %; hit 64 MiB는 절대 차이)\n")
    w("| case | run | R | " + " | ".join(m for m, _ in metrics) + " | hit 64 MiB |")
    w("| --- | --- | --- | " + " | ".join("---" for _ in metrics) + " | --- |")
    for k, lab in CASES.items():
        m0 = ws[MAIN].get(("middle", k))
        for run in CHECKS:
            r = ws[run].get(("middle", k))
            if not (m0 and r):
                continue
            cells = [f"{(warm(r, p) / warm(m0, p) - 1) * 100:+.0f}" for _, p in metrics]
            d64 = warm(r, "lru_curve.14") - warm(m0, "lru_curve.14")
            w(f"| {lab} | {NAME[run]} | 1/{1 << r['trace']['bits']} | " + " | ".join(cells) + f" | {d64:+.3f} |")

    w("\n## trace 비용(캠페인 pass 시간 대비 %)과 검사(FIFO 예측 / emulator 읽기량)\n")
    w("| case | run | R | cold | warm | FIFO / emu |")
    w("| --- | --- | --- | --- | --- | --- |")
    for k, lab in CASES.items():
        for run in [MAIN] + CHECKS:
            f = FACTOR.get(run, 1)
            t, b, r = times[run].get(("middle", k, f)), campaign.get(("middle", k, f)), ws[run].get(("middle", k))
            if not (t and b and r):
                continue
            wr = r.get("whole_run") or {}
            chk = f"{wr['fifo_miss_bytes'] / wr['emu_bytes']:.3f}" if wr.get("emu_bytes") else "-"
            w(f"| {lab} | {NAME[run]} | 1/{1 << r['trace']['bits']} | {(t[0] / b[0] - 1) * 100:+.1f} | "
              f"{(t[1] / b[1] - 1) * 100:+.1f} | {chk} |")
    (a.data / "TABLES.md").write_text("\n".join(out) + "\n")
    print(a.data / "TABLES.md")


if __name__ == "__main__":
    main()
