"""Join reference-group and fill-owner markers to the exact random input, one page at a time."""
import csv
import hashlib
import statistics
import struct
from collections import defaultdict
from pathlib import Path

DEST = Path(__file__).resolve().parent
RESULTS = DEST.parents[2] / "AccelSim2-GIDS/gids/results"
PREVIOUS = RESULTS / "bam_array_issue_20261123"
CURRENT = RESULTS / "bam_slotcal_20261124"
SHA = "da4a3c6131e03aab816f96d6e3724839a843652f718866b1acefeb2b40ebe578"


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write(path, data):
    with path.open("w") as output:
        writer = csv.DictWriter(output, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def analyze(path, ssds, capacity):
    raw = (PREVIOUS / f"control/input/{ssds}/h2d-32768-0.bin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    page_for_lane = [v[0] // 512 for v in struct.iter_unpack("<Q", raw)]
    assert len(page_for_lane) == 4096
    expected_groups = {(tid // 32, page) for tid, page in enumerate(page_for_lane)}
    assert len(expected_groups) == 3847
    stamps = {
        int(r["tid"]): {k: int(v) for k, v in r.items() if k != "tid"}
        for r in rows(path)
    }
    observed = {(tid // 32, page_for_lane[tid]) for tid in stamps}
    assert observed == expected_groups, (path, len(observed), len(expected_groups))
    owners = {int(r["tid"]): r for r in rows(path.with_name("slot_reasons.csv"))}
    assert len(owners) == 256 and len({r["address"] for r in owners.values()}) == 256
    by_page = defaultdict(list)
    for tid, t in stamps.items():
        assert t["ref_add"] <= t["ref_sub"] and t["ref_sub"] > 0
        by_page[page_for_lane[tid]].append(t)
    pages = []
    for tid, owner in owners.items():
        page = page_for_lane[tid]
        assert int(owner["address"]) == page
        t = stamps[tid]
        assert 0 < t["slot_enter"] <= t["slot_exit"] <= t["valid"] <= t["ref_sub"]
        refs = by_page[page]
        last = max(r["ref_sub"] for r in refs)
        pages.append(
            dict(
                page=page,
                tid=tid,
                slot=int(owner["slot"]),
                refs=len(refs),
                attempts=int(owner["attempts"]),
                enter=t["slot_enter"],
                alloc=t["slot_exit"],
                valid=t["valid"],
                owner_sub=t["ref_sub"],
                last_sub=last,
            )
        )
    grouped = defaultdict(list)
    for row in pages:
        grouped[row["slot"]].append(row)
    assert len(grouped) == min(capacity, 256)
    assert all(0 <= slot < capacity for slot in grouped)
    # The timers follow the source operations; collect signed reuse gaps rather
    # than assuming that a delayed marker exactly coincides with an atomic update.
    gaps = [
        (b["alloc"] - a["last_sub"]) / 1000
        for rs in grouped.values()
        for ordered in [sorted(rs, key=lambda r: r["alloc"])]
        for a, b in zip(ordered, ordered[1:])
    ]
    summary = dict(
        pages=len(pages),
        ref_groups=len(stamps),
        warp_page_pairs=len(observed),
        reuse_pairs=len(gaps),
        negative_reuse_gaps=sum(x < 0 for x in gaps),
    )
    if gaps:
        summary["reuse_gap_p50_us"] = statistics.median(gaps)
        summary["reuse_gap_min_us"] = min(gaps)
    else:
        summary.update(reuse_gap_p50_us=None, reuse_gap_min_us=None)
    for label, a, b in [
        ("search", "enter", "alloc"),
        ("fill", "alloc", "valid"),
        ("owner_release", "valid", "owner_sub"),
        ("last_group_release", "valid", "last_sub"),
        ("slot_held_marker", "alloc", "last_sub"),
    ]:
        spans = sorted((r[b] - r[a]) / 1000 for r in pages)
        summary[label + "_p50_us"] = statistics.median(spans)
        summary[label + "_p90_us"] = statistics.quantiles(
            spans, n=10, method="inclusive"
        )[8]
    return summary, pages


def attach_command_markers(pages, path):
    is_gpu = path.suffix == ".csv"
    if is_gpu:
        commands = rows(path)
    else:
        with path.open() as handle:
            commands = list(csv.DictReader(handle, delimiter="\t"))
    primary = {int(c["slba"]) // 8: c for c in commands if int(c["nlb"]) == 8}
    assert len(primary) == sum(int(c["nlb"]) == 8 for c in commands) == 256
    for p in pages:
        c = primary[p["page"]]
        assert int(c["slba"]) == p["page"] * 8 and int(c["opcode"]) == 2
        if is_gpu:
            # Nearest representative in the slot's 64-bit globaltimer epoch.
            # The hardware command fields are the lower 32 bits of that timer.
            def unwrap(x):
                return (
                    p["alloc"] + ((int(x) - p["alloc"] + 2**31) % 2**32) - 2**31
                )

            fetch, post = unwrap(c["fetch_lo"]), unwrap(c["post_lo"])
        else:
            fetch, post = (int(c[k]) / 1000 for k in ("fetch_ps", "post_ps"))
        assert (
            post >= fetch
            and max(abs(fetch - p["alloc"]), abs(p["valid"] - post)) < 100_000_000
        )
        p.update(fetch=fetch, post=post)
    intervals = {}
    for label, a, b in [
        ("alloc_to_first_fetch", "alloc", "fetch"),
        ("primary_device", "fetch", "post"),
        ("post_to_valid", "post", "valid"),
    ]:
        values = sorted((p[b] - p[a]) / 1000 for p in pages)
        intervals[label + "_p50_us"] = statistics.median(values)
        intervals[label + "_p90_us"] = statistics.quantiles(
            values, n=10, method="inclusive"
        )[8]
        intervals[label + "_mean_us"] = statistics.mean(values)
        intervals[label + "_negative_n"] = sum(x < 0 for x in values)
    return intervals


def passive(folder, n):
    placement = rows(PREVIOUS / f"sim/active_model/{n}/placement.csv")
    cta = {int(r["sm"]): int(r["block"]) for r in placement}
    assert len(set(cta.values())) == len(cta) == 64
    stamps = defaultdict(dict)
    with (folder / "warp_events.tsv").open() as events:
        for r in csv.DictReader(events, delimiter="\t"):
            warp = int(r["warp"])
            sm = int(r["sm"])
            mask = int(r["lane_mask"], 16)
            assert warp in [0, 1]
            for lane in range(32):
                if mask & (1 << lane):
                    tid = cta[sm] * 64 + warp * 32 + lane
                    assert r["event"] not in stamps[tid]
                    stamps[tid][r["event"]] = int(r["cycle"]) / 1.41
    raw = (PREVIOUS / f"control/input/{n}/h2d-32768-0.bin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    page_for_lane = [v[0] // 512 for v in struct.iter_unpack("<Q", raw)]
    groups = defaultdict(list)
    for tid, v in stamps.items():
        assert v["ref_add"] <= v["ref_sub"]
        groups[page_for_lane[tid]].append(v)
    assert len(groups) == 256
    assert {(tid // 32, page_for_lane[tid]) for tid in stamps} == {
        (tid // 32, page) for tid, page in enumerate(page_for_lane)
    }
    data = []
    for page, refs in groups.items():
        owners = [r for r in refs if "slot_enter" in r]
        assert len(owners) == 1
        owner = owners[0]
        assert (
            owner["slot_enter"]
            <= owner["slot_exit"]
            <= owner["valid"]
            <= owner["ref_sub"]
        )
        data.append(
            dict(
                page=page,
                enter=owner["slot_enter"],
                alloc=owner["slot_exit"],
                valid=owner["valid"],
                owner_sub=owner["ref_sub"],
                last_sub=max(r["ref_sub"] for r in refs),
            )
        )
    return data, len(stamps)


def main():
    all_rows = []

    def append(data, path, arm, n, cap, rep, kernel_us, retained):
        row = dict(
            platform="GPU2" if arm == "times" else "GPU-init-Storage-sim",
            arm=arm,
            ssds=n,
            slots=cap,
            rep=rep,
            kept=retained,
            kernel_us=kernel_us,
            pages=len(data),
        )
        for label, a, b in [
            ("search", "enter", "alloc"),
            ("fill", "alloc", "valid"),
            ("owner_release", "valid", "owner_sub"),
            ("last_group_release", "valid", "last_sub"),
            ("to_last_reference", "enter", "last_sub"),
        ]:
            x = [(p[b] - p[a]) / 1000 for p in data]
            row[label + "_mean_us"] = statistics.mean(x)
            row[label + "_p50_us"] = statistics.median(x)
            row[label + "_p90_us"] = statistics.quantiles(x, n=10, method="inclusive")[
                8
            ]
        row.update(attach_command_markers(data, path))
        assert (
            abs(
                row["fill_mean_us"]
                - sum(
                    row[k + "_mean_us"]
                    for k in ["alloc_to_first_fetch", "primary_device", "post_to_valid"]
                )
            )
            < 1e-5
        )
        all_rows.append(row)

    import json

    native = []
    for p in sorted(CURRENT.glob("hw/runs/*/*/times/*/slot_times.csv")):
        if not (p.parent / "success").exists():
            continue
        cap, n, rep = map(int, [p.parts[-5], p.parts[-4], p.parts[-2]])
        meta = json.loads((p.parent / "run.json").read_text())
        if meta["split"] == "warmup":
            continue
        kern = [
            r
            for r in rows(p.parent / "kernel_activity.csv")
            if "random_access_kernel" in r["name"]
        ]
        assert len(kern) == 1
        t = (int(kern[0]["end_ns"]) - int(kern[0]["start_ns"])) / 1000
        _, pages = analyze(p, n, cap)
        native.append((n, cap, rep, t, pages, p.parent / "ring.csv"))
    for n, cap in sorted({(r[0], r[1]) for r in native}):
        cohort = [r for r in native if r[:2] == (n, cap)]
        ts = [r[3] for r in cohort]
        if len(ts) < 2:
            continue
        q1, _, q3 = statistics.quantiles(ts, n=4, method="inclusive")
        for _, _, rep, t, pages, p in cohort:
            append(
                pages,
                p,
                "times",
                n,
                cap,
                rep,
                t,
                q1 - 1.5 * (q3 - q1) <= t <= q3 + 1.5 * (q3 - q1),
            )
    for p in sorted(CURRENT.glob("control/passive/*/*/verified.json")):
        arm = p.parts[-3]
        n = int(p.parts[-2])
        cap = 64
        if arm == "times":
            _, pages = analyze(p.parent / "slot_times.csv", n, cap)
        else:
            pages, _ = passive(p.parent, n)
        z = json.loads(p.read_text())
        compare = json.loads(Path(z["baseline"]).read_text())
        assert compare["status"] == "RAN" and compare["kernel_cycles"] == z["cycles"]
        append(
            pages,
            p.parent / "nvme.tsv",
            "sim_" + arm,
            n,
            cap,
            0,
            z["cycles"] / 1410,
            True,
        )
    if not all_rows:
        return
    write(DEST / "page_stages_runs.csv", all_rows)
    result = []
    for key in sorted(
        {(r["platform"], r["arm"], r["ssds"], r["slots"]) for r in all_rows}
    ):
        runs = [
            r
            for r in all_rows
            if (r["platform"], r["arm"], r["ssds"], r["slots"]) == key and r["kept"]
        ]
        if not runs:
            continue
        row = dict(zip(("platform", "arm", "ssds", "slots"), key))
        row.update(kept=len(runs), total_pages=len(runs) * 256)
        row.update(
            {
                k: statistics.median(r[k] for r in runs)
                for k in runs[0]
                if k not in ("platform", "arm", "ssds", "slots", "rep", "kept", "pages")
            }
        )
        result.append(row)
    write(DEST / "page_stages.csv", result)


if __name__ == "__main__":
    main()
