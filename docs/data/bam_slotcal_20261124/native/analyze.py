"""Reduce GPU-init-Storage-sim native find_slot cohort from per-process GPU2 evidence."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv, hashlib, json, os, re, struct

ROOT = Path(os.environ.get("GDIO_NATIVE_RESULTS", Path(__file__).resolve().parent))
SHA = "da4a3c6131e03aab816f96d6e3724839a843652f718866b1acefeb2b40ebe578"
REASONS = (
    "slot_locked",
    "free_cas_failed",
    "assigned_cas_failed",
    "refs_only",
    "busy_only",
    "busy_and_refs",
    "lost_busy_claim",
    "ref_after_claim",
)


def csvrows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    if not rows:
        return
    p = ROOT / name
    t = p.with_suffix(".tmp")
    with t.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    t.replace(p)


def quant(v, q):
    a = sorted(v)
    if not a:
        return None
    t = (len(a) - 1) * q
    i = int(t)
    return a[i] if i == len(a) - 1 else a[i] + (t - i) * (a[i + 1] - a[i])


def analyze_run(d):
    rec = json.loads((d / "run.json").read_text())
    n = rec["ssd"]
    slots = rec["slots"]
    arm = rec["arm"]
    rep = rec["rep"]
    assert (
        rec["rc"] == 0
        and rec["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-fixture-A"
    )
    events = [json.loads(l) for l in (d / "emulator.jsonl").read_text().splitlines()]
    assert all(
        e["device"]["pci_bus_id"] == "0000:05:00.0" and e["emu"]["inflight_at_stop"] == 0
        for e in events
    )
    assert [x["emu"]["n_devices"] for x in events] == list(range(1, n + 1)) and all(
        not x["emu"]["completed"] for x in events[:-1]
    )
    e = events[-1]["emu"]
    ring = csvrows(d / "ring.csv")
    byq = defaultdict(list)
    for x in ring:
        z = {k: int(v) for k, v in x.items()}
        assert z["opcode"] == 2 and z["cid"] == z["cq_cid"] and z["phase"] == 1
        byq[z["dev"] * 16 + z["qid"] - 1].append(z)
    assert all(x["ticket"] == i for qs in byq.values() for i, x in enumerate(qs))
    qs = csvrows(d / "queue_stats.csv")
    assert len(qs) == 16 * n and all(
        int(q["completed"]) == len(byq[i])
        and int(q["bytes"]) == sum(x["nlb"] * 512 for x in byq[i])
        for i, q in enumerate(qs)
    )
    pr = [x for x in ring if int(x["nlb"]) == 8]
    aux = [x for x in ring if int(x["nlb"]) == 1]
    assert {int(x["dev"]) for x in pr} == set(range(n))
    assert len(pr) == 256 and len(pr) + len(aux) == len(ring) == e["completed"] == e["fetched"]
    assert {int(x["slba"]) for x in pr} == set(range(0, 2048, 8))
    dat = (d / "assignment.bin").read_bytes()
    assert hashlib.sha256(dat).hexdigest() == SHA
    assignment = struct.unpack("<4096Q", dat)
    assert "Number of Read Ops: 4096" in (d / "stdout.log").read_text()
    act = [x for x in csvrows(d / "kernel_activity.csv") if "random_access_kernel" in x["name"]]
    assert len(act) == 1 and int(act[0]["grid_x"]) == 64 and int(act[0]["threads"]) == 64
    kernel = (int(act[0]["end_ns"]) - int(act[0]["start_ns"])) / 1000
    ts = csvrows(d / "slot_ticket.csv")[0]
    attempts = int(ts["after"])
    assert int(ts["before"]) == 0 and attempts == int(ts["attempts"]) >= 256
    qu = [x for x in qs if int(x["completed"])]
    window = (
        max(int(x["last_post_ns"]) for x in qu) - min(int(x["first_fetch_ns"]) for x in qu)
    ) / 1000
    r = dict(
        slots=slots,
        ssds=n,
        arm=arm,
        rep=rep,
        split=rec["split"],
        kernel_us=kernel,
        first_fetch_last_post_us=window,
        primary=len(pr),
        auxiliary=len(aux),
        active_queues=len(qu),
        slot_attempts=attempts,
        failed=attempts - 256,
        attempts_per_fill=attempts / 256,
        relative_sm_GHz=e["sm_cycles_per_ns"],
        binary_sha=rec["binary_sha256"],
        start_unix_ns=rec["timestamp"],
    )
    for device in range(n):
        r["controller_" + str(device) + "_primary"] = sum(int(z["dev"]) == device for z in pr)
    reasons = []
    if arm != "stock":
        raw = csvrows(d / "slot_reasons.csv")
        alloc = set()
        assert len(raw) == len(pr)
        for x in raw:
            g = {k: int(v) for k, v in x.items()}
            assert (
                g["address"] == assignment[g["tid"]] // 512
                and g["address"] not in alloc
                and g["slot"] < slots
            )
            alloc.add(g["address"])
            s = dict(
                slot_locked=g["locked"],
                free_cas_failed=g["free_cas_failed"],
                assigned_cas_failed=g["assigned_cas_failed"],
                refs_only=g["has_ref"] - g["has_both"],
                busy_only=g["has_busy"] - g["has_both"],
                busy_and_refs=g["has_both"],
                lost_busy_claim=g["lost_busy_claim"],
                ref_after_claim=g["ref_after_claim"],
            )
            assert sum(s.values()) + 1 == g["attempts"] and min(s.values()) >= 0
            reasons.append(
                dict(
                    slots=slots,
                    ssds=n,
                    arm=arm,
                    rep=rep,
                    tid=g["tid"],
                    cta=g["tid"] // 64,
                    warp=(g["tid"] % 64) // 32,
                    lane=g["tid"] % 32,
                    page=g["address"],
                    slot=g["slot"],
                    free_success=g["free_success"],
                    attempts=g["attempts"],
                    **s
                )
            )
        assert sum(g["attempts"] for g in reasons) == attempts
        r["free_success"] = sum(g["free_success"] for g in reasons)
        r["evicted_success"] = len(reasons) - r["free_success"]
        assert r["free_success"] == slots
        r["max_attempts_one_fill"] = max(g["attempts"] for g in reasons)
        for k in REASONS:
            r[k] = sum(q[k] for q in reasons)
            r[k + "_pct_failed"] = 100 * r[k] / (attempts - 256) if attempts > 256 else None
        if arm in ("times", "cq"):
            t = [{k: int(v) for k, v in y.items()} for y in csvrows(d / "slot_times.csv")]
            eq = defaultdict(list)
            for tid, ix in enumerate(assignment):
                eq[tid // 32, ix // 512].append(tid)
            assert {y["tid"] for y in t} == {min(g) for g in eq.values()}
            assert len(t) == 3847 and all(y["ref_add"] <= y["ref_sub"] for y in t)
            owners = {g["tid"] for g in reasons}
            assert {y["tid"] for y in t if y["slot_enter"]} == owners
            assert all(
                y["ref_add"] <= y["slot_enter"] <= y["slot_exit"] <= y["valid"] <= y["ref_sub"]
                for y in t
                if y["slot_enter"]
            )
            r["reference_groups"] = len(t)
    return r, reasons


def main():
    runs = []
    owners = []
    groups = defaultdict(list)
    summaries = []
    for f in sorted((ROOT / "runs").glob("*/*/*/*/success")):
        row, local = analyze_run(f.parent)
        runs.append(row)
        owners.extend(local)
        groups[row["slots"], row["ssds"], row["arm"]].append(row)
    for (sz, n, arm), rs in sorted(groups.items()):
        ms = [v for v in rs if v["split"] == "measured"]
        if not ms:
            continue
        m = [v["kernel_us"] for v in ms]
        lo, hi = quant(m, 0.25), quant(m, 0.75)
        width = hi - lo
        keep = [
            v for v in ms if width == 0 or lo - 1.5 * width <= v["kernel_us"] <= hi + 1.5 * width
        ]
        for v in ms:
            v["retained"] = int(v in keep)
        row = dict(
            slots=sz,
            ssds=n,
            arm=arm,
            measured=len(ms),
            kept=len(keep),
            keep="|".join(str(v["rep"]) for v in keep),
            removed="|".join(str(v["rep"]) for v in ms if v not in keep),
            raw_kernel_us=median(m),
            min_kernel_us=min(m),
            max_kernel_us=max(m),
            kernel_q1=lo,
            kernel_q3=hi,
        )
        exclude = set(row) | {"rep", "split", "retained", "binary_sha", "start_unix_ns"}
        for k in sorted(set.intersection(*(set(v) for v in keep)) - exclude):
            values = [v[k] for v in keep if v[k] is not None]
            row[k] = median(values) if values else None
        row["sum_failed"] = sum(v["failed"] for v in keep)
        if arm != "stock":
            for k in REASONS:
                row["sum_" + k] = sum(v[k] for v in keep)
                row["pooled_" + k + "_pct"] = (
                    100 * row["sum_" + k] / row["sum_failed"] if row["sum_failed"] else None
                )
        summaries.append(row)
    pairs = []
    idx = {
        (v["slots"], v["ssds"], v["rep"], v["arm"]): v for v in runs if v.get("split") == "measured"
    }
    for (s, n, rep, arm), v in idx.items():
        if arm == "stock" or (s, n, rep, "stock") not in idx:
            continue
        a = idx[s, n, rep, "stock"]
        p = dict(
            slots=s,
            ssds=n,
            rep=rep,
            arm=arm,
            both_retained=int(v.get("retained", 0) and a.get("retained", 0)),
            launch_separation_s=abs(v["start_unix_ns"]-a["start_unix_ns"])/1.e9,
        )
        for k in ("kernel_us", "slot_attempts", "auxiliary", "active_queues"):
            p["stock_" + k] = a[k]
            p["diagnostic_" + k] = v[k]
            p["change_" + k] = v[k] - a[k]
            p["change_" + k + "_pct"] = 100 * (v[k] - a[k]) / a[k] if a[k] else None
        pairs.append(p)
    save("native_runs.csv", runs)
    save("summary.csv", summaries)
    save("paired.csv", pairs)
    comparison_groups = defaultdict(list)
    for pair in pairs:
        if pair["both_retained"]:
            comparison_groups[pair["slots"],pair["ssds"],pair["arm"]].append(pair)
    comparative = []
    for (sl,n,arm),ps in sorted(comparison_groups.items()):
        body=dict(slots=sl,ssds=n,arm=arm,reference="stock",matched=len(ps),reps="|".join(str(v["rep"]) for v in ps),median_start_separation_s=median(v["launch_separation_s"] for v in ps))
        for field in ("kernel_us","slot_attempts","auxiliary","active_queues"):
            body["median_paired_change_"+field]=median(v["change_"+field] for v in ps)
            percentages=[v["change_"+field+"_pct"] for v in ps if v["change_"+field+"_pct"] is not None]
            body["median_paired_change_"+field+"_pct"]=median(percentages) if percentages else None
        comparative.append(body)
    save("perturbation.csv",comparative)
    save("owners.csv", owners)
    from cq_aggregate import analyze as analyze_cq

    analyze_cq(ROOT, runs, save, quant)
    print(len(runs), "validated;", len(owners), "classified owners", flush=True)


if __name__ == "__main__":
    main()
