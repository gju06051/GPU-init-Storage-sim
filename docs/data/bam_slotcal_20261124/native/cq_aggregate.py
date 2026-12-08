"""Join each primary CQE to measured callbacks for the lane which won the page fill."""
from collections import defaultdict
from statistics import mean, median
import csv


def read(p):
    with p.open() as f:
        return [{k: int(x) for k, x in v.items()} for v in csv.DictReader(f)]


def extend(low, near):
    return near + ((low - (near & 0xFFFFFFFF) + (1 << 31)) % (1 << 32)) - (1 << 31)


PHASES = ["post_to_poll", "poll_to_dequeue", "dequeue_to_second_return", "second_return_to_valid"]


def join(root, r, quant):
    rep = r["rep"]
    n = r["ssds"]
    p = root / "runs" / "64" / str(n) / "cq" / f"{rep:02d}"
    ring = read(p / "ring.csv")
    main = {v["slba"] // 8: v for v in ring if v["nlb"] == 8}
    keys = lambda v: (v["dev"], v["qid"], v["cid"], v["slba"])
    aux = {keys(v): v for v in ring if v["nlb"] == 1}
    times = {x["tid"]: x for x in read(p / "slot_times.csv")}
    cq = {x["tid"]: x for x in read(p / "slot_cq.csv")}
    reasons = read(p / "slot_reasons.csv")
    assert len(main) == len(cq) == 256 and {g["tid"] for g in reasons} == set(cq)
    rows = []
    for g in reasons:
        tid = g["tid"]
        pg = g["address"]
        t = times[tid]
        c = cq[tid]
        pr = main[pg]
        auxcmd = aux.get(keys(pr))
        fetch = extend(pr["fetch_lo"], t["slot_exit"])
        post = extend(pr["post_lo"], fetch)
        assert (
            t["slot_exit"]
            <= fetch
            <= post
            <= c["primary_poll_return"]
            <= c["primary_dequeue_return"]
            <= c["enqueue_second_return"]
            <= t["valid"]
            <= t["ref_sub"]
        ), (r, pg, t, c, pr)
        ticks = [
            post,
            c["primary_poll_return"],
            c["primary_dequeue_return"],
            c["enqueue_second_return"],
            t["valid"],
        ]
        row = dict(
            slots=64,
            ssds=n,
            rep=rep,
            split=r["split"],
            retained=r.get("retained"),
            tid=tid,
            page=pg,
            dev=pr["dev"],
            qid=pr["qid"],
            cid=pr["cid"],
            issued_secondary=int(auxcmd is not None),
            primary_post=post,
            primary_fetch=fetch,
            primary_poll_return=ticks[1],
            primary_dequeue_return=ticks[2],
            enqueue_second_return=ticks[3],
            valid=t["valid"],
            slot_exit=t["slot_exit"],
        )
        for k, a, b in zip(PHASES, ticks, ticks[1:]):
            row[k + "_ns"] = b - a
        row["post_to_valid_ns"] = t["valid"] - post
        row["slot_exit_to_fetch_ns"] = fetch - t["slot_exit"]
        if auxcmd:
            af = extend(auxcmd["fetch_lo"], post)
            ap = extend(auxcmd["post_lo"], af)
            assert c["primary_dequeue_return"] <= af <= ap <= c["enqueue_second_return"]
            row.update(secondary_fetch=af, secondary_post=ap)
        rows.append(row)
    assert sum(x["issued_secondary"] for x in rows) == len(aux)
    return rows


def analyze(root, runs, save, quant):
    rows = []
    rs = []
    for r in runs:
        if r["arm"] != "cq":
            continue
        a = join(root, r, quant)
        rows.extend(a)
        for tag, subset in [
            ("all", a),
            ("issued_secondary", [x for x in a if x["issued_secondary"]]),
            ("other_request_covered", [x for x in a if not x["issued_secondary"]]),
        ]:
            if not subset:
                continue
            s = dict(
                ssds=r["ssds"],
                rep=r["rep"],
                split=r["split"],
                retained=r.get("retained"),
                group=tag,
                pages=len(subset),
            )
            for k in PHASES + ["post_to_valid", "slot_exit_to_fetch"]:
                vals = [x[k + "_ns"] / 1000 for x in subset]
                s[k + "_mean_us"] = mean(vals)
                s[k + "_p50_us"] = median(vals)
                s[k + "_p90_us"] = quant(vals, 0.90)
            rs.append(s)
    if not rows:
        return
    groups = defaultdict(list)
    for s in rs:
        if s["retained"]:
            groups[s["ssds"], s["group"]].append(s)
    sums = []
    for (n, tag), vals in sorted(groups.items()):
        q = dict(
            ssds=n,
            group=tag,
            runs=len(vals),
            observations=sum(x["pages"] for x in vals),
            reps="|".join(str(x["rep"]) for x in vals),
        )
        pool = [
            x
            for x in rows
            if x["ssds"] == n
            and x["retained"]
            and (tag == "all" or bool(x["issued_secondary"]) == (tag == "issued_secondary"))
        ]
        for k in PHASES + ["post_to_valid", "slot_exit_to_fetch"]:
            q[k + "_median_run_p50_us"] = median(x[k + "_p50_us"] for x in vals)
            q[k + "_median_run_mean_us"] = median(x[k + "_mean_us"] for x in vals)
            q[k + "_pooled_mean_us"] = mean(x[k + "_ns"] / 1000 for x in pool)
        q["sum_partition_error_ns"] = sum(
            sum(t[k + "_ns"] for k in PHASES) - t["post_to_valid_ns"] for t in pool
        )
        assert q["sum_partition_error_ns"] == 0
        sums.append(q)
    save("cq_owners.csv", rows)
    save("cq_runs.csv", rs)
    save("cq_summary.csv", sums)
