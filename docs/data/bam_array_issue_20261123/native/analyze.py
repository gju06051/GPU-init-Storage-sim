"""Regenerate per-command, per-run and warm-only summaries from native GPU2 runs."""
from collections import defaultdict, Counter
import csv, itertools, json, hashlib, math, os, re, struct
from pathlib import Path
from statistics import median

ROOT = Path(os.environ.get("GDIO_NATIVE_RESULTS", Path(__file__).resolve().parent)).resolve()
MASK = (1 << 32) - 1


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def numbers(r):
    return {k: int(v) for k, v in r.items()}


def quant(v, p):
    if not v:
        return None
    a = sorted(v)
    i = (len(a) - 1) * p
    lo = int(i)
    hi = math.ceil(i)
    return a[lo] + (a[hi] - a[lo]) * (i - lo)


def ranks(vals):
    order = sorted(range(len(vals)), key=vals.__getitem__)
    rank = [0.0] * len(vals)
    start = 0
    for _, items in itertools.groupby(order, key=vals.__getitem__):
        idx = list(items)
        end = start + len(idx)
        for i in idx:
            rank[i] = 0.5 * (start + end - 1)
        start = end
    return rank


def rank_corr(x, y):
    x = ranks(x)
    y = ranks(y)
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x)
    sy = sum((b - my) ** 2 for b in y)
    return cov / (sx * sy) ** 0.5 if sx and sy else None


def page_repeats(allruns, commands):
    keep = {(r["case"], r["nssd"], r["arm"], r["rep"]) for r in allruns if r.get("retained")}
    pages = defaultdict(lambda: defaultdict(dict))
    for x in commands:
        key = (x["case"], x["nssd"], x["arm"])
        if key + (x["rep"],) not in keep or x["nlb"] != 8:
            continue
        ps = pages[key][x["rep"]]
        assert x["slba"] not in ps
        ps[x["slba"]] = x
    result = []
    for (case, n, arm), vals in pages.items():
        for (ra, a), (rb, b) in itertools.combinations(sorted(vals.items()), 2):
            assert set(a) == set(b)
            pageset = sorted(a)
            r = dict(case=case, nssd=n, arm=arm, rep_a=ra, rep_b=rb, primary_pages=len(a))

            def equal(*keys):
                return sum(all(a[pg][k] == b[pg][k] for k in keys) for pg in pageset)

            r["same_controller"] = equal("dev")
            r["same_queue_number"] = equal("qid")
            r["same_dev_qid"] = equal("dev", "qid")
            r["fetch_order_spearman"] = rank_corr(
                [a[p]["fetch_ns"] for p in pageset], [b[p]["fetch_ns"] for p in pageset]
            )
            if arm == "traced":
                r["same_owner_warp"] = equal("cta", "warp")
                r["same_owner_lane"] = equal("cta", "warp", "lane")
                r["same_owner_sm"] = equal("sm")
            result.append(r)
    return result


def queue_profiles(allruns, cmds):
    keys = defaultdict(lambda: defaultdict(list))
    for x in cmds:
        keys[x["case"], x["nssd"], x["arm"], x["rep"]][x["dev"], x["qid"]].append(x)
    rows = []
    for r in allruns:
        k = (r["case"], r["nssd"], r["arm"], r["rep"])
        queues = keys[k]
        for dev, qid in itertools.product(range(r["nssd"]), range(1, 17)):
            cs = queues[dev, qid]
            ps = [x for x in cs if x["nlb"] == 8]
            row = dict(
                case=k[0],
                nssd=k[1],
                arm=k[2],
                rep=k[3],
                split=r["split"],
                retained=r.get("retained"),
                dev=dev,
                qid=qid,
                completed=len(cs),
                primary=len(ps),
                aux=len(cs) - len(ps),
            )
            if ps:
                row.update(
                    first_primary_fetch_ns=min(x["fetch_ns"] for x in ps),
                    last_primary_fetch_ns=max(x["fetch_ns"] for x in ps),
                )
                if r["arm"] == "traced":
                    row.update(
                        primary_issuing_warps=len({(x["cta"], x["warp"]) for x in ps}),
                        primary_issuing_sms=len({x["sm"] for x in ps}),
                    )
            rows.append(row)
    return rows


def paired_results(runs):
    idx = {(r["case"], r["nssd"], r["arm"], r["rep"]): r for r in runs if r["split"] == "measured"}
    result = []
    for (case, n, arm, rep), a in sorted(idx.items()):
        if arm not in ("ring", "capacity256"):
            continue
        for compare in (
            ("nosecond", "capacity256", "traced", "placement", "ring_postonly")
            if arm == "ring"
            else ("capacity256_postonly",)
        ):
            b = idx.get((case, n, compare, rep))
            if not b:
                continue
            r = dict(
                case=case,
                nssd=n,
                rep=rep,
                reference_arm=arm,
                arm=compare,
                both_retained=int(a.get("retained", 0) and b.get("retained", 0)),
                start_separation_s=abs(a["start_unix_ns"] - b["start_unix_ns"]) / 1e9,
            )
            for k in (
                "kernel_us",
                "window_us",
                "zero_inflight_us",
                "primary_fetch_span_us",
                "queues",
                "aux",
                "slot_attempts",
            ):
                if k not in a or k not in b:
                    continue
                r["ring_" + k] = a[k]
                r["arm_" + k] = b[k]
                r["change_" + k] = b[k] - a[k]
                if a[k]:
                    r["percent_" + k] = 100 * (b[k] - a[k]) / a[k]
            result.append(r)
    return result


def fields(name, times):
    return {name + "_n": len(times), **{name + str(p): quant(times, p / 100) for p in (50, 90, 99)}}


def gaps(times):
    times = sorted(times)
    return [b - a for a, b in zip(times, times[1:])]


def pairs(rows, tidkey, tkey):
    groups = defaultdict(list)
    for row in rows:
        groups[tidkey(row)].append(row[tkey])
    return [v for values in groups.values() for v in gaps(values)]


def save(name, rows):
    if not rows:
        return
    temp = (ROOT / name).with_suffix(".tmp")
    with temp.open("w") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        wr.writeheader()
        wr.writerows(rows)
    temp.replace(ROOT / name)


def summary_groups(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["case"], r["nssd"], r["arm"]].append(r)
    rows = []
    for (case, n, arm), allruns in groups.items():
        runs = [r for r in allruns if r["split"] == "measured"]
        if not runs:
            continue
        t = [r["kernel_us"] for r in runs]
        q1, q3 = quant(t, 0.25), quant(t, 0.75)
        spread = q3 - q1
        keep = [
            r
            for r in runs
            if not spread or q1 - 1.5 * spread <= r["kernel_us"] <= q3 + 1.5 * spread
        ]
        for r in runs:
            r.update(retained=int(r in keep))
        s = dict(
            case=case,
            nssd=n,
            arm=arm,
            runs=len(t),
            retained_count=len(keep),
            excluded_count=len(t) - len(keep),
            reps_used="|".join(str(r["rep"]) for r in keep),
            excluded="|".join(str(r["rep"]) for r in runs if r not in keep),
            q1_us=q1,
            q3_us=q3,
        )
        for k in sorted(
            set.intersection(*[set(r) for r in keep])
            - {
                "case",
                "nssd",
                "arm",
                "rep",
                "retained",
                "assignment_sha",
                "start_unix_ns",
                "binary_sha",
            }
        ):
            vals = [r[k] for r in keep if isinstance(r[k], (float, int))]
            if vals:
                s[k] = median(vals)
        s["raw_median_kernel_us"] = median(t)
        rows.append(s)
    return rows


def occupancy(rows, first, last, traced):
    # Half-open intervals. Priority reflects the furthest downstream command on this GPU.
    events = defaultdict(lambda: [0, 0, 0])
    events[first]
    events[last]

    def span(lo, hi, stage):
        lo = max(first, lo)
        hi = min(last, hi)
        if hi > lo:
            events[lo][stage] += 1
            events[hi][stage] -= 1

    for x in rows:
        span(x["fetch_ns"], x["post_ns"], 2)
        if traced:
            span(x["publish_after_mmio_ns"], x["fetch_ns"], 1)
            span(x["issue_ns"], x["publish_after_mmio_ns"], 0)
    counts = [0, 0, 0]
    duration = [0, 0, 0, 0]
    prev = first
    gaps = []
    open_idle = None
    for now, change in sorted(events.items()):
        if now > prev:
            level = 3 if counts[2] else 2 if counts[1] else 1 if counts[0] else 0
            duration[level] += now - prev
        old_live = counts[2]
        counts = [a + b for a, b in zip(counts, change)]
        if old_live and not counts[2]:
            open_idle = now
        if counts[2] and not old_live and open_idle is not None:
            if now > open_idle:
                gaps.append(now - open_idle)
            open_idle = None
        prev = now
    assert prev == last and counts == [0, 0, 0] and sum(duration) == last - first
    out = dict(
        fetched_inflight_us=duration[3] / 1000,
        zero_inflight_us=sum(duration[:3]) / 1000,
        zero_inflight_intervals=len(gaps),
        longest_zero_inflight_us=max(gaps, default=0) / 1000,
    )
    if traced:
        out.update(
            no_sq_entry_yet_us=duration[0] / 1000,
            sq_entered_unpublished_us=duration[1] / 1000,
            published_unfetched_us=duration[2] / 1000,
        )
    return out


def run(path):
    d = path.parent
    rep = int(d.name)
    case = d.parent.name
    n = int(d.parent.parent.name)
    arm = d.parent.parent.parent.name
    common = dict(case=case, nssd=n, arm=arm, rep=rep)
    r = dict(common)
    rec = json.loads((d / "run.json").read_text())
    assert rec["rc"] == 0
    r["start_unix_ns"] = rec["timestamp"]
    r["binary_sha"] = rec["binary_sha256"]
    r["split"] = rec["split"]
    rows = [numbers(x) for x in read(d / "ring.csv")]
    queues = [numbers(x) for x in read(d / "queue_stats.csv")]
    js = json.loads((d / "emulator.jsonl").read_text().strip().splitlines()[-1])
    desc = js["emu"]
    assert (
        js["device"]["pci_bus_id"] == "0000:05:00.0"
        and js["device"]["sms"] == 108
        and desc["inflight_at_stop"] == 0
    )
    r["SM_GHz"] = desc["sm_cycles_per_ns"]
    r["resident_emulator_sms"] = "|".join(map(str, desc["smids"]))

    assert len(rows) == desc["completed"] and sum(x["nlb"] * 512 for x in rows) == desc["bytes"]
    acts = [
        (int(a["start_ns"]), int(a["end_ns"]))
        for a in read(d / "kernel_activity.csv")
        if not a["name"].startswith("_ZN3emu") and a["name"] != "_Z15throttle_memoryPj"
    ]
    prev = 0
    total = 0
    for lo, hi in sorted(acts):
        total += hi - max(lo, prev)
        prev = hi
    bases = set()
    infq = defaultdict(list)
    for x in rows:
        infq[(x["dev"], x["qid"])].append(x)
    for (dev, qid), xs in infq.items():
        q = queues[dev * 16 + qid - 1]
        assert q["queue"] == dev * 16 + qid - 1
        assert (
            q["fetched"] == len(xs)
            and q["fetched"] == q["completed"]
            and q["bytes"] == 512 * sum(x["nlb"] for x in xs)
        )
        assert max(x["ticket"] for x in xs) < 1024 and len(set(x["ticket"] for x in xs)) == len(xs)
        first = min(xs, key=lambda x: x["ticket"])
        last = max(xs, key=lambda x: x["ticket"])
        bases.add((first["fetch_lo"] - (q["first_fetch_ns"] - 1)) & MASK)
        bases.add((last["post_lo"] - (q["last_post_ns"] - 1)) & MASK)
    assert len(bases) == 1, (common, bases)
    base = bases.pop()
    for x in rows:
        x["fetch_ns"] = (x["fetch_lo"] - base) & MASK
        x["post_ns"] = (x["post_lo"] - base) & MASK
        assert (
            x["post_ns"] >= x["fetch_ns"]
            and x["opcode"] == 2
            and x["cid"] == x["cq_cid"]
            and x["phase"] == 1
        )
    first = min(x["fetch_ns"] for x in rows)
    last = max(x["post_ns"] for x in rows)
    assignment = None
    if case == "array":
        data = (d / "assignment.bin").read_bytes()
        assignment = struct.unpack("<4096Q", data)
        r["assignment_sha"] = hashlib.sha256(data).hexdigest()
        assert {x["slba"] // 8 for x in rows if x["nlb"] == 8} == set(i // 512 for i in assignment)
        assert len([x for x in rows if x["nlb"] == 8]) == 256
        assert "Number of Read Ops: 4096" in (d / "stdout.log").read_text()
    else:
        outputs = re.findall(r"total in gpu:\s*(\d+)", (d / "stdout.log").read_text())
        assert len(outputs) == (1 if case == "reduction" else 2) and set(outputs) == {"2147450880"}
    for x in rows:
        x["fetch_ns"] -= first
        x["post_ns"] -= first

    def of(sz):
        return [x for x in rows if x["nlb"] == sz]

    prim, aux = of(8), of(1)
    assert len(prim) + len(aux) == len(rows)
    r.update(
        kernel_us=total / 1000,
        window_us=(last - first) / 1000,
        primary=len(prim),
        aux=len(aux),
        queues=len(infq),
        controllers=len(set(x["dev"] for x in rows)),
        primary_fetch_span_us=(max(x["fetch_ns"] for x in prim) - min(x["fetch_ns"] for x in prim))
        / 1000,
    )
    r.update(
        **fields("fetch_primary_gap_ns", gaps([x["fetch_ns"] for x in prim])),
        **fields("fetch_primary_distinct_gap_ns", gaps(set(x["fetch_ns"] for x in prim))),
        **fields("fetch_to_post_ns", [x["post_ns"] - x["fetch_ns"] for x in rows])
    )
    qc = Counter((x["dev"], x["qid"]) for x in prim)
    r.update(
        primary_queues=len(qc),
        hottest_primary_queue=max(qc.values()),
        effective_primary_queues=len(prim) ** 2 / sum(v * v for v in qc.values()),
        top4_primary_queue_fraction=sum(sorted(qc.values(), reverse=True)[:4]) / len(prim),
    )
    for dnum in range(n):
        r["controller" + str(dnum)] = sum(1 for x in rows if x["dev"] == dnum)
    if arm == "traced":
        ev = [numbers(x) for x in read(d / "issue.csv")]
        issue = {}
        pub = {}
        events = 0
        pubsize = []
        for e in ev:
            t = (e["t_ns"] - (base + first)) & MASK
            if t > MASK // 2:
                t -= MASK + 1
            if e["kind"] == 0:
                k = (e["sq_db"], e["a"])
                assert k not in issue
                issue[k] = (t, e)
            else:
                events += 1
                pubsize.append(e["b"] - e["a"])
                for i in range(e["a"], e["b"]):
                    k = (e["sq_db"], i)
                    assert k not in pub
                    pub[k] = (t, e)
        keys = {(x["sq_db"], x["ticket"]) for x in rows}
        assert set(issue) == set(pub) == keys
        for x in rows:
            key = x["sq_db"], x["ticket"]
            ts, a = issue[key]
            tp, b = pub[key]
            x.update(
                issue_ns=ts,
                publish_after_mmio_ns=tp,
                cta=a["block"],
                warp=a["thread"] // 32,
                lane=a["thread"] % 32,
                sm=a["sm"],
                publisher_cta=b["block"],
                publisher_warp=b["thread"] // 32,
                publisher_lane=b["thread"] % 32,
                publisher_sm=b["sm"],
            )
            assert ts <= tp and x["qid"] == 1 + (a["sm"] % 16), (common, x)
            if assignment and x["nlb"] == 8:
                assert 8 * (assignment[64 * a["block"] + a["thread"]] // 512) == x["slba"], (
                    common,
                    x,
                )
        r.update(
            publishes=events,
            mean_cmds_per_publish=len(rows) / events,
            maximum_cmds_per_publish=max(pubsize),
            q_mod16_matches=len(rows),
            sm_count=len({x["sm"] for x in prim}),
            requesting_ctas=len({x["cta"] for x in prim}),
            requesting_warps=len({(x["cta"], x["warp"]) for x in prim}),
            owner_diff_pub=sum(
                (x["cta"], x["warp"], x["lane"])
                != (x["publisher_cta"], x["publisher_warp"], x["publisher_lane"])
                for x in rows
            ),
        )
        r.update(
            **fields(
                "primary_inwarp_issue_gap_ns",
                pairs(prim, lambda x: (x["cta"], x["warp"]), "issue_ns"),
            ),
            **fields("primary_issue_gap_ns", gaps([x["issue_ns"] for x in prim])),
            **fields(
                "issue_publish_ns", [x["publish_after_mmio_ns"] - x["issue_ns"] for x in rows]
            ),
            **fields("publish_fetch_ns", [x["fetch_ns"] - x["publish_after_mmio_ns"] for x in rows])
        )
        # Lanes executing the same sq_enqueue instruction may share one timestamp.
        episodes = defaultdict(set)
        for x in prim:
            episodes[x["cta"], x["warp"]].add(x["issue_ns"])
        r["primary_warp_issue_epochs"] = sum(map(len, episodes.values()))
        r.update(
            **fields(
                "primary_inwarp_distinct_issue_gap_ns",
                [dt for ts in episodes.values() for dt in gaps(ts)],
            )
        )
        r.update(
            **fields(
                "primary_issue_publish_ns",
                [x["publish_after_mmio_ns"] - x["issue_ns"] for x in prim],
            )
        )
        r.update(
            **fields(
                "aux_issue_publish_ns", [x["publish_after_mmio_ns"] - x["issue_ns"] for x in aux]
            )
        )
        r.update(
            **fields(
                "primary_publish_fetch_ns",
                [x["fetch_ns"] - x["publish_after_mmio_ns"] for x in prim],
            )
        )
        r["fetch_before_published_timestamp"] = sum(
            x["fetch_ns"] < x["publish_after_mmio_ns"] for x in rows
        )
        r["primary_issue_span_us"] = (
            max(x["issue_ns"] for x in prim) - min(x["issue_ns"] for x in prim)
        ) / 1000
        r["primary_submitter_mod16_bins"] = len({x["sm"] % 16 for x in prim})
        if assignment:
            contenders = defaultdict(lambda: defaultdict(list))
            for tid, index in enumerate(assignment):
                contenders[8 * (index // 512)][tid // 32].append(tid % 32)
            ranks_won = []
            lowest_lane = 0
            for x in prim:
                candidates = contenders[x["slba"]]
                linear_warp = x["cta"] * 2 + x["warp"]
                ranks_won.append(sorted(candidates).index(linear_warp))
                lowest_lane += int(x["lane"] == min(candidates[linear_warp]))
            r.update(
                lexicographically_first_warp_won=ranks_won.count(0),
                lowest_matching_lane_won=lowest_lane,
            )
            r.update(**fields("winning_warp_rank", ranks_won))
        chain = defaultdict(list)
        for x in rows:
            chain[x["dev"], x["qid"], x["cid"]].append(x)
        auxwait = []
        for vals in chain.values():
            for curr, following in zip(vals, vals[1:]):
                if curr["nlb"] == 8 and following["nlb"] == 1:
                    assert curr["slba"] == following["slba"]
                    auxwait.append(following["issue_ns"] - curr["post_ns"])
        assert len(auxwait) == len(aux), (common, len(auxwait), len(aux))
        r.update(**fields("primary_post_to_aux_issue_ns", auxwait))
    r.update(occupancy(rows, 0, last - first, arm == "traced"))
    if (d / "slot_ticket.csv").is_file():
        st = numbers(read(d / "slot_ticket.csv")[0])
        assert st["before"] == 0 and st["attempts"] == st["after"] and st["attempts"] >= len(prim)
        r["slot_initial_zero_source"] = (
            "createBuffer cudaMemset" if arm.endswith("_postonly") else "pre-kernel D2H observed"
        )
        r.update(
            slot_attempts=st["attempts"],
            slot_extra_attempts=st["attempts"] - len(prim),
            slot_attempts_per_page=st["attempts"] / len(prim),
        )

    if arm == "placement":
        ps = [numbers(v) for v in read(d / "placement.csv")]
        assert (
            len(ps) == 128
            and len(set(v["cta"] for v in ps)) == 64
            and all(len({x["sm"] for x in ps if x["cta"] == v["cta"]}) == 1 for v in ps)
        )
        smids = Counter(x["sm"] for x in ps if x["warp"] == 0)
        r.update(
            all_ctas=64,
            all_warps=128,
            all_sms=len(smids),
            max_ctas_on_one_sm=max(smids.values()),
            kernel_entry_span_us=(max(v["entry_ns"] for v in ps) - min(v["entry_ns"] for v in ps))
            / 1000,
        )
    return r, [dict(common, **x) for x in rows]


def main():
    allruns = []
    allcommands = []
    places = []
    for s in sorted((ROOT / "runs").glob("*/*/*/*/success")):
        r, rows = run(s)
        allruns.append(r)
        allcommands.extend(rows)
        if r["arm"] == "placement":
            v = [numbers(x) for x in read(s.parent / "placement.csv")]
            lo = min(x["entry_ns"] for x in v)
            places.extend(
                dict(nssd=r["nssd"], rep=r["rep"], entry_from_first_ns=x["entry_ns"] - lo, **x)
                for x in v
            )
    summaries = summary_groups(allruns)
    save("queue_profiles.csv", queue_profiles(allruns, allcommands))
    save("page_repeats.csv", page_repeats(allruns, allcommands))
    save("paired_effects.csv", paired_results(allruns))
    save("native_warm_summary.csv", summaries)
    save("native_trace_runs.csv", allruns)
    save("native_commands.csv", allcommands)
    save("cta_placement.csv", places)
    return allruns, summaries


if __name__ == "__main__":
    rs, ss = main()
    print(len(rs), "verified runs;", len(ss), "warm groups")
