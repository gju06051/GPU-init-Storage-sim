"""Split primary CQ post through page visibility in the same marked run on both machines."""
import json
import statistics
from lifetimes import CURRENT, DEST, rows, write, analyze, attach_command_markers


def extract(folder, n, kernel_us, platform, rep, kept):
    _, pages = analyze(folder / "slot_times.csv", n, 64)
    attach_command_markers(
        pages, folder / ("ring.csv" if platform == "GPU2" else "nvme.tsv")
    )
    cqs = {int(r["tid"]): r for r in rows(folder / "slot_cq.csv")}
    assert len(cqs) == 256
    result = dict(
        platform=platform,
        ssds=n,
        rep=rep,
        kept=kept,
        kernel_us=kernel_us,
        pages=len(pages),
    )
    for p in pages:
        q = cqs[p["tid"]]
        for k in [
            "primary_poll_return",
            "primary_dequeue_return",
            "enqueue_second_return",
        ]:
            p[k] = int(q[k])
        assert (
            p["primary_poll_return"]
            <= p["primary_dequeue_return"]
            <= p["enqueue_second_return"]
            <= p["valid"]
        )
    for label, a, b in [
        ("search", "enter", "alloc"),
        ("alloc_to_fetch", "alloc", "fetch"),
        ("device", "fetch", "post"),
        ("post_to_poll_return", "post", "primary_poll_return"),
        ("poll_to_dequeue_return", "primary_poll_return", "primary_dequeue_return"),
        ("ordering_read_protocol", "primary_dequeue_return", "enqueue_second_return"),
        ("ordering_end_to_valid", "enqueue_second_return", "valid"),
        ("post_to_valid", "post", "valid"),
        ("valid_to_last_reference", "valid", "last_sub"),
    ]:
        x = [(p[b] - p[a]) / 1000 for p in pages]
        result[label + "_mean_us"] = statistics.mean(x)
        result[label + "_p50_us"] = statistics.median(x)
        result[label + "_negative_n"] = sum(v < 0 for v in x)
    assert (
        abs(
            result["post_to_valid_mean_us"]
            - sum(
                result[k + "_mean_us"]
                for k in [
                    "post_to_poll_return",
                    "poll_to_dequeue_return",
                    "ordering_read_protocol",
                    "ordering_end_to_valid",
                ]
            )
        )
        < 1e-5
    )
    return result


def main():
    data = []
    for n in (1, 4):
        native = []
        for p in sorted(CURRENT.glob(f"hw/runs/64/{n}/*/*/slot_cq.csv")):
            if not (p.parent / "success").exists():
                continue
            meta = json.loads((p.parent / "run.json").read_text())
            if meta["split"] == "warmup":
                continue
            (k,) = [
                r
                for r in rows(p.parent / "kernel_activity.csv")
                if "random_access_kernel" in r["name"]
            ]
            native.append(
                (
                    int(p.parent.name),
                    (int(k["end_ns"]) - int(k["start_ns"])) / 1000,
                    p.parent,
                )
            )
        if len(native) >= 2:
            a, _, b = statistics.quantiles(
                [x[1] for x in native], n=4, method="inclusive"
            )
            for rep, t, folder in native:
                data.append(
                    extract(
                        folder,
                        n,
                        t,
                        "GPU2",
                        rep,
                        a - 1.5 * (b - a) <= t <= b + 1.5 * (b - a),
                    )
                )
        folder = CURRENT / f"control/cq/{n}"
        if (folder / "verified.json").exists():
            cycles = json.loads((folder / "verified.json").read_text())["cycles"]
            data.append(extract(folder, n, cycles / 1410, "GPU-init-Storage-sim", 0, True))
    if not data:
        return
    write(DEST / "completion_runs.csv", data)
    sums = []
    for platform, n in sorted({(r["platform"], r["ssds"]) for r in data}):
        rs = [
            r
            for r in data
            if r["platform"] == platform and r["ssds"] == n and r["kept"]
        ]
        if not rs:
            continue
        sums.append(
            dict(
                platform=platform,
                ssds=n,
                runs=len(rs),
                pages=sum(r["pages"] for r in rs),
                **{
                    k: statistics.median(r[k] for r in rs)
                    for k in rs[0]
                    if k not in ("platform", "ssds", "rep", "pages", "kept")
                },
            )
        )
    write(DEST / "completion.csv", sums)
    stages = [
        "post_to_poll_return",
        "poll_to_dequeue_return",
        "ordering_read_protocol",
        "ordering_end_to_valid",
        "post_to_valid",
    ]
    differences = []
    for n in (1, 4):
        samples = {
            p: [r for r in data if r["ssds"] == n and r["platform"] == p and r["kept"]]
            for p in ("GPU2", "GPU-init-Storage-sim")
        }
        if not all(samples.values()):
            continue
        counts = {p: sum(r["pages"] for r in group) for p, group in samples.items()}
        means = {
            p: {
                k: sum(r[k + "_mean_us"] * r["pages"] for r in group) / counts[p]
                for k in stages
            }
            for p, group in samples.items()
        }
        delta = {k: means["GPU2"][k] - means["GPU-init-Storage-sim"][k] for k in stages}
        total = delta["post_to_valid"]
        assert abs(total - sum(delta[k] for k in stages[:-1])) < 1e-5
        for k in stages:
            differences.append(
                dict(
                    ssds=n,
                    segment=k,
                    native_pages=counts["GPU2"],
                    simulator_pages=counts["GPU-init-Storage-sim"],
                    native_pooled_mean_us=means["GPU2"][k],
                    model_mean_us=means["GPU-init-Storage-sim"][k],
                    difference_us=delta[k],
                    share_of_post_to_valid_mean_difference_pct=100 * delta[k] / total
                    if total
                    else None,
                )
            )
    if differences:
        write(DEST / "completion_difference.csv", differences)


if __name__ == "__main__":
    main()
