#!/usr/bin/env python3
"""Compare two analyze_bottleneck_breakdown.py summaries run by run and pass:
the baseline campaign and a what-if (e.g. BaM without its second-read barrier).

    python3 compare_bottleneck_variants.py BASE/summary.json WHATIF/summary.json [OUT.md]

Per (config, run, pass) present in both: time, reads, GB/s, link share in the
kernels that read, commands in the devices, consume lag, and the time ratio
what-if / baseline. Prints a Markdown table (and writes it to OUT.md).
"""
import json
import sys


def load(path):
    return {(r["config"], r["run"], r["pass"]): r for r in json.load(open(path))}


def span_link(r):
    """The SSDs' busy share during the kernels that read."""
    return f"{100 * r['io_kernel_busy']:.1f}" if r.get("io_kernels") else "–"


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    base, what = load(argv[0]), load(argv[1])
    keys = sorted(set(base) & set(what), key=lambda k: (k[0] != "4k", k[2], k[1].startswith("bam_"), k[1]))
    lines = ["| Config | Run | Pass | Time µs (base → what-if) | × | Reads (base → what-if) | GB/s | "
             "Link % in reading kernels | In-device cmds | Consume lag µs |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in keys:
        b, w = base[k], what[k]
        if b.get("status") != "PASS" or w.get("status") != "PASS":
            continue
        ratio = w["time_us"] / b["time_us"] if b["time_us"] else float("nan")
        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]} | {b['time_us']:.1f} → {w['time_us']:.1f} | {ratio:.2f} | "
            f"{b['reads']:.0f} → {w['reads']:.0f} | {b['gbps']:.2f} → {w['gbps']:.2f} | "
            f"{span_link(b)} → {span_link(w)} | {b['in_device']:.1f} → {w['in_device']:.1f} | "
            f"{b['consume_lag_us']:.2f} → {w['consume_lag_us']:.2f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if len(argv) > 2:
        open(argv[2], "w").write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
