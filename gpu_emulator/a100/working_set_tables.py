#!/usr/bin/env python3
"""Tables of the working-set campaign (benchmarks/bam/working_set_20261026.md): per tier, case, variant and page
size (4 KiB, 64 KiB, 2 MiB), the working sets that benchmarks/scripts/working_set.py wrote (pull_traces.py), with
the runs' trace plans, the trace's cost against the untraced campaign, and the sampling checks (the half samples;
on full traces, the estimates from lower-rate samples against the exact values).

DATA holds working_set/<tier>/<case>/<run dir>.json and snapshot/ (the campaign's manifest and runs). Writes
DATA/working_sets.csv (a row per run, page size and pass, both estimators) and DATA/TABLES.md; --overview writes
only the README's figure, DATA/working_set_overview.png and .svg.

    python3 gpu_emulator/a100/working_set_tables.py gpu_emulator/docs/data/working_set_20261028 --estimator ratio
"""
import argparse
import csv
import gzip
import json
import math
import statistics as st
from pathlib import Path

from analyze_memory_resident import csv_file, markdown_table

PAGE = 4096
PAGES_MIB = 256  # 4 KiB pages a MiB
TIERS = ("small", "middle", "large", "xlarge")
GRAN = ("4KiB", "64KiB", "2MiB")
SUFFIX = {"adj": "", "ratio": "_ratio"}
# The README's cases that need GPU-initiated storage (an input larger than GPU memory, read where the computation
# points), by kind: their case numbers, and a color (the reference palette's first three categorical slots) and
# marker each
NEEDS_STORAGE = {"Vector search": (("01", "02", "03", "11", "25"), "#2a78d6", "o"),
                 "Graph and GNN": (("06", "15", "28"), "#eb6834", "s"),
                 "Selective gather": (("04", "05", "12"), "#1baf7a", "D")}
INPUT_NAMES = {"small": "fixtures", "middle": "2 GiB", "large": "8 GiB", "xlarge": "32 GiB"}  # the README's names


def mib(pages):
    x = pages / PAGES_MIB
    return f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def runs(data):
    """{(tier, case, variant): the working_set.py result of its run} from working_set/<tier>/<case>/<run>.json or
    .json.gz (the data folder keeps them compressed)."""
    out = {}
    for f in sorted([*(data / "working_set").glob("*/*/*.json"), *(data / "working_set").glob("*/*/*.json.gz")]):
        text = gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()
        name = f.name.split(".json")[0]
        for r in json.loads(text):
            out[(f.parent.parent.name, f.parent.name, name.rsplit("_x", 1)[0])] = r
    return out


def snapshot_runs(data):
    """{(tier, case, variant): the campaign's run record} (bam, PASS, the last one)."""
    out = {}
    for f in (data / "snapshot" / "runs").glob("*/*.json"):
        for r in json.loads(f.read_text()):
            if r["status"] == "PASS" and r["mode"] == "bam":
                out[(r["tier"], r["case"], r["variant"])] = r
    return out


def campaign_times(path):
    """{(tier, case, variant): (cold ms, warm ms)} of the untraced campaign's BaM x1, repetition 1."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["mode"] == "bam" and r["factor"] == "1" and r["rep"] == "1":
                ms = [float(x) for x in r["pass_ms"].split(";")]
                out[(r["tier"], r["case"], r["variant"])] = (ms[0], st.median(ms[1:]))
    return out


def storage_bytes(data, key):
    """The run's storage (bytes) from the campaign snapshot's generator record (inputs/<tier>/<case>.json)."""
    tier, case, variant = key
    path = data / "snapshot" / "inputs" / tier / f"{case}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["variants"].get(variant, {}).get("storage_total")


def pick(m, key, est):
    """A metric under the estimator: wss / lru_curve / classes with or without the ratio suffix."""
    s = SUFFIX[est]
    if key.startswith("wss"):
        return m[key.replace("_pages", f"{s}_pages")]
    head, _, k = key.partition(".")
    return m[head + s][k]


def warm(passes, f):
    vals = [f(m) for m in passes[1:]]
    return st.mean(vals) if vals else float("nan")


def halves_diff(m, key):
    """How far the two half samples' values lie apart, relative to the whole sample's (about 1.6 standard errors
    of the whole sample's value for normal errors); None without halves (full traces)."""
    h = m.get("halves")
    if not h or key not in h[0] or key not in h[1] or not m.get(key):
        return None
    return abs(h[0][key] - h[1][key]) / m[key]


def rows_csv(res, est):
    rows = []
    for (tier, case, variant), r in sorted(res.items()):
        for g in GRAN:
            for m in r["granularities"].get(g, {}).get("passes", []):
                row = {"tier": tier, "case": case, "variant": variant, "page_size": g, "pass": m["pass_"],
                       "full": m["full"], "bits": m["bits"], "sampled_units": m.get("sampled_units"),
                       "refs": m["refs"], "F_MiB": m["footprint_pages"] / PAGES_MIB,
                       "W_MiB": m["W_pages"] / PAGES_MIB}
                for e in ("adj", "ratio"):
                    for x in (50, 90, 95, 99):
                        row[f"wss{x}_{e}_MiB"] = pick(m, f"wss{x}_pages", e) / PAGES_MIB
                    for k, name in (("14", "64MiB"), ("18", "1GiB"), ("20", "4GiB")):
                        row[f"hit_{name}_{e}"] = pick(m, f"lru_curve.{k}", e)
                    for c in ("concurrent", "to_64MiB", "to_4GiB", "beyond", "cold"):
                        row[f"{c}_{e}"] = pick(m, f"classes.{c}", e)
                row["wss90_band_lo_MiB"], row["wss90_band_hi_MiB"] = (x / PAGES_MIB for x in m["wss90_band_pages"])
                d = halves_diff(m, f"wss90{SUFFIX[est]}_pages")
                row["wss90_halves_diff"] = "" if d is None else round(d, 4)
                rows.append(row)
    return rows


def validation(res, est, tier="middle"):
    """{page size: {bits: ([WSS90 relative errors], [hit at 64 MiB errors], [hit at 1 GiB errors], [sampled
    units])}} of the lower-rate samples of the tier's full traces (every pass) against the exact values."""
    out = {}
    for (t, _, _), r in res.items():
        if t != tier:
            continue
        for g in GRAN:
            for m in r["granularities"].get(g, {}).get("passes", []):
                for bits, samples in m.get("validation", {}).items():
                    e = out.setdefault(g, {}).setdefault(int(bits), ([], [], [], []))
                    for v in samples:
                        if "wss90_pages" not in v:
                            continue
                        e[0].append(v[f"wss90{SUFFIX[est]}_pages"] / m["wss90_pages"] - 1)
                        e[3].append(v["sampled_units"])
                        for i, k in ((1, "14"), (2, "18")):
                            key = f"hit{SUFFIX[est]}_{k}"
                            if key in v:
                                e[i].append(v[key] - m["lru_curve"][k])
    return out


def q(xs, p):
    xs = sorted(abs(x) for x in xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--estimator", choices=("adj", "ratio"), default="ratio",
                    help="the sampled runs' hit ratios and quantiles in the Markdown tables (both are in the CSV)")
    ap.add_argument("--plot", action="store_true", help="also DATA/working_sets.png and .svg (matplotlib)")
    ap.add_argument("--overview", action="store_true",
                    help="only DATA/working_set_overview.png and .svg, the README's figure (no tables)")
    ap.add_argument("--campaign", type=Path, default=Path(__file__).resolve().parents[1] /
                    "docs/data/scaled_tiers_20261026/runs.csv", help="the untraced campaign's runs.csv")
    a = ap.parse_args()
    est = a.estimator
    res = runs(a.data)
    if a.overview:
        overview(res, est, a.data, a.data / "working_set_overview")
        return
    snap = snapshot_runs(a.data) if (a.data / "snapshot").exists() else {}
    camp = campaign_times(a.campaign)
    csv_file(a.data / "working_sets.csv", rows_csv(res, est))
    out = []
    w = out.append
    w("# Working set 측정 2026-10-28: 표\n")
    w(f"`working_set_tables.py`가 만든다. 단위 MiB, warm은 pass 1·2 평균, 추정은 {est}"
      f"({'표본 안 비율' if est == 'ratio' else 'SHARDS_adj'}). 모든 값은 `working_sets.csv`에 있다.\n")
    w("- WSS90: 무한 LRU cache hit의 90 %를 얻는 가장 작은 cache(최소 W). 64 KiB·2 MiB 열은 그 단위로 잰 값이다.")
    w("- `~`: 반쪽 표본 둘이 15 % 넘게 갈린 값(표본 오차가 큼). full trace(모든 요청 기록)는 정확한 값이다.\n")

    w("\n## 요약 (warm pass, tier별 variant 분포)\n")
    rows = []
    for tier in TIERS:
        vals = []
        for k, r in res.items():
            gp = {g: r["granularities"].get(g, {}).get("passes", []) for g in GRAN}
            if k[0] != tier or not gp["4KiB"] or len(gp["4KiB"]) < 2:
                continue
            ws = {g: warm(gp[g], lambda m: pick(m, "wss90_pages", est)) if gp[g] else float("nan") for g in GRAN}
            f = gp["4KiB"][0]["footprint_pages"]
            cold = pick(gp["4KiB"][0], "wss90_pages", est)
            vals.append((ws["4KiB"] / f, ws["4KiB"], ws["64KiB"] / ws["4KiB"], ws["2MiB"] / ws["4KiB"],
                         ws["4KiB"] / max(cold, 1)))
        if not vals:
            continue

        def med(i):
            xs = sorted(v[i] for v in vals if v[i] == v[i])
            return f"{st.median(xs):.2g} ({xs[0]:.2g}–{xs[-1]:.2g})" if xs else "-"

        rows.append([tier, len(vals), med(0), sum(v[1] >= 1 << 20 for v in vals), med(2), med(3),
                     sum(v[3] < 1 for v in vals), med(4)])
    w(markdown_table(["tier", "variant", "WSS90/F 중앙 (범위)", "WSS90 ≥ 4 GiB", "64K/4K 중앙 (범위)",
                      "2M/4K 중앙 (범위)", "2M < 4K", "warm/cold 4K 중앙 (범위)"], rows))
    w("\n- F: cold pass가 참조한 4 KiB page의 크기. WSS90 ≥ 4 GiB: 4 KiB WSS90이 BaM cache(4 GiB) 이상인 variant 수.")
    w("- 64K/4K, 2M/4K: 같은 variant의 WSS90을 큰 page로 잰 값 ÷ 4 KiB로 잰 값. 2M < 4K: 그 비가 1보다 작은 variant 수.\n")

    w("\n## WSS90 (warm, MiB): benchmark x input tier\n")
    w("F(storage가 참조된 크기)는 tier마다 small ~수 MiB, middle 2 GiB, large 8 GiB, xlarge 32 GiB 안팎이다.\n")
    variants = sorted({k[1:] for k in res})
    for g in GRAN:
        rows = []
        for case, variant in variants:
            cells = []
            for tier in TIERS:
                ps = res.get((tier, case, variant), {}).get("granularities", {}).get(g, {}).get("passes", [])
                if not ps:
                    cells.append("-")
                    continue
                d = max((halves_diff(m, f"wss90{SUFFIX[est]}_pages") or 0) for m in ps[1:])
                cells.append(("~" if d > 0.15 else "") + mib(warm(ps, lambda m: pick(m, "wss90_pages", est))))
            rows.append([f"{case[:2]} {variant}"] + cells)
        w(f"\n{g}:\n")
        w(markdown_table(["case variant", *TIERS], rows))

    for tier in TIERS:
        keys = sorted(k for k in res if k[0] == tier)
        if not keys:
            continue
        w(f"\n## {tier}\n")
        rows = []
        for k in keys:
            gp = {g: res[k]["granularities"].get(g, {}).get("passes", []) for g in GRAN}
            p4 = gp["4KiB"]
            if not p4:
                continue

            def cell(g, key="wss90_pages", passes=None):
                ps = gp[g] if passes is None else passes
                if not ps:
                    return "-"
                v = warm(ps, lambda m: pick(m, key, est))
                d = max((halves_diff(m, key.replace("_pages", f"{SUFFIX[est]}_pages")) or 0) for m in ps[1:])
                return ("~" if d > 0.15 else "") + mib(v)

            full = all(m["full"] for g in GRAN for m in gp[g])
            ratio = warm(gp["2MiB"], lambda m: pick(m, "wss90_pages", est)) / \
                warm(p4, lambda m: pick(m, "wss90_pages", est)) if gp["2MiB"] else float("nan")
            rows.append([f"{k[1][:2]} {k[2]}", mib(p4[0]["footprint_pages"]), mib(warm(p4, lambda m: m["W_pages"])),
                         cell("4KiB"), cell("64KiB"), cell("2MiB"), f"{ratio:.1f}", cell("4KiB", "wss99_pages"),
                         mib(pick(p4[0], "wss90_pages", est)),
                         f"{warm(p4, lambda m: pick(m, 'lru_curve.20', est)):.2f}", "full" if full else
                         "/".join(f"1/{1 << gp[g][0]['bits']}" for g in GRAN if gp[g])])
        w(markdown_table(["case variant", "F", "W", "WSS90 4K", "WSS90 64K", "WSS90 2M", "2M/4K", "WSS99 4K",
                          "cold WSS90 4K", "hit 4 GiB", "R (4K/64K/2M)"], rows))
        w("\n distance 구간별 reference 비율(4 KiB, warm):\n")
        rows = []
        for k in keys:
            p4 = res[k]["granularities"].get("4KiB", {}).get("passes", [])
            if p4:
                rows.append([f"{k[1][:2]} {k[2]}"] + [f"{warm(p4, lambda m, c=c: pick(m, 'classes.' + c, est)):.2f}"
                                                      for c in ("concurrent", "to_64MiB", "to_4GiB", "beyond",
                                                                "cold")])
        w(markdown_table(["case variant", "동시", "W–64 MiB", "64 MiB–4 GiB", "4 GiB 초과", "cold"], rows))

    w("\n## 다시 읽기와 working set (large·xlarge, SSD ×1)\n")
    w("pass마다 storage보다 1.5배 넘게 읽은 run. 읽기/pass는 emulated SSD가 읽은 bytes ÷ storage ÷ pass 수다.\n")
    rows = []
    for tier in ("large", "xlarge"):
        for k in sorted(x for x in res if x[0] == tier):
            s_run = snap.get(k)
            storage = storage_bytes(a.data, k)
            if not s_run or not storage:
                continue
            reads = s_run["record"]["emu"]["bytes"] / storage / len(s_run["pass_ms"])
            if reads < 1.5:
                continue
            p4 = res[k]["granularities"]["4KiB"]["passes"]
            far = warm(p4, lambda m: pick(m, "classes.beyond", est) + pick(m, "classes.cold", est))
            wr = res[k].get("whole_run") or {}
            check = f"{wr['fifo_miss_bytes'] / wr['emu_bytes']:.2f}" if wr.get("emu_bytes") else "-"
            per_page = warm(p4, lambda m: m["refs"] / m["footprint_pages"])
            rows.append([tier, f"{k[1][:2]} {k[2]}", f"{reads:.1f}", mib(p4[0]["footprint_pages"]),
                         mib(warm(p4, lambda m: pick(m, "wss90_pages", est))),
                         mib(warm(p4, lambda m: pick(m, "wss99_pages", est))), f"{per_page:,.0f}", f"{far:.3f}",
                         f"{far * warm(p4, lambda m: m['refs']) * PAGE / storage:.1f}", check])
    w(markdown_table(["tier", "case variant", "읽기/pass ÷ storage", "F", "WSS90 4K", "WSS99 4K", "요청/page",
                      "4 GiB 너머 + cold", "LRU 예측", "FIFO 예측 / emu"], rows))
    w("\n- 요청/page: warm pass의 요청 수 ÷ F(4 KiB page). 4 GiB 너머 + cold: warm pass에서 distance가 4 GiB "
      "이상이거나 pass 안 첫 참조인 reference 비율(LRU 4 GiB cache의 miss). LRU 예측: 그 miss를 4 KiB씩 읽을 때의 "
      "읽기/pass ÷ storage.")
    w("- BaM cache는 FIFO다. FIFO 예측 / emu: run 전체의 4 KiB 표본을 4 GiB FIFO로 돌린 읽기 ÷ emulator가 읽은 "
      "bytes.\n")

    w("\n## 표본 검사: middle full trace를 낮은 R로 다시 뽑은 추정의 오차 (모든 pass, salt 둘)\n")
    for e in ("ratio", "adj"):
        val = validation(res, e)
        rows = []
        for g in GRAN:
            for bits, (ws, h14, h18, units) in sorted(val.get(g, {}).items()):
                rows.append([g, f"1/{1 << bits}", len(ws), f"{st.median(units):.0f}" if units else "-",
                             f"{q(ws, 0.5) * 100:.1f}", f"{q(ws, 0.9) * 100:.1f}", f"{q(h14, 0.5):.3f}",
                             f"{q(h14, 0.9):.3f}", f"{q(h18, 0.5):.3f}", f"{q(h18, 0.9):.3f}"])
        w(f"\n{e} 추정:\n")
        w(markdown_table(["page size", "R", "표본 수", "표본 단위(중앙)", "WSS90 |오차| % 중앙", "90 %",
                          "hit 64 MiB |차| 중앙", "90 %", "hit 1 GiB |차| 중앙", "90 %"], rows))

    w("\n## trace 계획과 비용\n")
    rows = []
    for k in sorted(res):
        r, s = res[k], snap.get(k)
        tr = r["trace"]
        units = [r["granularities"].get(g, {}).get("passes", [{}])[0].get("sampled_units", "-") for g in GRAN]
        t, c = (s["pass_ms"] if s else None), camp.get(k)
        cost = "-"
        if t and c:
            cost = f"{(t[0] / c[0] - 1) * 100:+.0f} / {(st.median(t[1:]) / c[1] - 1) * 100:+.0f}"
        wr = r.get("whole_run") or {}
        check = f"{wr['fifo_miss_bytes'] / wr['emu_bytes']:.3f}" if wr.get("emu_bytes") else "-"
        rows.append([k[0], f"{k[1][:2]} {k[2]}", ",".join(str(x["bits"]) for x in tr.get("samples", [])),
                     f"{max(tr['counts']) / 1e6:.3g}", f"{max(tr['refs']) / 1e6:.3g}", "/".join(map(str, units)),
                     cost, check, (s or {}).get("trace_plan", {}).get("source", "-")])
    w(markdown_table(["tier", "case variant", "bits 4K,64K,2M", "기록/pass (M)", "요청/pass (M)",
                      "표본 단위 4K/64K/2M", "pass 시간 cold / warm (%)", "FIFO 예측 / emu 읽기",
                      "계획"], rows))
    w("\n- FIFO 예측 / emu 읽기: run 전체의 4 KiB 표본을 BaM cache(4 GiB) 크기의 FIFO로 돌려 예측한 SSD 읽기량 ÷ "
      "emulator가 실제 읽은 bytes.")
    (a.data / "TABLES.md").write_text("\n".join(out) + "\n")
    print(a.data / "TABLES.md")
    if a.plot:
        plot(res, est, a.data / "working_sets")


def plot(res, est, stem):
    """WSS90 at 64 KiB and at 2 MiB against 4 KiB (warm passes), one point a variant and tier (middle, large,
    xlarge; small's footprints are W), on log axes with the diagonal: how much a larger page grows the working
    set; the points a larger page shrinks 4x or more carry their cases' numbers. Colors: the reference
    palette's first three categorical slots, which hold apart pairwise."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"middle": "#2a78d6", "large": "#eb6834", "xlarge": "#1baf7a"}
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), facecolor=surface, constrained_layout=True)
    for ax, g in zip(axes, ("64KiB", "2MiB")):
        ax.set_facecolor(surface)
        lo, hi = 1e9, 0
        shrink = []  # (x, y, case) of the points a larger page shrinks 4x or more
        for tier, color in colors.items():
            xs, ys = [], []
            for k, r in res.items():
                if k[0] != tier:
                    continue
                p4 = r["granularities"].get("4KiB", {}).get("passes", [])
                pg = r["granularities"].get(g, {}).get("passes", [])
                if p4 and pg:
                    xs.append(warm(p4, lambda m: pick(m, "wss90_pages", est)) / PAGES_MIB)
                    ys.append(warm(pg, lambda m: pick(m, "wss90_pages", est)) / PAGES_MIB)
                    if ys[-1] < xs[-1] / 4:
                        shrink.append((xs[-1], ys[-1], k[1][:2]))
            if xs:
                lo, hi = min(lo, *xs, *ys), max(hi, *xs, *ys)
                ax.scatter(xs, ys, s=36, color=color, edgecolors=surface, linewidths=1.0, label=tier, zorder=3)
        # the cases' numbers by those points, one label for points closer than 0.3 decades
        labels = []
        for x, y, case in sorted(shrink):
            near = next((l for l in labels if abs(math.log10(x / l[1])) < 0.3 and abs(math.log10(y / l[2])) < 0.3),
                        None)
            if near:
                near[0].add(case)
            else:
                labels.append([{case}, x, y])
        for cases, x, y in labels:
            ax.annotate(", ".join(sorted(cases)), (x, y), xytext=(5, -11), textcoords="offset points", color=muted,
                        fontsize=8)
        lim = (lo / 1.5, hi * 1.5)
        ax.plot(lim, lim, color=muted, linewidth=1, zorder=2)
        ax.text(lim[1] / 1.3, lim[1] / 1.3, "equal", color=muted, ha="right", va="bottom", fontsize=9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.grid(True, color=grid, linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted, labelsize=9)
        unit = g.replace("KiB", " KiB").replace("MiB", " MiB")
        ax.set_xlabel("WSS90 with 4 KiB pages (MiB)", color=ink)
        ax.set_ylabel(f"WSS90 with {unit} pages (MiB)", color=ink)
        ax.set_title(f"{unit} pages against 4 KiB, warm passes", color=ink, fontsize=11, loc="left")
    axes[0].legend(frameon=False, labelcolor=ink, fontsize=9, loc="upper left")
    for ext in ("png", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=160, facecolor=surface)
    plt.close(fig)
    print(f"{stem}.png")


def swarm(ys, width=0.3, step=0.045, near=0.07):
    """x offsets that keep a column's points apart: each point, in increasing log10 y, takes the offset nearest the
    column's middle whose earlier points all lie at least `near` away (in log10 y, with offsets scaled by
    near / step)."""
    out, placed = [0.0] * len(ys), []
    for i in sorted(range(len(ys)), key=lambda i: ys[i]):
        y = math.log10(ys[i])
        for j in range(int(width / step) * 2 + 1):
            dx = (j + 1) // 2 * step * (1 if j % 2 else -1)
            if all(math.hypot((dx - px) * near / step, y - py) >= near for px, py in placed):
                break
        out[i] = dx
        placed.append((dx, y))
    return out


def overview(res, est, data, stem):
    """The README's figure, on the variants of NEEDS_STORAGE's cases, with the tiers under INPUT_NAMES. Left: WSS90
    at 4 KiB pages per input size (warm passes, a dot a variant, colored by kind) against its largest input and the
    4 GiB BaM cache; the dots above the cache carry their cases' numbers. Right: at 32 GiB, the pages WSS90 spans at
    4 KiB, 64 KiB and 2 MiB. A dark bar and its label are a column's median."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator
    matplotlib.rcParams["svg.hashsalt"] = "working_set_overview"  # the same SVG ids on every run

    ink, ink2, muted, grid, axis, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    kind = {case: name for name, (cases, _, _) in NEEDS_STORAGE.items() for case in cases}
    res = {k: r for k, r in res.items() if k[1][:2] in kind}

    def wss90(r, g):
        ps = r["granularities"].get(g, {}).get("passes", [])
        return warm(ps, lambda m: pick(m, "wss90_pages", est)) if len(ps) > 1 else None

    def size(b):
        for unit, n in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
            if b >= n:
                return f"{b / n:.2g} {unit}" if b / n < 10 else f"{b / n:,.0f} {unit}"
        return f"{b:.0f} B"

    def column(ax, x, keys, ys, label):
        """The dots of keys at ys, in one swarm, and the median; returns each key's dot (x, y)."""
        xs = [x + o for o in swarm(ys)]
        for name, (_, color, marker) in NEEDS_STORAGE.items():
            pts = [(px, y) for k, px, y in zip(keys, xs, ys) if kind[k[1][:2]] == name]
            if pts:
                ax.scatter(*zip(*pts), s=32, color=color, marker=marker, edgecolors=surface, linewidths=0.8,
                           zorder=3)
        m = st.median(ys)
        ax.plot([x - 0.3, x + 0.3], [m, m], color=ink, lw=2, solid_capstyle="round", zorder=4)
        ax.annotate(label(m), (x + 0.3, m), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5,
                    color=ink)
        return dict(zip(keys, zip(xs, ys)))

    def style(ax, title, ylabel, ticks, labels):
        ax.set_facecolor(surface)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(labels)
        ax.grid(axis="y", color=grid, lw=0.8, zorder=0)
        ax.set_title(title, fontsize=10.5, color=ink, loc="left")
        ax.set_ylabel(ylabel, fontsize=9, color=ink2)
        ax.tick_params(colors=muted, labelcolor=ink2, labelsize=8.5)
        ax.tick_params(axis="x", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=surface, width_ratios=(1.45, 1))
    for x, tier in enumerate(TIERS):
        keys = [k for k in res if k[0] == tier and wss90(res[k], "4KiB")]
        storage = max(storage_bytes(data, k) or 0 for k in keys)
        left.plot([x - 0.3, x + 0.3], [storage, storage], color=muted, lw=1.5, solid_capstyle="butt", zorder=2)
        if x == len(TIERS) - 1:  # the lines' one label
            left.annotate("largest input", (x, storage), xytext=(0, 4), textcoords="offset points", ha="center",
                          va="bottom", fontsize=8, color=ink2)
        dots = column(left, x, keys, [wss90(res[k], "4KiB") * PAGE for k in keys], size)
        last = None  # (right side, y) of the last label: a label within 0.25 decades of it takes the other side
        for k, (px, y) in sorted(dots.items(), key=lambda d: d[1][1]):
            if y < 4 << 30:  # only the dots above the cache carry their cases' numbers
                continue
            right_side = px > x or (px == x and last is not None and not last[0] and math.log10(y / last[1]) < 0.25)
            left.annotate(k[1][:2], (px, y), xytext=(5 if right_side else -5, 0), textcoords="offset points",
                          ha="left" if right_side else "right", va="center", fontsize=7.5, color=ink2, zorder=5,
                          bbox=dict(boxstyle="square,pad=0.1", fc=surface, ec="none"))  # over the cache line
            last = (right_side, y)
    left.axhline(4 << 30, color=ink2, lw=1, ls=(0, (4, 3)), zorder=2)  # above the grid
    left.annotate("BaM cache 4 GiB", (-0.55, 4 << 30), xytext=(0, 3), textcoords="offset points", ha="left",
                  va="bottom", fontsize=8, color=ink2)
    ticks = [1 << s for s in range(12, 37, 4)]
    style(left, "WSS90 at 4 KiB pages by input size", "WSS90 (log)", ticks, [size(t) for t in ticks])
    left.set_ylim(2 << 10, 96 << 30)
    left.set_xticks(range(len(TIERS)), [INPUT_NAMES[t] for t in TIERS])
    left.set_xlim(-0.6, len(TIERS) - 0.15)

    for x, (g, unit) in enumerate((("4KiB", 1), ("64KiB", 16), ("2MiB", 512))):
        keys = [k for k, r in res.items() if k[0] == "xlarge" and wss90(r, g)]
        column(right, x, keys, [wss90(res[k], g) / unit for k in keys], lambda m: f"{m:,.0f}")
    ticks = [10 ** s for s in range(7)]
    style(right, f"Pages in WSS90 at {INPUT_NAMES['xlarge']} inputs, by page size", "pages (log)", ticks,
          [f"{t:,}" for t in ticks])
    right.set_xticks(range(3), ["4 KiB", "64 KiB", "2 MiB"])
    right.set_xlim(-0.6, 2.75)
    fig.legend(handles=[Line2D([], [], ls="none", marker=marker, ms=6.5, mfc=color, mec=surface, label=name)
                        for name, (_, color, marker) in NEEDS_STORAGE.items()],
               loc="upper right", ncol=3, frameon=False, fontsize=8.5, labelcolor=ink, handletextpad=0.3,
               columnspacing=1.4, borderaxespad=0.3)
    fig.text(0.01, 0.01, "A100 80GB, BaM with a 4 GiB cache of 4 KiB pages, SSD x1; the 13 variants of the 11 cases "
             "that need GPU-initiated storage, warm passes, a dot a variant, a bar the median.\nWSS90: the smallest "
             "LRU cache that gets 90 % of an infinite cache's hits.", fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(f"{stem}.{ext}", dpi=160, facecolor=surface, metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)
    print(f"{stem}.png")


if __name__ == "__main__":
    main()
