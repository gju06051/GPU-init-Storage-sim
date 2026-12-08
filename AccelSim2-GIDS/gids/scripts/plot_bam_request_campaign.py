#!/usr/bin/env python3
"""Publish conditional BaM request latency in core cycles, using only verified measurements."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from run_bam_request_matrix import analysis_hash, map_files
from matplotlib.ticker import MaxNLocator, FuncFormatter

PROGRAMS = (
    "array",
    "cache",
    "pattern",
    "bfs",
    "cc",
    "pagerank",
    "sssp",
    "sssp_float",
    "reduction",
    "scan",
    "vectoradd",
    "block",
    "iodepth-block",
    "readwrite",
)
RAW = {"block", "iodepth-block", "readwrite"}
PAGES = (4096, 2048, 1024, 512)
SSDS = (1, 2, 4, 10)
CONDITIONS = [(page, ssds) for page in PAGES for ssds in SSDS]
PATHS = ("immediate_hit", "miss_owner", "fill_waiter")
NAMES = {
    "immediate_hit": "Hit",
    "miss_owner": "Miss · issued fill",
    "fill_waiter": "Joined existing fill",
    "direct_nvme": "Direct NVMe command",
}
PARTS = (
    "mean_dram_cache_cycles",
    "mean_gpu_io_stack_cycles",
    "mean_storage_wait_cycles",
)
COLORS = ("#247363", "#d48b31", "#385aa0")
FIELDS = [
    "program",
    "page_bytes",
    "ssds",
    "path",
    "endpoint",
    "count",
    "lane_count",
    "pinned_reuse_count",
    "mean_total_cycles",
    *PARTS,
    "p50_total_cycles",
    "p95_total_cycles",
    "active_ssds_in_run",
    "physical_commands_in_run",
    "unresolved_no_proven_busy",
    "unresolved_early_io",
    "unresolved_ambiguous_generation",
]
INK = "#202e35"


def page_name(page):
    return f"{page//1024} KiB" if page >= 1024 else f"{page} B"


def load(base):
    cells, rows = {}, {}
    for app in PROGRAMS:
        current_map = map_files(base, app)
        if not current_map:
            continue
        active_version = analysis_hash({"program": app})
        for page, ssds in CONDITIONS:
            d = base / "cells" / f"{page}B-{ssds}ssd" / app
            marker = d / "verified.json"
            try:
                checked = json.loads(marker.read_text())
                if (
                    checked["status"] != "completed"
                    or checked.get("validation_schema") != 2
                    or checked["analyzer_sha256"] != active_version
                    or checked["map_sha256"] != current_map[2]
                ):
                    continue
                table = (d / "path_summary.csv").read_bytes()
                if hashlib.sha256(table).hexdigest() != checked["summary_sha256"]:
                    continue
                coverage = json.loads((d / "request_latency.json").read_text())
                record = json.loads((d / "record.json").read_text())
                if record.get("validation_schema") != 2:
                    continue
            except FileNotFoundError:
                continue  # A new map can invalidate a finished cell during the snapshot.
            if (
                coverage["program"] != app
                or int(coverage["page_bytes"]) != page
                or int(coverage["ssds"]) != ssds
            ):
                raise ValueError(f"Cell identity mismatch: {d}")
            commands = {
                device: int(counters["completed"])
                for device, counters in record["controllers"].items()
            }
            physical_commands = sum(commands.values())
            if physical_commands != coverage["coverage"]["physical_commands"]:
                raise ValueError(f"NVMe trace count differs from completed commands: {d}")
            active_ssds = sum(n > 0 for n in commands.values())
            cells[app, page, ssds] = dict(
                coverage["coverage"],
                active_ssds=active_ssds,
                completed_by_controller=commands,
                output_check=record["output_check"],
                validation_reference=record.get("validation_reference", "historical"),
            )
            with io.StringIO(table.decode("utf-8")) as stream:
                for row in csv.DictReader(stream):
                    if (row["program"], int(row["page_bytes"]), int(row["ssds"])) != (
                        app,
                        page,
                        ssds,
                    ):
                        raise ValueError(f"Summary identity mismatch: {d}")
                    key = (app, page, ssds, row["endpoint"], row["path"])
                    if key in rows:
                        raise ValueError(f"Duplicate summary: {key}")
                    if int(row["count"]) and row["path"] in (*PATHS, "direct_nvme"):
                        components = [float(row[k]) for k in PARTS if row[k]]
                        if len(components) != (
                            2 if app in RAW else 3
                        ) or not math.isclose(
                            sum(components),
                            float(row["mean_total_cycles"]),
                            rel_tol=1e-8,
                            abs_tol=1e-5,
                        ):
                            raise ValueError(f"Latency partition does not close: {key}")
                    row.update(
                        active_ssds_in_run=active_ssds,
                        physical_commands_in_run=physical_commands,
                    )
                    rows[key] = row
    return cells, rows


def tick_label(value, _=None):
    if value >= 1e6:
        return f"{value/1e6:g}M"
    if value >= 1e3:
        return f"{value/1e3:g}k"
    return f"{value:g}"


def default_endpoint(app):
    if app in RAW:
        return "sq_entry_store_to_cq_post"
    return "metadata_only" if app == "array" else "data_ready"


def save_miss_overview(table, destination):
    programs = (
        "cache",
        "pattern",
        "reduction",
        "scan",
        "vectoradd",
        "bfs",
        "cc",
        "pagerank",
        "sssp",
        "sssp_float",
    )
    values = {}
    with table.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["endpoint"] != "data_ready" or row["path"] != "miss_owner":
                continue
            if int(row["count"]) == 0:
                continue
            key = (row["program"], int(row["page_bytes"]), int(row["ssds"]))
            if key in values:
                raise ValueError(f"Duplicate measured miss cell {key}")
            values[key] = float(row["mean_total_cycles"]) / 1000
    if values.keys() != {
        (app, *condition) for app in programs for condition in CONDITIONS
    }:
        raise ValueError("The overview requires all 160 measured data-ready miss means")

    floor = 10 * math.floor(min(values.values()) / 10)
    ceiling = 100 * math.ceil(max(values.values()) / 100)
    norm = LogNorm(vmin=floor, vmax=ceiling)
    colors = plt.get_cmap("YlGnBu")
    fig, axes = plt.subplots(2, 5, figsize=(14, 7.35))
    fig.subplots_adjust(
        left=0.084, right=0.984, bottom=0.099, top=0.807, wspace=0.17, hspace=0.48
    )
    fig.text(
        0.025,
        0.961,
        "BaM page-miss latency",
        size=23,
        weight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.026,
        0.896,
        "Mean latency per warp-page request that issues a fill, from request to data-register ready.",
        size=10,
        color=INK,
        va="top",
    )
    for i, (app, ax) in enumerate(zip(programs, axes.flat)):
        matrix = [[values[app, page, ssds] for ssds in SSDS] for page in PAGES]
        image = ax.imshow(
            matrix, cmap=colors, norm=norm, aspect="auto", interpolation="nearest"
        )
        ax.set_title(app, loc="left", pad=7, size=12, weight="bold", color=INK)
        ax.set_xticks(range(len(SSDS)), SSDS)
        ax.set_yticks(range(len(PAGES)), [page_name(p) for p in PAGES])
        ax.tick_params(
            axis="both",
            which="both",
            length=0,
            labelsize=9,
            labelleft=i % 5 == 0,
            pad=5,
            colors=INK,
        )
        ax.set_xticks([0.5, 1.5, 2.5], minor=True)
        ax.set_yticks([0.5, 1.5, 2.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.spines[:].set_visible(False)
        for y, row in enumerate(matrix):
            for x, value in enumerate(row):
                red, green, blue, _ = colors(norm(value))
                linear = [
                    v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
                    for v in (red, green, blue)
                ]
                luminance = sum(c * v for c, v in zip((0.2126, 0.7152, 0.0722), linear))
                ax.text(
                    x,
                    y,
                    f"{value:.1f}",
                    va="center",
                    ha="center",
                    size=9,
                    color="white" if luminance < 0.179 else "#101820",
                )
    fig.text(
        0.017, 0.465, "BaM page size", rotation=90, va="center", color=INK, size=10
    )
    fig.text(0.53, 0.029, "Configured SSD count", ha="center", color=INK, size=10)
    legend = fig.add_axes([0.711, 0.928, 0.254, 0.014])
    bar = fig.colorbar(image, cax=legend, orientation="horizontal")
    anchors = [floor, *[n for n in (100, 200, 400) if floor < n < ceiling], ceiling]
    bar.set_ticks(anchors, labels=[str(n) for n in anchors])
    bar.ax.minorticks_off()
    bar.ax.tick_params(length=2, labelsize=8, width=0.6)
    bar.outline.set_visible(False)
    legend.set_title(
        "Thousands of GPU core cycles  ·  log color scale", loc="left", size=9, pad=5
    )
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


def chart(app, cells, rows, endpoint, compact=False):
    raw = app in RAW
    conditions = (
        [c for c in CONDITIONS if (app, *c) in cells] if compact else CONDITIONS
    )
    paths = ("direct_nvme",) if raw else PATHS
    height = max(3.9, 2.95 + 0.37 * len(conditions))
    figure, axes = plt.subplots(
        1,
        len(paths),
        figsize=(13.4, height),
        squeeze=False,
        sharey=True,
    )
    figure.subplots_adjust(
        left=0.13, right=0.97, top=1 - 1.6 / height, bottom=1.03 / height, wspace=0.28
    )
    figure.patch.set_facecolor("white")
    verified = sum((app, p, s) in cells for p, s in CONDITIONS)
    figure.text(0.025, 1 - 0.4 / height, app, fontsize=23, fontweight="bold", color=INK)
    name = {
        "data_ready": "Warp request to data-register ready",
        "sq_entry_store_to_cq_post": "GPU SQ-entry store to controller CQ post",
        "store_issue": "Request to payload store issue",
        "metadata_only": "Request to cache metadata endpoint",
    }.get(endpoint, endpoint.replace("_", " "))
    figure.text(
        0.026,
        1 - 0.68 / height,
        f"{name}   |   {verified}/16 configurations verified",
        fontsize=12,
        color=INK,
    )
    labels = ["DRAM Cache", "GPU I/O stack or dependent wait", "Storage wait"]
    if raw:
        labels[1] = "GPU SQ store to publication"
    ii = (1, 2) if raw else (0, 1, 2)
    figure.legend(
        [Patch(color=COLORS[i]) for i in ii],
        [labels[i] for i in ii],
        loc="upper left",
        bbox_to_anchor=(0.02, 1 - 0.76 / height),
        ncol=3,
        frameon=False,
    )
    for ax, path in zip(axes[0], paths):
        valid = {
            k: r
            for k, r in rows.items()
            if k[0] == app and k[3:] == (endpoint, path) and int(r["count"])
        }
        maximum = max([float(r["mean_total_cycles"]) for r in valid.values()] + [1])
        ax.set_xlim(0, maximum * 1.38)
        ax.set_ylim(len(conditions) - 0.3, -0.7)
        ax.set_title(NAMES[path], loc="left", fontweight="bold", color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FuncFormatter(tick_label))
        ax.grid(axis="x", color="#dee4e7", linewidth=0.55)
        ax.set_axisbelow(True)
        for y, (page, ssds) in enumerate(conditions):
            row = valid.get((app, page, ssds, endpoint, path))
            if row:
                left = 0
                for i in ii:
                    value = float(row[PARTS[i]])
                    ax.barh(y, value, left=left, color=COLORS[i], height=0.57)
                    if value and value / maximum >= (0.085 if raw else 0.235):
                        ax.text(
                            left + value / 2,
                            y,
                            f"{value:,.0f}",
                            ha="center",
                            va="center",
                            fontsize=7.2,
                            color="#161e25" if i == 1 else "white",
                        )
                    left += value
                ax.text(
                    left + maximum * 0.016,
                    y,
                    f"{left:,.0f}\nn={int(row['count']):,}",
                    va="center",
                    fontsize=7.3,
                    color=INK,
                )
            else:
                if (app, page, ssds) not in cells:
                    status = "pending"
                elif app == "array" and endpoint == "data_ready":
                    status = "load elided"
                else:
                    status = "no observations"
                ax.text(
                    maximum * 0.012, y, status, va="center", fontsize=7, color="#697981"
                )
        for y in range(1, len(conditions)):
            if conditions[y - 1][0] == conditions[y][0]:
                continue
            ax.axhline(y - 0.5, color="#a9b7bb", lw=0.7)
        ax.set_yticks(
            range(len(conditions)),
            [f"{page_name(p)}   ·   {s} SSD" for p, s in conditions],
            fontsize=8.2,
        )
        ax.set_xlabel(
            "Mean core cycles per " + ("command" if raw else "warp-page request"),
            fontsize=8.4,
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=8)
    note = (
        "Cache paths do not apply to direct NVMe. This endpoint excludes earlier command preparation and the final consumer load."
        if raw
        else "Each path has its own horizontal scale. A joined request inherits only the portion of its fill that remained while it waited."
    )
    if endpoint == "metadata_only":
        note = "The compiler elided the final data load. These cycles end when the cache slot address is reassembled."
    figure.text(0.026, 0.32 / height, note, fontsize=9, color=INK)
    unresolved = sum(
        int(row["count"])
        for (a, _, _, e, path), row in rows.items()
        if a == app and e == endpoint and path == "unresolved_busy"
    )
    caption = "Percentiles and exact component means are in latency.csv."
    if not raw:
        caption += f" BUSY retries with unproven fill attribution excluded: {unresolved:,} requests across the verified conditions."
    figure.text(
        0.026,
        0.12 / height,
        caption,
        fontsize=8.5,
        color="#45545b",
    )
    return figure


def comparisons(out, rows):
    # Keep one axis constant. Conditional means describe the requests observed
    # in each run; different page sizes can change the number and type of requests.
    measures = ("mean_total_cycles", *PARTS)
    fields = [
        "program",
        "endpoint",
        "path",
        "axis",
        "page_a",
        "ssds_a",
        "page_b",
        "ssds_b",
        "n_a",
        "n_b",
        *[f"delta_{m}" for m in measures],
    ]
    with (out / "comparisons.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for (app, page, ssds, endpoint, path), right in sorted(rows.items()):
            if int(right["count"]) == 0:
                continue
            anchors = []
            if page != 4096:
                anchors.append(("page_bytes", 4096, ssds))
            if ssds != 1:
                anchors.append(("ssds", page, 1))
            for axis, a, b in anchors:
                left = rows.get((app, a, b, endpoint, path))
                if not left or not int(left["count"]):
                    continue
                delta = {
                    f"delta_{m}": float(right[m]) - float(left[m])
                    for m in measures
                    if left[m] and right[m]
                }
                writer.writerow(
                    dict(
                        program=app,
                        endpoint=endpoint,
                        path=path,
                        axis=axis,
                        page_a=a,
                        ssds_a=b,
                        page_b=page,
                        ssds_b=ssds,
                        n_a=left["count"],
                        n_b=right["count"],
                        **delta,
                    )
                )


def endpoint_examples(cells, rows):
    lines = [
        "",
        "## 페이지 크기와 SSD 수 양 끝 조건의 비교",
        "",
        "각 칸은 DRAM Cache / GPU I/O 스택 / Storage 대기의 요청당 평균 사이클이다. 괄호 안은 해당 조건·경로의 요청 수다. "
        "기존 fill과 연결되지 않은 BUSY 재시도는 세 구간의 평균에서 제외한다. 비교할 때 아래 표의 요청 수와 CSV의 p95를 함께 확인할 수 있다.",
        "",
    ]
    for app in PROGRAMS:
        end = default_endpoint(app)
        if not any(a == app for a, _, _ in cells):
            continue
        lines.extend(
            [
                f"### {app}",
                "",
                "| 경로 | 4 KiB · SSD 1개 | 4 KiB · SSD 10개 | 512 B · SSD 1개 | 512 B · SSD 10개 |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for path in ("direct_nvme",) if app in RAW else PATHS:
            values = []
            for page, ssds in ((4096, 1), (4096, 10), (512, 1), (512, 10)):
                row = rows.get((app, page, ssds, end, path))
                if not row or not int(row["count"]):
                    values.append("표본 없음" if (app, page, ssds) in cells else "대기")
                    continue
                parts = [f"{float(row[m]):,.0f}" if row[m] else "해당 없음" for m in PARTS]
                values.append(" / ".join(parts) + f" ({int(row['count']):,})")
            lines.append("| " + " | ".join([NAMES[path], *values]) + " |")
        lines.append("")
    return lines


def generate(base, out, cells, rows, *, observed_at=None):
    now = (observed_at or datetime.now(ZoneInfo("Asia/Seoul"))).isoformat(timespec="seconds")
    with (out / "latency.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    comparisons(out, rows)
    observed = Counter()
    for (app, p, s, endpoint, path), r in rows.items():
        observed[endpoint, path] += int(r["count"])
    summary = dict(
        updated_kst=now,
        verified_cells=len(cells),
        planned_cells=224,
        by_workload=dict(Counter(key[0] for key in cells)),
        observations=[
            dict(endpoint=e, path=p, count=n) for (e, p), n in sorted(observed.items())
        ],
        per_cell=[
            dict(program=a, page_bytes=p, ssds=s, coverage=c)
            for (a, p, s), c in sorted(cells.items())
        ],
    )

    def score(app):
        samples = [
            (p, s, path)
            for (a, p, s, e, path), r in rows.items()
            if app == a and e == "data_ready" and path in PATHS and int(r["count"])
        ]
        return (
            min(len({p for p, s, x in samples}), len({s for p, s, x in samples})),
            len({(p, s) for p, s, x in samples}),
            len({x for p, s, x in samples}),
        )

    candidates = [a for a in PROGRAMS if a not in RAW and score(a)[0]]
    preview = (
        max(candidates, key=score)
        if candidates
        else next(
            (a for a in PROGRAMS if a in RAW and any(k[0] == a for k in cells)), None
        )
    )
    summary["preview_workload"] = preview
    (out / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    with PdfPages(out / "latency_by_workload.pdf") as pdf:
        for app in PROGRAMS:
            endpoint = default_endpoint(app)
            fig = chart(app, cells, rows, endpoint)
            pdf.savefig(fig)
            plt.close(fig)
            if any(k[0] == app for k in cells):
                fig = chart(app, cells, rows, endpoint, compact=True)
                fig.savefig(out / f"latency_{app}.png", dpi=135)
                if app == preview:
                    (out / "preview.png").write_bytes(
                        (out / f"latency_{app}.png").read_bytes()
                    )
                plt.close(fig)
        for app, e in sorted(
            {
                (app, e)
                for (app, _, _, e, _), r in rows.items()
                if int(r["count"]) and e not in ("data_ready", default_endpoint(app))
            }
        ):
            fig = chart(app, cells, rows, e)
            pdf.savefig(fig)
            plt.close(fig)
    lines = [
        "# BaM 기본 벤치마크의 요청 지연",
        "",
        f"{now} 기준 검증 완료 {len(cells)} / 224개 조건. BaM 페이지 4 KiB·2 KiB·1 KiB·512 B와 SSD 1·2·4·10개를 조합했다.",
        "",
        "[워크로드별 그래프](latency_by_workload.pdf) · [조건별 사이클·표본 수](latency.csv) · [단일 변수 변경 전후 사이클 차이](comparisons.csv) · [측정 범위](coverage.json)",
        "",
        "워프가 같은 동적 접근에서 같은 BaM 페이지를 요구한 lane 그룹 한 건을 분모로 삼는다. 세 구간의 평균 사이클 합은 그 경로의 요청당 평균 지연이다. 즉시 hit에는 같은 페이지의 기존 포인터 재사용이 포함될 수 있다. fill을 기다린 워프에는 진행 중인 장치 구간과 자기 대기가 겹친 시간만 귀속한다. 여러 워프가 기다린 시간을 더하면 같은 물리 명령의 장치 시간이 여러 번 들어갈 수 있다.",
        "",
        "| 구간 | 사이클 귀속 기준 |",
        "| --- | --- |",
        "| DRAM Cache 처리 | 워프 요청 시작부터 종료까지 캐시 주소·상태 조회, 슬롯 확보·공개, 데이터 접근 등 GPU의 I/O 함수 바깥에서 경과한 시간. 이 구간의 스케줄링·메모리 대기도 포함한다. |",
        "| GPU I/O 스택 | fill 또는 dirty 축출의 I/O 함수에 머문 시간 중 아래의 장치 대기를 뺀 시간. 합류 워프에는 소유 워프가 이 구간을 진행하는 동안 자신이 기다린 시간만 귀속한다. |",
        "| Storage 대기 | 연결된 실제 명령의 SQ doorbell 공개부터 컨트롤러가 CQ에 완료를 게시할 때까지. 여러 명령의 구간이 겹치면 요청당 한 번 계산한다. |",
        "",
        "최종 load의 레지스터 준비, payload store 발행, 캐시 메타데이터 처리 끝은 별도의 종료 조건이다. 원본 array는 최종 payload load가 제거됐다. block·iodepth-block·readwrite는 캐시를 우회하므로 실제 GPU SQ 엔트리 기록부터 CQ 게시까지의 명령당 사이클을 별도로 표시한다. 검증 전 조건·표본 없음·경로 부재는 차트에서 구분한다.",
        "",
        "SSD를 여러 개 설정해도 작은 입력에서는 일부 장치에만 명령이 갈 수 있다. CSV의 `active_ssds_in_run`과 `physical_commands_in_run`은 해당 실행 전체에서 명령을 처리한 SSD 수와 물리 명령 수다. 프로그램별 출력 검증 범위와 각 SSD가 처리한 명령 수는 coverage.json에 기록한다.",
        "",
        "| 워크로드 | 확인된 조건 / 16 | 즉시 hit 표본 | 직접 miss 표본 | 같은 fill 대기 표본 | 원인 미확정 BUSY 표본 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for app in PROGRAMS:
        counts = [
            sum(
                int(r["count"])
                for (a, _, _, e, x), r in rows.items()
                if a == app and e == "data_ready" and x == p
            )
            for p in (*PATHS, "unresolved_busy")
        ]
        display = (
            [f"{v:,}" for v in counts]
            if any(a == app for a, _, _ in cells) and app not in RAW | {"array"}
            else ["—"] * 4
        )
        label = (
            f"[{app}](latency_{app}.png)" if summary["by_workload"].get(app) else app
        )
        lines.append(
            "| "
            + " | ".join([label, str(summary["by_workload"].get(app, 0)), *display])
            + " |"
        )
    lines.extend(endpoint_examples(cells, rows))
    (out / "REPORT.ko.md").write_text("\n".join(lines) + "\n")
    if len(cells) == 224:
        save_miss_overview(out / "latency.csv", out / "latency_miss_overview.png")
        (out / "complete.json").write_text(
            json.dumps({"complete": True, "cells": 224, "published_kst": now}) + "\n"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    args = p.parse_args()
    base = args.base.resolve()
    report = base / "report"
    report.mkdir(parents=True, exist_ok=True)
    with (report / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cells, rows = load(base)
        if len(cells) < 224:
            (report / "complete.json").unlink(missing_ok=True)
        with TemporaryDirectory(dir=report) as temp:
            stage = Path(temp)
            generate(base, stage, cells, rows)
            for f in sorted(stage.iterdir(), key=lambda x: x.name == "complete.json"):
                os.replace(f, report / f.name)
    print(f"{len(cells)}/224 verified · {report}")


if __name__ == "__main__":
    main()
