"""Join verified full BaM array runs across input sizes; update the live and final reports."""
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parents[2]
RESULTS = ROOT / "AccelSim2-GIDS/gids/results"
NEW = RESULTS / DOCS.name
PREV = DOCS.parent / "bam_array24x_20261124"
OLD = RESULTS / PREV.name
SCALES = (1, 4, 8, 12, 24)
CLOCK_MHZ = 1410
KST = ZoneInfo("Asia/Seoul")


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as src:
        return list(csv.DictReader(src))


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def baseline(n):
    path = RESULTS / "bam_array_issue_20261123/control/normal/current" / str(n) / "array/sim/result.json"
    record = json.loads(path.read_text())
    traced = DOCS.parent / "bam_slotcal_20261124/array_errors.csv"
    small, = [r for r in read_csv(traced) if r["arm"] == "current"
              and int(r["slots"]) == 64 and int(r["ssds"]) == n]
    assert record["returncode"] == 0 and not record["errors"]
    assert int(small["cycles"]) == int(record["kernel_cycles"])
    assert int(small["primary"]) == 256
    capture = RESULTS / "bam_array_issue_20261123/control/input" / str(n) / "h2d-32768-0.bin"
    return dict(kernel_cycles=record["kernel_cycles"], primary_4k=int(small["primary"]),
                slot_attempts=int(small["attempts"]),
                assignment_sha256=hashlib.sha256(capture.read_bytes()).hexdigest())


def directory(scale, n):
    if scale == 24:
        return OLD / "sim" / str(n)
    return NEW / "sim" / str(scale) / str(n)


def verified_model(scale, n):
    if scale == 1:
        return baseline(n)
    file = directory(scale, n) / "result.json"
    if not file.exists():
        return None
    r = json.loads(file.read_text())
    assert r["status"] == "verified" and int(r["ssds"]) == n
    assert int(r["grid_ctas"]) == int(r["completed_ctas"]) == 64 * scale
    assert int(r["unique_global_pages"]) == 256 * scale
    assert int(r["lookups"]) == int(r["return_lanes"]) == 4096 * scale
    assert r["all_controllers_consumed"] and int(r["kernel_cycles"]) > 0
    return r


def compare():
    native = read_csv(PREV / "native/runs.csv") + read_csv(DOCS / "native/runs.csv")
    cells = []
    for scale in SCALES:
        for n in (1, 4):
            path = directory(scale, n)
            obs = [r for r in native if int(r["scale"]) == scale and int(r["ssds"]) == n
                   and r["stage"] == "measured"]
            reps = sorted(int(r["rep"]) for r in obs)
            assert len(reps) == len(set(reps)) <= 9
            r = verified_model(scale, n)
            state = "verified" if r else "running" if (path / "start.json").exists() else "queued"
            if not r and (path / "exit.json").exists():
                exit_info = json.loads((path / "exit.json").read_text())
                state = "validating" if exit_info["returncode"] == 0 else "retry_or_review"
            cell = dict(scale=scale, ssds=n, lookups=scale * 4096, domain_mib=scale,
                        grid_ctas=scale * 64, unique_pages=scale * 256,
                        cache_fraction=64/(scale*256), observed=len(reps), retained=None,
                        gpu_median_us=None, gpu_p25_us=None, gpu_p75_us=None,
                        gpu_primary=None, gpu_slot_attempts=None, assignment_sha256=None,
                        model_state=state, model_cycles=None, model_us=None, model_primary=None,
                        model_slot_attempts=None, error_pct=None, size_error_change_pp=None)
            if r:
                cell.update(model_cycles=int(r["kernel_cycles"]), model_us=int(r["kernel_cycles"])/CLOCK_MHZ,
                            model_primary=int(r["primary_4k"]), model_slot_attempts=int(r["slot_attempts"]),
                            assignment_sha256=r["assignment_sha256"])
            if len(reps) == 9:
                assert reps == list(range(2,11))
                kept = [row for row in obs if row["kept"] == "1"]
                h = {row["assignment_sha256"] for row in obs}
                assert len(h) == 1 and (r is None or r["assignment_sha256"] in h)
                assert all(int(row["grid_ctas"]) == scale*64 and int(row["inflight_at_stop"]) == 0
                           and int(row["writes"]) == 0 for row in obs)
                times = [float(row["kernel_us"]) for row in obs]
                q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
                lo, hi = q1-1.5*(q3-q1), q3+1.5*(q3-q1)
                assert {row["rep"] for row in kept} == {row["rep"] for row in obs if lo <= float(row["kernel_us"]) <= hi}
                timings = [float(row["kernel_us"]) for row in kept]
                low, median, high = statistics.quantiles(timings, n=4, method="inclusive")
                cell.update(gpu_median_us=median, gpu_p25_us=low, gpu_p75_us=high, retained=len(kept),
                            gpu_primary=statistics.median(float(row["primary"]) for row in kept),
                            gpu_slot_attempts=statistics.median(float(row["attempts"]) for row in kept),
                            assignment_sha256=h.pop())
                if r:
                    cell["error_pct"] = 100 * (cell["model_us"]/median - 1)
            cells.append(cell)
    reference = {r["ssds"]:abs(r["error_pct"]) for r in cells if r["scale"] == 1}
    for r in cells:
        actual, model = r["gpu_median_us"], r["model_us"]
        r["residual_us"] = model - actual if model is not None and actual is not None else None
        r["gpu_amortized_ns_per_lookup"] = actual*1000/r["lookups"] if actual is not None else None
        r["model_amortized_ns_per_lookup"] = model*1000/r["lookups"] if model is not None else None
        r["error_using_gpu_p75_pct"] = r["error_using_gpu_p25_pct"] = None
        if r["error_pct"] is not None:
            r["size_error_change_pp"] = abs(r["error_pct"]) - reference[r["ssds"]]
            r["error_using_gpu_p75_pct"] = 100*(model/r["gpu_p75_us"] - 1)
            r["error_using_gpu_p25_pct"] = 100*(model/r["gpu_p25_us"] - 1)
    return cells


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    axes[1].sharey(axes[0])
    colors = {1:"#137b80", 4:"#97514c"}
    scales = sorted({r["scale"] for r in rows})
    def values(group, key, factor=1):
        return [r[key]/factor if r[key] is not None else math.nan for r in group]
    for ax, n in zip(axes[:2], (1, 4)):
        group = [r for r in rows if r["ssds"] == n]
        gpu = values(group, "gpu_median_us", 1000)
        ax.plot(scales, gpu, "o-", color="#137b80", label="A100 + SSD emulator")
        ax.fill_between(scales, values(group,"gpu_p25_us",1000), values(group,"gpu_p75_us",1000),
                        color="#137b80", alpha=.16, label="A100 IQR")
        ax.plot(scales, values(group,"model_us",1000), "s--", color="#785898", label="GPU-init-Storage-sim")
        ax.set_yscale("log")
        ax.set_title(f"{n} SSD" + ("s" if n == 4 else ""))
        ax.set_ylabel("Full kernel time (ms, log scale)")
        axes[2].plot(scales, values(group,"error_pct"), marker="o" if n == 1 else "s",
                     color=colors[n], label=f"{n} SSD" + ("s" if n == 4 else ""))
        axes[2].fill_between(scales, values(group,"error_using_gpu_p75_pct"),
                             values(group,"error_using_gpu_p25_pct"), color=colors[n], alpha=.12)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].axhline(0,color="#555",linewidth=.8)
    axes[2].set_title("Signed model error")
    axes[2].set_ylabel("(Model / A100 − 1) × 100 (%)")
    axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.set_xlabel("Array workload scale")
        ax.set_xticks(scales, [f"{s}×" for s in scales])
        ax.set_xlim(0, max(scales) + 1)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    tmp=path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=170)
    plt.close(fig)
    tmp.replace(path)


def show(value, fmt=".2f", factor=1):
    return "—" if value is None else format(value/factor, fmt)


def progress_rows():
    entries = []
    for scale in SCALES[1:]:
        combined = OLD / "sim/progress.json" if scale == 24 else NEW / "sim/progress.json"
        group = json.loads(combined.read_text()) if combined.exists() else []
        for n in (1,4):
            cell = directory(scale, n)
            point = cell / "progress.json"
            tick = json.loads(point.read_text()) if point.exists() else next(
                (v for v in group if int(v["ssds"]) == n and int(v.get("scale", 24)) == scale), {})
            start = cell / "start.json"
            if start.exists():
                cpu = tick.get("cpu", json.loads(start.read_text())["cpu"])
                entries.append((scale, n, cpu, tick))
    return entries


def document(rows, complete, snapshot=False):
    now=datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    valid=sum(r["error_pct"] is not None for r in rows)
    sims=sum(r["model_state"] == "verified" for r in rows)
    native=sum(r["observed"] == 9 for r in rows)
    scales = sorted({r["scale"] for r in rows})
    title = "BaM array 4·8·12배 추가 실험 결과" if snapshot else "BaM array 입력 크기에 따른 GPU-init-Storage-sim 실행시간 오차"
    link_note = "1배는 같은 설정의 기존 실험을 연결했다." if snapshot else "1배와 24배는 같은 설정의 기존 실험을 연결했다."
    lines=["# " + title, "",
           f"{now} 기준, {len(rows)}개 조건 중 GPU 2 실측 {native}개, 모델 검증 {sims}개, 전체 커널 시간 비교 {valid}개를 마쳤다. " +
           link_note, "",
           "| 입력 | SSD | GPU 2 반복 | 채택 | GPU 2 중앙값(ms) | GPU-init-Storage-sim(ms) | 모델 사이클 | 오차 | 1배 대비 절대오차 변화 |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['scale']}배 | {r['ssds']} | {r['observed']} / 9 | " +
                     f"{show(r['retained'],'.0f')} | {show(r['gpu_median_us'],'.4f',1000)} | " +
                     f"{show(r['model_us'],'.4f',1000)} | {show(r['model_cycles'],',.0f')} | " +
                     f"{show(r['error_pct'],'+.2f') + '%' if r['error_pct'] is not None else '—'} | " +
                     f"{show(r['size_error_change_pp'],'+.2f') + '%p' if r['error_pct'] is not None else '—'} |")
    lines += ["", "오차는 100 × (모델 시간 / GPU 2 실측 중앙값 − 1)이다. 음수면 모델이 더 빠르다. "
              "마지막 열은 해당 크기의 절대오차에서 같은 SSD 구성의 1배 절대오차를 뺀 값이다. "
              "오차 그래프의 음영과 CSV의 P75·P25 기준 오차는 채택한 GPU 2 반복의 상·하위 사분위 시간을 분모로 넣은 범위다. "
              "—는 아직 비교에 필요한 측정이 끝나지 않은 값이다.", ""]
    if complete:
        lines += ["## 크기에 따른 변화", ""]
        for n in (1,4):
            group=[r for r in rows if r["ssds"] == n]
            abs_errors = [abs(r["error_pct"]) for r in group]
            direction = ("입력 크기마다 줄었다" if all(b < a for a,b in zip(abs_errors,abs_errors[1:])) else
                         "입력 크기마다 늘었다" if all(b > a for a,b in zip(abs_errors,abs_errors[1:])) else
                         "입력 크기에 따라 커지는 구간과 줄어드는 구간이 있었다")
            order = "·".join(str(s) for s in scales)
            lines += [f"- SSD {n}개에서 절대오차는 {direction}. {order}배 순서로 " +
                      ", ".join(f"{e:.2f}%" for e in abs_errors) + "였다. "
                      f"{scales[-1]}배와 1배의 전체 시간비는 실측 {group[-1]['gpu_median_us']/group[0]['gpu_median_us']:.2f}배, "
                      f"모델 {group[-1]['model_us']/group[0]['model_us']:.2f}배다."]
        by = {(r["scale"], r["ssds"]): r for r in rows}
        lines += ["", "| 입력 | SSD 1개 모델−실측(ms) | SSD 4개 모델−실측(ms) | SSD 1→4개 실측 속도비 | SSD 1→4개 모델 속도비 |",
                  "|---:|---:|---:|---:|---:|"]
        for sz in scales:
            a,b = by[sz,1], by[sz,4]
            lines.append(f"| {sz}배 | {a['residual_us']/1000:+.3f} | {b['residual_us']/1000:+.3f} | "
                         f"{a['gpu_median_us']/b['gpu_median_us']:.2f}배 | {a['model_us']/b['model_us']:.2f}배 |")
        filename = "added_sizes.png" if snapshot else "size_error.png"
        lines += ["", f"![입력 크기에 따른 전체 커널 시간과 오차]({filename})", ""]
    else:
        lines += ["## 진행 중인 실험", "",
                  "| 입력 | SSD | 모델 상태 | simhost CPU | 관측 사이클 | 기록된 고유 4 KiB 페이지 / 입력 페이지 |",
                  "|---:|---:|---|---:|---:|---:|"]
        states = {(r["scale"], r["ssds"]):r["model_state"] for r in rows}
        labels = {"verified":"검증 완료","running":"실행 중","validating":"검증 중",
                  "queued":"대기","retry_or_review":"재시도 확인 중"}
        for scale, n, cpu, p in progress_rows():
            lines.append(f"| {scale}배 | {n} | {labels[states[scale,n]]} | {cpu} | {show(p.get('gpu_sim_cycle'),',.0f')} | "
                         f"{show(p.get('durable_unique_primary_pages'),',.0f')} / {256*scale:,} |")
        lines += ["", "페이지 수는 현재까지 로그 버퍼에서 읽을 수 있었던 완료 기록이다. "
                  "GPU 2에서 조건을 교대로 직렬 측정하고, simhost은 서로 다른 물리 코어에서 각 조건을 한 번씩 실행한다.", ""]
        if (DOCS / "size_error.png").exists():
            lines += ["![현재까지 완료된 실행시간과 오차](size_error.png)", ""]
    lines += ["## 측정 조건", "",
              "원본 random_access_kernel에서 한 스레드가 한 번 조회한다. 1배의 4,096회 조회와 1 MiB 주소 범위를 같은 비율로 늘렸다. "
              "64스레드 CTA, 4 KiB 페이지, BaM DRAM Cache 64슬롯(256 KiB), SSD당 큐 16개·깊이 1,024, "
              "통계 atomic 비활성, A100과 SSD 타이밍을 고정했다. 입력 대비 캐시 용량은 25%, 6.25%, 3.125%, 2.083%, 1.042%다. "
              "규모가 커지면 동시에 실행할 워프 수도 늘어난다.", "",
              "실측은 물리 GPU 2의 CUPTI 응용 커널 시작~종료를 사용했다. 각 조건에서 cold 1회·scratch 예열 1회를 제외하고, "
              "새 프로세스 9회의 커널 시간에 Tukey 1.5×IQR을 적용했다. 각 모델은 한 번 완주한 커널의 사이클을 1.41 GHz로 환산했다. "
              "원본 커널은 최종 payload load가 컴파일 단계에서 제거되므로 실제 인덱스 바이트, 커널 종료, 페이지 채움과 큐 완료를 검증했다.", "",
              "[조건별 CSV](comparison.csv) · [이전 1배·24배 실측](../bam_array24x_20261124/native/runs.csv)"]
    links = [("native/runs.csv","추가 실측 원본"), ("input_audit.json","입력·I/O 검증"),
             ("io_milestones.csv","N번째 4 KiB 완료까지의 별도 구간"), ("simulator/results.csv","추가 모델 원본")]
    links = [f"[{label}]({path})" for path,label in links if (DOCS/path).exists()]
    if links:
        lines[-1] += " · " + " · ".join(links)
    return "\n".join(lines) + "\n"


def refresh():
    rows = compare()
    table = csv_text(rows)
    sealed = all(r["error_pct"] is not None for r in rows)
    prior = DOCS / "comparison.csv"
    changed = not prior.exists() or prior.read_text() != table
    if changed:
        save(prior, table)
    has_trend = any(r["scale"] in (4, 8, 12) and r["error_pct"] is not None for r in rows)
    if has_trend and (changed or not (DOCS / "size_error.png").exists()):
        plot(rows, DOCS / "size_error.png")
    added = [r for r in rows if r["scale"] != 24]
    snapshot = DOCS / "ADDED_SIZES.ko.md"
    if not snapshot.exists() and all(r["error_pct"] is not None for r in added):
        evid = json.loads((DOCS / "input_audit.json").read_text())
        audited = {(v["scale"], v["ssds"]) for v in evid["cells"] if v["model"]["verified"] and v["native"]["verified"]}
        if all((r["scale"], r["ssds"]) in audited for r in added):
            plot(added, DOCS / "added_sizes.png")
            save(snapshot, document(added, True, snapshot=True))
    if sealed:
        # The independent capture audit covers all ten model/hardware pairs.
        import subprocess
        subprocess.run([sys.executable, str(DOCS / "input_audit.py"), "--require-complete"], check=True)
        report = document(rows, True)
        save(DOCS / "REPORT.ko.md", report)
        save(DOCS / "STATUS.ko.md", report)
    else:
        save(DOCS / "STATUS.ko.md", document(rows, False))
    return sealed


if __name__ == "__main__":
    refresh()
