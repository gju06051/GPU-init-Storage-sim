"""Prepare a Korean readout from verified 4x array page lifetimes and untouched controls."""
import json
import os
from collections import defaultdict
from pathlib import Path

from analyze import COMPONENTS, DOC, LABELS, R, csv_rows, main as analyze, save_csv


def write(name, body):
    path = DOC / name
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(body.rstrip() + "\n")
    tmp.replace(path)


def score_differences(gaps):
    groups = defaultdict(dict)
    for row in gaps:
        if row["cohort"] == "all":
            groups[row["arm"], row["ssds"], row["split"]][row["segment"]] = row
    result = []
    for (arm, ssds, split), phases in sorted(groups.items()):
        distances = [abs(phases[stage]["gpu_minus_sim_mean_us"]) for stage in COMPONENTS]
        base = phases["held"]
        result.append(dict(arm=arm, ssds=ssds, split=split, gpu_pages=base["gpu_pages"],
                           gpu_repeats=base["gpu_repeats"], sim_pages=base["sim_pages"],
                           sum_abs_phase_gap_us=sum(distances),
                           sum_abs_phase_gap_pct=100*sum(distances)/base["gpu_mean_us"],
                           held_gpu_us=base["gpu_mean_us"], held_sim_us=base["sim_mean_us"],
                           reuse_gpu_us=phases["reuse"]["gpu_mean_us"],
                           reuse_sim_us=phases["reuse"]["sim_mean_us"]))
    save_csv("validation_scores.csv", result)
    return result


def overlap_table():
    conditions=defaultdict(list)
    for r in csv_rows(DOC/"contention.csv"):
        if r["kept"]=="True":
            conditions[r["arm"],int(r["ssds"])].append(r)
    values={}
    result=[]
    for (arm,n),rs in sorted(conditions.items()):
        weights={}
        means={}
        for key in ("overlap","clear"):
            field=f"prior_dequeue_{key}_pages"
            weights[key]=sum(int(r[field]) for r in rs)
            means[key]=(sum(int(r[field])*float(r[f"{key}_dequeue_mean_us"]) for r in rs if int(r[field]))/weights[key]
                        if weights[key] else None)
        search=sum(float(r["search_us"]) for r in rs)
        pct=100*sum(float(r["full_held_search_us"]) for r in rs)/search
        size=sum(weights.values())
        values[arm,n]=(weights["overlap"]/size,means)
        result.append(dict(arm=arm,ssds=n,pages=size,full64_search_pct=pct,
                           earlier_primary_pct=100*weights["overlap"]/size,
                           earlier_primary_us=means["overlap"],clear_us=means["clear"]))
    for r in result:
        arm,n=r["arm"],r["ssds"]
        r["dequeue_mix_us"]=None
        r["dequeue_within_class_us"]=None
        if arm=="gpu2" or ("gpu2",n) not in values:
            continue
        pm,m=values[arm,n];pg,g=values["gpu2",n]
        if any(x is None for x in (*m.values(),*g.values())):
            continue
        # Evaluate model class means with the GPU's observed share first.
        r["dequeue_mix_us"]=(pg-pm)*(m["overlap"]-m["clear"])
        r["dequeue_within_class_us"]=pg*(g["overlap"]-m["overlap"])+(1-pg)*(g["clear"]-m["clear"])
    save_csv("overlap_by_queue.csv",result)
    return result


def report():
    phases, gaps, stocks = analyze()
    scores = score_differences(gaps)
    overlap = overlap_table()
    from protocol_groups import summarize
    summarize()
    index = {(r["arm"],r["ssds"],r["split"],r["cohort"],r["segment"]):r for r in phases}
    manifest = json.loads((R/"sim/arms.json").read_text())
    available = {r["arm"] for r in phases}
    arms = [a for a,v in manifest.items() if v["diagnostic"] and a in available]
    count = {n: len([r for r in csv_rows(DOC/"native/runs.csv")
                      if int(r["ssds"])==n and r["stage"]=="measured"]) for n in (1,4)}
    text = ["# 4배 array의 BaM 슬롯 수명과 재사용", "",
            "524,288개 uint64 원소, 16,384회 조회, 4 KiB 페이지 1,024개, 슬롯 64개, stats-off 원본 조건이다. 실측은 물리 GPU 2의 A100과 GPU 내부 SSD 에뮬레이터를 사용한다. SSD 개수마다 독립적으로 비교한다.", "",
            "## 실행 및 검증", "",
            "| SSD | GPU 2 진단 측정 | GPU-init-Storage-sim 진단 검증 완료 | GPU-init-Storage-sim 원본 커널 검증 완료 |",
            "|---|---:|---|---|"]
    for n in (1,4):
        ready=[a for a in arms if (a,n,"model","all","held") in index]
        vanilla=[r["arm"] for r in stocks if r["ssds"]==n]
        text.append(f'| {n} | {count[n]}/9회 | {", ".join(ready) or "진행 중"} | {", ".join(vanilla)} |')
    text += ["", "## 슬롯 확보부터 재사용까지", "",
             "페이지 fill 1건당 산술평균(µs)이다. GPU 2는 cold 및 독립 warm-up을 제외한 진단 실행을 대상으로, 조건별 커널 시간의 1.5×IQR 범위에 든 반복을 사용한다. 모델은 검증을 통과한 결정적 실행별 1,024페이지다. 마커가 기록되지 않은 조건은 ‘대기’로 표시한다. 각 행의 8개 연속 구간은 같은 페이지의 확보 → 마지막 참조 해제까지 합산된다. 여러 페이지가 동시에 진행되므로 이 합은 전체 커널 시간이 아니다.", ""]
    for n in (1,4):
        gpu=index.get(("gpu2",n,"retained","all","held"))
        items=[("GPU 2","gpu2","retained")]+[(a,a,"model") for a in (["base"]+[x for x in arms if x!="base"])]
        text += [f"### SSD {n}개", "",
                 f'GPU 2 보존 표본 {gpu["repeats"] if gpu else 0}회, {gpu["pages"] if gpu else 0:,}페이지. 한 번의 실행에서 첫 확보 64건, 같은 슬롯의 다음 확보 960건을 확인한다.', "",
                 "| 구간 | "+" | ".join(name+" (µs)" for name,_,_ in items)+" |",
                 "|---|"+"---:|"*len(items)]
        for segment in ["search",*COMPONENTS,"held","post_valid","reuse","db_width"]:
            fmt=[]
            for _,arm,split in items:
                row=index.get((arm,n,split,"all",segment))
                fmt.append(f'{row["mean_us"]:.2f}' if row else "대기")
            text.append("| "+LABELS[segment]+" | "+" | ".join(fmt)+" |")
        if ("base",n,"model","all","held") in index and gpu:
            data=[r for r in gaps if r["arm"]=="base" and r["ssds"]==n and r["cohort"]=="all" and r["split"]=="retained" and r["segment"] in COMPONENTS]
            under=sorted((r for r in data if r["gpu_minus_sim_mean_us"]>0),key=lambda r:-r["gpu_minus_sim_mean_us"])[:3]
            text += ["", "GPU-init-Storage-sim이 짧게 추정한 상위 구간은 " + ", ".join(f'{LABELS[r["segment"]]} {r["gpu_minus_sim_mean_us"]:+.2f} µs' for r in under) + "이다."]
        text.append("")
    if all(("base",n,"model","all","held") in index and ("gpu2",n,"retained","all","held") in index for n in (1,4)):
        text += ["## 같은 슬롯을 빨리 다시 쓸 수 있었던 이유", ""]
        for n in (1,4):
            def get(arm,seg):
                return index[arm,n,"retained" if arm=="gpu2" else "model","all",seg]["mean_us"]
            diff=lambda phase:get("gpu2",phase)-get("base",phase)
            explain=sum(diff(phase) for phase in ("prepare","poll","dequeue"))
            text.append(f'- SSD {n}개에서 페이지당 슬롯 보유 시간이 실제보다 {diff("held"):.2f} µs 짧았다. 이 중 SQ 제출 준비, CQ 완료 발견, dequeue 반환 세 구간의 평균 차이가 {explain:.2f} µs({100*explain/diff("held"):.1f}%)였다. 최종 참조 차감 마커 이후에 같은 슬롯을 다시 확보하는 시간은 GPU 2 {get("gpu2","reuse"):.2f}, 모델 {get("base","reuse"):.2f} µs였다.')
        text += ["","SSD 서비스 지연을 바꾸지 않은 같은 도어벨 재생과 순차 대조군도 함께 확인한다. [공개 실기기·순차 대조](ARTIFACT.ko.md) · [페이지별 구간 차이](phase_differences.csv)", ""]
    text += ["탐색은 슬롯 확보 이전의 시간이다. 도어벨 경계는 실제 SQ tail MMIO store 앞뒤 타임스탬프의 중점이다. GPU 2에서 store가 외부 관측자에게 보이는 순간에는 별도 마커가 없다. fetch 시각과 완료 게시 시각은 에뮬레이터 큐에서 측정한다. dequeue 이후의 순서 보장 경로에는 조건에 따라 512 B 보조 명령이 포함된다. VALID와 최종 참조 해제는 해당 원자 연산 직후 마커다. 마지막 참조 해제 → 다음 확보는 물리 슬롯별 다음 세대가 관측된 960쌍에 대해서만 계산한다. 원자 연산과 마커 사이 스케줄링으로 음수 간격이 관측될 수 있어 그대로 보존한다.", "",
             "## 계측을 끈 원본 커널", "",
             "| 모델 | SSD | GPU 2 중앙값 (µs) | GPU 2 보존 / 9회 | GPU-init-Storage-sim (µs) | 부호 있는 오차 | 실측 시도/fill | 모델 시도/fill |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in stocks:
        attempts=s["model_slot_attempts"]
        text.append(f'| {s["arm"]} | {s["ssds"]} | {s["gpu_us"]:.2f} | {s["gpu_kept"]} | {s["model_us"]:.2f} | {s["signed_error_pct"]:+.2f}% | {s["gpu_slot_attempts"]/1024:.1f} | {attempts/1024:.1f} |')
    text += ["", "## 교체 대기와 같은 큐의 경합", "",
             "| 실행 | SSD | 64슬롯 모두 점유 중인 교체 탐색 시간 | 선행 주 읽기 미회수 비율 | 선행 있음 / 없음 평균 dequeue (µs) |",
             "|---|---:|---:|---:|---:|"]
    for r in overlap:
        if r["earlier_primary_us"] is not None and r["clear_us"] is not None:
            text.append(f'| {r["arm"]} | {r["ssds"]} | {r["full64_search_pct"]:.2f}% | {r["earlier_primary_pct"]:.1f}% | {r["earlier_primary_us"]:.2f} / {r["clear_us"]:.2f} |')
    text += ["", "점유 비율은 교체 요청 960건의 탐색 시간을 합한 분모에서 64개 물리 슬롯 모두 확보 후 최종 해제 전이었던 시간의 비율이다. 앞선 주 읽기는 같은 큐에서 SQ ticket이 더 작고 현재 poll 반환 때 dequeue 반환 마커에 도달하지 않은 명령이다. 해당 분류는 완료 큐 내부의 정확한 물리적 점유를 직접 읽은 수치와 다를 수 있다. [큐별 분류와 평균 차이 분해](overlap_by_queue.csv) · [도어벨 게시 lane·배치와 보조 읽기별 구간](protocol_groups.csv)"]
    text += ["", "원본 커널 오차 = (GPU-init-Storage-sim / GPU 2 − 1) × 100. 원본과 진단 빌드는 입력과 큐 설정을 일치시켰으며 각각의 PTX와 시간은 별도로 비교한다.", "",
             "## 독립 반복 검증", "",
             "GPU 2의 9회 예열 측정 중 실행 번호 02·04·06·08·10을 분석용으로, 03·05·07·09를 미리 분리한 검증용으로 쓴다. 이 두 집합은 전체 표본을 포함한다. 오차 합은 8개 비중첩 구간의 페이지당 평균에 대해 실측과 모델 간 절댓값 차이를 합한 값이다.", "",
             "| 모델 | SSD | GPU 2 검증 반복 / 페이지 | 구간 절대 오차 합 (µs/fill) | 실측 보유 시간 대비 |",
             "|---|---:|---:|---:|---:|"]
    for s in scores:
        if s["split"]=="heldout":
            text.append(f'| {s["arm"]} | {s["ssds"]} | {s["gpu_repeats"]} / {s["gpu_pages"]:,} | {s["sum_abs_phase_gap_us"]:.2f} | {s["sum_abs_phase_gap_pct"]:.2f}% |')
    if not scores:
        text.append("| 기준 모델 검증 중 | — | — | — | — |")
    from sq_analysis import table as sq_diagnostic, LABELS as sq_labels
    fine=sq_diagnostic()
    if fine:
        text += ["","## SQ 제출 준비와 CQ 발견의 추가 분해", "",
                 "주 4 KiB owner의 ticket 앞뒤와 SQ 엔트리 준비 표시, sq_enqueue 반환 직후를 추가로 기록한 별도 빌드다. 같은 빌드끼리 비교한다. 도어벨은 실제 게시자의 MMIO 쓰기 직전, poll 진입은 주 읽기 owner 기준이다.","",
                 "| SSD | 구간 | GPU 2 페이지 | GPU 2 (µs) | 모델 페이지 | 상세 모델 (µs) |",
                 "|---:|---|---:|---:|---:|---:|"]
        for r in sorted(fine,key=lambda r:(r["ssds"],list(sq_labels).index(r["stage"]))):
            fmt=lambda v: "대기" if v is None else f"{v:.2f}"
            text.append(f'| {r["ssds"]} | {sq_labels[r["stage"]]} | {r["gpu_pages"]:,} | {fmt(r["gpu_mean_us"])} | {r["model_pages"]:,} | {fmt(r["model_mean_us"])} |')
        text += ["", "[별도 진단의 단계별 차이](sq_owner_phases.csv) · [게시와 함수 반환의 겹침](native/sqstage/overlap.csv)"]
    control=csv_rows(DOC/"native/artifact/summary.csv")
    if control:
        target=float(control[0]["kernel_us"])
        text += ["","## 현재 상세 모델의 순차 array 독립 대조","",
                 f"실기기 아티팩트의 Optane 순차 경로를 16,384회 읽기, 512 B × 1,024슬롯으로 축소했다. SSD 하나에 큐 128쌍(깊이 1,024)을 두고 통계 atomic을 켰다. GPU 2의 fresh warmed 3회 CUPTI 중앙값은 {target:.3f} µs다. 원본 CUDA 이벤트 중앙값은 {float(control[0]['event_us']):.3f} µs다. 모델과는 응용 커널 경계로 비교한다. 양쪽에서 256개 주 페이지 읽기와 16,384회 논리 접근을 검사한다.","",
                 "| 상세 모델 | 전체 커널 (µs) | GPU 2 대비 |","|---|---:|---:|"]
        comparisons=[]
        for a in manifest:
            if manifest[a].get("fixture")!="artifact_seq":
                continue
            path=R/"sim"/a/"1/verified.json"
            if path.exists():
                v=json.loads(path.read_text())
                assert v["primary_512b"]==256 and v["scalar_accesses"]==16384
                t=v["kernel_us"]
                comparisons.append(dict(model=a,ssds=1,reads=16384,fills=256,gpu2_us=target,
                                        model_us=t,signed_error_pct=100*(t/target-1)))
                text.append(f"| {a} | {t:.3f} | {100*(t/target-1):+.2f}% |")
            else:
                text.append(f"| {a} | 대기 | 대기 |")
        save_csv("sequential_control.csv",comparisons)
    fixed = csv_rows(DOC/"fixed_doorbell.csv")
    if fixed:
        text += ["","## 같은 GPU 2 제출 시각을 넣은 SSD 서비스 검사","",
                 "각 주·보조 명령의 실측 SQ 도어벨(마커 중점), 컨트롤러, 큐, ticket, 크기를 고정하고 모델의 fetch와 CQ 게시를 다시 계산했다. 표는 실행마다 4 KiB 주 읽기 1,024건의 평균 절대오차를 구한 뒤 보존된 반복의 중앙값을 낸 값이다. 이 검사에서는 GPU가 다음 요청을 준비하는 피드백이 고정된다.","",
                 "| 모델 | SSD | 주 읽기 표본 | fetch MAE (µs) | CQ 게시 MAE (µs) |",
                 "|---|---:|---:|---:|---:|"]
        for a in fixed:
            text.append(f'| {a["arm"]} | {a["ssds"]} | {int(a["primary_observations"]):,} | {float(a["fetch_MAE_us"]):.2f} | {float(a["post_MAE_us"]):.2f} |')
        text += ["", "[실측 도어벨 입력 및 예측](fixed_doorbell_runs.csv) · [모델 자체 이벤트 재생 교차검증](fixed_doorbell_selfcheck.csv)"]
    text += ["", "[공개 BaM 실기기·에뮬레이터·GPU-init-Storage-sim 대조](ARTIFACT.ko.md) · [요청별 구간 분포](phase_summary.csv) · [GPU 2 진단 실행 및 시도 수](native/runs.csv) · [계측을 끈 커널 비교](stock_validation.csv)"]
    write("STATUS.ko.md","\n".join(text))
    if count=={1:9,4:9} and all(("base",n,"model","all","held") in index for n in (1,4)):
        from plot_phases import plot
        finalized=[a for a in arms if a!="base" and all((a,n,"model","all","held") in index for n in (1,4))]
        plot(["gpu2","base",*finalized[:2]])
        if not (DOC/"MEASUREMENTS.ko.md").exists():
            write("MEASUREMENTS.ko.md","\n".join(text))


if __name__=="__main__":
    report()
