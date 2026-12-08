"""Join only the matched SQ-owner diagnostic builds; all times are page means."""
from collections import defaultdict
from statistics import mean
from analyze import DOC, R, csv_rows, save_csv

LABELS={
    "slot_to_ticket_pre":"슬롯 확보 → SQ ticket atomic 직전",
    "ticket_operation":"SQ ticket atomic → 반환값 사용 가능",
    "ticket_to_ready":"ticket 반환 → SQ 엔트리 준비 표시",
    "ready_to_db_pre":"SQ 엔트리 준비 → 실제 도어벨 직전",
    "slot_to_db_pre":"슬롯 확보 → 실제 도어벨 직전",
    "post_to_poll_start":"CQ 게시 후 owner가 poll에 진입하기 전",
    "post_and_enter_to_poll_return":"CQ 게시·poll 진입 모두 끝남 → poll 반환",
    "post_to_poll_total":"CQ 게시 → poll 반환",
}


def table():
    cases=defaultdict(lambda:defaultdict(list))
    for p in csv_rows(DOC/"native/sqstage/owners.csv.gz"):
        if p["kept"]=="1" and p["stage"]=="measured":
            for k in LABELS:
                cases[int(p["ssds"]),k]["gpu2"].append(float(p[k])/1000)
    for n in (1,4):
        folder=R/"sim/sqstages"/str(n)
        if not (folder/"verified.json").exists():
            continue
        for p in csv_rows(folder/"pages.csv"):
            for k in LABELS:
                cases[n,k]["base"].append(float(p[k])/1000)
    output=[]
    for (n,k),entries in cases.items():
        gpu=entries["gpu2"];model=entries["base"]
        g=mean(gpu) if gpu else None; m=mean(model) if model else None
        output.append(dict(ssds=n,stage=k,gpu_pages=len(gpu),gpu_mean_us=g,model_pages=len(model),
                           model_mean_us=m,delta_gpu_minus_model_us=g-m if g is not None and m is not None else None))
    save_csv("sq_owner_phases.csv",output)
    return output
