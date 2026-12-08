"""Partition the SQE-ready to publisher-before-doorbell interval in observed batches."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parent
DOC = OUT.parent
RAW = DOC.parents[2] / "AccelSim2-GIDS/gids/results" / DOC.name
PARTS = ("prior_batch", "earlier_ticket", "later_ticket", "all_ready_to_doorbell")


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return list(csv.DictReader(stream))


def partition(source, n, rep, pages, batches):
    order = defaultdict(list)
    for row in batches:
        order[int(row["sq_db"])].append(row)
    lookup = {}
    for db, events in order.items():
        last_pre, last_tail = 0, 0
        for event in sorted(events, key=lambda v: int(v["tail_begin"])):
            first, stop = int(event["tail_begin"]), int(event["tail_end"])
            current_pre = int(event["pre_ns"])
            assert first == last_tail and first < stop and last_pre <= current_pre
            lookup[db, first] = stop, last_pre, current_pre
            last_tail, last_pre = stop, current_pre

    marked = {(int(r["sq_db"]), int(r["ticket"])): int(r["sqe_ready"]) for r in pages}
    assert len(marked) == len(pages) == 1024
    result = []
    for row in pages:
        db, ticket, first = (int(row[k]) for k in ("sq_db", "ticket", "pub_tail_begin"))
        stop, previous_pre, current_pre = lookup[db, first]
        assert stop == int(row["pub_tail_end"]) and current_pre == int(row["pub_pre"])
        assert first <= ticket < stop
        ready = marked[db, ticket]
        size = stop - first
        part = dict(source=source, ssds=n, rep=rep, batch_size=size, total=current_pre-ready,
                    self_publisher=row["owner_tid"]==row["publisher_tid"])
        result.append(part)
        if any((db, seq) not in marked for seq in range(first, stop)):
            continue
        prefix_ready = max(marked[db, seq] for seq in range(first, ticket+1))
        full_ready = max(marked[db, seq] for seq in range(first, stop))
        # An earlier recorded publication can overlap readiness of this batch.
        # Count that interval first so all four observed intervals are disjoint.
        prior = max(ready, previous_pre)
        prefix = max(prior, prefix_ready)
        complete = max(prefix, full_ready)
        assert ready <= prior <= prefix <= complete <= current_pre
        part.update(prior_batch=prior-ready, earlier_ticket=prefix-prior,
                    later_ticket=complete-prefix, all_ready_to_doorbell=current_pre-complete)
        assert sum(part[k] for k in PARTS) == part["total"]
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        measured = PARTS[0] in row
        views = ["all_commands", "all_primary_batches" if measured else "batch_contains_aux"]
        if measured:
            views.append("single_primary" if row["batch_size"] == 1 else "multi_primary")
        for rep in (row["rep"], "pooled"):
            for view in views:
                groups[row["source"], row["ssds"], rep, view].append(row)
    output = []
    for (source,n,rep,view), cases in groups.items():
        record = dict(source=source, ssds=n, rep=rep, cohort=view, primary_owners=len(cases),self_published=sum(r["self_publisher"] for r in cases),
                      ready_to_db_mean_us=mean(r["total"] for r in cases)/1000)
        all_measured = all(PARTS[0] in r for r in cases)
        for k in PARTS:
            record[k+"_mean_us"] = mean(r[k] for r in cases)/1000 if all_measured else None
        record["all_ready_to_doorbell_p50_us"] = median(r[PARTS[-1]] for r in cases)/1000 if all_measured else None
        output.append(record)
    return output


def main():
    native = defaultdict(list)
    for row in read(DOC/"native/sqstage/owners.csv.gz"):
        if row["kept"]=="1" and row["stage"]=="measured":
            native[int(row["ssds"]),int(row["rep"])].append(row)
    data = []
    for (n,rep), pages in native.items():
        batches = read(RAW/"hw/sqstage/runs/4"/str(n)/f"{rep:02d}"/"slot_publish.csv")
        data.extend(partition("gpu2",n,rep,pages,batches))
    for n in (1,4):
        cell = RAW/"sim/sqstages"/str(n)
        if (cell/"verified.json").exists():
            assert json.loads((cell/"verified.json").read_text())["sq_owner_stage_coverage"]==1024
            data.extend(partition("model",n,0,read(cell/"pages.csv"),read(cell/"slot_publish.csv")))
    rows=summarize(data)
    destination=OUT/'sq_batch_readiness.csv'
    staged=destination.with_suffix('.tmp')
    with staged.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(destination)


if __name__=="__main__":
    main()
