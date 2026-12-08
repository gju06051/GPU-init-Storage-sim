"""Compare matched 4 KiB completion milestones in the original 24x run."""
import csv
import statistics
from pathlib import Path
from compare import read, write, measured

DOCS = Path(__file__).resolve().parent
RUN = DOCS.parents[2] / "AccelSim2-GIDS/gids/results" / DOCS.name


def native_completions(sample):
    folder = RUN / "hw" / sample["raw_dir"]
    ring = read(folder / "ring.csv")
    assert len(ring) == int(sample["completed"])
    first = ring[0]
    queue_id = int(first["dev"]) * 16 + int(first["qid"]) - 1
    queue, = [q for q in read(folder / "queue_stats.csv") if int(q["queue"]) == queue_id]
    mask = (1 << 32) - 1
    origin = (int(first["fetch_lo"]) - int(queue["first_fetch_ns"]) + 1) & mask
    posts = sorted((int(r["post_lo"]) - origin) & mask for r in ring if r["nlb"] == "8")
    assert len(posts) == int(sample["primary"])
    assert posts[-1] - posts[0] <= float(sample["first_fetch_last_post_us"]) * 1000 + 1
    return posts


def model_completions(n):
    raw = (RUN / "sim" / str(n) / "nvme.tsv").read_bytes()
    lines = raw[:raw.rfind(b"\n") + 1].decode().splitlines()
    rows = csv.DictReader(lines, delimiter="\t")
    posts = [int(r["post_ps"]) for r in rows if r["nlb"] == "8"]
    if posts != sorted(posts):
        raise ValueError("Trace does not record CQ posts in time order")
    return posts


def milestones():
    rows = read(DOCS / "native/runs.csv")
    out = []
    for n in (1, 4):
        samples = [r for r in rows if int(r["scale"]) == 24 and int(r["ssds"]) == n
                   and r["stage"] == "measured"]
        if len(samples) < 9:
            continue
        kept = [r for r in samples if measured(r)]
        if not kept or any(int(r["ring_omitted"]) for r in kept):
            continue
        native = [native_completions(r) for r in kept]
        model = model_completions(n)
        for k in (128, 256, 512, 1024, 2048, 4096, 6144):
            if len(model) < k:
                continue
            gpu_us = statistics.median((posts[k - 1] - posts[0]) / 1000 for posts in native)
            model_us = (model[k - 1] - model[0]) / 1e6
            out.append(dict(ssds=n, primary_completion=k, native_kept=len(kept),
                            gpu_us=gpu_us, model_us=model_us, error_pct=100 * (model_us / gpu_us - 1)))
    return out


if __name__ == "__main__":
    rows = milestones()
    if rows:
        write(DOCS / "io_milestones.csv", rows)
