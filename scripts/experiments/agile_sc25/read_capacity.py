"""Control experiment for the cache-capacity mechanism in AGILE Figure 10."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
VARIANTS = {"bam": ("bam", 0), "agile_sync": ("agile", 0), "agile_prefetch": ("agile", 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new experiment directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    def measure(case):
        slots, variant = case
        mode, ahead = VARIANTS[variant]
        cfg = {"workload": "page_read", "software_mode": mode, "pages": 8, "passes": 2,
               "cache_pages": slots, "prefetch_pages": ahead}
        name = f"cache{slots}_{variant}"
        path = out / (name + ".json")
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        subprocess.run([sys.executable, ROOT / "scripts/run_simulator.py", "--io-config", path,
                        "--out", out / name], cwd=ROOT, check=True)
        record = json.loads((out / name / "result.json").read_text())
        if record["status"] != "PASS":
            raise ValueError(f"{name} failed verification")
        ctrl, = record["controllers"].values()
        return {"cache_slots": slots, "variant": variant,
                "cycles": record["kernel_cycles"], "reads": int(ctrl["reads"]),
                "bytes": int(ctrl["bytes"]), "peak_inflight": int(ctrl["max_inflight_per_queue"]),
                "passes": record["passes"], "checked_words": record["verified_output"]["checked_words"],
                "binary_sha256": record["binary_sha256"], "runtime_sha256": record["runtime_sha256"],
                "config_sha256": record["effective_config_sha256"]}

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(measure, ((n, v) for n in (1, 2, 4, 8) for v in VARIANTS)))
    baseline = {r["cache_slots"]: r["cycles"] for r in rows if r["variant"] == "bam"}
    for row in rows:
        row["speedup_over_bam"] = baseline[row["cache_slots"]] / row["cycles"]
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
