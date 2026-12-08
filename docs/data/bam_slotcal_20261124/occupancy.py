"""Wall-clock intervals with at least one emulator command between fetch and CQ post."""
import statistics
import sys
from lifetimes import CURRENT, DEST, rows, write

sys.path.insert(0, str(DEST.parent / "bam_array_issue_20261123"))
from intervals import describe, hardware, model


def main():
    metrics = [
        "span_us",
        "zero_inflight_us",
        "any_inflight_us",
        "mean_residence_us",
        "queues",
        "commands",
        "primary_reads_issued_by_odd_smid",
    ]
    output = []
    for n in (1, 4):
        for cap in (64, 128, 256):
            cohort = next(
                r
                for r in rows(CURRENT / "hw/summary.csv")
                if (r["arm"], int(r["ssds"]), int(r["slots"])) == ("stock", n, cap)
            )
            samples = []
            for rep in map(int, cohort["keep"].split("|")):
                raw = CURRENT / f"hw/runs/{cap}/{n}/stock/{rep:02}/ring.csv"
                sample = describe(hardware(raw))
                assert sample["primary_4KiB"] == sample["unique_primary_pages"] == 256
                samples.append(sample)
            output.append(
                dict(
                    platform="GPU2",
                    ssds=n,
                    slots=cap,
                    retained=len(samples),
                    kernel_us=cohort["kernel_us"],
                    **{k: statistics.median(r[k] for r in samples) for k in metrics},
                )
            )
        path = CURRENT / f"control/passive/stock/{n}/nvme.tsv"
        s = describe(model(path))
        ref = next(
            r
            for r in rows(DEST / "array_errors.csv")
            if r["arm"] == "current" and int(r["ssds"]) == n and int(r["slots"]) == 64
        )
        assert s["commands"] == int(ref["primary"]) + int(ref["secondary"])
        output.append(
            dict(
                platform="GPU-init-Storage-sim",
                ssds=n,
                slots=64,
                retained=1,
                kernel_us=ref["sim_us"],
                **{k: s[k] for k in metrics},
            )
        )
    write(DEST / "command_occupancy.csv", output)


if __name__ == "__main__":
    main()
