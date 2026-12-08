"""Audit diagnostic controller-service and iSLIP runs against their original fixtures."""
import json
from intervals import DEST, OLD, RUN, csvout, read


def total(controllers, name):
    return sum(int(controller[name]) for controller in controllers)


def main():
    hardware = read(DEST.parent / "bam14_warmcal_20261123/gpu_summary.csv")
    trials = []
    for path in sorted((RUN / "control/cross").glob("*/*/*/sim/result.json")):
        variant, ssds, app = path.parts[-5:-2]
        run = json.loads(path.read_text())
        assert run["status"] == "RAN" and run["returncode"] == 0 and not run["errors"], path
        assert run["bam_range_statistics"] == "off"
        controllers = list(run["controllers"].values())
        assert len(controllers) == int(ssds)
        reads, writes, count, size = (total(controllers, k) for k in ("reads", "writes", "completed", "bytes"))
        assert reads + writes == count
        mode = run["ssd_environment"]["GPU_UBENCH_SSD_DATA"]
        check = "controller drain; application vector not exported"
        if app == "iodepth-block":
            assert reads == 8192 and writes == 0 and size == 8192 * 4096
            check = "8192 original raw 4 KiB reads"
        if app == "array":
            assert writes == 0 and size == 256 * 4096 + (count - 256) * 512
            check = "256 full pages plus secondary 512 B reads"
        if app == "readwrite":
            source = path.parents[1] / "rw_pattern_32k.bin"
            assert source.stat().st_size == 32768
            assert source.read_bytes() == source.with_suffix(".bin.nvme").read_bytes()
            check = "32768 read-back bytes"
        old = json.loads((OLD / "production" / ssds / app / "sim/result.json").read_text())
        ref = next(r for r in hardware if (r["partition"], r["ssds"], r["program"]) == ("validation", ssds, app))
        gpu_us = float(ref["filtered_median_us"])
        previous_us = old["kernel_cycles"] / 1410
        us = run["kernel_cycles"] / 1410
        trials.append(dict(
            workload=app, ssds=ssds, variant=variant, fixture_data_mode=mode,
            scope="pattern negative control" if variant == "copy_visit" and mode == "pattern" else "diagnostic",
            gpu_us=gpu_us, gpu_retained=ref["kept"], previous_us=previous_us, diagnostic_us=us,
            signed_error_pct=100 * (us / gpu_us - 1), commands=count, transferred_bytes=size, check=check,
        ))
    assert len(trials) == 12
    csvout(DEST / "cross_controls.csv", trials)


if __name__ == "__main__":
    main()
