"""Replay one of the 28 published calibration fixtures using the normal simulator and BaM binaries."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "AccelSim2-GIDS/gids/scripts"))
import run_uarch_campaign as campaign
from run_simulator import bam_build_profile, run, sha256


def main():
    fixtures = json.loads((HERE / "fixtures.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=sorted({x["program"] for x in fixtures}))
    parser.add_argument("--ssds", type=int, required=True, choices=[1, 4])
    parser.add_argument("--out", type=Path, required=True, help="new directory for this repetition")
    parser.add_argument("--model", choices=["published", "current", "current-copy-visit", "gpu2-copy-service"],
                        default="published", help="published baseline, current GPU 2 profile, legacy copy-visit experiment, or measured GPU 2 copy service")
    parser.add_argument("--inputs", type=Path, default=REPO / campaign.CAMPAIGN["artifacts"]["inputs"])
    args = parser.parse_args()
    fixture = next(x for x in fixtures if x["program"] == args.workload and x["ssds"] == args.ssds)
    if args.model == "published":
        # Preserve this report's simulator and options as the campaign evolves.
        build_label = "bam_a100_gpu2_ref_20261123"
        options = dict(campaign.simulator_options(False))
        options["-gpgpu_nvme_emu_resident_ctas"] = 2
    else:
        profile = campaign.CAMPAIGN["gpu2_emulator"]
        copy_service = args.model == "gpu2-copy-service"
        build_label = (profile["copy_service"] if copy_service else profile)["build_label"]
        options = dict(campaign.simulator_options(True, copy_service))
        if args.model == "current-copy-visit":
            if fixture["env"].get("GPU_UBENCH_SSD_DATA") != "copy":
                parser.error("the copy-service measurement requires the emulator's copy data mode")
            profile = HERE.parent / "bam_array_issue_20261123/copy_service.json"
            options.update(json.loads(profile.read_text())["options"])
    inputs = args.inputs.resolve()
    hashes = json.loads((HERE / "provenance.json").read_text())["matched_input_sha256"]
    for name, digest in hashes.items():
        if sha256(inputs / name) != digest:
            parser.error(f"input hash differs for {inputs / name}")
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=False)

    def expand(value):
        return value.replace("{INPUTS}", str(inputs)).replace("{RUN_DIR}", str(work))

    for op in fixture["prepare"]:
        if "copy" in op:
            shutil.copyfile(expand(op["copy"]), expand(op["to"]))
        elif "zero_file" in op:
            with open(expand(op["zero_file"]), "wb") as f:
                f.truncate(op["bytes"])
        else:
            raise ValueError(op)
    simulator = REPO / "AccelSim2-GIDS/gpu-simulator/build" / build_label / "gpgpu-sim"
    program = [str(REPO / "gpu_emulator/build" / build_label / "simbam" / args.workload)]
    program.extend(expand(arg) for arg in fixture["argv"])
    counters, hoist = bam_build_profile(program)
    if counters != "off":
        parser.error("this calibration requires a BaM build with range statistics disabled")
    if hoist is not None:
        options.setdefault("-gpgpu_ptx_hoist_mem", hoist)
    config = work / "profile.config"
    config.write_text(campaign.a100_config_text(options))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = run(program, work / "sim", build=simulator, config=config,
                 fetch_ns=options["-gpgpu_nvme_fetch_ns"], post_ns=options["-gpgpu_nvme_post_ns"],
                 max_cycles=options["-gpgpu_max_cycle"], ssd_env={k: expand(v) for k, v in fixture["env"].items()})
    print(f"{result['status']} {args.workload} SSD={args.ssds} cycles={result['kernel_cycles']}")
    return int(result["status"] == "FAIL" or len(result["controllers"]) != args.ssds)


if __name__ == "__main__":
    raise SystemExit(main())
