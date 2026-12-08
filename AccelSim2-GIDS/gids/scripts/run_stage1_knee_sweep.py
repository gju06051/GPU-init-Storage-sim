#!/usr/bin/env python3
"""Frozen, explicitly synthetic multi-count one-factor bottleneck sweep.

The original 108-row product campaign and its lock are never edited. This
wrapper materializes independently locked manifests and delegates execution,
exact drain, budgets and provenance to the existing scaling runner.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import run_stage1_ssd_scaling_matrix as scaling

DEFAULT_MANIFEST = scaling.INTEGRATION_ROOT / "calibration/stage1_knee_manifest.json"


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def read_frozen(path: Path) -> dict:
    value = json.loads(path.read_text())
    lock = json.loads(path.with_suffix(".lock.json").read_text())
    if not value.get("frozen") or lock.get("manifest_digest") != digest(value):
        raise ValueError(f"frozen manifest/lock mismatch: {path}")
    return value


def load_inputs(path: Path) -> tuple[dict, dict]:
    extension = read_frozen(path)
    base_path = path.parent / extension["base_manifest"]
    base = read_frozen(base_path)
    if digest(base) != extension["base_manifest_digest"]:
        raise ValueError("knee extension no longer matches its frozen base")
    if extension["evidence_class"] != "synthetic_mechanism_validation_not_product_calibration":
        raise ValueError("knee points must remain explicitly synthetic")
    counts = extension["ssd_counts"]
    if counts != sorted(set(counts)) or len(counts) < 3 or any(n <= 0 or n > 128 for n in counts):
        raise ValueError("need at least three unique increasing SSD counts in [1,128]")
    if extension["per_ssd_miops"] <= 0 or extension["mode"] != "full_cold_storage":
        raise ValueError("invalid fixed service/mode")
    if set(extension["profiles"]) != set(base["gpu_profiles"]):
        raise ValueError("A100 reproduction and H100 exploration must remain separate")
    if len(set(extension["relief_variations"])) != len(extension["relief_variations"]):
        raise ValueError("duplicate relief variations")
    available = {row["id"] for row in base["one_factor_ablations"]}
    if not set(extension["relief_variations"]) <= available:
        raise ValueError("unknown relief variation")
    for profile in base["gpu_profiles"].values():
        profile["gpgpusim_config"] = str(scaling.resolve_relative(base_path, profile["gpgpusim_config"]))
    for source in base.get("source_manifests", []):
        source["path"] = str(scaling.resolve_relative(base_path, source["path"]))
    return extension, base


def derived_manifest(extension: dict, base: dict, count: int) -> dict:
    value = copy.deepcopy(base)
    product = copy.deepcopy(base["ssd_products"][extension["product_template"]])
    product["source"] = "Synthetic fixed per-SSD service; NOT a measured multi-SSD product"
    product["points"] = [{"ssd_count": count,
                          "target_miops": extension["per_ssd_miops"] * count,
                          "provenance": "linear_projection"}]
    value["ssd_products"][extension["synthetic_product"]] = product
    value["representative_crossover_point"] = {
        "product": extension["synthetic_product"], "ssd_count": count,
        "mode": extension["mode"]}
    value["one_factor_ablations"] = [row for row in base["one_factor_ablations"]
                                      if row["id"] in extension["relief_variations"]]
    value["knee_extension"] = {"manifest_digest": digest(extension),
                                "evidence_class": extension["evidence_class"]}
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=scaling.INTEGRATION_ROOT / "results/stage1_knee")
    parser.add_argument("--counts", type=scaling.csv_int_set)
    parser.add_argument("--profiles", type=scaling.csv_set)
    parser.add_argument("--request-scale-divisor", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout", type=int, default=0)
    args = parser.parse_args()
    try:
        extension, base = load_inputs(args.manifest.resolve())
        if args.counts and not args.counts <= set(extension["ssd_counts"]):
            raise ValueError("count selection is outside the frozen extension")
        if args.profiles and not args.profiles <= set(extension["profiles"]):
            raise ValueError("profile selection is outside the frozen extension")
        if args.request_scale_divisor <= 0 or args.timeout < 0:
            raise ValueError("invalid request divisor/timeout")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    out = args.out_dir.resolve()
    manifests = out / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    failures = 0
    index = []
    for count in extension["ssd_counts"]:
        if args.counts and count not in args.counts:
            continue
        manifest = derived_manifest(extension, base, count)
        path = manifests / f"ssd{count}.json"
        payload = json.dumps(manifest, indent=2) + "\n"
        if path.exists() and path.read_text() != payload:
            parser.error(f"refusing to overwrite a different experiment manifest: {path}")
        path.write_text(payload)
        path.with_suffix(".lock.json").write_text(json.dumps({
            "schema_version": 1, "manifest_digest": digest(manifest),
            "parent_manifest_digest": digest(extension)}, indent=2) + "\n")
        command = [sys.executable, str(scaling.SCRIPT_DIR / "run_stage1_ssd_scaling_matrix.py"),
                   "--manifest", str(path), "--campaigns", "one_factor_ablation",
                   "--products", extension["synthetic_product"],
                   "--profiles", ",".join(sorted(args.profiles or set(extension["profiles"]))),
                   "--request-scale-divisor", str(args.request_scale_divisor),
                   "--timeout", str(args.timeout), "--out-dir", str(out / f"ssd{count}")]
        if args.dry_run:
            command.append("--dry-run")
        if args.resume:
            command.append("--resume")
        result = subprocess.run(command, check=False)
        failures += result.returncode != 0
        index.append({"ssd_count": count, "manifest": str(path),
                      "manifest_digest": digest(manifest), "exit": result.returncode,
                      "aggregate": str(out / f"ssd{count}/aggregate_summary.csv")})
        (out / "index.json").write_text(json.dumps({
            "evidence_class": extension["evidence_class"],
            "extension_digest": digest(extension), "dry_run": args.dry_run,
            "request_scale_divisor": args.request_scale_divisor, "groups": index}, indent=2) + "\n")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
