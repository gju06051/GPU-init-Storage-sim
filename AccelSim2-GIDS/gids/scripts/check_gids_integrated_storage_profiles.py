#!/usr/bin/env python3
"""Validate measured SSD latency selection for integrated GIDS scenarios."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from run_bam_swarmio_benchmark_matrix import (
    INTEGRATED_SYSTEM_PROFILES,
    resolve_integrated_storage_latency,
    scenario_map,
)


SCRIPT_DIR = Path(__file__).resolve().parent
MATRIX = SCRIPT_DIR / "run_bam_swarmio_benchmark_matrix.py"
BREAKDOWN = SCRIPT_DIR / "run_gids_bam_breakdown_matrix.py"
CONFIG_DIR = SCRIPT_DIR.parent / "configs" / "accelsim" / "canonical"
CONFIG_ROOT = SCRIPT_DIR.parent / "configs" / "accelsim"
CONFIG_MATRIX_DOC = SCRIPT_DIR.parent / "configs" / "CONFIG_MATRIX.md"

PER_DEVICE_ENVIRONMENT = (
    "GIDS_STORAGE_BACKEND_MODEL",
    "GIDS_STORAGE_DEVICE_MODEL",
    "GIDS_ACTIVE_SSDS",
    "GIDS_QUEUE_PAIRS_PER_SSD",
    "GIDS_STORAGE_CONTROLLERS_PER_SSD",
    "GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH",
    "GIDS_STORAGE_QUEUE_DEPTH",
    "GIDS_STORAGE_TARGET_MIOPS",
    "GIDS_STORAGE_TARGET_PARTITIONS",
    "GIDS_STORAGE_READ_TARGET_MIOPS",
    "GIDS_STORAGE_WRITE_TARGET_MIOPS",
    "GIDS_STORAGE_READ_MIOPS_PER_SSD",
    "GIDS_STORAGE_WRITE_MIOPS_PER_SSD",
    "GIDS_STORAGE_READ_BANDWIDTH_GBPS",
    "GIDS_STORAGE_WRITE_BANDWIDTH_GBPS",
    "GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD",
    "GIDS_STORAGE_WRITE_BANDWIDTH_GBPS_PER_SSD",
    "GIDS_STORAGE_READ_LATENCY",
    "GIDS_STORAGE_WRITE_LATENCY",
    "GIDS_STORAGE_LATENCY",
    "GIDS_STORAGE_READ_JITTER_CYCLES",
    "GIDS_STORAGE_WRITE_JITTER_CYCLES",
    "GIDS_STORAGE_JITTER_CYCLES",
    "GIDS_STORAGE_READ_TAIL_EXTRA_CYCLES",
    "GIDS_STORAGE_WRITE_TAIL_EXTRA_CYCLES",
    "GIDS_STORAGE_TAIL_EXTRA_CYCLES",
    "GIDS_STORAGE_READ_TAIL_PPM",
    "GIDS_STORAGE_WRITE_TAIL_PPM",
    "GIDS_STORAGE_TAIL_PPM",
    "GIDS_STORAGE_TAIL_SEED",
)

EXPECTED = {
    ("bam_a100_gen4", "optane_11us"): 15_510,
    ("bam_a100_gen4", "samsung_324us"): 456_840,
    ("h100_gen5_exploration", "optane_11us"): 21_780,
    ("h100_gen5_exploration", "samsung_324us"): 641_520,
}


def run(*args: str) -> str:
    proc = subprocess.run(
        [sys.executable, *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return proc.stdout


def require(text: str, expected: str, context: str) -> None:
    if expected not in text:
        raise AssertionError(f"{context}: missing {expected!r}\n{text}")


def main() -> int:
    for (system_name, ssd_name), cycles in EXPECTED.items():
        actual, provenance = resolve_integrated_storage_latency(
            system_name, ssd_name, 0
        )
        assert actual == cycles, (system_name, ssd_name, actual, cycles)
        assert provenance == "measured_profile"

    assert set(INTEGRATED_SYSTEM_PROFILES) == {
        "bam_a100_gen4",
        "h100_gen5_exploration",
    }
    for matrix_profile in ("smoke", "persistent", "saturation", "iodepth", "full"):
        for scenario in scenario_map(matrix_profile).values():
            assert scenario.storage_latency_cycles == 21_780
            assert scenario.storage_latency_cycles != 20

    # Both full-GPU profiles expose 160 L2 subpartitions. Plain IPoly rounds
    # that to an unsupported 256-way hash and aborts on the first allocation;
    # the non-power-of-two geometry must use AccelSim's IPoly-Modulo path.
    for config_path in (
        CONFIG_DIR / "a100_hbm2e_full_40ch.gpgpusim.config",
        CONFIG_DIR / "h100_sxm_hbm3sid_full_80ch.gpgpusim.config",
        CONFIG_ROOT / "a100_5stack_hbm2e.config",
        CONFIG_ROOT / "h100_sxm_hbm3_80ch.config",
    ):
        config_text = config_path.read_text(encoding="utf-8")
        require(
            config_text,
            "-gpgpu_memory_partition_indexing 6",
            f"{config_path.name} non-power-of-two partition hashing",
        )
        require(
            config_text,
            "5-way modulo offsets",
            f"{config_path.name} modulo-factor documentation",
        )
        require(
            config_text,
            "32 hashed groups",
            f"{config_path.name} power-of-two-factor documentation",
        )
        assert "5 groups of 32" not in config_text
        assert "five supported 32-way hash groups" not in config_text

    config_doc = CONFIG_MATRIX_DOC.read_text(encoding="utf-8")
    for env_name in PER_DEVICE_ENVIRONMENT:
        require(config_doc, env_name, "per-device SSD configuration documentation")
    for profile_name in (
        "bam_a100_gen4",
        "bam_a100_pcie4",
        "h100_gen5_exploration",
        "h100_pcie5",
    ):
        require(config_doc, profile_name, "A100/H100 profile separation")

    for script_path in (MATRIX, BREAKDOWN):
        source = script_path.read_text(encoding="utf-8")
        assert re.search(r"storage_latency_cycles\s*=\s*20(?!\d)", source) is None
        assert re.search(r"default\s*=\s*20(?!\d)", source) is None

    synthetic, provenance = resolve_integrated_storage_latency(
        "h100_gen5_exploration", "optane_11us", 20
    )
    assert synthetic == 20
    assert provenance == "explicit_synthetic_override"

    with tempfile.TemporaryDirectory(prefix="gids-storage-profile-") as temp:
        temp_path = Path(temp)
        h100 = run(
            str(MATRIX),
            "--profile",
            "smoke",
            "--scenarios",
            "bam_direct_block_512b_q128_smoke",
            "--dry-run",
            "--out-dir",
            str(temp_path / "h100"),
        )
        require(h100, "--latencies 21780", "H100/Optane matrix command")
        require(
            h100,
            "h100_sxm_hbm3sid_full_80ch.gpgpusim.config",
            "H100 canonical config",
        )
        require(
            h100,
            "--gids-dram-cache-native-req-bytes 64",
            "calibrated HBM chunk default",
        )
        require(
            h100,
            "--gids-pcie-fabric-bytes-per-cycle 32",
            "H100/Gen5 PCIe profile",
        )

        a100_samsung = run(
            str(MATRIX),
            "--profile",
            "full",
            "--scenarios",
            "bam_block_512b_q128_full",
            "--system-profile",
            "bam_a100_gen4",
            "--ssd-latency-profile",
            "samsung_324us",
            "--dry-run",
            "--out-dir",
            str(temp_path / "a100-samsung"),
        )
        require(
            a100_samsung,
            "--latencies 456840",
            "A100/Samsung matrix command",
        )
        require(
            a100_samsung,
            "a100_hbm2e_full_40ch.gpgpusim.config",
            "A100 canonical config",
        )
        require(
            a100_samsung,
            "--gids-pcie-fabric-bytes-per-cycle 18",
            "A100/Gen4 PCIe profile",
        )

        explicit_synthetic = run(
            str(MATRIX),
            "--profile",
            "smoke",
            "--scenarios",
            "bam_direct_block_512b_q128_smoke",
            "--storage-latency-cycles",
            "20",
            "--dry-run",
            "--out-dir",
            str(temp_path / "synthetic"),
        )
        require(
            explicit_synthetic,
            "20 cycles (explicit_synthetic_override)",
            "synthetic provenance",
        )
        require(
            explicit_synthetic,
            "--latencies 20",
            "synthetic matrix command",
        )

        legacy_record = run(
            str(MATRIX),
            "--profile",
            "smoke",
            "--scenarios",
            "bam_direct_block_512b_q128_smoke",
            "--gids-dram-cache-native-req-bytes",
            "record",
            "--dry-run",
            "--out-dir",
            str(temp_path / "legacy-record"),
        )
        require(
            legacy_record,
            "record (legacy_synthetic_record_granularity)",
            "legacy record-granularity provenance",
        )
        require(
            legacy_record,
            "--gids-dram-cache-native-req-bytes 512",
            "legacy record-granularity command",
        )

        a100_breakdown = run(
            str(BREAKDOWN),
            "--dry-run",
            "--out-dir",
            str(temp_path / "breakdown-a100"),
        )
        require(
            a100_breakdown,
            "--latencies 15510",
            "A100/Optane breakdown command",
        )
        require(
            a100_breakdown,
            "a100_hbm2e_1stack_8ch.gpgpusim.config",
            "A100 one-stack breakdown config",
        )
        require(
            a100_breakdown,
            "--gids-dram-cache-native-req-bytes 64",
            "breakdown calibrated HBM chunk default",
        )
        require(
            a100_breakdown,
            "--gids-pcie-fabric-bytes-per-cycle 18",
            "breakdown A100/Gen4 PCIe profile",
        )

        h100_breakdown = run(
            str(BREAKDOWN),
            "--system-profile",
            "h100_gen5_exploration",
            "--ssd-latency-profile",
            "samsung_324us",
            "--dry-run",
            "--out-dir",
            str(temp_path / "breakdown-h100"),
        )
        require(
            h100_breakdown,
            "--latencies 641520",
            "H100/Samsung breakdown command",
        )
        require(
            h100_breakdown,
            "h100_sxm_hbm3sid_1stack_16ch.gpgpusim.config",
            "H100 one-stack breakdown config",
        )
        require(
            h100_breakdown,
            "--gids-pcie-fabric-bytes-per-cycle 32",
            "breakdown H100/Gen5 PCIe profile",
        )

    print("integrated GIDS storage profiles: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
