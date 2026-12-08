#!/usr/bin/env python3
"""Small fail-closed scalar adapter for completed native simulator stdout.

The caller must first establish successful, condition-matched final execution.
This parser neither proves completion nor reads progress snapshots. A missing
key stays missing; it is not an observed zero. More than one occurrence is
ambiguous (for example multiple kernel epochs) and is rejected, not summed.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
import re


METRICS = [
    {
        "id": "native_gpu_occupancy_percent", "key": "gpu_occupancy",
        "unit": "percent", "role": "hardware_candidate", "window": "kernel",
        "population": "sampled native GPU warp slots",
        "definition": "100 times aggregate filled warp slots divided by aggregate theoretical warp slots; not a scheduler-ready-warp ratio.",
    },
    {
        "id": "native_completed_warp_instructions", "key": "gpgpu_n_tot_w_icount",
        "unit": "warp_instructions", "role": "hardware_candidate", "window": "kernel",
        "population": "native shader statistics in the single accepted kernel epoch",
        "definition": "Sum of completed native warp instructions across shaders. The shader-stat counters are cumulative; kernel-window interpretation requires a single-kernel run or external epoch matching.",
    },
    {
        "id": "native_accounted_thread_instructions", "key": "gpgpu_n_tot_thrd_icount",
        "unit": "lane_instructions", "role": "mechanism", "window": "kernel",
        "population": "native shader lane-accounting statistics in the single accepted kernel epoch",
        "definition": "Sum of shader m_num_sim_insn: full warp width per completed warp instruction when lane clock gating is disabled, otherwise active lanes. Not interchangeable with active-lane gpu_sim_insn; cumulative shader scope requires epoch matching.",
    },
    {
        "id": "native_l1d_accesses", "key": "L1D_total_cache_accesses",
        "unit": "cache_accesses", "role": "hardware_candidate", "window": "kernel",
        "population": "native L1D accesses, excluding intercepted GIDS storage operations and L2-only replay children",
        "definition": "Native L1D aggregate accesses across clusters. Use as denominator for its matching misses, not for logical GIDS accesses.",
    },
    {
        "id": "native_l1d_misses", "key": "L1D_total_cache_misses",
        "unit": "cache_accesses", "role": "hardware_candidate", "window": "kernel",
        "population": "native L1D accesses in the accepted cache-stat epoch",
        "definition": "Native L1D misses; matching miss fraction is misses/accesses only when accesses is positive. Native sector/coalescing policy must match the hardware metric.",
    },
    {
        "id": "native_l1d_pending_hits", "key": "L1D_total_cache_pending_hits",
        "unit": "cache_accesses", "role": "mechanism", "window": "kernel",
        "population": "native L1D requests finding a reserved cache line/sector",
        "definition": "Native cache pending-hit accounting (HIT_RESERVED), distinct from a data-ready cache hit and not an MSHR occupancy integral.",
    },
    {
        "id": "native_l1d_reservation_failures", "key": "L1D_total_cache_reservation_fails",
        "unit": "failed_attempts", "role": "mechanism", "window": "kernel",
        "population": "native L1D admission attempts",
        "definition": "Native L1D reservation-failure attempts; one logical request may retry multiple times. Not unique requests, elapsed cycles, or a fraction bounded by one when divided by accesses.",
    },
    {
        "id": "native_icnt_request_packets", "key": "Req_Network_injected_packets_num",
        "unit": "packets", "role": "hardware_candidate", "window": "kernel",
        "population": "actual local request-network injections, including native L2 replay children",
        "definition": "Request-network packet count from LocalInterconnect, not the shader-side icnt_total_pkts_simt_to_mem counter. This is packets, not flits or payload bytes, and excludes sidecar HBM/control/SSD-DMA paths that bypass ICNT.",
    },
    {
        "id": "native_icnt_reply_packets", "key": "Reply_Network_injected_packets_num",
        "unit": "packets", "role": "hardware_candidate", "window": "kernel",
        "population": "actual local reply-network injections, including native replay responses",
        "definition": "Reply-network packet count from LocalInterconnect. The original replay parent's local FIFO delivery is not a second network packet; request/reply counts are not assumed to be equal for arbitrary workloads.",
    },
]

_BY_KEY = {metric["key"]: metric for metric in METRICS}
_LINE = re.compile(r"^\s*(" + "|".join(re.escape(key) for key in _BY_KEY) + r")\s*=\s*(.*?)\s*$")
_INTEGER = re.compile(r"[0-9]+\Z")
_PERCENT = re.compile(r"([+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*%\Z")


def parse_native_scalars(text: str) -> dict[str, int | float]:
    """Return exact native counter keys to values; no inferred zero defaults.

    Known counters must have exactly one occurrence and their source's explicit
    unit syntax. Counts are unsigned integer literals. Occupancy requires `%`
    and remains in percentage units (0..100), rather than silently becoming a
    unit fraction. Non-finite values and unsupported units are rejected.
    """
    if not isinstance(text, str):
        raise TypeError("native stdout must be text")
    result: dict[str, int | float] = {}
    for line in text.splitlines():
        match = _LINE.fullmatch(line)
        if not match:
            continue
        key, raw = match.groups()
        if key in result:
            raise ValueError("duplicate_native_scalar:" + key)
        if _BY_KEY[key]["unit"] == "percent":
            percent = _PERCENT.fullmatch(raw)
            if percent is None:
                raise ValueError("invalid_native_percent:" + key)
            try:
                value = Decimal(percent.group(1))
                if not value.is_finite() or value < 0 or value > 100:
                    raise ValueError("out_of_range_native_percent:" + key)
                numeric = float(value)
            except InvalidOperation as error:
                raise ValueError("invalid_native_percent:" + key) from error
            if not math.isfinite(numeric):
                raise ValueError("nonfinite_native_percent:" + key)
            result[key] = numeric
        else:
            if _INTEGER.fullmatch(raw) is None:
                raise ValueError("invalid_native_count:" + key)
            result[key] = int(raw)
    return result
