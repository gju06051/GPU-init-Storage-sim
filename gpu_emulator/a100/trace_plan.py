"""The page trace's sampling plan of one run (benchmarks/bam/working_set_20261026.md).

bam_workloads -DBW_PAGE_TRACE records three samples at once, one per page size: 4 KiB pages, 64 KiB and 2 MiB
units (UNITS, log2 pages a unit), each with its own rate R = 2^-bits. A pass may keep `cap` records (8 B each in
GPU memory). The plan:
- a run whose passes fit in BUDGET x cap records traces every reference (bits 0): every page size is then exact;
- otherwise each sample starts at the rate that draws TARGET units (from the 2026-10-28 pilot and the full-trace
  tests: 4 KiB is within 1-3 % from ~8k pages, 64 KiB within 1-2 % from 2k units, 2 MiB within ~5 % from 256);
  over the budget, the densest sample halves (on a tie, the finer one: it has more units to spare); spare budget
  goes to the coarse samples first, which have the fewest units, up to SPARE x TARGET units (more buys little).
- cap: as large as the run's GPU memory leaves (the campaign's peak for that run, RESERVE_MIB spare).
"""
import math

UNITS = (0, 4, 9)
TARGET = (8192, 2048, 256)
SPARE = 4
BUDGET = 0.6  # of the cap: room for the request-count prediction and for how many references the drawn units get
GPU_MIB = 81920  # A100 80 GB
RESERVE_MIB = 4096
CAP_MIN, CAP_MAX = 1 << 24, 1 << 30


def cap_for(peak_mib):
    """The largest power-of-two record buffer the run's GPU memory leaves (peak_mib: its untraced peak)."""
    free = (GPU_MIB - RESERVE_MIB - (peak_mib or 0)) * (1 << 20) // 8
    cap = CAP_MIN
    while cap * 2 <= min(free, CAP_MAX):
        cap *= 2
    return cap


def bits_for(refs, pages, cap):
    """Sampling bits per sample for passes of `refs` requests over `pages` 4 KiB pages (the storage); refs None
    (not known yet): every reference -- an overflowing run is rerun with the device's exact count."""
    budget = BUDGET * cap
    if refs is None or refs <= budget:
        return (0, 0, 0)
    bits = [max(0, int(math.floor(math.log2(max(1, pages >> u) / t)))) for u, t in zip(UNITS, TARGET)]

    def volume(b):
        return refs * sum(2.0 ** -x for x in b)

    while volume(bits) > budget:
        densest = min(bits)
        bits[next(i for i, b in enumerate(bits) if b == densest)] += 1
    for i in reversed(range(len(bits))):  # spare budget: the coarse samples first
        while (bits[i] > 0 and volume([b - (j == i) for j, b in enumerate(bits)]) <= budget
               and (pages >> UNITS[i]) >> (bits[i] - 1) <= SPARE * TARGET[i]):
            bits[i] -= 1
    return tuple(bits)


def volume(refs, bits):
    """Expected records a pass (the samples' union, independent hashes)."""
    return refs * (1 - math.prod(1 - 2.0 ** -b for b in bits))
