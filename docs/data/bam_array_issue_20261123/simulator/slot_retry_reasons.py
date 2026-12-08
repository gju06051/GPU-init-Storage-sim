"""Reconstruct exclusive find_slot outcomes from existing random-array PTX lane counts.

PTX line numbers below refer to the checked production binary. All counters used
for differences are unpredicated instructions in a single branch arm. A
predicated branch's instruction count alone does not say how many lanes took it.
"""
import csv
import hashlib
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[3] / "AccelSim2-GIDS/gids/results"
PTX_NAME = "array.1.sm_90.ptx"
PTX_SHA256 = "ebd900a7feeb3f12a5b9ec5bc0c5842b461af1fbb6835d66af52c25e8d859b0b"


def simulator_counts(folder):
    ptx = (folder / PTX_NAME).read_bytes()
    assert hashlib.sha256(ptx).hexdigest() == PTX_SHA256, "Re-map the control flow for this PTX"
    counts = {int(line): int(count) for line, count in re.findall(
        rf"^{re.escape(PTX_NAME)} (\d+) : (\d+) ", (folder / "gpgpu_inst_stats.txt").read_text(), re.M)}
    # Slot ticket, initial lock load and common end of the attempt.
    attempts = counts[4309]
    assert attempts == counts[4331] == counts[5713]
    free_cas, unlocked_cas = counts[4343], counts[4369]
    free_success, victim_checked = counts[4355], counts[4388]
    # 4390-4392 combines BUSY (0x40000000) and reference count (0x1fffffff).
    # Only if both were zero does 4400 fetch_or BUSY. 4407 is executed when
    # the returned BUSY bit was clear. 4417 releases BUSY if a reference raced.
    claim, prior_busy_clear = counts[4400], counts[4407]
    replaced = counts[5689]
    assert prior_busy_clear - replaced == counts.get(4417, 0)
    assert replaced == counts[4422] == counts[5701]
    assert victim_checked == counts[5709]  # release every acquired victim slot
    assert free_success + replaced == counts[5717] == 256  # actual loop exits
    outcomes = {
        "initial_slot_locked": attempts - free_cas - unlocked_cas,
        "free_slot_cas_failed": free_cas - free_success,
        "unlocked_slot_cas_failed": unlocked_cas - victim_checked,
        "victim_initial_busy_or_referenced": victim_checked - claim,
        "victim_became_busy_before_claim": claim - prior_busy_clear,
        "victim_gained_reference_before_claim": prior_busy_clear - replaced,
        "success_free_slot": free_success,
        "success_replaced_victim": replaced,
    }
    assert all(v >= 0 for v in outcomes.values()) and sum(outcomes.values()) == attempts
    return {"slot_attempts": attempts, **outcomes}


def main():
    with (HERE.parent / "native/native_trace_runs.csv").open() as file:
        native = list(csv.DictReader(file))
    rows = []
    for n in (1, 4):
        historical = RESULTS / f"bam14_warmcal_20261123/sim/emu_resident_only/{n}/array"
        current = RESULTS / f"bam_array_issue_20261123/control/normal/current/{n}/array/sim"
        for arm, folder in (("previous_model", historical), ("active_model", current)):
            rows.append(dict(ssds=n, arm=arm, retained_runs=1, statistic="count", **simulator_counts(folder)))
        # The unmodified application exposes the aggregate page-ticket count
        # through a post-run snapshot. Its branch outcomes were never recorded.
        retained = [int(r["slot_attempts"]) for r in native if r["case"] == "array" and
                    r["arm"] == "ring" and int(r["nssd"]) == n and
                    int(r["rep"]) >= 2 and r["retained"] == "1"]
        rows.append(dict(ssds=n, arm="GPU2_ring", retained_runs=len(retained),
                         statistic="median_of_run_counts", slot_attempts=median(retained)))
    with (HERE / "slot_retry_reasons.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
