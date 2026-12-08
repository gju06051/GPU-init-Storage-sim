"""Score the same array inputs against post-scratch A100 GPU 2 runs."""
from pathlib import Path
import json
import hashlib
import re
import sys
from lifetimes import DEST, CURRENT, PREVIOUS, rows, write

sys.path.insert(0, str(DEST.parent / "bam_array_issue_20261123/simulator"))
from slot_retry_reasons import simulator_counts


def model_row(arm, n, cap, folder):
    rec = json.loads((folder / "result.json").read_text())
    assert (
        rec["status"] == "RAN"
        and rec["bam_range_statistics"] == "off"
        and len(rec["controllers"]) == n
        and not rec["errors"]
    )
    reqs = list(rec["controllers"].values())
    count = sum(int(q["completed"]) for q in reqs)
    assert count == sum(int(q["reads"]) for q in reqs)
    assert sum(int(q["bytes"]) for q in reqs) == 256 * 4096 + (count - 256) * 512
    return dict(
        arm=arm,
        ssds=n,
        slots=cap,
        cycles=rec["kernel_cycles"],
        attempts=simulator_counts(folder)["slot_attempts"]
        if cap == 64
        else ticket_count(folder),
        primary=256,
        secondary=count - 256,
    )


def ticket_count(folder):
    ptx = folder / "array.1.sm_90.ptx"
    assert (
        hashlib.sha256(ptx.read_bytes()).hexdigest()
        == "ebd900a7feeb3f12a5b9ec5bc0c5842b461af1fbb6835d66af52c25e8d859b0b"
    )
    return int(
        re.search(
            r"^array\.1\.sm_90\.ptx 4309 : (\d+)",
            (folder / "gpgpu_inst_stats.txt").read_text(),
            re.M,
        )[1]
    )


def main():
    hw = rows(CURRENT / "hw/summary.csv")
    pr = []
    models = []
    for n in (1, 4):
        for cap, folder in [
            (64, PREVIOUS / f"control/normal/current/{n}/array/sim"),
            (128, CURRENT / f"control/normal/{n}-128/sim"),
            (256, PREVIOUS / f"control/active_all_slots/{n}/sim"),
        ]:
            models.append(model_row("current", n, cap, folder))
        for cap in (64, 128, 256):
            folder = CURRENT / f"control/l2_atomic_load/{n}-{cap}/sim"
            if (folder / "result.json").is_file():
                models.append(model_row("l2_atomic_load_1.5", n, cap, folder))
    for p in sorted(CURRENT.glob("sim/*/*/*/record.json")):
        z = json.loads(p.read_text())
        assert z["primary"] == 256
        models.append(
            dict(
                arm=z["variant"],
                ssds=int(z["ssds"]),
                slots=int(z["slots"]),
                cycles=z["cycles"],
                attempts=z["slot_attempts"],
                primary=z["primary"],
                secondary=z["aux"],
            )
        )
    for m in models:
        h = next(
            (
                v
                for v in hw
                if v["arm"] == "stock"
                and int(v["ssds"]) == m["ssds"]
                and int(v["slots"]) == m["slots"]
            ),
            None,
        )
        if h is None:
            continue
        sim = m["cycles"] / 1410
        ref = float(h["kernel_us"])
        count = float(h["slot_attempts"])
        pr.append(
            dict(
                **m,
                sim_us=sim,
                hw_us=ref,
                hw_repetitions=h["kept"],
                hw_slot_attempts=count,
                error_pct=100 * (sim / ref - 1),
                attempt_error_pct=100 * (m["attempts"] / count - 1),
            )
        )
    write(DEST / "array_errors.csv", pr)
    result = []
    for n in (1, 4):
        for cap in (64, 256):
            for arm in ("stock", "count", "times"):
                h = next(
                    (
                        v
                        for v in hw
                        if v["arm"] == arm
                        and int(v["ssds"]) == n
                        and int(v["slots"]) == cap
                    ),
                    None,
                )
                if h is not None:
                    result.append(
                        dict(
                            platform="GPU2",
                            variant=arm,
                            ssds=n,
                            slots=cap,
                            kept=h["kept"],
                            kernel_us=h["kernel_us"],
                            attempts=h["slot_attempts"],
                            failed=h["failed"],
                            locked=h.get("slot_locked", ""),
                            free_cas=h.get("free_cas_failed", ""),
                            assigned_cas=h.get("assigned_cas_failed", ""),
                            busy_and_ref=h.get("busy_and_refs", ""),
                            only_ref=h.get("refs_only", ""),
                            only_busy=h.get("busy_only", ""),
                            both_or_ref="",
                            late_busy=h.get("lost_busy_claim", ""),
                            late_ref=h.get("ref_after_claim", ""),
                        )
                    )
                if arm == "stock":
                    m = next(
                        x
                        for x in models
                        if x["arm"] == "current"
                        and x["ssds"] == n
                        and x["slots"] == cap
                    )
                    q = (
                        {}
                        if cap != 64
                        else simulator_counts(
                            PREVIOUS / f"control/normal/current/{n}/array/sim"
                        )
                    )
                    result.append(
                        dict(
                            platform="GPU-init-Storage-sim",
                            variant=arm,
                            ssds=n,
                            slots=cap,
                            kept=1,
                            kernel_us=m["cycles"] / 1410,
                            attempts=m["attempts"],
                            failed=m["attempts"] - 256,
                            locked=q.get("initial_slot_locked"),
                            free_cas=q.get("free_slot_cas_failed"),
                            assigned_cas=q.get("unlocked_slot_cas_failed"),
                            busy_and_ref="",
                            only_ref="",
                            only_busy="",
                            both_or_ref=q.get("victim_initial_busy_or_referenced"),
                            late_busy=q.get("victim_became_busy_before_claim"),
                            late_ref=q.get("victim_gained_reference_before_claim"),
                        )
                    )
                else:
                    folder = CURRENT / f"control/{arm}/{n}-{cap}/sim"
                    if not (folder / "slot_reasons.csv").exists():
                        continue
                    rs = rows(folder / "slot_reasons.csv")
                    z = json.loads((folder / "result.json").read_text())
                    assert len(rs) == 256 and z["status"] == "RAN"

                    def count(k):
                        return sum(int(r[k]) for r in rs)

                    tries = count("attempts")
                    both = count("has_both")
                    failed = (
                        count("locked")
                        + count("free_cas_failed")
                        + count("assigned_cas_failed")
                        + count("has_ref")
                        + count("has_busy")
                        - both
                        + count("lost_busy_claim")
                        + count("ref_after_claim")
                    )
                    assert (
                        tries
                        == failed + len(rs)
                        == int(rows(folder / "slot_ticket.csv")[0]["attempts"])
                    )
                    result.append(
                        dict(
                            platform="GPU-init-Storage-sim",
                            variant=arm,
                            ssds=n,
                            slots=cap,
                            kept=1,
                            kernel_us=z["kernel_cycles"] / 1410,
                            attempts=tries,
                            failed=failed,
                            locked=count("locked"),
                            free_cas=count("free_cas_failed"),
                            assigned_cas=count("assigned_cas_failed"),
                            busy_and_ref=both,
                            only_ref=count("has_ref") - both,
                            only_busy=count("has_busy") - both,
                            both_or_ref="",
                            late_busy=count("lost_busy_claim"),
                            late_ref=count("ref_after_claim"),
                        )
                    )
    write(DEST / "matched_counters.csv", result)


if __name__ == "__main__":
    main()
