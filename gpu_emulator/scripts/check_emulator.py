#!/usr/bin/env python3
"""GPU correctness checks: isolated SSD data/save files and invalid commands.

    make build/emu_validate
    python3 scripts/check_emulator.py --gpu 0

Invalid command probes deliberately fault their own CUDA context. They must
exit promptly with the expected diagnostic; a timeout is a failed test.
"""
import argparse
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ubench import ROOT, runio


def outcome(result, test, prefix):
    if result["timed_out"]:
        return False
    if test != "isolation":
        code = {"opcode": 1, "nsid": 2, "lba": 3, "prp": 5, "prp2": 6}.get(test)
        marker = f"unsupported request error={code} " if code else "invalid PRP list entry"
        return result["rc"] != 0 and marker in result["stdout"] + result["stderr"]
    records = runio.program_records(result["stdout"])
    if result["rc"] or len(records) != 1 or records[0].get("bad_words") != 0:
        return False
    e = records[0]["emu"]
    if e["n_devices"] != 2 or e["completed"] != 5 or e["inflight_at_stop"] or e["image_scope"] != "per_device":
        return False
    for device, value in enumerate((0xaaaaaaaa, 0xbbbbbbbb)):
        path = Path(f"{prefix}.d{device}.r0")
        expected = struct.pack("<Q", value) * 64 + bytes(65536 - 512)
        if not path.exists() or path.read_bytes() != expected:
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runio.add_common_args(ap, label="emulator_check", timeout=30)
    ap.add_argument("--build", default="build")
    args = ap.parse_args()
    build = os.path.abspath(os.path.join(ROOT, args.build))
    binary = os.path.join(build, "emu_validate")
    if not args.dry_run and not os.path.isfile(binary):
        ap.error("build the probe first: make build/emu_validate")
    s = runio.Session(args, script="check_emulator.py", label="emulator_check", binaries=[binary], build=build)
    cases = [("isolation", "gpu"), ("isolation", "host")] + [
        (t, "gpu") for t in ("opcode", "lba", "nsid", "prp", "prp2", "list")]
    try:
        for rep in range(args.repeat):
            for test, backing in cases:
                name = f"{test}_{backing}_{rep}"
                prefix = s.rd.file(name)
                r = s.run(name, [binary, f"--test={test}", f"--backing={backing}", f"--save={prefix}"],
                          timeout=args.timeout)
                if r is None:
                    continue
                Path(prefix + ".log").write_text(r["stdout"] + r["stderr"])
                ok = outcome(r, test, prefix)
                s.done(r, ok=ok, note="expected rejection" if ok and test != "isolation" else test)
                print(f"{'PASS' if ok else 'FAIL'} {name}", flush=True)
    finally:
        code = s.finish()
    return code


if __name__ == "__main__":
    sys.exit(main())
