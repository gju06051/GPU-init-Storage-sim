"""Validate every native returned ticket and same-address pair of active warp lanes."""
from collections import defaultdict, Counter
from pathlib import Path
import csv, gzip, struct, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    agg = defaultdict(Counter)
    steps = defaultdict(Counter)
    examples = []
    ordered = []
    sf = struct.Struct("<9I")
    with gzip.open(ROOT / "returns.bin.gz", "rb") as f:
        while hdr := f.read(sf.size):
            magic, width, cta, tdim, mask, naddr, rep, n0, n1 = sf.unpack(hdr)
            assert magic == 0x4744494F
            warp = cta * tdim // 32
            values = np.frombuffer(f.read(warp * 32 * 8), dtype="<u8").reshape(warp, 32)
            places = np.frombuffer(f.read(warp * 4), dtype="<u4")
            assert len(places) == warp
            inactive = [i for i in range(32) if not (mask >> i) & 1]
            if inactive:
                assert (values[:, inactive] == np.uint64(2**64 - 1)).all()
            key = (width, cta, tdim, f"0x{mask:08x}", naddr)
            count = agg[key]
            count["launches"] += 1
            count["warps"] += warp
            for addr in range(naddr):
                lanes = [i for i in range(32) if ((mask >> i) & 1) and i % naddr == addr]
                expected = len(lanes) * warp
                assert expected == (n0, n1)[addr]
                if not lanes:
                    continue
                vs = values[:, lanes].astype(np.int64)
                nlanes = len(lanes)
                assert np.array_equal(np.sort(vs, axis=None), np.arange(expected))
                count["atomic_returns"] += expected
                count["same_addr_warp_groups"] += warp
                il, ir = np.triu_indices(nlanes, 1)
                diff = vs[:, ir] - vs[:, il]
                assert (diff != 0).all()
                count["ascending_pairs"] += int((diff > 0).sum())
                count["descending_pairs"] += int((diff < 0).sum())
                if len(lanes) > 1:
                    d = np.diff(vs, axis=1)
                    asc = (d > 0).all(axis=1)
                    desc = (d < 0).all(axis=1)
                    vals, counts = np.unique(d, return_counts=True)
                    for val, freq in zip(vals, counts):
                        steps[key][int(val)] += int(freq)

                    count["ascending_groups"] += int(asc.sum())
                    count["descending_groups"] += int(desc.sum())
                    count["mixed_direction_groups"] += int((~(asc | desc)).sum())
                    contiguous = np.max(vs, axis=1) - np.min(vs, axis=1) == len(lanes) - 1
                    count["contiguous_groups"] += int(contiguous.sum())
                    count["interleaved_groups"] += int((~contiguous).sum())
                    if not np.all(asc) and len(ordered) < 250:
                        for w in np.where(~asc)[0][:5]:
                            ordered.append(
                                dict(
                                    width=width,
                                    cta=cta,
                                    tdim=tdim,
                                    mask=hex(mask),
                                    naddr=naddr,
                                    rep=rep,
                                    warp=int(w),
                                    addr=addr,
                                    sm=int(places[w]),
                                    values=vs[w].tolist(),
                                )
                            )
                if rep == 0:
                    for w in range(min(3, warp)):
                        for l in lanes:
                            examples.append(
                                dict(
                                    width=width,
                                    cta=cta,
                                    tdim=tdim,
                                    mask=f"0x{mask:08x}",
                                    naddr=naddr,
                                    addr=addr,
                                    warp=w,
                                    sm=int(places[w]),
                                    lane=l,
                                    old=int(values[w, l]),
                                )
                            )

    def save(filename, rs):
        with (ROOT / filename).open("w") as o:
            wr = csv.DictWriter(o, fieldnames=list(dict.fromkeys(k for a in rs for k in a.keys())))
            wr.writeheader()
            wr.writerows(rs)

    groups = [
        dict(width=k[0], ctas=k[1], threads=k[2], mask=k[3], addresses=k[4], **v)
        for k, v in agg.items()
    ]
    assert len(groups) == 80 and all(x["launches"] == 32 for x in groups)
    for g, (k, h) in zip(groups, steps.items()):
        assert g["width"] == k[0] and g["mask"] == k[3]
        den = sum(h.values())
        g["neighbor_pairs"] = den
        g["neighbor_gap_of_one"] = h[1]
        g["neighbor_ticket_gap_max"] = max(h)
        for pct in (50, 90, 99):
            target = (den * pct + 99) // 100
            acc = 0
            for v, frequency in sorted(h.items()):
                acc += frequency
                if acc >= target:
                    g["neighbor_ticket_gap_p" + str(pct)] = v
                    break
    save("pairs.csv", groups)
    save("examples.csv", examples)
    (ROOT / "descending_examples.json").write_text(json.dumps(ordered, indent=2))
    sumc = defaultdict(Counter)
    for k, v in agg.items():
        sumc[k[0], k[4]].update(v)
    report = dict(
        groups=len(groups),
        raw_sha256=hashlib.sha256((ROOT / "returns.bin.gz").read_bytes()).hexdigest(),
        totals={str(k): v for k, v in sorted(sumc.items())},
    )
    (ROOT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["totals"])


if __name__ == "__main__":
    main()
