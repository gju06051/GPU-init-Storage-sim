#!/usr/bin/env python3
"""Attribute synchronous BaM demand accesses to cache processing, GPU I/O and visible SSD wait.

Input events carry instruction-issue or register-writeback cycles, never sampled PC counts.
One observation represents active lanes from a dynamic access to the same physical cache page.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from analyze_bam_request_trace import addresses, lanes, require, window_length


CATEGORIES = ("immediate_hit", "miss_owner", "fill_waiter")
MEASURES = (
    "total_cycles",
    "dram_cache_cycles",
    "gpu_io_stack_cycles",
    "storage_wait_cycles",
)


def tsv(path):
    if not path.is_file():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


@dataclass(slots=True, eq=False)
class Access:
    warp: tuple
    seq: int
    start: int
    mask: int
    kind: str
    events: list = field(default_factory=list)
    finished: int = 0
    terminals: dict = field(default_factory=dict)
    state_by_lane: dict = field(default_factory=dict)
    observed_owner: dict = field(default_factory=dict)
    confirmed_retries: dict = field(default_factory=dict)


@dataclass(slots=True, eq=False)
class Demand:
    warp: tuple
    seq: int
    start: int
    mask: int
    slot: int
    state: int | None
    endpoint: str
    issued: int
    end: int
    path: str
    subtype: str
    join: int | None
    hit: int | None
    publish: int | None
    io_windows: list
    stores: list
    owner_proven: int | None
    confirmed_retries: dict
    commands: list = field(default_factory=list)

    @property
    def key(self):
        return ":".join(map(str, (*self.warp, self.seq, hex(self.mask))))


def track_ownership(access, name, tick, mask, addrs, live):
    # A claimant can lose to a concurrent eviction. Only the branch reached
    # after successfully setting BUSY establishes an owner for this generation.
    token = access.warp, access.seq
    for lane in lanes(mask):
        if name == "lookup":
            access.state_by_lane[lane] = addrs[lane]
        state = access.state_by_lane[lane]
        key = access.warp[0], state
        if name in {"lookup", "wait_lookup"}:
            require(addrs[lane] == state, "Retry accessed a different logical page")
            access.observed_owner[lane] = live.get(key)
        elif name == "fill_owner":
            require(key not in live, "Two live fill owners for a logical page")
            live[key] = token
        elif name == "publish":
            require(
                addrs[lane] == state and live.pop(key, None) == token,
                "Page publication without its proven owner",
            )
        elif name == "fill_wait":
            observed = access.observed_owner.get(lane)
            if observed is not None and live.get(key) == observed:
                access.confirmed_retries.setdefault((lane, observed), tick)


def decode(trace, page_bytes, program):
    active = {}
    pending = {}
    live = {}
    counters = Counter()
    sequences = Counter()
    reads = []
    for row in tsv(trace / "warp_events.tsv"):
        name = row["event"]
        warp = (int(row["kernel_uid"]), int(row["sm"]), int(row["dynamic_warp"]))
        mask = int(row["lane_mask"], 0)
        tick = int(row["cycle"])
        uid = (warp, int(row["inst_uid"]))
        if name.startswith("elided_"):
            require(
                program == "array",
                f"Source map unexpectedly omits final payload in {program}",
            )
            counters[name + "_events"] += 1
            counters[name + "_lanes"] += mask.bit_count()
            continue
        if name == "payload_ready":
            require(uid in pending, f"Unexpected payload writeback {uid} at {tick}")
            issued, issued_mask, by_access = pending.pop(uid)
            require(
                issued_mask == mask and issued <= tick,
                f"Invalid payload writeback for {uid}",
            )
            for access, subset, lane_addrs in by_access:
                finish(
                    access,
                    subset,
                    lane_addrs,
                    issued,
                    tick,
                    "data_ready",
                    page_bytes,
                    reads,
                )
            counters["payload_writebacks"] += 1
            continue
        if name in {"request", "request_ptr", "request_store"}:
            sequences[warp] += 1
            access = Access(warp, sequences[warp], tick, mask, name)
            for lane in lanes(mask):
                require(
                    (warp, lane) not in active,
                    f"Overlapping logical accesses: {warp}, lane {lane}, tick {tick}, previous {active.get((warp,lane)) and active[warp,lane].start}",
                )
                active[warp, lane] = access
            counters["started_lane_accesses"] += mask.bit_count()
            counters["dynamic_instructions_started"] += 1
            continue
        if name in {"flush_sq_store", "flush_only"}:
            continue
        groups = defaultdict(int)
        for lane in lanes(mask):
            access = active.get((warp, lane))
            require(
                access is not None,
                f"{name} outside mapped logical access: {warp}, lane {lane}, tick {tick}",
            )
            groups[access] |= 1 << lane
        if name in {"payload", "payload_store", "metadata_return"}:
            lane_addrs = addresses(row["lane_addresses"])
            if name != "metadata_return":
                require(
                    set(lane_addrs) == set(lanes(mask)),
                    f"Missing payload addresses for {uid}",
                )
            parts = []
            for access, subset in groups.items():
                for lane in lanes(subset):
                    del active[warp, lane]
                if name == "metadata_return":
                    finish_metadata(access, subset, tick, reads)
                    counters["metadata_return_lanes"] += subset.bit_count()
                elif name == "payload_store":
                    finish(
                        access,
                        subset,
                        lane_addrs,
                        tick,
                        tick,
                        "store_issue",
                        page_bytes,
                        reads,
                    )
                else:
                    parts.append((access, subset, lane_addrs))
            if name == "payload":
                require(uid not in pending, f"Duplicate dynamic payload {uid}")
                pending[uid] = (tick, mask, parts)
            counters["terminal_lanes"] += mask.bit_count()
            continue
        addrs_for_event = (
            addresses(row["lane_addresses"])
            if name in {"lookup", "wait_lookup", "publish", "sq_store"}
            else None
        )
        for access, subset in groups.items():
            if name in {"lookup", "wait_lookup", "fill_wait", "fill_owner", "publish"}:
                track_ownership(access, name, tick, subset, addrs_for_event, live)
            if name in {"wait_lookup", "fill_wait"}:
                # Retries can account for most of a contended trace. Only the first
                # observed BUSY for each representative lane starts its dependency.
                if name == "wait_lookup":
                    continue
                new_lanes = subset & ~access.terminals.get("waited", 0)
                if not new_lanes:
                    continue
                subset = new_lanes
                access.terminals["waited"] = access.terminals.get("waited", 0) | subset
            access.events.append((name, tick, subset, addrs_for_event))
    require(
        not active and not pending and not live,
        f"Unfinished requests: {len(active)} lanes, {len(pending)} loads, {len(live)} fills",
    )
    observed_data_lanes = sum(
        r.mask.bit_count() for r in reads if r.endpoint != "metadata_only"
    )
    require(
        counters["started_lane_accesses"]
        == counters["terminal_lanes"]
        == observed_data_lanes + counters["metadata_return_lanes"],
        "Warp lane coverage does not close",
    )
    return reads, counters


def finish_metadata(access, subset, tick, reads):
    # The compiler omitted the payload load, but the returned cache slot still
    # reaches each coalescing leader's dependent MOV. Final payload address
    # cannot recover the mask of each page, so report latency per leader.
    require(not access.finished & subset, "Two metadata returns for one lane")
    for lane in lanes(subset):
        access.terminals["return", lane] = tick
    access.finished |= subset
    if access.finished != access.mask:
        return
    states = {}
    for name, _, mask, addrs in access.events:
        if name == "lookup":
            for lane in lanes(mask):
                require(
                    lane not in states and addrs[lane] not in states.values(),
                    "Repeated metadata coalescer leader",
                )
                states[lane] = addrs[lane]
    require(states, "Metadata return without any cache lookup")
    for lane in states:
        end = access.terminals["return", lane]
        reads.append(decode_page(access, 1 << lane, None, "metadata_only", end, end))


def finish(access, subset, lane_addrs, issued, ready, endpoint, page_bytes, reads):
    require(not access.finished & subset, "Two endpoints for one lane access")
    for lane in lanes(subset):
        slot = lane_addrs[lane] // page_bytes * page_bytes
        key = (endpoint, slot)
        prior_mask, prior_issue, prior_end = access.terminals.get(
            key, (0, issued, ready)
        )
        access.terminals[key] = (
            prior_mask | (1 << lane),
            min(prior_issue, issued),
            max(prior_end, ready),
        )
    access.finished |= subset
    if access.finished != access.mask:
        return
    for key, times in access.terminals.items():
        if key == "waited":
            continue
        endpoint, slot = key
        group, issue, end = times
        reads.append(decode_page(access, group, slot, endpoint, issue, end))


def decode_page(access, group, slot, endpoint, issued, ready):
    events = defaultdict(list)
    states = set()
    stores = []
    for name, tick, subset, addrs_at_event in access.events:
        overlap = subset & group
        if not overlap:
            continue
        events[name].append(tick)
        if name in {"lookup", "publish", "sq_store"}:
            observed = {addrs_at_event[lane] for lane in lanes(overlap)}
            if name == "sq_store":
                stores.extend((tick, a) for a in observed)
            else:
                states.update(observed)
    info = f"{access.warp}/{access.seq}/{group:x}"
    require(access.start <= issued <= ready, f"Invalid end cycle {info}")
    join = min(events["fill_wait"], default=None)
    publish = min(events["publish"], default=None)
    windows = []
    subtype = "page_lookup"
    if not events["lookup"]:
        require(
            access.kind in {"request_ptr", "request_store"}
            and not states
            and not stores
            and not events["fill_owner"]
            and not events["hit"],
            f"Missing page lookup {info}",
        )
        path, subtype = "immediate_hit", "pinned_reuse"
    elif events["fill_owner"]:
        path = "miss_owner"
        require(
            len(states) == 1
            and publish is not None
            and events["io_begin"]
            and events["io_done"],
            f"Incomplete fill {info}: {dict(events)}",
        )
        begin, done = min(events["io_begin"]), min(events["io_done"])
        require(
            access.start
            <= min(events["fill_owner"])
            <= begin
            <= done
            <= publish
            <= issued,
            f"Unordered fill {info}",
        )
        windows.append((begin, done))
        starts = iter(events["evict_begin"])
        left = next(starts, None)
        for right in events["evict_done"]:
            require(left is not None, f"Unpaired dirty eviction return {info}")
            require(
                access.start <= left <= right <= begin,
                f"Unordered dirty eviction I/O {info}",
            )
            windows.append((left, right))
            # CID ticket allocation can retry. Keep the first issue after the
            # previous write returned and consume attempts within this call.
            left = next(starts, None)
            while left is not None and left <= right:
                left = next(starts, None)
        require(left is None, f"Dirty write call did not return {info}")
    else:
        require(
            len(states) == 1
            and events["hit"]
            and publish is None
            and not stores
            and not events["io_begin"],
            f"Unresolved lookup outcome {info}: {dict(events)}",
        )
        path = "fill_waiter" if join is not None else "immediate_hit"
    return Demand(
        access.warp,
        access.seq,
        access.start,
        group,
        slot,
        next(iter(states), None),
        endpoint,
        issued,
        ready,
        path,
        subtype,
        join,
        min(events["hit"], default=None),
        publish,
        windows,
        stores,
        min(events["fill_owner"], default=None),
        {
            token: t
            for (lane, token), t in access.confirmed_retries.items()
            if group & (1 << lane)
        },
    )


def command_key(cmd):
    return tuple(cmd[k] for k in ("controller", "qid", "sq_seq"))


def join_commands(trace, reads, program):
    owners = [r for r in reads if r.path == "miss_owner"]
    commands = [
        {k: int(v, 0) for k, v in row.items()} for row in tsv(trace / "nvme.tsv")
    ]
    require(
        len({command_key(c) for c in commands}) == len(commands),
        "Duplicate physical command identities",
    )
    queues = defaultdict(list)
    for cmd in commands:
        require(
            cmd["doorbell_cycle"] <= cmd["post_cycle"],
            f"Invalid command timestamps: {command_key(cmd)}",
        )
        queues[cmd["sqe_addr"]].append(cmd)
    for entries in queues.values():
        entries.sort(key=lambda c: c["doorbell_cycle"])
    # A given physical SQ slot cannot be written for generation n+1 until n
    # was submitted. The next publication covering this entry is unique.
    ticks = {a: [c["doorbell_cycle"] for c in entries] for a, entries in queues.items()}
    used = set()
    for owner in owners:
        for store_cycle, address in owner.stores:
            index = bisect_left(ticks.get(address, ()), store_cycle)
            require(
                index < len(queues[address]),
                f"SQ store without command: {owner.key}, {address:#x}",
            )
            cmd = queues[address][index]
            require(
                command_key(cmd) not in used
                and (owner.endpoint == "metadata_only" or cmd["prp1"] == owner.slot)
                and any(
                    left
                    <= store_cycle
                    <= cmd["doorbell_cycle"]
                    <= cmd["post_cycle"]
                    <= right
                    for left, right in owner.io_windows
                ),
                f'Unproven SQE/PRP/I-O interval match: {owner.key}, {command_key(cmd)}, {cmd["opcode"]}',
            )
            used.add(command_key(cmd))
            owner.commands.append(cmd)
        require(
            any(c["opcode"] == 2 for c in owner.commands),
            f"No read for miss owner {owner.key}",
        )
    orphan = [c for c in commands if command_key(c) not in used]
    if orphan and program == "vectoradd":
        flush_start = standalone_flush_start(trace / "stdout.log")
        require(
            all(
                c["opcode"] == 1 and c["doorbell_cycle"] >= flush_start for c in orphan
            ),
            "Unmatched demand traffic outside vectoradd flush",
        )
    elif program != "array" or reads:
        require(not orphan, f"{len(orphan)} commands without a demand origin")
    return {
        "physical_commands": len(commands),
        "joined_demand_commands": len(used),
        "outside_read_roi": len(orphan),
        "demand_reads": sum(
            c["opcode"] == 2 and command_key(c) in used for c in commands
        ),
        "demand_writes": sum(
            c["opcode"] == 1 and command_key(c) in used for c in commands
        ),
    }


def standalone_flush_start(path):
    name = ""
    kernel_cycles = 0
    with path.open() as stream:
        for line in stream:
            if line.startswith("kernel_name ="):
                name = line.split("=", 1)[1].strip()
            elif line.startswith("gpu_sim_cycle ="):
                kernel_cycles = int(line.split("=")[1])
            elif line.startswith("gpu_tot_sim_cycle =") and "__flush" in name:
                return int(line.split("=")[1]) - kernel_cycles
    raise ValueError("No standalone vectoradd flush in stdout")


def check_logical_counters(trace, reads, program, counters):
    """Compare warp groups to independent lane-weighted BaM counters."""
    log = trace / "stdout.log"
    if not log.is_file() or program == "probe":
        return {}
    pattern = re.compile(
        r"#READ IOs:\s*(\d+)\s+#Accesses:\s*(\d+)\s+#Misses:\s*(\d+).*?#Hits:\s*(\d+)"
    )
    with log.open() as stream:
        matches = []
        disabled = False
        for line in stream:
            if line.strip() == "BaM range statistics disabled":
                disabled = True
            elif m := pattern.search(line):
                matches.append(m.groups())
    if disabled:
        require(not matches, "Mixed enabled and disabled BaM counter reports")
        return {"reported_counter_scope": "disabled", "reported_logical_accesses": None,
                "reported_lane_hits": None, "reported_lane_misses": None, "reported_page_reads": None}
    require(matches, f"Missing original BaM access counters for {program}")
    n_reads, accesses, misses, hits = (
        sum(int(r[i]) for r in matches) for i in range(4)
    )
    require(accesses == misses + hits, "Cache counters do not close")
    # vectoradd prints only the two input ranges. Output C is separately
    # measured by the store endpoint; comparing it here double-counts coverage.
    scoped = [
        r
        for r in reads
        if (program != "vectoradd" or r.endpoint == "data_ready")
        and r.subtype != "pinned_reuse"
    ]
    owners = [r for r in scoped if r.path == "miss_owner"]
    coverage = dict(
        reported_logical_accesses=accesses,
        reported_lane_hits=hits,
        reported_lane_misses=misses,
        reported_page_reads=n_reads,
        reported_counter_scope="A/B inputs"
        if program == "vectoradd"
        else "all reported ranges",
    )
    if program == "array":
        # Its metadata-return instruction lacks the per-page follower masks.
        observed_accesses = (
            counters["metadata_return_lanes"] or counters["elided_request_lanes"]
        )
        observed_reads = len(owners) if scoped else counters["elided_fill_owner_lanes"]
        require(
            (observed_accesses, observed_reads) == (accesses, n_reads),
            f"Array access count or physical-page fills differ: {observed_accesses}, {observed_reads} vs {accesses}, {n_reads}",
        )
    else:
        observed = (
            sum(r.mask.bit_count() for r in scoped),
            sum(r.mask.bit_count() for r in owners),
            len(owners),
        )
        require(
            observed == (accesses, misses, n_reads),
            f"Source/trace mismatch, {program} (lookup lanes, miss lanes, fills): {observed} vs {(accesses,misses,n_reads)}",
        )
    return coverage


def attributed(reads):
    generations = defaultdict(list)
    for read in reads:
        if read.path == "miss_owner":
            generations[read.warp[0], read.state].append(read)
    for entries in generations.values():
        entries.sort(key=lambda r: r.publish)
    times = {k: [r.publish for r in entries] for k, entries in generations.items()}
    for r in reads:
        owner = r if r.path == "miss_owner" else None
        dep = r.start
        path = r.path
        confirmed = None
        reason = ""
        if path == "fill_waiter":
            key = r.warp[0], r.state
            dep = r.join
            published = times.get(key, ())
            index = bisect_left(published, dep)
            after_hit = bisect_right(published, r.hit)
            entries = generations[key]
            if after_hit == index + 1 and entries[index].slot == r.slot:
                candidate = entries[index]
                confirmed = r.confirmed_retries.get((candidate.warp, candidate.seq))
                if confirmed is None:
                    reason = "no_busy_observation_during_proven_ownership"
                elif window_length(candidate.io_windows, dep, confirmed):
                    # Earlier retries could have been waiting for another operation.
                    # Do not silently assign that ambiguous period to cache or I/O.
                    reason = "io_precedes_first_proven_busy"
                else:
                    owner = candidate
                    dep = confirmed
            else:
                reason = "ambiguous_page_generation"
            if owner is None:
                path = "unresolved_busy"
        total = r.end - r.start
        io = window_length(owner.io_windows, dep, r.end) if owner else 0
        storage = (
            window_length(
                [(c["doorbell_cycle"], c["post_cycle"]) for c in owner.commands],
                dep,
                r.end,
            )
            if owner
            else 0
        )
        require(0 <= storage <= io <= total, f"Non-closing request partition: {r.key}")
        yield dict(
            request_id=r.key,
            endpoint=r.endpoint,
            path=path,
            subtype=r.subtype,
            start_cycle=r.start,
            ready_cycle=r.end,
            busy_first_cycle=r.join,
            busy_confirmed_cycle=confirmed,
            fill_owner_proven_cycle=owner.owner_proven if owner else None,
            unresolved_reason=reason,
            lane_count=None if r.endpoint == "metadata_only" else r.mask.bit_count(),
            fill_owner_id=owner.key if owner else "",
            total_cycles=total,
            dram_cache_cycles=(total - io if path != "unresolved_busy" else None),
            gpu_io_stack_cycles=(io - storage if path != "unresolved_busy" else None),
            storage_wait_cycles=(storage if path != "unresolved_busy" else None),
        )


def summarize(reads, program, page_bytes, ssds, out, write_requests):
    stats = defaultdict(lambda: (Counter(), []))
    detailed = None
    if write_requests:
        detailed = gzip.open(out / "requests.csv.gz", "wt", newline="", compresslevel=1)
    try:
        writer = None
        for row in attributed(reads):
            if detailed:
                if writer is None:
                    writer = csv.DictWriter(detailed, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            tally, samples = stats[row["endpoint"], row["path"]]
            tally["count"] += 1
            tally["lane_count"] += row["lane_count"] or 0
            tally["pinned_reuse_count"] += row["subtype"] == "pinned_reuse"
            if row["unresolved_reason"]:
                tally[row["unresolved_reason"]] += 1
            for k in MEASURES:
                if row[k] is not None:
                    tally[k] += row[k]
            samples.append(row["total_cycles"])
    finally:
        if detailed:
            detailed.close()
    output = []
    endpoints = {"data_ready"} | {e for e, path in stats}
    for endpoint in sorted(endpoints):
        paths = list(CATEGORIES) + sorted(
            {p for e, p in stats if e == endpoint and p not in CATEGORIES}
        )
        for path in paths:
            tally, samples = stats[endpoint, path]
            samples.sort()
            n = len(samples)
            row = dict(
                program=program,
                page_bytes=page_bytes,
                ssds=ssds,
                path=path,
                endpoint=endpoint,
                count=n,
                lane_count=None if endpoint == "metadata_only" else tally["lane_count"],
                pinned_reuse_count=tally["pinned_reuse_count"],
                unresolved_no_proven_busy=tally[
                    "no_busy_observation_during_proven_ownership"
                ],
                unresolved_early_io=tally["io_precedes_first_proven_busy"],
                unresolved_ambiguous_generation=tally["ambiguous_page_generation"],
            )
            for k in MEASURES:
                measured = n and (k == "total_cycles" or path in CATEGORIES)
                row["sum_" + k] = tally[k] if measured else None
                row["mean_" + k] = tally[k] / n if measured else None
            for pct in (50, 95):
                row[f"p{pct}_total_cycles"] = (
                    samples[math.ceil(n * pct / 100) - 1] if n else None
                )
            output.append(row)
    return output


def run(trace, program, page_bytes, ssds, out, write_requests=False):
    require(
        page_bytes > 0 and not page_bytes & (page_bytes - 1),
        "Expected power-of-two page size",
    )
    reads, counts = decode(trace, page_bytes, program)
    require(reads or program == "array", "No terminal request observations")
    if program == "array" and not reads:
        require(
            counts["elided_request_events"] and counts["elided_lookup_events"],
            "No dynamic evidence for the statically elided array access",
        )
    coverage = join_commands(trace, reads, program)
    coverage.update(check_logical_counters(trace, reads, program, counts))
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as directory:
        temp = Path(directory)
        rows = summarize(reads, program, page_bytes, ssds, temp, write_requests)
        report = {
            "program": program,
            "page_bytes": page_bytes,
            "ssds": ssds,
            "status": "PASS",
            "coverage": {**counts, **coverage},
            "paths": rows,
        }
        if program == "array":
            report["coverage"]["data_ready_endpoint"] = "compiler_elided_unused_payload"
            report["coverage"][
                "metadata_scope"
            ] = "warp/page coalescing leader at dependent cache-slot reassembly; per-page lane count unavailable"
        with (temp / "path_summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        (temp / "request_latency.json").write_text(json.dumps(report, indent=2) + "\n")
        for p in sorted(temp.iterdir(), key=lambda p: p.name == "request_latency.json"):
            p.replace(out / p.name)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--program", required=True)
    p.add_argument("--page-bytes", required=True, type=int)
    p.add_argument("--ssds", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--write-requests", action="store_true")
    args = p.parse_args()
    run(
        args.trace,
        args.program,
        args.page_bytes,
        args.ssds,
        args.out,
        args.write_requests,
    )


if __name__ == "__main__":
    main()
