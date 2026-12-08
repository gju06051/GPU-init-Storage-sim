#!/usr/bin/env python3
"""Join BaM demand-read instruction events to visible NVMe commands and GPU load writeback."""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def lanes(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def window_length(windows, start, end):
    """Duration of the union of causal intervals inside [start, end)."""
    cursor = start
    total = 0
    for left, right in sorted(windows):
        left, right = max(left, cursor), min(right, end)
        if left < right:
            total += right - left
            cursor = right
    return total


@dataclass
class Access:
    kernel: str
    warp: tuple
    seq: int
    start: int
    mask: int
    events: list = field(default_factory=list)
    issued_mask: int = 0


@dataclass
class Read:
    access: Access
    mask: int
    page: int
    state_address: int
    issued: int
    ready: int
    path: str
    lookup: int
    hit: int | None
    joined: int | None
    io_begin: int | None
    io_done: int | None
    publish: int | None
    submissions: list
    commands: list = field(default_factory=list)

    @property
    def id(self):
        kernel, sm, dynamic = self.access.warp
        return f"{kernel}:{sm}:{dynamic}:{self.access.seq}:0x{self.mask:x}"


def addresses(raw):
    if not raw or raw == "-":
        return {}
    return {
        int(lane): int(addr, 0)
        for lane, addr in (part.split(":") for part in raw.split(","))
    }


def warp_reads(path, page_bytes):
    # The dynamic instruction UID survives stalls and split memory transactions.
    active = {}
    sequences = defaultdict(int)
    payloads = {}
    completed = []
    accesses = []
    for row in records(path):
        warp = tuple(int(row[k]) for k in ("kernel_uid", "sm", "dynamic_warp"))
        event = row["event"]
        tick = int(row["cycle"])
        mask = int(row["lane_mask"], 16)
        require(mask > 0, f"Empty lane mask: {row}")
        uid = (warp, int(row["inst_uid"]))
        if event == "payload_ready":
            require(uid in payloads, f"Load completion without issue: {uid}")
            access, issue, issue_mask, addrs = payloads.pop(uid)
            require(
                mask == issue_mask and tick >= issue, f"Load completion mismatch: {uid}"
            )
            completed.append((access, issue, tick, mask, addrs))
            continue
        if event == "request":
            sequences[warp] += 1
            access = Access(row["kernel"], warp, sequences[warp], tick, mask)
            accesses.append(access)
            for lane in lanes(mask):
                require(
                    (warp, lane) not in active,
                    f"New request before payload issue: {warp}/{lane}",
                )
                active[warp, lane] = access
            continue
        addrs = addresses(row["lane_addresses"])
        # Diverged lanes can be at different dynamic accesses of the same static API.
        grouped = {}
        for lane in lanes(mask):
            access = active.get((warp, lane))
            require(
                access is not None,
                f"{event} outside a mapped request: {warp}/{lane} at {tick}",
            )
            grouped[access.seq] = (
                access,
                grouped.get(access.seq, (None, 0))[1] | (1 << lane),
            )
        if event == "payload":
            require(
                uid not in payloads
                and len(grouped) == 1
                and set(addrs) == set(lanes(mask)),
                f"Unresolved final payload: {uid}",
            )
            access = next(iter(grouped.values()))[0]
            access.issued_mask |= mask
            payloads[uid] = (access, tick, mask, addrs)
            for lane in lanes(mask):
                del active[warp, lane]
        else:
            for access, subset in grouped.values():
                access.events.append((event, tick, subset, addrs))
    require(
        accesses and not active and not payloads,
        "Missing request issue, final load or register writeback",
    )
    require(all(a.mask == a.issued_mask for a in accesses), "Uncovered request lanes")

    reads = []
    for access, issued, ready, mask, addrs in completed:
        pages = defaultdict(int)
        for lane in lanes(mask):
            pages[addrs[lane] // page_bytes * page_bytes] |= 1 << lane
        for page, group in pages.items():
            first = {}
            state_addrs = set()
            submissions = []
            for name, tick, subset, addresses_at_event in access.events:
                overlap = subset & group
                if overlap:
                    first.setdefault(name, tick)
                    if name in {"lookup", "wait_lookup", "publish"}:
                        state_addrs.update(
                            addresses_at_event[lane] for lane in lanes(overlap)
                        )
                    if name == "sq_store":
                        submissions.extend(
                            (tick, addr)
                            for addr in {
                                addresses_at_event[lane] for lane in lanes(overlap)
                            }
                        )
            require(
                len(state_addrs) == 1,
                f"No unique page state for {access.warp}, sequence {access.seq}: {state_addrs}",
            )
            owner, joined, hit = (
                first.get(k) for k in ("fill_owner", "fill_wait", "hit")
            )
            begin, done, publish = (
                first.get(k) for k in ("io_begin", "io_done", "publish")
            )
            require(
                "lookup" in first and access.start <= first["lookup"] <= issued,
                "Missing initial cache lookup",
            )
            if owner is not None:
                require(
                    all(t is not None for t in (begin, done, publish))
                    and access.start
                    <= owner
                    <= begin
                    <= done
                    <= publish
                    <= issued
                    <= ready,
                    f"Incomplete or unordered fill: {access.warp}, {first}",
                )
                path = "miss_owner"
            else:
                require(
                    hit is not None
                    and access.start <= hit <= issued <= ready
                    and (joined is None or first["lookup"] <= joined <= hit)
                    and not submissions
                    and all(t is None for t in (begin, done, publish)),
                    f"No confirmed hit: {access.warp}, {first}",
                )
                path = "fill_waiter" if joined is not None else "immediate_hit"
            reads.append(
                Read(
                    access,
                    group,
                    page,
                    state_addrs.pop(),
                    issued,
                    ready,
                    path,
                    first["lookup"],
                    hit,
                    joined,
                    begin,
                    done,
                    publish,
                    submissions,
                )
            )
    return sorted(reads, key=lambda r: (r.access.start, r.id))


def command_id(cmd):
    return (cmd["controller"], cmd["qid"], cmd["sq_seq"])


def analyze(trace, page_bytes, require_all_commands=False):
    reads = warp_reads(trace / "warp_events.tsv", page_bytes)
    owners = [read for read in reads if read.path == "miss_owner"]
    commands = [
        {k: int(v, 0) for k, v in cmd.items()} for cmd in records(trace / "nvme.tsv")
    ]
    # Match the GPU store to the first word of the SQE, the payload PRP
    # and the request lifetime. Another warp can ring the doorbell.
    pending = defaultdict(list)
    fill_generations = defaultdict(list)
    for read in owners:
        for tick, address in read.submissions:
            pending[address].append((tick, read))
        fill_generations[read.access.warp[0], read.state_address, read.page].append(
            read
        )
    seen = set()
    for cmd in commands:
        key = command_id(cmd)
        require(key not in seen, f"Duplicate CQ completion {key}")
        seen.add(key)
        pub, post = cmd["doorbell_cycle"], cmd["post_cycle"]
        require(pub <= post, f"Command completed before publication: {key}")
        entries = pending[cmd["sqe_addr"]]
        matches = [
            index
            for index, (tick, r) in enumerate(entries)
            if r.page == cmd["prp1"] and r.io_begin <= tick <= pub <= post <= r.io_done
        ]
        if not matches:
            require(not require_all_commands, f"Unattributed NVMe command: {key}")
            continue
        require(
            len(matches) == 1 and cmd["opcode"] == 2,
            f"Ambiguous or non-read fill: {key}",
        )
        _, issuer = entries.pop(matches[0])
        issuer.commands.append(cmd)
    require(
        not any(pending.values()),
        "A measured SQ store has no matching posted NVMe command",
    )
    require(all(r.commands for r in owners), "Missing NVMe commands for a miss owner")
    result = []
    for read in reads:
        owner = read if read.path == "miss_owner" else None
        start, end = read.access.start, read.ready
        dep_start = start
        if read.path == "fill_waiter":
            dep_start = read.joined
            matches = [
                r
                for r in fill_generations[
                    read.access.warp[0], read.state_address, read.page
                ]
                if r.access.start <= dep_start <= r.publish <= read.issued
            ]
            require(
                len(matches) == 1,
                f"No unique shared fill for {read.id}: {[r.id for r in matches]}",
            )
            owner = matches[0]
        cmds = owner.commands if owner is not None else []
        storage = window_length(
            [(c["doorbell_cycle"], c["post_cycle"]) for c in cmds], dep_start, end
        )
        io = (
            window_length([(owner.io_begin, owner.io_done)], dep_start, end)
            if owner is not None
            else 0
        )
        elapsed = end - start
        require(
            0 <= storage <= io <= elapsed, f"Invalid latency partition for {read.id}"
        )
        result.append(
            dict(
                request_id=read.id,
                kernel=read.access.kernel,
                kernel_uid=read.access.warp[0],
                sm=read.access.warp[1],
                dynamic_warp=read.access.warp[2],
                lane_mask=hex(read.mask),
                page_state=hex(read.state_address),
                gpu_cache_slot_address=hex(read.page),
                path=read.path,
                fill_owner_id=owner.id if owner is not None else "",
                request_cycle=start,
                first_lookup_cycle=read.lookup,
                hit_slot_cycle=read.hit,
                join_cycle=read.joined,
                fill_io_begin_cycle=owner.io_begin if owner else None,
                fill_io_done_cycle=owner.io_done if owner else None,
                fill_publish_cycle=owner.publish if owner else None,
                payload_issue_cycle=read.issued,
                payload_ready_cycle=end,
                total_cycles=elapsed,
                dram_cache_cycles=elapsed - io,
                gpu_io_stack_cycles=io - storage,
                storage_wait_cycles=storage,
                dependent_nvme_ids=",".join(
                    ":".join(map(str, command_id(c))) for c in cmds
                ),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--page-bytes", type=int, required=True)
    parser.add_argument(
        "--strict-commands",
        action="store_true",
        help="require every completed SSD command to belong to a measured fill",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        args.page_bytes > 0 and args.page_bytes & (args.page_bytes - 1) == 0,
        "Expected power-of-two BaM page size",
    )
    rows = analyze(args.trace, args.page_bytes, args.strict_commands)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
