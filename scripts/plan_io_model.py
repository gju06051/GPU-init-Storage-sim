#!/usr/bin/env python3
"""Validate an I/O architecture experiment and report resource sharing.

This is a configuration/planning tool, not a GPU performance simulator.
The resulting JSON cannot enable timed PCIe or native DMA in the current
device-code runtime. See docs/architecture/io_model.md for the integration contract.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def fields(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError("expected an object")
    missing, extra = set(required) - obj.keys(), obj.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"invalid fields: missing={sorted(missing)}, unknown={sorted(extra)}")


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum or value > (1 << 63) - 1:
        raise ValueError(f"{name} must be an integer in [{minimum}, 2^63-1]")


def indexed(rows, kind):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{kind} must be a nonempty list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{kind} requires nonempty string ids")
        if row["id"] in result:
            raise ValueError(f"duplicate {kind} id: {row['id']}")
        result[row["id"]] = row
    return result


def validate(config):
    fields(config, ("schema_version", "name", "evidence", "gpu_ports", "links", "controllers",
                    "ssds", "ssd_profiles", "dma"))
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("unsupported schema_version")
    if config["evidence"] != "synthetic_design":
        raise ValueError("this schema describes synthetic designs, not calibrated hardware")
    if not isinstance(config["name"], str) or not config["name"]:
        raise ValueError("name must be a nonempty string")
    ports = indexed(config["gpu_ports"], "GPU port")
    links = indexed(config["links"], "link")
    controllers = indexed(config["controllers"], "controller")
    ssds = indexed(config["ssds"], "SSD")
    profiles = indexed(config["ssd_profiles"], "SSD profile")
    for port in ports.values():
        fields(port, ("id",))
    for profile in profiles.values():
        fields(profile, ("id", "latency_model", "read", "write"))
        if profile["latency_model"] not in ("max", "sum"):
            raise ValueError("latency_model must be max or sum")
        for direction in ("read", "write"):
            fields(profile[direction], ("iops", "bandwidth_Bps", "latency_ns"))
            for key, value in profile[direction].items():
                integer(value, key, 0 if key == "latency_ns" else 1)
    for ssd in ssds.values():
        fields(ssd, ("id", "profile"))
        if ssd["profile"] not in profiles:
            raise ValueError(f"unknown SSD profile: {ssd['profile']}")
    for link in links.values():
        fields(link, ("id", "from", "to", "g2d_Bps", "d2g_Bps", "propagation_ns"))
        if not all(isinstance(link[k], str) and link[k] for k in ("from", "to")) or link["from"] == link["to"]:
            raise ValueError("link endpoints must be distinct nonempty node names")
        for key in ("g2d_Bps", "d2g_Bps", "propagation_ns"):
            integer(link[key], key, 0 if key == "propagation_ns" else 1)
    used_links, used_ssds, used_ports = set(), set(), set()
    for c in controllers.values():
        fields(c, ("id", "gpu_port", "ssd", "path", "sq_depth", "cq_depth", "max_inflight"))
        if c["gpu_port"] not in ports or c["ssd"] not in ssds:
            raise ValueError("controller references an unknown GPU port or SSD")
        if c["ssd"] in used_ssds:
            raise ValueError("v1 requires one NVMe controller per SSD; sharing media needs an explicit arbiter")
        for key in ("sq_depth", "cq_depth"):
            integer(c[key], key, 2)
            if c[key] > 65536 or c[key] & (c[key] - 1):
                raise ValueError(f"{key} must be a power of two, at most 65536")
        integer(c["max_inflight"], "max_inflight")
        path = c["path"]
        if not isinstance(path, list) or not path or any(not isinstance(k, str) for k in path):
            raise ValueError("path must be a nonempty list of link ids")
        node, visited = "gpu:" + c["gpu_port"], set()
        for key in path:
            if key not in links or links[key]["from"] != node or node in visited:
                raise ValueError(f"disconnected or cyclic controller path: {c['id']}")
            visited.add(node)
            node = links[key]["to"]
            used_links.add(key)
        if node != "ssd:" + c["ssd"] or node in visited:
            raise ValueError(f"path does not terminate at its SSD: {c['id']}")
        used_ports.add(c["gpu_port"])
        used_ssds.add(c["ssd"])
    if used_links != links.keys() or used_ssds != ssds.keys() or used_ports != ports.keys():
        raise ValueError("unused links, SSDs or GPU ports make the experiment ambiguous")
    # A GPU port denotes one physical link, not several independently rated lanes.
    for port in ports:
        roots = {c["path"][0] for c in controllers.values() if c["gpu_port"] == port}
        if len(roots) != 1:
            raise ValueError("controllers on one GPU port must share its first link")
    dma = config["dma"]
    fields(dma, ("target", "chunk_bytes", "max_inflight_bytes"))
    if dma["target"] != "native_l2_hbm":
        raise ValueError("DMA target must identify the planned native_l2_hbm integration")
    for key in ("chunk_bytes", "max_inflight_bytes"):
        integer(dma[key], key)
    if dma["chunk_bytes"] % 32 or dma["max_inflight_bytes"] < dma["chunk_bytes"]:
        raise ValueError("DMA chunks must align to 32 bytes and fit the finite byte budget")
    return config


def plan(config, request_bytes=4096, ssd_scale=1, pcie_scale=1):
    integer(request_bytes, "request_bytes")
    integer(ssd_scale, "ssd_scale")
    integer(pcie_scale, "pcie_scale")
    config = copy.deepcopy(config)
    validate(config)
    for profile in config["ssd_profiles"]:
        for direction in ("read", "write"):
            for key in ("iops", "bandwidth_Bps"):
                profile[direction][key] *= ssd_scale
    for link in config["links"]:
        for key in ("g2d_Bps", "d2g_Bps"):
            link[key] *= pcie_scale
    validate(config)
    profiles = indexed(config["ssd_profiles"], "profile")
    ssds = indexed(config["ssds"], "SSD")
    links = indexed(config["links"], "link")
    offered = {}
    endpoints = []
    for c in config["controllers"]:
        profile = profiles[ssds[c["ssd"]]["profile"]]
        rates = {d: min(profile[d]["iops"] * request_bytes, profile[d]["bandwidth_Bps"])
                 for d in ("read", "write")}
        offered[c["id"]] = rates
        endpoints.append({"controller": c["id"], "gpu_port": c["gpu_port"], "ssd": c["ssd"],
            "isolated_read_payload_ceiling_Bps": min(rates["read"], *(links[k]["d2g_Bps"] for k in c["path"])),
            "isolated_write_payload_ceiling_Bps": min(rates["write"], *(links[k]["g2d_Bps"] for k in c["path"]))})
    sharing = []
    for key, link in links.items():
        users = [c["id"] for c in config["controllers"] if key in c["path"]]
        sharing.append({"link": key, "controllers": users,
            "read_offered_Bps": sum(offered[c]["read"] for c in users), "read_capacity_Bps": link["d2g_Bps"],
            "write_offered_Bps": sum(offered[c]["write"] for c in users), "write_capacity_Bps": link["g2d_Bps"]})
    return {"schema_version": 1, "status": "DESIGN_ONLY", "runtime_integration": "not_implemented",
            "scope": "payload-only isolated ceilings and shared-link demand; not achieved GPU throughput",
            "excludes": ["BaM software cost", "protocol traffic", "latency/queue-depth limits",
                         "switch arbitration", "DMA credits", "native L2/HBM contention"],
            "request_bytes": request_bytes, "ssd_scale": ssd_scale, "pcie_scale": pcie_scale,
            "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "counts": {"gpu_ports": len(config["gpu_ports"]), "nvme_controllers": len(config["controllers"]),
                       "ssds": len(config["ssds"]), "links": len(config["links"])},
            "controllers": endpoints, "link_sharing": sharing, "effective_config": config}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--request-bytes", type=int, default=4096)
    p.add_argument("--ssd-scale", type=int, default=1, help="scale SSD IOPS and BW; hold latency and PCIe fixed")
    p.add_argument("--pcie-scale", type=int, default=1, help="independent link bandwidth scale; never implicit")
    p.add_argument("--out", type=Path, help="new output file; otherwise print JSON")
    a = p.parse_args()
    try:
        result = plan(json.loads(a.config.read_text()), a.request_bytes, a.ssd_scale, a.pcie_scale)
        text = json.dumps(result, indent=2) + "\n"
        if a.out:
            with a.out.open("x") as stream:
                stream.write(text)
        else:
            print(text, end="")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
