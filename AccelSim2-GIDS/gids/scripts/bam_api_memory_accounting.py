"""Independent requested-byte ledger gate; not global GPU residency enforcement."""
from __future__ import annotations


def uint64(value, name, *, positive=False):
    if type(value) is not int or not (int(positive) <= value <= 2**64 - 1):
        raise ValueError("memory_accounting:invalid_uint64:" + name)
    return value


def expected_accounting(case, result: dict, inputs, selected) -> dict:
    """Derive allocation shapes from the algorithm, never echoed byte totals."""
    graph = case.workload in {"bfs", "cc"}
    shapes = ({"row_offsets": (case.vertices + 1, 8),
               "col_indices": (result["edges"], 8),
               "state_current": (case.vertices, 4), "state_next": (case.vertices, 4)}
              if graph else {name: (case.elements, 8) for name in (*inputs, "output")})
    def rounded(value, quantum):
        return uint64(((value + quantum - 1) // quantum) * quantum, "rounded_bytes")
    arrays = []
    for name, (elements, element_bytes) in shapes.items():
        uint64(elements, name + ":elements", positive=True)
        logical = uint64(elements * element_bytes, name + ":logical_bytes", positive=True)
        storage = name in selected
        backing = rounded(logical, 128) if storage else 0
        arrays.append(dict(name=name, immutable_input=name in inputs,
                           placement="storage" if storage else "native", elements=elements,
                           element_bytes=element_bytes, logical_bytes=logical,
                           native_resident_bytes=0 if storage else logical,
                           storage_functional_backing_bytes=backing,
                           storage_logical_page_rounded_bytes=rounded(logical, 4096) if storage else 0,
                           storage_page_rounded_bytes=rounded(backing, 4096) if storage else 0))
    configured = case.hbm_budget_bytes is not None
    totals = {name: sum(array[name] for array in arrays) for name in
              ("native_resident_bytes", "storage_functional_backing_bytes",
               "storage_logical_page_rounded_bytes", "storage_page_rounded_bytes")}
    totals.update(immutable_input_bytes=sum(a["logical_bytes"] for a in arrays if a["immutable_input"]),
                  mutable_state_bytes=sum(a["logical_bytes"] for a in arrays if not a["immutable_input"]),
                  workload_allocation_bytes=sum(a["logical_bytes"] for a in arrays),
                  storage_logical_bytes=sum(a["logical_bytes"] for a in arrays if a["placement"] == "storage"))
    for name, value in totals.items():
        uint64(value, name)
    required = uint64(totals["native_resident_bytes"] + case.cache_bytes, "native_and_cache_bytes")
    if configured:
        uint64(required + case.reserved_hbm_bytes, "modeled_hbm_required_bytes")
    return dict(scope="frontend_requested_allocation_bytes", schema_version=1,
                native_bytes_exclude_allocator_padding=True, global_allocation_enforcement=False,
                storage_backing_counted_in_hbm=False,
                reserved_hbm_bytes_source="caller_estimate" if configured else "unconfigured",
                arrays=arrays, **totals, page_bytes=4096, cache_capacity_bytes=case.cache_bytes,
                native_and_cache_bytes=required,
                storage_footprint_exceeds_cache_capacity=totals["storage_page_rounded_bytes"] > case.cache_bytes,
                capacity_admission="pass" if configured else "unconfigured",
                hbm_budget_bytes=case.hbm_budget_bytes, reserved_hbm_bytes=case.reserved_hbm_bytes,
                modeled_hbm_required_bytes=required + case.reserved_hbm_bytes if configured else None,
                immutable_input_exceeds_hbm_budget=totals["immutable_input_bytes"] > case.hbm_budget_bytes if configured else None,
                workload_allocation_exceeds_hbm_budget=totals["workload_allocation_bytes"] > case.hbm_budget_bytes if configured else None)


def errors(case, result: dict, inputs, selected, *, required: bool = False) -> list[str]:
    actual = result.get("memory_accounting")
    if actual is None:
        return ["missing_memory_accounting"] if required or case.hbm_budget_bytes is not None else []
    if not isinstance(actual, dict):
        return ["invalid_memory_accounting"]
    expected = expected_accounting(case, result, inputs, selected)
    failures = []
    # Strict type checks matter: Python otherwise equates True with 1.
    for key, value in expected.items():
        if key == "arrays":
            continue
        if key not in actual or type(actual[key]) is not type(value) or actual[key] != value:
            failures.append("memory_accounting:" + key)
    arrays = actual.get("arrays")
    if not isinstance(arrays, list) or len(arrays) != len(expected["arrays"]):
        failures.append("memory_accounting:arrays")
    else:
        by_name = {array.get("name"): array for array in arrays if isinstance(array, dict) and
                   isinstance(array.get("name"), str)}
        if len(by_name) != len(arrays) or set(by_name) != {a["name"] for a in expected["arrays"]}:
            failures.append("memory_accounting:array_identity")
        for array in expected["arrays"]:
            actual_array = by_name.get(array["name"], {})
            for key, value in array.items():
                if key not in actual_array or type(actual_array[key]) is not type(value) or actual_array[key] != value:
                    failures.append("memory_accounting:array:" + array["name"] + ":" + key)
    if case.hbm_budget_bytes is not None and expected["modeled_hbm_required_bytes"] > case.hbm_budget_bytes:
        failures.append("memory_accounting:over_budget")
    return failures
