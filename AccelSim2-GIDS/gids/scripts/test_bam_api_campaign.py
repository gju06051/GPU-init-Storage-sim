#!/usr/bin/env python3
"""Synthetic result-gate/plan tests; these are NOT simulator or hardware evidence."""

from copy import deepcopy
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_bam_api_campaign as gate
from test_stage1_v2_native_validation import fixture as native_fixture


def options(command):
    """Parse the runner's paired arguments and reject duplicate settings."""
    result, environment = {}, {}
    assert len(command[2:]) % 2 == 0
    for flag, value in zip(command[2::2], command[3::2]):
        assert flag.startswith("--"), flag
        if flag == "--extra-env":
            key, value = value.split("=", 1)
            assert key not in environment, key
            environment[key] = value
        else:
            assert flag not in result, flag
            result[flag] = value
    return result, environment


def ledger(case, reads):
    text = (f"GIDS SSD array: scheduler=per_device accepted={reads} completed={reads} "
            "inflight=0 invalid_queue=0 nonmonotonic=0\n")
    for identity in range(case.ssds):
        count = reads // case.ssds + (identity < reads % case.ssds)
        text += (f"GIDS SSD device {identity}: reads={count} accepted={count} completed={count} "
                 f"inflight=0 writes=0 write_bytes=0 read_bytes={count * 4096}\n")
    return text


def fixture(case=gate.Case("bfs")):
    graph = case.workload in {"bfs", "cc"}
    storage = gate.selected_arrays(case)
    parents = 8 if storage else 0
    reads = parents if case.cache_mode == "cold" else 0
    native_case = gate.native.Case(case.key, "bam_api", parents, reads, parents - reads, case.cache_bytes)
    summary, text = native_fixture(native_case)
    summary.update(gids_total_busy_waits="0", gids_total_cache_probes=str(parents))
    for start, end in (("gids_total_dram_cache_requests", "gids_total_dram_cache_native_completions"),
                       ("gids_total_control_memory_requests", "gids_total_control_native_completions")):
        summary[start] = summary[end] = str(parents)
    split = case.vertices // 2
    edge_bound = split * (split - 1) + (case.vertices - split) * (case.vertices - split - 1)
    iterations, edges = (2, min(case.vertices * 4, case.vertices * case.degree * 2, edge_bound)) if graph else (1, 0)
    logical = {"row_offsets": iterations * case.vertices * 2,
               "col_indices": iterations * edges} if graph else {
                   name: case.elements for name in gate.INPUTS[case.workload]}
    mutable = {"state_current", "state_next"} if graph else {"output"}
    result = {"workload": case.workload,
              "placement": "custom" if case.storage_arrays is not None else case.placement,
              "seed": case.seed, "elements": 0 if graph else case.elements,
              "vertices": case.vertices if graph else 0, "edges": edges,
              "requested_degree": case.degree if graph else 0, "iterations": iterations,
              "storage_arrays": storage,
              "native_arrays": sorted(set(gate.INPUTS[case.workload]) - set(storage) | mutable),
              "oracle_ok": True, "converged": True,
              "logical_reads_by_array": logical, "logical_input_reads": sum(logical.values()),
              "logical_storage_reads": sum(logical[name] for name in storage),
              "checksum": "0123456789abcdef", "topology_hash": "abcdef0123456789" if graph else "0000000000000000",
              "model_scope": "deterministic_algorithm_proxy"}
    result["memory_accounting"] = gate.memory_accounting.expected_accounting(case, result, gate.INPUTS[case.workload], storage)
    text += "gids_storage_api[0]_mode = explicit\n" + ledger(case, reads)
    return summary, text, result


def echo(text, result):
    return text + "GIDS_API_WORKLOAD_RESULT " + json.dumps(result) + "\n"


class BamApiPlanTests(unittest.TestCase):
    def test_optional_capacity_has_distinct_identity_and_preserves_historical_keys(self):
        base = gate.Case("bfs")
        legacy = {k: v for k, v in asdict(base).items() if k not in ("hbm_budget_bytes", "reserved_hbm_bytes")}
        self.assertTrue(base.key.endswith(gate.evidence.canonical_digest(legacy)[:12]))
        budgeted = replace(base, hbm_budget_bytes=80 * 1024**3, reserved_hbm_bytes=1024**3)
        self.assertNotEqual(base.key, budgeted.key)
        command = gate.workload_command(budgeted)
        for flag, value in (("--hbm-budget-bytes", 80 * 1024**3), ("--cache-bytes", base.cache_bytes),
                            ("--reserved-hbm-bytes", 1024**3)):
            self.assertEqual(command[command.index(flag) + 1], str(value))
        self.assertNotIn("--cache-bytes", gate.workload_command(base))
        for changes in ({"hbm_budget_bytes": 1}, {"reserved_hbm_bytes": 0},
                        {"hbm_budget_bytes": 0, "reserved_hbm_bytes": 0},
                        {"hbm_budget_bytes": True, "reserved_hbm_bytes": 0},
                        {"cache_bytes": 1048576.0}, {"cache_bytes": True},
                        {"hbm_budget_bytes": 2**64, "reserved_hbm_bytes": 0},
                        {"hbm_budget_bytes": 1048576, "reserved_hbm_bytes": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gate.workload_command(replace(base, **changes))

    def test_plan_counts_unique_stable_keys_and_smoke_pressure_exclusion(self):
        for suite, count in (("smoke", 28), ("graph", 70), ("capacity", 6)):
            with self.subTest(suite=suite):
                cases = gate.build_plan(suite)
                self.assertEqual(len(cases), count)
                self.assertEqual(len({case.key for case in cases}), count)
                self.assertEqual(cases, gate.build_plan(suite))
                self.assertTrue(all(gate.selected_arrays(case) is not None for case in cases))
        self.assertTrue(all(case.cache_bytes > 4096 for case in gate.build_plan("smoke")))
        self.assertEqual({case.cache_bytes for case in gate.build_plan("graph")}, {1048576})
        with self.assertRaises(ValueError):
            gate.build_plan("hardware_calibration")

    def test_smoke_covers_every_input_placement_and_two_full_profiles(self):
        cases = gate.build_plan("smoke")
        for workload in gate.INPUTS:
            placements = ("memory", "storage") if workload == "sequential_read" else gate.PLACEMENTS
            for placement in placements:
                self.assertIn(gate.Case(workload, placement), cases)
        full = [case for case in cases if case.profile in gate.PROFILES]
        self.assertEqual(len(full), 4)
        self.assertEqual({case.profile for case in full}, set(gate.PROFILES))
        self.assertTrue(all(case.ssds == 2 and case.product == "gids_optane_4kb_read" and
                            case.vertices == 4 and case.degree == 1 and case.placement == "storage" for case in full))
        samsung = [case for case in cases if case.product == "bam_samsung_4kb_read"]
        self.assertEqual(len(samsung), 2)
        self.assertTrue(all(case.profile == "h100_smoke" and case.ssds == 2 and case.placement == "storage"
                            and case.vertices == 4 and case.degree == 1 for case in samsung))

    def test_selected_array_aliases_and_named_overrides(self):
        for workload, names in gate.INPUTS.items():
            primary = names[-1] if workload in {"bfs", "cc"} else names[0]
            for placement, expected in (("memory", []), ("storage", sorted(names)),
                                        ("mixed", [primary]),
                                        ("reverse_mixed", sorted(set(names) - {primary}))):
                self.assertEqual(gate.selected_arrays(gate.Case(workload, placement)), expected)
            self.assertEqual(gate.selected_arrays(gate.Case(workload, storage_arrays="none")), [])
            self.assertEqual(gate.selected_arrays(gate.Case(workload, storage_arrays=",".join(reversed(names)))),
                             sorted(names))
        for selected in ("", "output", "state_current", "col_indices,col_indices", "col_indices,unknown"):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                gate.selected_arrays(gate.Case("bfs", storage_arrays=selected))
        with self.assertRaises(ValueError):
            gate.selected_arrays(gate.Case("bfs", "auto"))

    def test_workload_command_has_exact_executable_and_unambiguous_placement(self):
        case = gate.Case("bfs", seed=19, storage_arrays="row_offsets,col_indices")
        command = gate.workload_command(case)
        self.assertEqual(Path(command[0]), gate.PROXY)
        self.assertTrue(Path(command[0]).is_absolute())
        self.assertNotIn("--placement", command)
        self.assertEqual(command[command.index("--storage-arrays") + 1], "row_offsets,col_indices")
        self.assertEqual(command[command.index("--seed") + 1], "19")
        self.assertIn("--placement", gate.workload_command(replace(case, storage_arrays=None)))

    def test_explicit_command_fixes_api_queue_control_and_4k_transfer_semantics(self):
        command = gate.command_for(gate.Case("bfs"), Path("/tmp/bam-api-unit-not-run"), 0)
        args, env = options(command)
        for key, expected in {"gids-storage-api": "explicit", "gids-storage-window-file": "",
                              "gids-storage-window-fallback": "none", "gids-num-queues": "128",
                              "queue-limits": "1024", "gids-sq-depth": "1024", "gids-cq-depth": "1024",
                              "gids-cid-count": "1024", "gids-control-queue-depth": "1024",
                              "gids-dram-cache-queue-depth": "1024", "gids-storage-queue-depth": "0",
                              "gids-page-size": "4096", "gids-target-unit-bytes": "4096",
                              "gids-swarmio-io-unit-bytes": "4096", "gids-dram-cache-native-req-bytes": "64",
                              "gids-control-native-req-bytes": "32", "gids-bam-second-read": "0",
                              "completion-driven-gids-drain": "on", "gids-progress": "on",
                              "gids-progress-interval-ms": "5000", "timeout": "0", "jobs": "1"}.items():
            self.assertEqual(args["--" + key], expected, key)
        for key, expected in {"GIDS_STORAGE_DEVICE_MODEL": "per_device", "GIDS_STORAGE_BLOCK_SIZE": "512",
                              "GIDS_STORAGE_CONTROLLERS_PER_SSD": "1", "GIDS_STORAGE_CONTROLLER_QUEUE_DEPTH": "1024",
                              "GIDS_STORAGE_QUEUE_MAPPING": "ssd_data_mapping", "GIDS_STORAGE_DATA_MAPPING": "striped",
                              "GIDS_STORAGE_READ_MIOPS_PER_SSD": "0", "GIDS_STORAGE_READ_BANDWIDTH_GBPS_PER_SSD": "0",
                              "GIDS_CONTROL_LAYOUT_RESERVE_DEPTH": "4096", **gate.native.PROFILE_FLAGS["native_l2_v2"]}.items():
            self.assertEqual(env[key], expected, key)

    def test_profiles_convert_each_device_latency_and_do_not_reuse_smoke_gpu(self):
        expected = {("bam_a100_pcie4", "gids_optane_4kb_read"): (15510, "18"),
                    ("bam_a100_pcie4", "bam_samsung_4kb_read"): (456840, "18"),
                    ("h100_pcie5", "gids_optane_4kb_read"): (21780, "32"),
                    ("h100_pcie5", "bam_samsung_4kb_read"): (641520, "32")}
        for (profile, product), (latency, pcie) in expected.items():
            with self.subTest(profile=profile, product=product):
                args, env = options(gate.command_for(gate.Case("bfs", profile=profile, product=product),
                                                     Path("/tmp/bam-api-unit-not-run"), 0))
                self.assertEqual(args["--latencies"], str(latency))
                self.assertEqual(env["GIDS_STORAGE_READ_LATENCY"], str(latency))
                self.assertEqual(args["--gids-pcie-fabric-bytes-per-cycle"], pcie)
                self.assertNotEqual(Path(args["--gpgpusim-config"]), gate.native.CONFIG)
                self.assertIn("full_", args["--gpgpusim-config"])
        args, _ = options(gate.command_for(gate.Case("bfs"), Path("/tmp/bam-api-unit-not-run"), 180))
        self.assertEqual(Path(args["--gpgpusim-config"]), gate.native.CONFIG)
        self.assertEqual(args["--timeout"], "180")

    def test_one_factor_changes_preserve_gpu_cache_api_controls(self):
        base = gate.Case("bfs", profile="bam_a100_pcie4")
        args, env = options(gate.command_for(base, Path("/tmp/bam-api-unit-not-run"), 0))
        variants = [(replace(base, ssds=2), {"--gids-target-miops"}, {"GIDS_ACTIVE_SSDS", "GIDS_NUM_CONTROLLERS"}),
                    (replace(base, hbm_chunk=128), {"--gids-dram-cache-native-req-bytes"}, set()),
                    (replace(base, cache_mode="cache_only"), set(), {"GIDS_CACHE_PREPOPULATE_WINDOWS"}),
                    (replace(base, cache_bytes=2097152), {"--gids-cache-capacity"}, set())]
        for case, arg_changes, env_changes in variants:
            with self.subTest(case=case):
                changed_args, changed_env = options(gate.command_for(case, Path("/tmp/bam-api-unit-not-run"), 0))
                self.assertEqual({key for key in args if args[key] != changed_args[key]}, arg_changes)
                self.assertEqual({key for key in env if env[key] != changed_env[key]}, env_changes)

    def test_invalid_device_and_native_parameters_rejected(self):
        for change in ({"ssds": 0}, {"ssds": 3}, {"profile": "a100_smoke"}, {"product": "45.8_miops"},
                       {"cache_mode": "direct"}, {"hbm_chunk": 4096}, {"cache_bytes": 0}, {"cache_bytes": 4097}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate.command_for(replace(gate.Case("bfs"), **change), Path("/tmp/bam-api-unit-not-run"), 0)


class BamApiResultGateTests(unittest.TestCase):
    def test_cache_outcomes_include_busy_coalescing_without_double_counting_io(self):
        case = gate.Case("bfs", cache_mode="cache_only")
        summary, text, result = fixture(case)
        summary.update(gids_total_hits="5", gids_total_busy_waits="3")
        self.assertEqual(gate.validate(case, summary, echo(text, result))[0], [])
        for field in ("gids_total_accesses", "gids_total_hits", "gids_total_misses",
                      "gids_total_busy_waits", "gids_total_cache_probes"):
            for value in (None, "NaN", str(int(summary[field]) + 1)):
                with self.subTest(field=field, value=value):
                    self.assertTrue(gate.validate(case, dict(summary, **{field: value}), echo(text, result))[0])
        metrics = gate.result_metrics(case, summary)
        self.assertEqual(metrics["resident_hit_fraction"], 5 / 8)
        self.assertEqual(metrics["busy_coalesced_fraction"], 3 / 8)
        self.assertEqual(metrics["native_replay_sector_bytes"], 32)
        self.assertEqual(metrics["native_dma_fill_chunk_bytes"], 64)
        self.assertAlmostEqual(metrics["simulated_gpu_us"], 40000 / 1980)

    def test_memory_ledger_is_strict_but_historical_metadata_stays_optional(self):
        case = gate.Case("bfs")
        summary, text, result = fixture(case)
        self.assertEqual(gate.validate(case, summary, echo(text, result), require_memory_accounting=True)[0], [])
        missing = dict(result)
        missing.pop("memory_accounting")
        self.assertEqual(gate.validate(case, summary, echo(text, missing))[0], [])
        self.assertIn("missing_memory_accounting", gate.validate(case, summary, echo(text, missing), require_memory_accounting=True)[0])
        for field, original in result["memory_accounting"].items():
            changed = deepcopy(result)
            changed["memory_accounting"].pop(field)
            with self.subTest(field=field):
                self.assertTrue(gate.validate(case, summary, echo(text, changed))[0])
        for field in result["memory_accounting"]["arrays"][0]:
            changed = deepcopy(result)
            changed["memory_accounting"]["arrays"][0][field] = "incorrect"
            with self.subTest(array_field=field):
                self.assertTrue(gate.validate(case, summary, echo(text, changed))[0])
        changed = deepcopy(result)
        changed["memory_accounting"]["schema_version"] = True
        self.assertTrue(gate.validate(case, summary, echo(text, changed))[0])
        changed = deepcopy(result)
        changed["memory_accounting"]["arrays"][1] = changed["memory_accounting"]["arrays"][0]
        self.assertTrue(gate.validate(case, summary, echo(text, changed))[0])
        changed = deepcopy(result)
        changed["edges"] = float(changed["edges"])
        self.assertTrue(gate.validate(case, summary, echo(text, changed))[0])
        for invalid in (True, -1, 1.0, 2**64):
            with self.subTest(shape=invalid), self.assertRaises(ValueError):
                gate.memory_accounting.expected_accounting(case, dict(result, edges=invalid), gate.INPUTS[case.workload], gate.selected_arrays(case))
        for large in (2**61, (2**64 - 1) // 8):
            with self.subTest(overflow=large), self.assertRaises(ValueError):
                gate.memory_accounting.expected_accounting(case, dict(result, edges=large), gate.INPUTS[case.workload], gate.selected_arrays(case))

    def test_capacity_admission_checks_native_states_cache_and_declared_reserve(self):
        base = gate.Case("bfs", hbm_budget_bytes=80 * 1024**3, reserved_hbm_bytes=1024**3)
        for placement in gate.PLACEMENTS:
            case = replace(base, placement=placement)
            summary, text, result = fixture(case)
            self.assertEqual(gate.validate(case, summary, echo(text, result))[0], [])
            memory = result["memory_accounting"]
            self.assertEqual(memory["mutable_state_bytes"], case.vertices * 8)
            self.assertEqual(memory["modeled_hbm_required_bytes"], memory["native_resident_bytes"] + case.cache_bytes + case.reserved_hbm_bytes)
            changed = replace(case, hbm_budget_bytes=case.cache_bytes + case.reserved_hbm_bytes)
            bad = deepcopy(result)
            bad["memory_accounting"] = gate.memory_accounting.expected_accounting(changed, bad, gate.INPUTS[case.workload], gate.selected_arrays(case))
            self.assertIn("memory_accounting:over_budget", gate.validate(changed, summary, echo(text, bad))[0])
            bad.pop("memory_accounting")
            self.assertIn("missing_memory_accounting", gate.validate(case, summary, echo(text, bad))[0])

    def test_good_fixture_all_smoke_cases(self):
        for case in gate.build_plan("smoke"):
            with self.subTest(case=case.key):
                summary, text, result = fixture(case)
                self.assertEqual(gate.validate(case, summary, echo(text, result)), ([], result))

    def test_workload_identity_oracle_and_mapping_fail_closed(self):
        case = gate.Case("bfs")
        summary, text, result = fixture(case)
        changes = {"workload": "cc", "seed": 9, "placement": "memory", "elements": 1,
                   "vertices": 9, "requested_degree": 9, "model_scope": "real_bam",
                   "oracle_ok": 1, "converged": False, "storage_arrays": ["row_offsets"],
                   "native_arrays": ["state_current"], "checksum": "not-a-hash", "topology_hash": "0"}
        for name, value in changes.items():
            with self.subTest(name=name):
                self.assertTrue(gate.validate(case, summary, echo(text, dict(result, **{name: value})))[0])
                missing = dict(result)
                missing.pop(name)
                self.assertTrue(gate.validate(case, summary, echo(text, missing))[0])
        for changed in (text, echo(echo(text, result), result), text + "GIDS_API_WORKLOAD_RESULT {invalid}\n"):
            self.assertTrue(gate.validate(case, summary, changed)[0])

    def test_numeric_work_metadata_cannot_be_missing_zero_or_self_consistent_wrong(self):
        for case in (gate.Case("bfs"), gate.Case("vector_add")):
            summary, text, result = fixture(case)
            for field in ("edges", "iterations", "logical_reads_by_array", "logical_input_reads", "logical_storage_reads"):
                missing = dict(result)
                missing.pop(field)
                with self.subTest(workload=case.workload, missing=field):
                    self.assertTrue(gate.validate(case, summary, echo(text, missing))[0])
            for factor in (0, 2):
                changed = deepcopy(result)
                changed["logical_reads_by_array"] = {key: value * factor for key, value in result["logical_reads_by_array"].items()}
                changed["logical_input_reads"] *= factor
                changed["logical_storage_reads"] *= factor
                with self.subTest(workload=case.workload, factor=factor):
                    self.assertTrue(gate.validate(case, summary, echo(text, changed))[0])
            for count in (None, -1, 0, "NaN", case.vertices + 1):
                with self.subTest(workload=case.workload, iterations=count):
                    self.assertTrue(gate.validate(case, summary, echo(text, dict(result, iterations=count)))[0])
            for edges in ((0, 3, case.vertices * case.degree * 2 + 2) if case.workload == "bfs" else (1, 128)):
                with self.subTest(workload=case.workload, edges=edges):
                    self.assertTrue(gate.validate(case, summary, echo(text, dict(result, edges=edges)))[0])

    def test_every_drain_and_completion_presence_field_is_required(self):
        case = gate.Case("bfs")
        summary, text, result = fixture(case)
        zero_fields = ("exit_code", "timed_out", "max_cycle_hit", "summary_recovered_from_logs",
                       "gids_completion_drain_limit_hit", *gate.native.ZERO_FIELDS)
        for field in zero_fields:
            for value in (None, "1", "NaN", "-1"):
                with self.subTest(field=field, value=value):
                    self.assertTrue(gate.validate(case, dict(summary, **{field: value}), echo(text, result))[0])
        for field in ("final_sim_stats_present", "backend_runtime_stats_present", "gids_runtime_stats_present",
                      "tot_sim_cycles", "l2_accesses"):
            for value in (None, "0"):
                with self.subTest(field=field, value=value):
                    self.assertTrue(gate.validate(case, dict(summary, **{field: value}), echo(text, result))[0])

    def test_parent_replay_hbm_and_control_conservation(self):
        case = gate.Case("bfs")
        summary, text, result = fixture(case)
        fields = (*gate.native.PARENT_FIELDS, "gids_total_storage_read_requests", "gids_total_cache_slot_ref_releases",
                  "gids_total_cache_slot_replay_completions", "gids_total_dram_cache_native_completions",
                  "gids_total_control_native_completions")
        for field in fields:
            with self.subTest(field=field):
                changed = dict(summary, **{field: str(int(summary[field]) + 1)})
                self.assertTrue(gate.validate(case, changed, echo(text, result))[0])
        for field in ("gids_total_storage_writeback_requests", "gids_total_storage_writeback_completions"):
            self.assertIn("unexpected_storage_write", gate.validate(case, dict(summary, **{field: "1"}), echo(text, result))[0])

    def test_native_only_and_cold_cache_mode_routing_separation(self):
        for case in (gate.Case("bfs", "memory"), gate.Case("bfs", cache_mode="cache_only")):
            summary, text, result = fixture(case)
            changed = dict(summary, gids_total_storage_read_completions="1", gids_total_storage_read_requests="1")
            self.assertIn("unexpected_ssd_io", gate.validate(case, changed, echo(text, result))[0])
        case = gate.Case("bfs")
        summary, text, result = fixture(case)
        changed = dict(summary, gids_total_storage_read_completions="0", gids_total_storage_read_requests="0")
        self.assertIn("cold_storage_not_exercised", gate.validate(case, changed, echo(text, result))[0])
        for replacement in ("legacy", "missing"):
            changed = text.replace("gids_storage_api[0]_mode = explicit", "" if replacement == "missing" else "gids_storage_api[0]_mode = legacy")
            self.assertIn("missing_explicit_routing", gate.validate(case, summary, echo(changed, result))[0])

    def test_native_child_atomic_visibility_and_origin_errors_rejected(self):
        case = gate.Case("bfs")
        summary, text, result = fixture(case)
        for old, new in (("gids_native_replay[0]_pending = 0", "gids_native_replay[0]_pending = 1"),
                         ("gids_native_replay[0]_return_callback_count = 8", "gids_native_replay[0]_return_callback_count = 9"),
                         ("metadata_atomic_releases = 4", "metadata_atomic_releases = 3"),
                         ("dma_visibility_published = 8", "dma_visibility_published = 7"),
                         ("traffic_gpu_control_completed_bytes = 128", "traffic_gpu_control_completed_bytes = 127")):
            with self.subTest(old=old):
                self.assertIn(old, text)
                self.assertTrue(gate.validate(case, summary, echo(text.replace(old, new), result))[0])

    def test_final_cumulative_counter_snapshot_is_not_summed(self):
        case = gate.Case("bfs")
        summary, final_text, result = fixture(case)
        partial = final_text.replace("_pending = 0", "_pending = 1").replace("_issued = 8", "_issued = 3")
        combined = partial + final_text
        self.assertEqual(gate.validate(case, summary, echo(combined, result))[0], [])
        final = gate.final_counter_text(combined)
        self.assertEqual(final.count("gids_native_replay[0]_issued ="), 1)
        self.assertIn("gids_native_replay[0]_issued = 8", final)
        self.assertNotIn("GIDS SSD array", final)
        self.assertTrue(gate.validate(case, summary, echo(final_text + partial, result))[0])

    def test_per_device_ledger_requires_final_4k_read_conservation(self):
        case = gate.Case("bfs", ssds=2)
        good = ledger(case, 8)
        self.assertEqual(gate.device_errors(case, good, 8), [])
        for changed in ("", good.replace("scheduler=per_device", "scheduler=fluid"),
                        good.replace("device 1:", "device 2:"),
                        good.replace("read_bytes=16384", "read_bytes=2048"),
                        good.replace("inflight=0", "inflight=1"),
                        good.replace("completed=4", "completed=3"),
                        good.replace("reads=4", "reads=3"),
                        good.replace("writes=0", "writes=1"),
                        good.replace("accepted=8", "accepted=9"),
                        good.replace("invalid_queue=0", "invalid_queue=NaN"),
                        good.replace("nonmonotonic=0", ""),
                        good + good.splitlines()[-1] + "\n"):
            with self.subTest(ledger=changed):
                self.assertTrue(gate.device_errors(case, changed, 8))
        self.assertEqual(gate.device_errors(case, ledger(case, 2) + good, 8), [])

    def test_cross_placement_oracle_independent_of_profile_and_storage_count(self):
        case = gate.Case("bfs")
        _, _, result = fixture(case)
        def run(value, chosen=case, status="PASS"):
            return {"key": chosen.key, "case": asdict(chosen), "status": status, "workload_result": value}
        baseline = run(result)
        other = replace(case, placement="reverse_mixed", profile="bam_a100_pcie4", ssds=2)
        self.assertEqual(gate.cross_placement_errors([baseline, run(result, other)]), [])
        for field in ("checksum", "topology_hash", "edges", "iterations", "logical_input_reads"):
            changed = dict(result, **{field: "different"})
            with self.subTest(field=field):
                self.assertTrue(gate.cross_placement_errors([baseline, run(changed, other)]))
                self.assertEqual(gate.cross_placement_errors([baseline, run(changed, other, "FAIL")]), [])
                self.assertEqual(gate.cross_placement_errors([baseline, run(changed, replace(other, seed=2))]), [])


class BamApiPreparationTests(unittest.TestCase):
    def test_cancellation_never_hides_oracle_timeout_or_provenance_failure(self):
        self.assertTrue(gate.cancelled_execution(-15, None, True))
        self.assertTrue(gate.cancelled_execution(1, {"exit_code": "-15", "timed_out": "0"}, True))
        self.assertFalse(gate.cancelled_execution(-15, None, False))
        self.assertFalse(gate.cancelled_execution(1, {"exit_code": "-15", "timed_out": "1"}, True))
        self.assertFalse(gate.cancelled_execution(1, {"exit_code": "2", "timed_out": "0"}, True))
        self.assertFalse(gate.cancelled_execution(-15, {"exit_code": "4", "timed_out": "0"}, True))
        self.assertFalse(gate.cancelled_execution(-15, {"exit_code": "124", "timed_out": "1"}, True))
        self.assertFalse(gate.cancelled_execution(-15, {"exit_code": "0", "timed_out": "0", "max_cycle_hit": "1"}, True))
        self.assertFalse(gate.cancelled_execution(-15, {"exit_code": "0", "timed_out": "0", "final_sim_stats_present": "1"}, True))
        runs = [{"status": "PASS"}, {"status": "CANCELLED"}]
        self.assertEqual(gate.campaign_status(runs, 3, [], True), "CANCELLED")
        self.assertEqual(gate.campaign_status(runs, 3, ["source_changed"], True), "FAIL")
        self.assertEqual(gate.campaign_status(runs + [{"status": "FAIL"}], 3, [], True), "FAIL")
        self.assertEqual(gate.campaign_status(runs[:1], 1, [], True), "PASS")
        self.assertEqual(gate.campaign_status(runs[:1], 3, [], False), "FAIL")
        self.assertEqual(gate.outcome_counts(runs, 4, 1),
                         dict(finished=2, completed=2, passed=1, failed=0, cancelled=1, queued=1))

    def prepare_empty(self, out):
        with patch.object(gate, "capture_inputs", return_value={"frozen": 1}), patch.object(gate, "build_plan", return_value=[]):
            return gate.prepare(out, "smoke", 1, 0)

    def test_preparation_records_no_hardware_accuracy_claim(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "campaign"
            prepared = self.prepare_empty(out)
            self.assertIsNone(prepared["hardware_mse"])
            self.assertFalse(prepared["paper_dataset_reproduction"])
            self.assertEqual(prepared["evidence_class"], gate.EVIDENCE)
            self.assertEqual(prepared["digest"], gate.evidence.canonical_digest({key: value for key, value in prepared.items() if key != "digest"}))
            with self.assertRaisesRegex(ValueError, "output exists"):
                self.prepare_empty(out)

    def test_digest_tampering_and_source_change_fail_before_subprocess(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(gate.subprocess, "run") as dispatch:
            out = Path(temporary) / "campaign"
            prepared = self.prepare_empty(out)
            changed = dict(prepared, jobs=2)
            gate.write_json(out / "prepared.json", changed)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                gate.run(out)
            self.assertFalse((out / "run.claim").exists())
            gate.write_json(out / "prepared.json", prepared)
            with patch.object(gate, "capture_inputs", return_value={"frozen": 2}):
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    gate.run(out)
            dispatch.assert_not_called()
            self.assertTrue((out / "run.claim").is_dir())

    def test_atomic_claim_prevents_second_coordinator(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(gate.subprocess, "run") as dispatch:
            out = Path(temporary) / "campaign"
            self.prepare_empty(out)
            (out / "run.claim").mkdir()
            with self.assertRaisesRegex(ValueError, "already claimed"):
                gate.run(out)
            dispatch.assert_not_called()

    def test_manifest_edit_after_preparation_cannot_dispatch(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(gate.subprocess, "run") as dispatch:
            out = Path(temporary) / "campaign"
            with patch.object(gate, "capture_inputs", return_value={"frozen": 1}), patch.object(gate, "build_plan", return_value=[gate.Case("bfs")]):
                prepared = gate.prepare(out, "smoke", 1, 0)
                manifest = Path(prepared["rows"][0]["manifest"]["path"])
                manifest.write_text("changed benchmark command\n")
                with self.assertRaisesRegex(ValueError, "manifest changed"):
                    gate.run(out)
            dispatch.assert_not_called()

    def test_manifest_edit_immediately_before_dispatch_stops_with_failed_report(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(gate.subprocess, "run") as dispatch:
            out = Path(temporary) / "campaign"
            with patch.object(gate, "capture_inputs", return_value={"frozen": 1}), patch.object(gate, "build_plan", return_value=[gate.Case("bfs")]):
                prepared = gate.prepare(out, "smoke", 1, 0)
            manifest = Path(prepared["rows"][0]["manifest"]["path"])
            captures = 0
            def capture():
                nonlocal captures
                captures += 1
                if captures == 2:
                    manifest.write_text("changed immediately before dispatch\n")
                return {"frozen": 1}
            with patch.object(gate, "capture_inputs", side_effect=capture), patch.object(gate.signal, "signal"), \
                    patch.object(gate.telemetry, "snapshot", return_value={}), redirect_stdout(io.StringIO()):
                self.assertEqual(gate.run(out), 1)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["completed"], 0)
            self.assertIn("source_binary_or_manifest_changed_before_dispatch", report["errors"])
            dispatch.assert_not_called()

    def test_manifest_change_during_worker_cannot_pass_final_campaign(self):
        with tempfile.TemporaryDirectory() as temporary:
            out, case = Path(temporary) / "campaign", gate.Case("bfs")
            with patch.object(gate, "capture_inputs", return_value={"frozen": 1}), patch.object(gate, "build_plan", return_value=[case]):
                prepared = gate.prepare(out, "smoke", 1, 0)
            row = prepared["rows"][0]
            manifest, destination = Path(row["manifest"]["path"]), Path(row["destination"])
            summary, text, result = fixture(case)
            raw = destination / "raw"
            raw.mkdir()
            stdout = raw / "simulator.stdout"
            stdout.write_text(echo(text, result))
            (raw / "summary.csv").write_text("synthetic fixture,not simulator evidence\n")
            summary["stdout"] = str(stdout)
            def dispatch(*args, **kwargs):
                manifest.write_text("changed while the worker was running\n")
                return SimpleNamespace(returncode=0)
            with patch.object(gate, "capture_inputs", return_value={"frozen": 1}), patch.object(gate.signal, "signal"), \
                    patch.object(gate.subprocess, "run", side_effect=dispatch), \
                    patch.object(gate.native, "read_row", return_value=summary), \
                    patch.object(gate.telemetry, "snapshot", return_value={}), redirect_stdout(io.StringIO()):
                self.assertEqual(gate.run(out), 1)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(report["runs"][0]["status"], "PASS")
            self.assertIn("workload_manifest_changed:" + case.key, report["errors"])


if __name__ == "__main__":
    unittest.main()
