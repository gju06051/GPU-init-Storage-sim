#!/usr/bin/env python3
"""Atomic divert guard and strict GIDS_* env parsing: compiled parser unit plus
source-wiring contracts for the pre-L2 intercept, the guard probe runner's
report parsing, and the cudaHostRegister containment check (not GPU runs).

The simulator-level behaviour (abort message, count_only counter, one-time
warning, mode-dependent default) is exercised by
run_storage_atomic_guard_probe.py on the built gids_storage_atomic_guard_probe
binary; these tests pin the pieces that run cannot see (every accepted/rejected
env spelling, where in the intercept the guard fires) and the runner's gate on
fixture stdout/stderr so a simulator run cannot pass vacuously.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import run_stage1_v2_native_validation as native
import run_storage_atomic_guard_probe as guard

GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"
LIBCUDA = GIDS.parent / "gpu-simulator/gpgpu-sim/libcuda"
PROBE_SOURCE = GIDS.parent / "gpu_benchmark/benchmarks/prepare/src/gids_storage_atomic_guard_probe.cu"
EXPLICIT_ABORT, EXPLICIT_COUNT_ONLY, LEGACY_DEFAULT = guard.CASES


def between(text: str, start: str, end: str) -> str:
    """Return the source span after the first `start` up to the next `end`."""
    head = text.split(start, 1)
    if len(head) != 2:
        raise AssertionError(f"missing marker: {start!r}")
    return head[1].split(end, 1)[0]


class EnvParseUnitTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "g++ required for the header unit")
    def test_compiled_env_parse_unit(self):
        with tempfile.TemporaryDirectory(prefix="gids-env-parse-") as temporary:
            binary = Path(temporary) / "env_parse_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            "-I", str(CORE), str(GIDS / "tests/env_parse_unit.cc"),
                            "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
            self.assertIn("env_parse_unit: ok", result.stdout)

    def test_backend_env_helpers_delegate_to_header_parsers_and_abort_on_invalid(self):
        source = (CORE / "gids_backend.cc").read_text()
        self.assertIn('#include "gids_env_parse.h"', source)
        u32 = between(source, "unsigned gids_backend_t::env_u32(", "\n}\n")
        self.assertIn("env_u64(name, default_value)", u32)
        u64 = between(source, "unsigned long long gids_backend_t::env_u64(", "\n}\n")
        self.assertIn("gids::env::parse_u64(value, &parsed)", u64)
        self.assertIn("case gids::env::U64_EMPTY:\n      return default_value;", u64)
        self.assertIn("is not an unsigned integer", u64)
        self.assertIn("abort();", u64)
        boolean = between(source, "bool gids_backend_t::env_bool(", "\n}\n")
        self.assertIn("gids::env::parse_bool(value)", boolean)
        self.assertIn("case gids::env::BOOL_EMPTY:\n      return default_value;", boolean)
        self.assertIn("is not a boolean", boolean)
        self.assertIn("abort();", boolean)
        # No silent fallback survives in either helper.
        self.assertNotIn("if (end == value) return default_value;", u64 + boolean)


class StorageAtomicPolicyTests(unittest.TestCase):
    def policy_block(self):
        source = (CORE / "gids_backend.cc").read_text()
        return between(source, "const char *storage_atomic_policy_default =",
                       "m_gids_control_shared_addresses = env_bool(")

    def test_default_follows_storage_api_mode_and_env_always_wins(self):
        source = (CORE / "gids_backend.cc").read_text()
        # Member defaults before the constructor body resolves the knob.
        self.assertIn("m_gids_storage_atomic_policy(GIDS_STORAGE_ATOMIC_ABORT)", source)
        self.assertIn("m_gids_storage_atomic_policy_from_env(false)", source)
        self.assertIn("m_gids_storage_atomic_diverts(0)", source)
        block = self.policy_block()
        self.assertIn('m_gids_storage_api_explicit ? "abort" : "count_only"', block)
        self.assertIn('getenv("GIDS_STORAGE_ATOMIC_POLICY")', block)
        # Same unset/empty rule as env_str(): an empty value is the default.
        self.assertIn("storage_atomic_policy_env && storage_atomic_policy_env[0]", block)
        self.assertIn("? storage_atomic_policy_env\n"
                      "                                          : storage_atomic_policy_default", block)
        self.assertIn('strcmp(storage_atomic_policy, "count_only") == 0', block)
        self.assertIn("m_gids_storage_atomic_policy = GIDS_STORAGE_ATOMIC_COUNT_ONLY", block)
        self.assertIn('strcmp(storage_atomic_policy, "abort") == 0', block)
        self.assertIn("m_gids_storage_atomic_policy = GIDS_STORAGE_ATOMIC_ABORT", block)
        self.assertIn("Unsupported GIDS_STORAGE_ATOMIC_POLICY=%s", block)
        self.assertIn("abort();", block)
        # The legacy default is exactly the pre-guard behaviour, not a new mode.
        self.assertNotIn('env_str("GIDS_STORAGE_ATOMIC_POLICY"', source)

    def test_count_only_prints_one_process_wide_warning_at_construction(self):
        block = self.policy_block()
        warning = between(block, "if (m_gids_enabled &&\n      m_gids_storage_atomic_policy == GIDS_STORAGE_ATOMIC_COUNT_ONLY) {",
                          "\n  }\n")
        self.assertIn("static bool warned_count_only = false;", warning)
        self.assertIn("if (!warned_count_only) {", warning)
        self.assertIn("warned_count_only = true;", warning)
        self.assertIn("fprintf(stderr,", warning)
        text = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', warning))
        self.assertTrue(text.startswith(guard.WARNING_PREFIX), text)
        self.assertIn("results are not functionally valid for kernels that atomically update storage-backed data", text)
        self.assertIn("fflush(stderr);", warning)
        # Printed regardless of whether the policy came from env or default.
        self.assertNotIn("from_env", warning)

    def test_divert_counts_under_count_only_and_aborts_with_the_documented_message(self):
        source = (CORE / "gids_backend.cc").read_text()
        body = between(source, "void gids_backend_t::storage_atomic_divert(", "\n}\n")
        count_branch = between(body, "GIDS_STORAGE_ATOMIC_COUNT_ONLY) {", "}")
        self.assertIn("m_gids_storage_atomic_diverts++;", count_branch)
        self.assertIn("return;", count_branch)
        message = between(body, "fprintf(stderr,", ");")
        self.assertIn('"GIDS: atomic %s to storage-backed address 0x%llx from SM %u warp "', message)
        self.assertIn('"%u; storage atomics are not modeled by the typed API (see "', message)
        self.assertIn('"docs/archive/development/bam_compat_plan.md; set GIDS_STORAGE_ATOMIC_POLICY=count_only "', message)
        self.assertIn("opcode ? opcode : \"atomic\", addr, sm_id, warp_id", message)
        text = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', message))
        self.assertRegex(text.replace("%s", "atom").replace("%llx", "c0000000").replace("%u", "3"), guard.ABORT_RE)
        # Buffered stdout evidence (probe lines, statistics) survives the abort.
        self.assertLess(body.index("return;"), body.index("fflush(stdout);"))
        self.assertLess(body.index("fflush(stdout);"), body.index("abort();"))

    def test_print_exports_policy_source_and_counter_per_partition(self):
        source = (CORE / "gids_backend.cc").read_text()
        printer = between(source, "void gids_backend_t::print(FILE *fp) const {", "print_v2_stat(fp);")
        self.assertIn('"gids_storage_atomic_policy[%u] = %s\\n"', printer)
        self.assertIn('"gids_storage_atomic_policy_source[%u] = %s\\n"', printer)
        self.assertIn('m_gids_storage_atomic_policy_from_env ? "env" : "default"', printer)
        self.assertIn('"gids_storage_atomic_diverts[%u] = %llu\\n"', printer)
        self.assertIn("m_gids_storage_atomic_diverts", printer)
        # The runner's regexes match the exact printed shape.
        self.assertTrue(guard.POLICY_RE.search("gids_storage_atomic_policy[3] = count_only\n"))
        self.assertTrue(guard.SOURCE_RE.search("gids_storage_atomic_policy_source[3] = default\n"))
        self.assertTrue(guard.DIVERTS_RE.search("gids_storage_atomic_diverts[3] = 12\n"))

    def test_header_declares_policy_enum_source_flag_counter_and_entry_point(self):
        header = (CORE / "gids_backend.h").read_text()
        self.assertIn("GIDS_STORAGE_ATOMIC_ABORT,\n    GIDS_STORAGE_ATOMIC_COUNT_ONLY,", header)
        self.assertIn("gids_storage_atomic_policy_t m_gids_storage_atomic_policy;", header)
        self.assertIn("bool m_gids_storage_atomic_policy_from_env;", header)
        self.assertIn("unsigned long long m_gids_storage_atomic_diverts;", header)
        self.assertIn("void storage_atomic_divert(const char *opcode, unsigned long long addr,", header)
        comment = between(header, "// Called by the pre-L2 intercept for every atomic access", "void storage_atomic_divert(")
        self.assertIn("The default depends on GIDS_STORAGE_API_MODE", comment)
        self.assertIn("explicit", comment)
        self.assertIn("legacy defaults to count_only", comment)
        self.assertIn("gids_storage_atomic_policy_source = env|default", comment)
        self.assertNotIn("abort (default)", comment)


class PreL2InterceptWiringTests(unittest.TestCase):
    def test_partition_unit_delegates_to_the_backend(self):
        header = (CORE / "l2cache.h").read_text()
        self.assertIn("void gids_pre_l2_storage_atomic_divert(const char *opcode,", header)
        source = (CORE / "l2cache.cc").read_text()
        body = between(source, "void memory_partition_unit::gids_pre_l2_storage_atomic_divert(", "\n}\n")
        self.assertIn("m_gids_backend->storage_atomic_divert(opcode, addr, sm_id, warp_id);", body)

    def test_classifier_tests_isatomic_before_the_ptx_lookup_and_covers_atom_and_red(self):
        source = (CORE / "shader.cc").read_text()
        self.assertIn('#include "../cuda-sim/ptx_ir.h"', source)
        body = between(source, "static const char *gids_storage_atomic_opcode(", "\n}\n")
        self.assertLess(body.index("inst.isatomic()"), body.index("pc_to_instruction(inst.pc)"))
        fallback = between(body, "if (!inst.isatomic()) {", "\n  }\n")
        self.assertIn("opcode != ATOM_OP && opcode != RED_OP", fallback)
        self.assertIn("return NULL;", fallback)
        self.assertIn("get_opcode_cstr()", fallback)
        # The lookup names the opcode on both paths; the comment must not claim
        # it only runs for non-atomics.
        self.assertEqual(body.count("pc_to_instruction(inst.pc)"), 2)
        comment = between(source, "// PTX opcode of a warp instruction the pre-L2 intercept is about to divert",
                          "static const char *gids_storage_atomic_opcode(")
        self.assertIn("isatomic() is\n// checked first", comment)
        self.assertIn("lookup then names the opcode", comment)
        self.assertIn("for non-atomics, catches red.*", comment)
        self.assertNotIn("only\n// runs when it is false", comment)

    def test_guard_fires_after_admission_and_before_the_backend_push(self):
        source = (CORE / "shader.cc").read_text()
        block = between(source, "if (gids_pre_l2_handles_accessq_back(inst)) {\n    unsigned issue_slots",
                        "return inst.accessq_empty();")
        # One classification per warp instruction per cycle, outside the slot loop.
        self.assertLess(block.index("gids_storage_atomic_opcode(m_core->get_gpu(), inst)"),
                        block.index("for (unsigned i = 0; i < issue_slots; ++i)"))
        full_check = block.index("if (mp->gids_pre_l2_full(mf)) {")
        guard_call = block.index("if (gids_atomic_opcode) {")
        push = block.index("mp->push_gids_pre_l2(mf);")
        self.assertLess(full_check, guard_call)
        self.assertLess(guard_call, push)
        call = between(block, "if (gids_atomic_opcode) {", "}")
        self.assertIn("mp->gids_pre_l2_storage_atomic_divert(", call)
        self.assertIn("gids_atomic_opcode, gids_access.get_addr(), m_core->get_sid(),", call)
        self.assertIn("inst.warp_id()", call)
        # Exactly one divert call site: the two L1D-path stalls in
        # process_memory_access_queue are untouched and non-atomic
        # classification behaviour is unchanged.
        self.assertEqual(source.count("gids_pre_l2_storage_atomic_divert("), 1)
        self.assertEqual(len(re.findall(r"if \(gids_pre_l2_handles_accessq_back\(inst\)\) return COAL_STALL;", source)), 2)
        predicate = between(source, "bool ldst_unit::gids_pre_l2_handles_accessq_back(warp_inst_t &inst) {", "\n}\n")
        self.assertNotIn("isatomic", predicate)


class HostRegisterContainmentTests(unittest.TestCase):
    """cudaHostRegister rejects any byte overlap with a recorded range.

    The overlap helper is compiled out of cuda_runtime_api.cc verbatim into a
    harness with a stand-in cuda_runtime_api struct, so the test exercises the
    shipped code rather than a re-implementation.
    """

    HARNESS = r"""
#include <cstddef>
#include <cstdio>
#include <map>
struct cuda_runtime_api { std::map<void *, size_t> host_registered_memory; };
%s
static int failures = 0;
static void expect(bool actual, bool wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s\n", label); }
}
int main() {
  cuda_runtime_api api;
  api.host_registered_memory[(void *)0x1000] = 0x100;   // [0x1000, 0x1100)
  api.host_registered_memory[(void *)0x3000] = 0x100;   // [0x3000, 0x3100)
  expect(host_registered_range_overlaps(&api, 0x1000, 0x1100), true, "identical");
  expect(host_registered_range_overlaps(&api, 0x0800, 0x2000), true, "candidate_strictly_contains_record");
  expect(host_registered_range_overlaps(&api, 0x1010, 0x1020), true, "candidate_contained_by_record");
  expect(host_registered_range_overlaps(&api, 0x0f00, 0x1001), true, "overlap_at_head");
  expect(host_registered_range_overlaps(&api, 0x10ff, 0x1200), true, "overlap_at_tail");
  expect(host_registered_range_overlaps(&api, 0x0800, 0x4000), true, "candidate_contains_two_records");
  expect(host_registered_range_overlaps(&api, 0x1080, 0x3080), true, "spans_gap_touching_both");
  expect(host_registered_range_overlaps(&api, 0x1100, 0x3000), false, "exactly_fills_gap");
  expect(host_registered_range_overlaps(&api, 0x0000, 0x1000), false, "adjacent_below");
  expect(host_registered_range_overlaps(&api, 0x3100, 0x4000), false, "adjacent_above");
  expect(host_registered_range_overlaps(&api, 0x2000, 0x2100), false, "disjoint_between");
  cuda_runtime_api empty;
  expect(host_registered_range_overlaps(&empty, 0x1000, 0x1100), false, "empty_registry");
  if (!failures) std::printf("host_register_overlap_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def helper_source(self):
        source = (LIBCUDA / "cuda_runtime_api.cc").read_text()
        start = source.index("static bool host_registered_range_overlaps(")
        return source[start:source.index("\n}\n", start) + 3]

    def test_register_uses_the_neighbour_test_and_reports_already_registered(self):
        source = (LIBCUDA / "cuda_runtime_api.cc").read_text()
        helper = self.helper_source()
        self.assertIn("ranges.lower_bound((void *)base)", helper)
        self.assertIn("(unsigned long long)above->first < end", helper)
        self.assertIn("if (above == ranges.begin()) return false;", helper)
        self.assertIn("--below;", helper)
        self.assertIn("below_base + below->second > base", helper)
        body = between(source, "cudaError_t cudaHostRegisterInternal(", "\n}\n")
        check = between(body, "if (host_registered_range_overlaps(ctx->api, base, end)) {", "}")
        self.assertIn("return g_last_cudaError = cudaErrorHostMemoryAlreadyRegistered;", check)
        self.assertLess(body.index("host_registered_range_overlaps("),
                        body.index("ctx->api->host_registered_memory[ptr] = size;"))
        # The old pointer-in-range probe (which missed a candidate that strictly
        # contains a record) is gone from the registration path.
        self.assertNotIn("find_host_registered_range(ctx->api, (void *)(end - 1))", body)

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_overlap_helper_covers_containment_both_ways(self):
        with tempfile.TemporaryDirectory(prefix="gids-host-register-") as temporary:
            harness = Path(temporary) / "host_register_overlap_unit.cc"
            harness.write_text(self.HARNESS % self.helper_source())
            binary = Path(temporary) / "host_register_overlap_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("host_register_overlap_unit: ok", result.stdout)


def stats_block(policy: str, source: str, diverts: tuple[int, ...]) -> str:
    return "".join(f"gids_storage_atomic_policy[{p}] = {policy}\n"
                   f"gids_storage_atomic_policy_source[{p}] = {source}\n"
                   f"gids_storage_atomic_diverts[{p}] = {d}\n" for p, d in enumerate(diverts))


def guard_stdout(case, *, control="PASS", diverts=(3, 1), unregister="PASS", final=None, exit_marker=None):
    """Fixture stdout in the order a real run prints it: registration, control
    kernel case, end-of-kernel statistics, atomic launch, then (unless the
    policy aborts) the observed atomic, the unregister case, statistics with the
    counted diverts, the probe's final marker and the simulator exit marker."""
    marker = guard.MARKER
    address = "0xc0000000"
    window = "storage_offset=0 registration_id=1" if case.storage_api == "explicit" else "window=GIDS_STORAGE_WINDOW_FILE"
    text = (f"{marker}_REGISTRATION mode={case.storage_api} address={address} bytes=4096 {window}\n"
            f"{marker}_CASE name=control_load_sum status={control} expected=1837056 actual=1837056\n"
            + stats_block(case.expected_policy, case.expected_source, (0,) * len(diverts))
            + f"{marker}_ATOMIC_LAUNCH lanes=32 address={address}\n")
    if case.expect_abort:
        return text
    cases = 1
    text += f"{marker}_ATOMIC_OBSERVED lanes=32 incremented=0 returned_old=0 untouched_tail=992 of 992\n"
    if case.storage_api == "explicit":
        text += f"{marker}_CASE name=unregister_succeeds status={unregister} status=0 registration_id=1\n"
        cases += 1
    text += stats_block(case.expected_policy, case.expected_source, diverts)
    text += final if final is not None else f"{marker} PASS cases={cases} failures=0\n"
    text += exit_marker if exit_marker is not None else guard.EXIT_MARKER + "\n"
    return text


ABORT_LINE = ("GIDS: atomic atom to storage-backed address 0xc0000000 from SM 0 warp 0; storage atomics are "
              "not modeled by the typed API (see docs/archive/development/bam_compat_plan.md; set GIDS_STORAGE_ATOMIC_POLICY=count_only "
              "to count instead of abort)\n")
WARNING_LINE = (guard.WARNING_PREFIX + " - results are not functionally valid for kernels that atomically "
                "update storage-backed data\n")


def guard_stderr(case, *, warnings=None, abort=None) -> str:
    text = WARNING_LINE * (case.expected_warnings if warnings is None else warnings)
    if abort if abort is not None else case.expect_abort:
        text += ABORT_LINE
    return text


class GuardCaseContractTests(unittest.TestCase):
    """Mode -> default policy mapping as the runner expects the simulator to report it."""

    def test_explicit_default_is_abort_from_default(self):
        self.assertEqual((EXPLICIT_ABORT.storage_api, EXPLICIT_ABORT.policy_env), ("explicit", None))
        self.assertEqual((EXPLICIT_ABORT.expected_policy, EXPLICIT_ABORT.expected_source), ("abort", "default"))
        self.assertTrue(EXPLICIT_ABORT.expect_abort)
        self.assertEqual(EXPLICIT_ABORT.expected_warnings, 0)

    def test_legacy_default_is_count_only_from_default_with_one_warning(self):
        self.assertEqual((LEGACY_DEFAULT.storage_api, LEGACY_DEFAULT.policy_env), ("legacy", None))
        self.assertEqual((LEGACY_DEFAULT.expected_policy, LEGACY_DEFAULT.expected_source), ("count_only", "default"))
        self.assertFalse(LEGACY_DEFAULT.expect_abort)
        self.assertEqual(LEGACY_DEFAULT.expected_warnings, 1)

    def test_env_value_wins_and_is_reported_as_env(self):
        self.assertEqual(EXPLICIT_COUNT_ONLY.policy_env, "count_only")
        self.assertEqual((EXPLICIT_COUNT_ONLY.expected_policy, EXPLICIT_COUNT_ONLY.expected_source), ("count_only", "env"))
        self.assertFalse(EXPLICIT_COUNT_ONLY.expect_abort)
        self.assertEqual(EXPLICIT_COUNT_ONLY.expected_warnings, 1)

    def test_case_names_are_unique_and_cover_both_modes_and_both_sources(self):
        self.assertEqual(len({case.name for case in guard.CASES}), len(guard.CASES))
        self.assertEqual({case.storage_api for case in guard.CASES}, {"explicit", "legacy"})
        self.assertEqual({case.expected_source for case in guard.CASES}, {"env", "default"})


class GuardStatsParsingTests(unittest.TestCase):
    def test_last_value_per_partition_and_total(self):
        stdout = stats_block("abort", "default", (0, 0)) + stats_block("count_only", "env", (5, 7))
        stats = guard.parse_guard_stats(stdout)
        self.assertEqual(stats["policy"], {0: "count_only", 1: "count_only"})
        self.assertEqual(stats["source"], {0: "env", 1: "env"})
        self.assertEqual(stats["diverts"], {0: 5, 1: 7})
        self.assertEqual(stats["diverts_total"], 12)

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = guard.parse_guard_stats("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats, {"policy": {}, "source": {}, "diverts": {}, "diverts_total": 0})


class GuardEvaluationTests(unittest.TestCase):
    def evaluate(self, case, stdout=None, stderr=None, exit_code=None, max_cycle_hit="0"):
        stdout = guard_stdout(case) if stdout is None else stdout
        stderr = guard_stderr(case) if stderr is None else stderr
        exit_code = ("134" if case.expect_abort else "0") if exit_code is None else exit_code
        return guard.evaluate_case(case, stdout, stderr, exit_code, max_cycle_hit)

    def test_every_case_passes_on_its_fixture(self):
        for case in guard.CASES:
            seen, errors = self.evaluate(case)
            self.assertEqual(errors, [], case.name)
            self.assertEqual(seen["registration_mode"], case.storage_api)
            self.assertTrue(seen["atomic_launched"])

    def test_abort_case_records_the_message_fields(self):
        seen, errors = self.evaluate(EXPLICIT_ABORT)
        self.assertEqual(errors, [])
        self.assertEqual(seen["abort_messages"], [dict(opcode="atom", addr="c0000000", sm="0", warp="0")])
        self.assertIsNone(seen["final_marker"])
        self.assertFalse(seen["exit_detected"])

    def test_abort_case_rejects_missing_message(self):
        _, errors = self.evaluate(EXPLICIT_ABORT, stderr="")
        self.assertIn("missing storage atomic abort message on stderr", errors)

    def test_abort_case_rejects_wrong_opcode(self):
        _, errors = self.evaluate(EXPLICIT_ABORT, stderr=ABORT_LINE.replace("atomic atom to", "atomic ld to"))
        self.assertIn("abort message names an unexpected opcode", errors)

    def test_abort_case_rejects_normal_exit_or_zero_exit_code_or_final_marker(self):
        stdout = guard_stdout(EXPLICIT_ABORT) + guard.EXIT_MARKER + "\n"
        _, errors = self.evaluate(EXPLICIT_ABORT, stdout=stdout)
        self.assertIn("simulator exited normally although policy abort was expected", errors)
        _, errors = self.evaluate(EXPLICIT_ABORT, exit_code="0")
        self.assertIn("exit code 0 although policy abort was expected", errors)
        stdout = guard_stdout(EXPLICIT_ABORT) + f"{guard.MARKER} PASS cases=2 failures=0\n"
        _, errors = self.evaluate(EXPLICIT_ABORT, stdout=stdout)
        self.assertIn("probe printed its final marker although policy abort was expected", errors)

    def test_abort_case_rejects_count_only_warning(self):
        _, errors = self.evaluate(EXPLICIT_ABORT, stderr=WARNING_LINE + ABORT_LINE)
        self.assertIn("1 count_only warning lines on stderr, expected 0", errors)

    def test_abort_case_requires_default_source_and_abort_policy_statistics(self):
        stdout = guard_stdout(EXPLICIT_ABORT).replace("_source[0] = default", "_source[0] = env")
        _, errors = self.evaluate(EXPLICIT_ABORT, stdout=stdout)
        self.assertIn("gids_storage_atomic_policy_source != default", errors)
        stdout = guard_stdout(EXPLICIT_ABORT).replace("policy[1] = abort", "policy[1] = count_only")
        _, errors = self.evaluate(EXPLICIT_ABORT, stdout=stdout)
        self.assertIn("gids_storage_atomic_policy != abort", errors)
        stdout = re.sub(r"^gids_storage_atomic_.*\n", "", guard_stdout(EXPLICIT_ABORT), flags=re.M)
        _, errors = self.evaluate(EXPLICIT_ABORT, stdout=stdout)
        self.assertIn("guard statistics missing from stdout", errors)

    def test_count_only_cases_require_diverts_exit_marker_and_zero_exit(self):
        for case in (EXPLICIT_COUNT_ONLY, LEGACY_DEFAULT):
            _, errors = self.evaluate(case, stdout=guard_stdout(case, diverts=(0, 0)))
            self.assertIn("gids_storage_atomic_diverts is zero: no atomic was diverted into storage", errors, case.name)
            _, errors = self.evaluate(case, stdout=guard_stdout(case, exit_marker=""))
            self.assertIn("missing normal simulator exit marker", errors, case.name)
            _, errors = self.evaluate(case, exit_code="134")
            self.assertIn("simulator exit code '134', expected 0", errors, case.name)
            _, errors = self.evaluate(case, max_cycle_hit="1")
            self.assertIn("simulator hit its cycle budget", errors, case.name)

    def test_count_only_cases_reject_abort_message_and_wrong_warning_count(self):
        for case in (EXPLICIT_COUNT_ONLY, LEGACY_DEFAULT):
            _, errors = self.evaluate(case, stderr=guard_stderr(case, abort=True))
            self.assertIn("abort message printed although policy count_only was expected", errors, case.name)
            _, errors = self.evaluate(case, stderr=guard_stderr(case, warnings=0))
            self.assertIn("0 count_only warning lines on stderr, expected 1", errors, case.name)
            # One backend per memory partition must still warn once per process.
            _, errors = self.evaluate(case, stderr=guard_stderr(case, warnings=2))
            self.assertIn("2 count_only warning lines on stderr, expected 1", errors, case.name)

    def test_count_only_cases_require_the_probe_final_marker_once(self):
        _, errors = self.evaluate(EXPLICIT_COUNT_ONLY, stdout=guard_stdout(EXPLICIT_COUNT_ONLY, final=""))
        self.assertIn("missing unique probe final marker", errors)
        stdout = guard_stdout(EXPLICIT_COUNT_ONLY) + f"{guard.MARKER} PASS cases=2 failures=0\n"
        _, errors = self.evaluate(EXPLICIT_COUNT_ONLY, stdout=stdout)
        self.assertIn("missing unique probe final marker", errors)
        stdout = guard_stdout(EXPLICIT_COUNT_ONLY, final=f"{guard.MARKER} FAIL cases=2 failures=1\n")
        _, errors = self.evaluate(EXPLICIT_COUNT_ONLY, stdout=stdout)
        self.assertTrue(any(error.startswith("probe final marker") for error in errors), errors)
        # Legacy has no unregister case: an explicit-shaped final marker is wrong there.
        stdout = guard_stdout(LEGACY_DEFAULT, final=f"{guard.MARKER} PASS cases=2 failures=0\n")
        _, errors = self.evaluate(LEGACY_DEFAULT, stdout=stdout)
        self.assertTrue(any("PASS cases=1 failures=0" in error for error in errors), errors)

    def test_source_and_policy_mismatch_rejected_for_count_only_cases(self):
        stdout = guard_stdout(EXPLICIT_COUNT_ONLY).replace("_source[1] = env", "_source[1] = default")
        _, errors = self.evaluate(EXPLICIT_COUNT_ONLY, stdout=stdout)
        self.assertIn("gids_storage_atomic_policy_source != env", errors)
        stdout = guard_stdout(LEGACY_DEFAULT).replace("_source[0] = default", "_source[0] = env")
        _, errors = self.evaluate(LEGACY_DEFAULT, stdout=stdout)
        self.assertIn("gids_storage_atomic_policy_source != default", errors)
        stdout = guard_stdout(LEGACY_DEFAULT).replace("policy[0] = count_only", "policy[0] = abort")
        _, errors = self.evaluate(LEGACY_DEFAULT, stdout=stdout)
        self.assertIn("gids_storage_atomic_policy != count_only", errors)

    def test_control_kernel_and_registration_mode_are_gated_for_every_case(self):
        for case in guard.CASES:
            _, errors = self.evaluate(case, stdout=guard_stdout(case, control="FAIL"))
            self.assertIn("control load kernel did not pass through the storage path", errors, case.name)
            other = "legacy" if case.storage_api == "explicit" else "explicit"
            stdout = guard_stdout(case).replace(f"_REGISTRATION mode={case.storage_api} ", f"_REGISTRATION mode={other} ")
            _, errors = self.evaluate(case, stdout=stdout)
            self.assertIn(f"probe registration mode {other!r} != {case.storage_api!r}", errors, case.name)
            stdout = re.sub(r"^.*_ATOMIC_LAUNCH.*\n", "", guard_stdout(case), flags=re.M)
            _, errors = self.evaluate(case, stdout=stdout)
            self.assertIn("probe never reached the atomic launch", errors, case.name)

    def test_observed_atomic_outcome_is_recorded_not_judged(self):
        stdout = guard_stdout(EXPLICIT_COUNT_ONLY).replace("incremented=0 returned_old=0", "incremented=32 returned_old=32")
        seen, errors = self.evaluate(EXPLICIT_COUNT_ONLY, stdout=stdout)
        self.assertEqual(errors, [])
        self.assertEqual(seen["atomic_observed"]["incremented"], 32)
        seen, errors = self.evaluate(EXPLICIT_COUNT_ONLY)
        self.assertEqual(errors, [])
        self.assertEqual(seen["atomic_observed"]["incremented"], 0)


class GuardProbePtxTests(unittest.TestCase):
    PTX = "\tld.global.u32 \t%r1, [%rd4];\n\tatom.global.add.u32 \t%r2, [%rd6], 1;\n\tst.global.u32 \t[%rd8], %r2;\n"

    def test_single_atom_add_passes(self):
        self.assertEqual(guard.validate_probe_ptx(self.PTX), [])

    def test_missing_or_duplicated_atom_rejected(self):
        self.assertEqual(guard.validate_probe_ptx(self.PTX.replace("atom.global.add.u32", "ld.global.u32")),
                         ["embedded PTX has 0 atom.global.add.u32 instructions, expected 1"])
        self.assertEqual(guard.validate_probe_ptx(self.PTX + "\tatom.global.add.u32 \t%r3, [%rd6], 1;\n"),
                         ["embedded PTX has 2 atom.global.add.u32 instructions, expected 1"])

    def test_result_less_red_rejected_and_comments_ignored(self):
        self.assertTrue(guard.validate_probe_ptx(self.PTX + "\tred.global.add.u32 \t[%rd6], 1;\n"))
        self.assertEqual(guard.validate_probe_ptx(self.PTX + "// red.global.add.u32 in a comment\n"), [])


class GuardRunnerCommandTests(unittest.TestCase):
    def command(self, case, legacy_window="tsv", **overrides):
        kwargs = dict(manifest=Path("/m/manifest.tsv"), row_name="row", out_dir=Path("/o/raw"),
                      timeout=600, max_cycle=1000)
        kwargs.update(overrides)
        return guard.runner_command(case, legacy_window=legacy_window, **kwargs)

    def option(self, command, name):
        return command[command.index(name) + 1]

    def extra_env(self, command):
        return dict(command[i + 1].split("=", 1) for i in range(len(command) - 1) if command[i] == "--extra-env")

    def test_explicit_cases_use_explicit_api_without_windows(self):
        for case in (EXPLICIT_ABORT, EXPLICIT_COUNT_ONLY):
            command = self.command(case)
            self.assertEqual(command[:2], [__import__("sys").executable, str(native.RUNNER)])
            self.assertEqual(self.option(command, "--gids-storage-api"), "explicit")
            self.assertEqual(self.option(command, "--gids-storage-window-file"), "")
            self.assertEqual(self.option(command, "--gids-storage-base"), "0")
            self.assertEqual(self.option(command, "--gids-storage-size"), "0")
            self.assertEqual(self.option(command, "--manifest"), "/m/manifest.tsv")
            self.assertEqual(self.option(command, "--benchmarks"), "row")
            self.assertEqual(self.option(command, "--out-dir"), "/o/raw")
            self.assertEqual(self.option(command, "--timeout"), "600")
            self.assertEqual(self.option(command, "--max-cycle"), "1000")
            self.assertEqual(self.option(command, "--gids-completion-drain-max-extra-cycle"), "1000")

    def test_policy_env_only_for_the_env_case(self):
        self.assertNotIn("GIDS_STORAGE_ATOMIC_POLICY", self.extra_env(self.command(EXPLICIT_ABORT)))
        self.assertNotIn("GIDS_STORAGE_ATOMIC_POLICY", self.extra_env(self.command(LEGACY_DEFAULT)))
        self.assertEqual(self.extra_env(self.command(EXPLICIT_COUNT_ONLY))["GIDS_STORAGE_ATOMIC_POLICY"], "count_only")

    def test_legacy_case_covers_the_buffer_by_tsv_window_or_range_all(self):
        tsv = self.command(LEGACY_DEFAULT)
        self.assertEqual(self.option(tsv, "--gids-storage-api"), "legacy")
        self.assertEqual(self.option(tsv, "--gids-storage-window-file"), "auto")
        self.assertEqual(self.option(tsv, "--gids-storage-window-fallback"), "none")
        range_all = self.command(LEGACY_DEFAULT, legacy_window="range_all")
        self.assertEqual(self.option(range_all, "--gids-storage-window-file"), "")
        self.assertEqual(self.option(range_all, "--gids-storage-base"), "0")
        self.assertEqual(self.option(range_all, "--gids-storage-size"), "0")
        with self.assertRaises(ValueError):
            self.command(LEGACY_DEFAULT, legacy_window="window")
        with self.assertRaises(ValueError):
            self.command(LEGACY_DEFAULT, max_cycle=0)

    def test_native_l2_v2_profile_and_pre_l2_intercept_are_selected(self):
        command = self.command(EXPLICIT_ABORT)
        env = self.extra_env(command)
        for name, value in native.PROFILE_FLAGS["native_l2_v2"].items():
            self.assertEqual(env[name], value, name)
        self.assertEqual(self.option(command, "--gids-intercept-path"), "pre_l2_pseudo_op")
        self.assertEqual(self.option(command, "--gids-completion-path"), "cache_slot_replay")
        self.assertEqual(self.option(command, "--backend"), "gids")
        self.assertEqual(self.option(command, "--gids-page-size"), "4096")
        # Options are set once: no duplicated flag survives the overrides.
        flags = [item for item in command if item.startswith("--") and item != "--extra-env"]
        self.assertEqual(len(flags), len(set(flags)))


class GuardProbeSourceTests(unittest.TestCase):
    """The probe's printed shape is what the runner parses, and its storage
    registration bypass stays inside the probe."""

    def test_markers_match_the_runner(self):
        source = PROBE_SOURCE.read_text()
        self.assertIn(f'constexpr const char *kMarker = "{guard.MARKER}";', source)
        for suffix in ("_CASE name=%s status=%s %s", "_REGISTRATION mode=explicit address=0x%llx bytes=%u ",
                       "_REGISTRATION mode=legacy address=0x%llx bytes=%u ", "_ATOMIC_LAUNCH lanes=%u address=0x%llx",
                       "_ATOMIC_OBSERVED lanes=%u incremented=%u returned_old=%u ", " PASS cases=%u failures=0"):
            self.assertIn(f'"%s{suffix}', source, suffix)
        self.assertIn('tally.record("control_load_sum"', source)
        self.assertIn('tally.record("unregister_succeeds"', source)

    def test_registration_goes_through_the_c_abi_or_the_legacy_tsv_shim(self):
        source = PROBE_SOURCE.read_text()
        self.assertIn("#include <gids/storage_abi.h>", source)
        self.assertIn('#include "gids_sim_alloc.hpp"', source)
        for symbol in ("gidsSimStorageApiVersion", "gidsSimStorageRegister", "gidsSimStorageUnregister"):
            self.assertIn(f'dlsym(RTLD_DEFAULT, "{symbol}")', source)
        self.assertIn("GIDS_STORAGE_AUTO_OFFSET", source)
        self.assertIn('gids_sim::register_storage_window(words, kBytes, 0, "guard_probe")', source)
        # The typed API itself is not touched and no hook is added to it.
        self.assertNotIn("#include <gids/storage.hpp>", source)
        self.assertNotIn("storage_array<", source)
        self.assertNotIn("GIDS_STORAGE_API_TEST_HOOK", (GIDS / "include/gids/storage.hpp").read_text())
        self.assertNotIn("GIDS_STORAGE_API_TEST_HOOK", (GIDS / "include/gids/storage_abi.h").read_text())

    def test_control_kernel_has_no_atomic_and_atomic_kernel_uses_the_result(self):
        source = PROBE_SOURCE.read_text()
        control = between(source, "__global__ void control_load_kernel(", "\n}\n")
        self.assertNotIn("atomic", control)
        atomic = between(source, "__global__ void atomic_add_kernel(", "\n}\n")
        self.assertIn("old[threadIdx.x] = atomicAdd(&words[threadIdx.x], 1u);", atomic)
        self.assertLess(source.index("control_load_kernel<<<"), source.index("atomic_add_kernel<<<"))
        self.assertIn("kWords * sizeof(unsigned)", source)
        self.assertIn("constexpr unsigned kWords = 1024;", source)


if __name__ == "__main__":
    unittest.main()
