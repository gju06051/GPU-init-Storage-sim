#!/usr/bin/env python3
"""GIDS_BAM_EXTRA_REGS_PER_THREAD / GIDS_BAM_EXTRA_SHMEM_PER_CTA (M3-3):
compiled harness on the shipped occupancy arithmetic
(shader_core_config::gids_cta_resource_limits and gids_grid_clamped_max_cta,
the bodies max_cta(), the concurrent-kernel occupancy accounting, the pre-L2
resource context and gpgpu_sim's per-launch record all call), source-wiring
contracts (env names and defaults through the strict env_u32 helper at one
parse site each, max_cta() built on the shared helper with the historical
`limited by` print and grid clamp, occupy/release_shader_resource_1block and
the pre-L2 intercept sized by the same helper, the historical `(regs + 3) &
~3` no longer duplicated anywhere, the per-launch record taken at both
select_kernel push sites and cleared with the kernel names, the evidence
lines / runtime-stat keys, the runner's summary regexes untouched, the
validator's echo gate), the stdout parser and the cuobjdump measurement
parser of bam_kernel_resources.py.

The simulator-level behaviour (the printed CTA/core limit dropping 32 -> 11
on the pattern demo with cycles unchanged because its 8-CTA grid never fills
an SM, and 16 -> 5 CTAs per SM on bfs impl_type 4 with the cycle change that
follows) is the M3-3 demo under results/bam_compat_m3m4_20260916/extra_regs/;
these tests pin what those runs cannot see: the exact limit arithmetic for
extras of 0 (bit-for-bit the historical rule) and for positive extras, the
round-up to a multiple of 4 after the addition, a shared-memory extra turning
an smem-free kernel into an smem-limited one, and the grid clamp.
"""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import bam_kernel_resources as kr
import run_fixed_backend_matrix as runner
import run_stage1_v2_native_validation as gate

GIDS = Path(__file__).resolve().parent.parent
CORE = GIDS.parent / "gpu-simulator/gpgpu-sim/src/gpgpu-sim"


def between(text: str, start: str, end: str) -> str:
    """Return the source span after the first `start` up to the next `end`."""
    head = text.split(start, 1)
    if len(head) != 2:
        raise AssertionError(f"missing marker: {start!r}")
    return head[1].split(end, 1)[0]


def function_body(source: str, signature: str) -> str:
    """The shipped definition starting at `signature` through its closing brace."""
    start = source.index(signature)
    return source[start:source.index("\n}\n", start) + 3]


def read(name: str) -> str:
    return (CORE / name).read_text()


class EnvContractTests(unittest.TestCase):
    def test_env_names_defaults_and_strict_helper_at_one_parse_site_each(self):
        source = read("gids_backend.cc")
        regs = function_body(source, "unsigned gids_backend_t::bam_extra_regs_per_thread() {")
        smem = function_body(source, "unsigned gids_backend_t::bam_extra_shmem_per_cta() {")
        self.assertIn('static const unsigned extra = env_u32("GIDS_BAM_EXTRA_REGS_PER_THREAD", 0);', regs)
        self.assertIn('static const unsigned extra = env_u32("GIDS_BAM_EXTRA_SHMEM_PER_CTA", 0);', smem)
        self.assertEqual(source.count('"GIDS_BAM_EXTRA_REGS_PER_THREAD"'), 1)
        self.assertEqual(source.count('"GIDS_BAM_EXTRA_SHMEM_PER_CTA"'), 1)
        for body in (regs, smem):  # env_u32 aborts on trailing text; no parsing of their own
            self.assertNotIn("getenv", body)
            self.assertNotIn("strtoul", body)
        self.assertEqual(kr.ENV_REGS, "GIDS_BAM_EXTRA_REGS_PER_THREAD")
        self.assertEqual(kr.ENV_SHMEM, "GIDS_BAM_EXTRA_SHMEM_PER_CTA")
        self.assertEqual(kr.ENV_DEFAULTS, {kr.ENV_REGS: 0, kr.ENV_SHMEM: 0})

    def test_accessors_are_public_and_the_backend_keeps_the_resolved_values(self):
        header = read("gids_backend.h")
        public = between(header, "class gids_backend_t {\n public:", "\n private:")
        self.assertIn("static unsigned bam_extra_regs_per_thread();", public)
        self.assertIn("static unsigned bam_extra_shmem_per_cta();", public)
        self.assertIn("unsigned m_gids_bam_extra_regs_per_thread;\n  unsigned m_gids_bam_extra_shmem_per_cta;", header)
        source = read("gids_backend.cc")
        self.assertIn("m_gids_bam_extra_regs_per_thread(bam_extra_regs_per_thread()),\n"
                      "      m_gids_bam_extra_shmem_per_cta(bam_extra_shmem_per_cta()),", source)
        comment = between(header, "  static const char *storage_call_model_name();\n",
                          "  static unsigned bam_extra_regs_per_thread();")
        self.assertIn("Process-wide", comment)
        self.assertIn("0 / 0 is the historical behaviour", comment)
        self.assertIn("scripts/bam_kernel_resources.py", comment)


class OccupancyArithmeticContractTests(unittest.TestCase):
    def test_shared_helper_is_declared_on_the_shader_config(self):
        header = read("shader.h")
        config = between(header, "class shader_core_config : public core_config {", "\nclass shader_core_stats")
        self.assertIn("struct gids_cta_resource_limits_t {", config)
        for field in ("padded_cta_size", "regs_per_thread", "effective_regs_per_thread", "regs_per_cta",
                      "smem_per_cta", "dynamic_smem_per_cta", "reserved_smem_per_cta", "effective_smem_per_cta",
                      "limit_threads", "limit_shmem", "limit_regs", "limit_cta", "max_cta"):
            self.assertIn(f"    unsigned {field};", config)
        self.assertIn("gids_cta_resource_limits_t gids_cta_resource_limits(\n      unsigned threads_per_cta, int regs, "
                      "int smem, unsigned dynamic_smem,\n      unsigned extra_regs, unsigned extra_smem) const;", config)
        self.assertIn("unsigned gpgpu_shmem_reserved_per_cta;\n  unsigned gpgpu_shmem_alloc_granularity;", config)
        self.assertIn("gids_cta_resource_limits_t gids_cta_resource_limits(\n      const kernel_info_t &k) const;",
                      config)
        self.assertIn("unsigned gids_grid_clamped_max_cta(unsigned max_cta,\n                                     "
                      "unsigned num_blocks) const;", config)

    def test_kernel_overload_reads_the_knobs_the_ptxas_counts_and_the_dynamic_bytes(self):
        body = function_body(read("shader.cc"), "shader_core_config::gids_cta_resource_limits_t\n"
                             "shader_core_config::gids_cta_resource_limits(const kernel_info_t &k) const {")
        self.assertIn("ptx_sim_kernel_info(k.entry())", body)
        self.assertIn("gids_cta_resource_limits(k.threads_per_cta(), kernel_info->regs,\n"
                      "                                  kernel_info->smem, k.dynamic_shared_mem(),\n"
                      "                                  gids_backend_t::bam_extra_regs_per_thread(),\n"
                      "                                  gids_backend_t::bam_extra_shmem_per_cta());", body)

    def test_max_cta_is_built_on_the_helper_with_the_historical_print_and_clamp(self):
        source = read("shader.cc")
        body = function_body(source, "unsigned int shader_core_config::max_cta(const kernel_info_t &k) const {")
        self.assertIn("const gids_cta_resource_limits_t limits = gids_cta_resource_limits(k);\n"
                      "  unsigned result = limits.max_cta;", body)
        self.assertIn('printf("GPGPU-Sim uArch: CTA/core = %u, limited by:", result);\n'
                      '    if (result == limits.limit_threads) printf(" threads");\n'
                      '    if (result == limits.limit_shmem) printf(" shmem");\n'
                      '    if (result == limits.limit_regs) printf(" regs");\n'
                      '    if (result == limits.limit_cta) printf(" cta_limit");', body)
        self.assertIn("  result = gids_grid_clamped_max_cta(result, k.num_blocks());\n\n"
                      "  assert(result <= MAX_CTA_PER_SHADER);", body)
        # The adaptive L1 carve-out sees the effective per-CTA bytes.
        self.assertIn("unsigned total_shmem = limits.effective_smem_per_cta * result;", body)
        self.assertNotIn("kernel_info->smem", body)
        self.assertNotIn("kernel_info->regs", body)
        # The historical round-up lives in the helper only.
        self.assertEqual(source.count("& ~3"), 1)
        helper = function_body(source, "shader_core_config::gids_cta_resource_limits_t\n"
                               "shader_core_config::gids_cta_resource_limits(unsigned threads_per_cta,")
        self.assertIn("limits.regs_per_cta =\n      limits.padded_cta_size * ((limits.effective_regs_per_thread + 3) "
                      "& ~3u);", helper)
        self.assertIn("limits.regs_per_thread = static_cast<unsigned>(std::max(0, regs));", helper)
        self.assertIn("limits.effective_regs_per_thread = limits.regs_per_thread + extra_regs;", helper)
        self.assertIn("unsigned long long cta_smem =\n      (unsigned long long)limits.smem_per_cta + dynamic_smem;\n"
                      "  if (cta_smem > 0) {\n"
                      "    limits.reserved_smem_per_cta = gpgpu_shmem_reserved_per_cta;", helper)
        self.assertIn("limits.effective_smem_per_cta = static_cast<unsigned>(\n"
                      "      std::min<unsigned long long>(cta_smem + extra_smem, UINT_MAX));", helper)
        self.assertIn("if (limits.effective_smem_per_cta > 0)\n    limits.limit_shmem = gpgpu_shmem_size / "
                      "limits.effective_smem_per_cta;", helper)
        self.assertIn("if (limits.effective_regs_per_thread > 0)\n    limits.limit_regs = gpgpu_shader_registers / "
                      "limits.regs_per_cta;", helper)

    def test_concurrent_kernel_accounting_and_the_pre_l2_context_use_the_helper(self):
        gpu = read("gpu-sim.cc")
        occupy = function_body(gpu, "bool shader_core_ctx::occupy_shader_resource_1block(kernel_info_t &k,")
        release = function_body(gpu, "void shader_core_ctx::release_shader_resource_1block(unsigned hw_ctaid,")
        for body in (occupy, release):
            self.assertIn("m_config->gids_cta_resource_limits(k);", body)
            self.assertIn("limits.effective_smem_per_cta", body)
            self.assertIn("unsigned int used_regs = limits.regs_per_cta;", body)
            self.assertNotIn("kernel_info->", body)
            self.assertNotIn("& ~3", body)
        self.assertIn("m_occupied_shmem += limits.effective_smem_per_cta;\n    m_occupied_regs += used_regs;", occupy)
        self.assertNotIn("& ~3", gpu)
        shader = read("shader.cc")
        cycle = function_body(shader, "bool ldst_unit::memory_cycle(warp_inst_t &inst,")
        context = between(cycle, "      if (gids_warp && gids_kernel) {", "        mf->set_gids_shader_resource_context(")
        self.assertIn("m_config->gids_cta_resource_limits(*gids_kernel);\n"
                      "          cta_registers = limits.regs_per_cta;\n"
                      "          cta_shared_bytes = limits.effective_smem_per_cta;", context)


class LaunchRecordContractTests(unittest.TestCase):
    def test_record_taken_at_both_select_kernel_push_sites_and_cleared_with_the_names(self):
        gpu = read("gpu-sim.cc")
        select = function_body(gpu, "kernel_info_t *gpgpu_sim::select_kernel() {")
        self.assertEqual(select.count("m_executed_kernel_names.push_back("), 2)
        self.assertEqual(select.count("gids_record_kernel_resources(*m_running_kernels["), 2)
        self.assertLess(select.index("m_executed_kernel_names.push_back("),
                        select.index("gids_record_kernel_resources("))
        clear = function_body(gpu, "void gpgpu_sim::clear_executed_kernel_info() {")
        self.assertIn("m_executed_kernel_uids.clear();\n  m_executed_kernel_resources.clear();", clear)
        record = function_body(gpu, "void gpgpu_sim::gids_record_kernel_resources(const kernel_info_t &kernel) {")
        # Baseline = the same arithmetic with both extras at 0; max_cta() is not called
        # (its print and L1 reconfiguration keep their historical position).
        self.assertIn("record.baseline = m_shader_config->gids_cta_resource_limits(\n"
                      "      record.threads_per_cta, kernel_info->regs, kernel_info->smem,\n"
                      "      kernel.dynamic_shared_mem(), 0, 0);", record)
        self.assertIn("record.limits = m_shader_config->gids_cta_resource_limits(kernel);", record)
        self.assertIn("gids_grid_clamped_max_cta(\n      record.limits.max_cta, record.num_blocks);", record)
        self.assertNotIn("max_cta(kernel)", record)
        self.assertIn("if (record.limits.max_cta < record.baseline.max_cta)\n    totals.extra_limited_launches++;",
                      record)
        self.assertIn("if (record.max_cta_per_sm < record.baseline_max_cta_per_sm)\n"
                      "    totals.occupancy_reduced_launches++;", record)
        header = read("gpu-sim.h")
        self.assertIn("struct gids_kernel_resources_t {", header)
        self.assertIn("struct gids_kernel_resource_totals_t {", header)
        self.assertIn("void gids_record_kernel_resources(const kernel_info_t &kernel);", header)
        self.assertIn("std::vector<gids_kernel_resources_t>\n      m_executed_kernel_resources;", header)

    def test_print_sits_in_the_kernel_launch_block_and_names_every_field(self):
        gpu = read("gpu-sim.cc")
        stat = function_body(gpu, "void gpgpu_sim::gpu_print_stat(unsigned long long streamID) {")
        self.assertIn('printf("kernel_stream_id = %llu\\n", streamID);\n  print_gids_kernel_resources(statfout);\n',
                      stat)
        printer = function_body(gpu, "void gpgpu_sim::print_gids_kernel_resources(FILE *fp) const {")
        self.assertIn('"GIDS BaM kernel resources: extra_regs_per_thread=%u "\n'
                      '          "extra_shmem_per_cta=%u kernels=%zu launches=%llu "\n'
                      '          "extra_limited_launches=%llu occupancy_reduced_launches=%llu "\n'
                      '          "max_cta_per_sm_min=%llu effective_regs_per_thread_max=%llu "\n'
                      '          "effective_smem_per_cta_max=%llu\\n"', printer)
        self.assertIn("gids_backend_t::bam_extra_regs_per_thread(),\n          gids_backend_t::bam_extra_shmem_per_cta(),",
                      printer)
        line = ('"GIDS kernel resources uid=%u threads_per_cta=%u num_blocks=%u "\n'
                '            "regs=%u effective_regs=%u regs_per_cta=%u smem=%u%s "\n'
                '            "effective_smem=%u limit_threads=%u limit_shmem=%s limit_regs=%s "\n'
                '            "limit_cta=%u max_cta_resource=%u max_cta_per_sm=%u "\n'
                '            "baseline_max_cta_resource=%u baseline_max_cta_per_sm=%u "\n'
                '            "limited_by=%s name=%s\\n"')
        self.assertIn(line, printer)
        for label in ('",threads"', '",shmem"', '",regs"', '",cta_limit"', '",grid"'):
            self.assertIn(label, printer)
        # The launch's dynamic bytes and the reserve only when non-zero: lines without stay as they were.
        self.assertIn('if (r.limits.dynamic_smem_per_cta)\n      launch_smem +=\n'
                      '          " dynamic_smem=" + std::to_string(r.limits.dynamic_smem_per_cta);', printer)
        self.assertIn('if (r.limits.reserved_smem_per_cta)\n      launch_smem +=\n'
                      '          " reserved_smem=" + std::to_string(r.limits.reserved_smem_per_cta);', printer)
        self.assertEqual(kr.OPTIONAL_LAUNCH_FIELDS, ("dynamic_smem", "reserved_smem"))
        self.assertIn('if (limit == (unsigned)-1) return "none";', gpu)
        # The printed token order is the parser's field order.
        self.assertEqual(kr.LAUNCH_FIELDS, ("uid", "threads_per_cta", "num_blocks", "regs", "effective_regs",
                                            "regs_per_cta", "smem", "effective_smem", "limit_threads", "limit_shmem",
                                            "limit_regs", "limit_cta", "max_cta_resource", "max_cta_per_sm",
                                            "baseline_max_cta_resource", "baseline_max_cta_per_sm", "limited_by",
                                            "name"))


class StatisticsContractTests(unittest.TestCase):
    def test_backend_print_echoes_the_knobs_per_partition_after_the_m3_2_line(self):
        source = read("gids_backend.cc")
        printer = function_body(source, "void gids_backend_t::print(FILE *fp) const {")
        line = ('"GIDS BaM kernel resources partition %u: "\n'
                '              "extra_regs_per_thread=%u extra_shmem_per_cta=%u launches=%llu "\n'
                '              "extra_limited_launches=%llu occupancy_reduced_launches=%llu "\n'
                '              "max_cta_per_sm_min=%llu effective_regs_per_thread_max=%llu "\n'
                '              "effective_smem_per_cta_max=%llu\\n"')
        self.assertIn(line, printer)
        self.assertIn("m_partition_id, m_gids_bam_extra_regs_per_thread,\n              m_gids_bam_extra_shmem_per_cta,",
                      printer)
        self.assertIn("if (m_gpu) totals = m_gpu->gids_kernel_resource_totals();", printer)
        self.assertLess(printer.index("GIDS storage call model partition %u"), printer.index(line))
        self.assertEqual(kr.TOTALS_FIELDS, ("extra_regs_per_thread", "extra_shmem_per_cta", "launches",
                                            "extra_limited_launches", "occupancy_reduced_launches",
                                            "max_cta_per_sm_min", "effective_regs_per_thread_max",
                                            "effective_smem_per_cta_max"))

    def test_runtime_stat_keys(self):
        stat = function_body(read("gids_backend.cc"), "void gids_backend_t::print_stat(FILE *fp) {")
        for key in ("bam_extra_regs_per_thread = %u", "bam_extra_shmem_per_cta = %u",
                    "kernel_launches_recorded = %llu", "kernel_extra_limited_launches = %llu",
                    "kernel_occupancy_reduced_launches = %llu", "kernel_max_cta_per_sm_min = %llu",
                    "kernel_effective_regs_per_thread_max = %llu", "kernel_effective_smem_per_cta_max = %llu"):
            self.assertIn(f'"%s[%u]_{key}\\n"', stat)

    def test_runner_summary_regexes_ignore_the_new_lines(self):
        partition = ("GIDS backend partition 0: enabled=1 hit_rate=0.5 accesses=8 hits=4 misses=4 cache_probes=8 "
                     "busy_waits=0 queue_full=0 sq_full=0 cq_full=0 cid_full=0 storage_reads=4\n")
        extra = fixture_stdout(64, 0, launches=1) + (
            "GIDS BaM kernel resources partition 0: extra_regs_per_thread=64 extra_shmem_per_cta=0 launches=1 "
            "extra_limited_launches=1 occupancy_reduced_launches=0 max_cta_per_sm_min=1 "
            "effective_regs_per_thread_max=92 effective_smem_per_cta_max=0\n")
        self.assertEqual(runner.extract_gids_partition_stats(partition),
                         runner.extract_gids_partition_stats(partition + extra))
        self.assertFalse(runner.BACKEND_PRINT_RE.search(extra))
        for name in ("GIDS_PARTITION_STAT_RE", "GIDS_PENDING_STAT_RE", "GIDS_STORAGE_WINDOW_STAT_RE"):
            self.assertFalse(getattr(runner, name).search(extra), name)
        self.assertIsNone(runner.STAT_RE.match("GIDS kernel resources uid=1 threads_per_cta=64"))
        lines = gate.knob_partition_stats(extra)
        self.assertEqual(lines["GIDS BaM kernel resources"][0]["extra_regs_per_thread"], "64")
        self.assertEqual(lines["GIDS BaM kernel resources"][0]["extra_shmem_per_cta"], "0")


class ValidatorKnobEchoTests(unittest.TestCase):
    """A profile naming either knob is gated on the partition echo (value);
    nothing drains.  No shipped profile names them, so the ptxas counts alone
    stay in force everywhere, bam_gpu_side included."""

    def test_knobs_registered_but_not_in_any_profile(self):
        self.assertEqual(gate.KNOB_ECHOES["GIDS_BAM_EXTRA_REGS_PER_THREAD"],
                         ("GIDS BaM kernel resources", "extra_regs_per_thread", None))
        self.assertEqual(gate.KNOB_ECHOES["GIDS_BAM_EXTRA_SHMEM_PER_CTA"],
                         ("GIDS BaM kernel resources", "extra_shmem_per_cta", None))
        for name, flags in gate.PROFILE_FLAGS.items():
            self.assertNotIn("GIDS_BAM_EXTRA_REGS_PER_THREAD", flags, name)
            self.assertNotIn("GIDS_BAM_EXTRA_SHMEM_PER_CTA", flags, name)
        self.assertTrue(gate.KNOB_LINE_RE.match(
            "GIDS BaM kernel resources partition 2: extra_regs_per_thread=64 extra_shmem_per_cta=0\n"))

    def test_echo_gate_on_a_profile_that_names_the_knobs(self):
        evidence = ("GIDS BaM kernel resources partition 0: extra_regs_per_thread=64 extra_shmem_per_cta=4096 "
                    "launches=3 extra_limited_launches=3 occupancy_reduced_launches=3 max_cta_per_sm_min=5 "
                    "effective_regs_per_thread_max=88 effective_smem_per_cta_max=4096\n")
        knobs = {"GIDS_BAM_EXTRA_REGS_PER_THREAD": "64", "GIDS_BAM_EXTRA_SHMEM_PER_CTA": "4096"}
        self.assertEqual(gate.knob_echo_errors(evidence, knobs, {0}), [])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("extra_regs_per_thread=64", "extra_regs_per_thread=0"),
                                               knobs, {0}), ["runtime_feature_mismatch:0:extra_regs_per_thread"])
        self.assertEqual(gate.knob_echo_errors(evidence.replace("extra_shmem_per_cta=4096", "extra_shmem_per_cta=0"),
                                               knobs, {0}), ["runtime_feature_mismatch:0:extra_shmem_per_cta"])
        self.assertEqual(gate.knob_echo_errors("", knobs, {0}),
                         ["missing_knob_evidence:0:extra_regs_per_thread", "missing_knob_evidence:0:extra_shmem_per_cta"])
        with mock.patch.dict(gate.PROFILE_FLAGS, {"extras_test": dict(gate.PROFILE_FLAGS["native_l2_v2"], **knobs)}):
            flags = gate.PROFILE_FLAGS["extras_test"]
            self.assertEqual({name: value for name, value in flags.items() if name in gate.KNOB_ECHOES}, knobs)


# ---------------------------------------------------------------- fixtures

PATTERN = dict(threads_per_cta=64, num_blocks=8, regs=28, smem=0, name="_Z21kernel_random_warp_pcImEvP9array_d_tIT_EPS1_mmPyPmmmm")
BFS = dict(threads_per_cta=128, num_blocks=1024, regs=24, smem=0, name="_Z18kernel_coalesce_pcP9array_d_tImEPjjmPKmS4_Pm")
SM = dict(threads=2048, regs=65536, shmem=233472, cta=32, shaders=26)


def limits_for(kernel: dict, extra_regs: int, extra_smem: int) -> dict:
    """Python mirror of the shipped arithmetic, used only to build fixture text
    (the compiled harness pins the shipped C++ against fixed expected values)."""
    padded = -(-kernel["threads_per_cta"] // 32) * 32
    eff_regs = kernel["regs"] + extra_regs
    eff_smem = kernel["smem"] + extra_smem
    regs_per_cta = padded * ((eff_regs + 3) & ~3)
    limit_threads = SM["threads"] // padded
    limit_shmem = SM["shmem"] // eff_smem if eff_smem else None
    limit_regs = SM["regs"] // regs_per_cta if eff_regs else None
    limits = [limit_threads, SM["cta"]] + [v for v in (limit_shmem, limit_regs) if v is not None]
    resource = min(limits)
    per_sm = resource
    if kernel["num_blocks"] < resource * SM["shaders"]:
        per_sm = -(-kernel["num_blocks"] // SM["shaders"])
    labels = [name for name, value in (("threads", limit_threads), ("shmem", limit_shmem), ("regs", limit_regs),
                                       ("cta_limit", SM["cta"])) if value == resource]
    if per_sm < resource:
        labels.append("grid")
    return dict(padded=padded, eff_regs=eff_regs, eff_smem=eff_smem, regs_per_cta=regs_per_cta,
                limit_threads=limit_threads, limit_shmem=limit_shmem, limit_regs=limit_regs, resource=resource,
                per_sm=per_sm, limited_by=labels)


def launch_line(uid: int, kernel: dict, extra_regs: int, extra_smem: int) -> str:
    on = limits_for(kernel, extra_regs, extra_smem)
    off = limits_for(kernel, 0, 0)
    text = lambda v: "none" if v is None else str(v)  # noqa: E731
    return ("GIDS kernel resources uid={uid} threads_per_cta={t} num_blocks={b} regs={r} effective_regs={er} "
            "regs_per_cta={rpc} smem={s} effective_smem={es} limit_threads={lt} limit_shmem={ls} limit_regs={lr} "
            "limit_cta={lc} max_cta_resource={mr} max_cta_per_sm={mp} baseline_max_cta_resource={bmr} "
            "baseline_max_cta_per_sm={bmp} limited_by={lb} name={n}\n").format(
        uid=uid, t=kernel["threads_per_cta"], b=kernel["num_blocks"], r=kernel["regs"], er=on["eff_regs"],
        rpc=on["regs_per_cta"], s=kernel["smem"], es=on["eff_smem"], lt=on["limit_threads"], ls=text(on["limit_shmem"]),
        lr=text(on["limit_regs"]), lc=SM["cta"], mr=on["resource"], mp=on["per_sm"], bmr=off["resource"],
        bmp=off["per_sm"], lb=",".join(on["limited_by"]) or "none", n=kernel["name"])


def fixture_stdout(extra_regs: int, extra_smem: int, launches: int = 3, kernel: dict = PATTERN,
                   partitions: int = 2) -> str:
    """`launches` kernel-end blocks of one launch each (cumulative totals),
    preceded by the front end's ptxas line and followed by the partition echoes."""
    text = f"GPGPU-Sim PTX: Kernel '{kernel['name']}' : regs={kernel['regs']}, lmem=0, smem={kernel['smem']}, cmem=0\n"
    on = limits_for(kernel, extra_regs, extra_smem)
    off = limits_for(kernel, 0, 0)
    for uid in range(1, launches + 1):
        totals = dict(extra_regs_per_thread=extra_regs, extra_shmem_per_cta=extra_smem, kernels=1, launches=uid,
                      extra_limited_launches=uid if on["resource"] < off["resource"] else 0,
                      occupancy_reduced_launches=uid if on["per_sm"] < off["per_sm"] else 0,
                      max_cta_per_sm_min=on["per_sm"], effective_regs_per_thread_max=on["eff_regs"],
                      effective_smem_per_cta_max=on["eff_smem"])
        text += "kernel_stream_id = 0\n"
        text += "GIDS BaM kernel resources: " + " ".join(f"{k}={v}" for k, v in totals.items()) + "\n"
        text += launch_line(uid, kernel, extra_regs, extra_smem)
        text += f"gpu_sim_cycle = {1000 * uid}\n"
        for p in range(partitions):
            del totals["kernels"]
            text += (f"GIDS BaM kernel resources partition {p}: " + " ".join(f"{k}={v}" for k, v in totals.items())
                     + "\n")
            totals["kernels"] = 1
    return text


class FixtureStdoutParsingTests(unittest.TestCase):
    def test_launch_lines_totals_partitions_and_ptxas_counts(self):
        stats = kr.parse_simulator_stdout(fixture_stdout(64, 0))
        self.assertEqual(len(stats["launches"]), 3)
        first = stats["launches"][0]
        self.assertEqual((first["uid"], first["regs"], first["effective_regs"], first["regs_per_cta"]), (1, 28, 92, 5888))
        self.assertEqual((first["limit_threads"], first["limit_shmem"], first["limit_regs"], first["limit_cta"]),
                         (32, None, 11, 32))
        self.assertEqual((first["max_cta_resource"], first["max_cta_per_sm"]), (11, 1))
        self.assertEqual((first["baseline_max_cta_resource"], first["baseline_max_cta_per_sm"]), (32, 1))
        self.assertEqual(first["limited_by"], ["regs", "grid"])
        self.assertEqual(first["name"], PATTERN["name"])
        self.assertEqual(stats["totals"]["launches"], 3)
        self.assertEqual(stats["totals"]["extra_limited_launches"], 3)
        self.assertEqual(stats["totals"]["occupancy_reduced_launches"], 0)
        self.assertEqual(set(stats["partitions"]), {0, 1})
        self.assertEqual(stats["partitions"][1]["effective_regs_per_thread_max"], 92)
        self.assertEqual(stats["ptxas"][PATTERN["name"]], {"regs": 28, "smem": 0})
        self.assertEqual(kr.check_invariants(stats), [])

    def test_default_run_matches_its_baseline(self):
        stats = kr.parse_simulator_stdout(fixture_stdout(0, 0, kernel=BFS))
        launch = stats["launches"][0]
        self.assertEqual((launch["max_cta_resource"], launch["max_cta_per_sm"]), (16, 16))
        self.assertEqual(launch["limited_by"], ["threads"])
        self.assertEqual(stats["totals"]["extra_limited_launches"], 0)
        self.assertEqual(kr.check_invariants(stats), [])

    def test_bfs_extras_reduce_occupancy_and_shmem_extra_creates_a_limit(self):
        regs = kr.parse_simulator_stdout(fixture_stdout(64, 0, kernel=BFS))
        self.assertEqual((regs["launches"][0]["max_cta_resource"], regs["launches"][0]["max_cta_per_sm"]), (5, 5))
        self.assertEqual(regs["totals"]["occupancy_reduced_launches"], 3)
        self.assertEqual(kr.check_invariants(regs), [])
        smem = kr.parse_simulator_stdout(fixture_stdout(0, 65536, kernel=BFS))
        launch = smem["launches"][0]
        self.assertEqual((launch["effective_smem"], launch["limit_shmem"], launch["max_cta_per_sm"]), (65536, 3, 3))
        self.assertEqual(launch["limited_by"], ["shmem"])
        self.assertEqual(kr.check_invariants(smem), [])

    def test_dynamic_shared_tokens_and_the_cta_allocation_invariant(self):
        # covariance_chunks-like launch on the A100 config: 32 KB dynamic + the 1 KB reserve, 4 CTAs per SM.
        totals = ("GIDS BaM kernel resources: extra_regs_per_thread=0 extra_shmem_per_cta=0 kernels=1 launches=1 "
                  "extra_limited_launches=0 occupancy_reduced_launches=0 max_cta_per_sm_min=1 "
                  "effective_regs_per_thread_max=40 effective_smem_per_cta_max=33792\n")
        line = ("GIDS kernel resources uid=1 threads_per_cta=128 num_blocks=64 regs=40 effective_regs=40 "
                "regs_per_cta=5120 smem=0 dynamic_smem=32768 reserved_smem=1024 effective_smem=33792 "
                "limit_threads=16 limit_shmem=4 limit_regs=12 limit_cta=32 max_cta_resource=4 max_cta_per_sm=1 "
                "baseline_max_cta_resource=4 baseline_max_cta_per_sm=1 limited_by=shmem,grid name=_Zcov\n")
        stats = kr.parse_simulator_stdout(totals + line)
        launch = stats["launches"][0]
        self.assertEqual((launch["smem"], launch["dynamic_smem"], launch["reserved_smem"], launch["effective_smem"]),
                         (0, 32768, 1024, 33792))
        self.assertEqual(kr.check_invariants(stats), [])
        # Lines without the tokens (launches without shared memory) have neither.
        plain = kr.parse_simulator_stdout(fixture_stdout(0, 0, kernel=BFS))["launches"][0]
        self.assertEqual((plain["dynamic_smem"], plain["reserved_smem"]), (0, 0))
        # More than one allocation unit of rounding, a missing reserve, or a reserve without shared memory.
        for old, new in (("effective_smem=33792", "effective_smem=34048"), ("reserved_smem=1024 ", ""),
                         ("dynamic_smem=32768 ", "")):
            with self.subTest(old=old, new=new):
                text = totals + line.replace(old, new)
                if "34048" in new:
                    text = text.replace("effective_smem_per_cta_max=33792", "effective_smem_per_cta_max=34048")
                self.assertIn("effective_smem_ne_cta_smem_plus_extra:1",
                              kr.check_invariants(kr.parse_simulator_stdout(text)))

    def test_absent_statistics_are_empty_not_defaulted(self):
        stats = kr.parse_simulator_stdout("gids_storage_api[0]_mode = explicit\n")
        self.assertEqual(stats, {"launches": [], "totals": {}, "partitions": {}, "ptxas": {}})
        self.assertEqual(kr.check_invariants(stats), ["missing_kernel_resources_totals_line"])

    def test_malformed_lines_are_errors(self):
        good = fixture_stdout(64, 0)
        with self.assertRaises(ValueError):
            kr.parse_simulator_stdout("GIDS kernel resources uid=1 threads_per_cta=64\n")
        with self.assertRaises(ValueError):
            kr.parse_simulator_stdout(good.replace("limited_by=regs,grid", "limited_by=regs,l1"))
        with self.assertRaises(ValueError):
            kr.parse_simulator_stdout(good.replace("uid=1 threads_per_cta=64", "uid=1 uid=1 threads_per_cta=64"))
        with self.assertRaises(ValueError):
            kr.parse_simulator_stdout(good.replace("limit_shmem=none", "limit_shmem=n/a"))

    def test_invariant_checks_fail_closed(self):
        good = fixture_stdout(64, 0)
        cases = {
            "effective_regs_ne_regs_plus_extra:1": ("uid=1 threads_per_cta=64 num_blocks=8 regs=28 effective_regs=92",
                                                    "uid=1 threads_per_cta=64 num_blocks=8 regs=28 effective_regs=91"),
            "regs_per_cta_ne_padded_times_round4:1": ("regs_per_cta=5888 smem=0 effective_smem=0 limit_threads=32 "
                                                      "limit_shmem=none limit_regs=11 limit_cta=32 max_cta_resource=11 "
                                                      "max_cta_per_sm=1 baseline_max_cta_resource=32 "
                                                      "baseline_max_cta_per_sm=1 limited_by=regs,grid name=_Z21",
                                                      "regs_per_cta=5889 smem=0 effective_smem=0 limit_threads=32 "
                                                      "limit_shmem=none limit_regs=11 limit_cta=32 max_cta_resource=11 "
                                                      "max_cta_per_sm=1 baseline_max_cta_resource=32 "
                                                      "baseline_max_cta_per_sm=1 limited_by=regs,grid name=_Z21"),
            "max_cta_resource_ne_min_limit:2": ("uid=2 threads_per_cta=64 num_blocks=8 regs=28 effective_regs=92 "
                                                "regs_per_cta=5888 smem=0 effective_smem=0 limit_threads=32 "
                                                "limit_shmem=none limit_regs=11 limit_cta=32 max_cta_resource=11",
                                                "uid=2 threads_per_cta=64 num_blocks=8 regs=28 effective_regs=92 "
                                                "regs_per_cta=5888 smem=0 effective_smem=0 limit_threads=32 "
                                                "limit_shmem=none limit_regs=11 limit_cta=32 max_cta_resource=12"),
            "launch_lines_ne_totals_launches": ("kernels=1 launches=3", "kernels=1 launches=4"),
            "extra_limited_launches_ne_launch_lines": ("launches=3 extra_limited_launches=3",
                                                       "launches=3 extra_limited_launches=2"),
            "max_cta_per_sm_min_ne_launch_lines": ("max_cta_per_sm_min=1 effective_regs_per_thread_max=92 "
                                                   "effective_smem_per_cta_max=0\nGIDS kernel resources uid=3",
                                                   "max_cta_per_sm_min=2 effective_regs_per_thread_max=92 "
                                                   "effective_smem_per_cta_max=0\nGIDS kernel resources uid=3"),
            "partition_echo_differs:1": ("partition 1: extra_regs_per_thread=64", "partition 1: extra_regs_per_thread=0"),
            "duplicate_launch_uid": ("GIDS kernel resources uid=3", "GIDS kernel resources uid=2"),
            "launch_counts_ne_ptxas:1": ("regs=28, lmem=0", "regs=29, lmem=0"),
        }
        for error, (old, new) in cases.items():
            with self.subTest(error=error):
                broken = good.replace(old, new)
                self.assertNotEqual(broken, good)
                self.assertIn(error, kr.check_invariants(kr.parse_simulator_stdout(broken)))
        default = fixture_stdout(0, 0).replace("max_cta_per_sm=1 baseline_max_cta_resource=32",
                                               "max_cta_per_sm=1 baseline_max_cta_resource=33")
        errors = kr.check_invariants(kr.parse_simulator_stdout(default))
        self.assertIn("default_run_differs_from_baseline:1", errors)

    def test_compare_runs_reports_the_limit_drop_and_the_grid_bound_case(self):
        with tempfile.TemporaryDirectory(prefix="gids-kernel-res-") as temporary:
            root = Path(temporary)
            for name, extras, cycles in (("off", (0, 0), 275477), ("on", (64, 0), 275477)):
                raw = root / name / "raw" / "canonical" / "bam_pattern" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(*extras, launches=11))
                (root / name / "raw" / "summary.csv").write_text(
                    "name,tot_sim_cycles,gids_total_accesses,kernel_launches\n"
                    f"bam_pattern,{cycles},22528,11\n")
            report = kr.compare_runs(root / "off", root / "on")
        self.assertEqual(report["extras_on"], {kr.ENV_REGS: 64, kr.ENV_SHMEM: 0})
        self.assertTrue(report["resource_limit_lowered"])
        self.assertFalse(report["occupancy_reduced"])  # 8 CTAs on 26 SMs: one per SM either way
        self.assertEqual(report["max_cta_resource_off_on"], [[32] * 11, [11] * 11])
        self.assertEqual(report["max_cta_per_sm_off_on"], [[1] * 11, [1] * 11])
        self.assertEqual(report["tot_sim_cycles_delta"], 0)
        self.assertTrue(report["same_access_count"])
        self.assertEqual(report["errors"], [])

    def test_compare_runs_flags_swapped_or_missing_extras(self):
        with tempfile.TemporaryDirectory(prefix="gids-kernel-res-") as temporary:
            root = Path(temporary)
            for name, extras in (("a", (64, 0)), ("b", (0, 0))):
                raw = root / name / "raw" / "canonical" / "x" / "row"
                raw.mkdir(parents=True)
                (raw / "stdout.log").write_text(fixture_stdout(*extras, kernel=BFS))
                (root / name / "raw" / "summary.csv").write_text("name,tot_sim_cycles\nx,10\n")
            report = kr.compare_runs(root / "a", root / "b")
        self.assertEqual(report["errors"], ["off_run_has_extras", "on_run_without_extras"])
        with tempfile.TemporaryDirectory(prefix="gids-kernel-res-") as temporary:
            (Path(temporary) / "raw").mkdir()
            with self.assertRaises(FileNotFoundError):
                kr.find_stdout_log(Path(temporary))


CUOBJDUMP_SHIM = """
Fatbin elf code:
================
arch = sm_90
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0

Fatbin ptx code:
================
arch = sm_90
code version = [8,3]
host = linux
compile_size = 64bit
compressed

Fatbin elf code:
================
arch = sm_90
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:65
 Function _Z21kernel_random_warp_pcImEvP9array_d_tIT_EPS1_mmPyPmmmm:
  REG:28 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:600 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z18kernel_random_warpImEvPT_mmPyPmmmm:
  REG:32 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:592 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z16kernel_random_pcImEvP9array_d_tIT_EPS1_PmmPy:
  REG:24 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:568 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

CUOBJDUMP_REAL = CUOBJDUMP_SHIM.replace("REG:28 STACK:0 SHARED:0", "REG:92 STACK:0 SHARED:1024").replace(
    "REG:24 STACK:0 SHARED:0 LOCAL:0", "REG:70 STACK:48 SHARED:0 LOCAL:48").replace(
    "REG:32 STACK:0", "REG:30 STACK:0") + """
Fatbin elf code:
================
arch = sm_80
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:65
 Function _Z21kernel_random_warp_pcImEvP9array_d_tIT_EPS1_mmPyPmmmm:
  REG:96 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:600 TEXTURE:0 SURFACE:0 SAMPLER:0
"""


class CuobjdumpParsingTests(unittest.TestCase):
    def test_resource_usage_by_arch_and_kernel(self):
        shim = kr.parse_cuobjdump_resource_usage(CUOBJDUMP_SHIM)
        self.assertEqual(set(shim), {"sm_90"})
        self.assertEqual(shim["sm_90"][PATTERN["name"]]["REG"], 28)
        self.assertEqual(shim["sm_90"][PATTERN["name"]]["SHARED"], 0)
        self.assertEqual(shim["sm_90"][PATTERN["name"]]["CONSTANT[0]"], 600)
        self.assertEqual(len(shim["sm_90"]), 3)
        real = kr.parse_cuobjdump_resource_usage(CUOBJDUMP_REAL)
        self.assertEqual(set(real), {"sm_90", "sm_80"})
        self.assertEqual(real["sm_80"][PATTERN["name"]]["REG"], 96)
        self.assertEqual(kr.select_arch(shim, None), "sm_90")
        self.assertEqual(kr.select_arch(real, "sm_80"), "sm_80")
        with self.assertRaises(ValueError):
            kr.select_arch(real, None)
        with self.assertRaises(ValueError):
            kr.select_arch(shim, "sm_70")

    def test_malformed_dumps_are_errors(self):
        with self.assertRaises(ValueError):
            kr.parse_cuobjdump_resource_usage(CUOBJDUMP_SHIM.replace("arch = sm_90\n", ""))
        with self.assertRaises(ValueError):
            kr.parse_cuobjdump_resource_usage(CUOBJDUMP_SHIM.replace("REG:28 STACK:0 SHARED:0", "REG:28 STACK:0"))
        with self.assertRaises(ValueError):
            kr.parse_cuobjdump_resource_usage(CUOBJDUMP_SHIM + CUOBJDUMP_SHIM.replace("REG:28", "REG:29"))
        self.assertEqual(kr.parse_cuobjdump_resource_usage(CUOBJDUMP_SHIM + CUOBJDUMP_SHIM)["sm_90"][PATTERN["name"]]["REG"],
                         28)  # an identical repeat is fine

    def test_pairing_deltas_and_recommendation(self):
        shim = kr.parse_cuobjdump_resource_usage(CUOBJDUMP_SHIM)["sm_90"]
        real = kr.parse_cuobjdump_resource_usage(CUOBJDUMP_REAL)["sm_90"]
        rows = kr.pair_kernels(real, shim)
        by_name = {row["kernel"]: row for row in rows}
        self.assertEqual(by_name[PATTERN["name"]]["regs_delta"], 64)
        self.assertEqual(by_name[PATTERN["name"]]["shared_delta"], 1024)
        self.assertEqual(by_name["_Z16kernel_random_pcImEvP9array_d_tIT_EPS1_PmmPy"]["regs_delta"], 46)
        self.assertEqual(by_name["_Z18kernel_random_warpImEvPT_mmPyPmmmm"]["regs_delta"], -2)
        recommendation = kr.recommend(rows)
        self.assertEqual(recommendation[kr.ENV_REGS], 64)
        self.assertEqual(recommendation[kr.ENV_SHMEM], 1024)
        self.assertEqual(recommendation["paired_kernels"], 3)
        self.assertEqual(recommendation["unpaired_kernels"], [])
        self.assertEqual(recommendation["regs_delta_min"], -2)
        # A launch-bounded kernel whose overhead spilled is named, not modelled.
        self.assertEqual(by_name["_Z16kernel_random_pcImEvP9array_d_tIT_EPS1_PmmPy"]["local_delta"], 48)
        self.assertEqual(by_name["_Z16kernel_random_pcImEvP9array_d_tIT_EPS1_PmmPy"]["stack_delta"], 48)
        self.assertEqual(by_name[PATTERN["name"]]["local_delta"], 0)
        self.assertEqual(recommendation["spill_kernels"], ["_Z16kernel_random_pcImEvP9array_d_tIT_EPS1_PmmPy"])
        # The kernel filter narrows the max to the kernels a run launches.
        filtered = kr.pair_kernels(real, shim, kernel_filter="random_pc")
        self.assertEqual([row["kernel"] for row in filtered], ["_Z16kernel_random_pcImEvP9array_d_tIT_EPS1_PmmPy"])
        self.assertEqual(kr.recommend(filtered)[kr.ENV_REGS], 46)
        # A negative-only delta is floored at 0 and an unpaired kernel is listed.
        alone = kr.pair_kernels({"_Zonly": {"REG": 10, "SHARED": 0}}, shim)
        self.assertEqual(alone[0]["regs_delta"], None)
        self.assertEqual(kr.recommend(alone), {kr.ENV_REGS: 0, kr.ENV_SHMEM: 0, "paired_kernels": 0,
                                               "unpaired_kernels": ["_Zonly"], "regs_delta_min": None,
                                               "shared_delta_min": None, "spill_kernels": [],
                                               "note": kr.recommend(alone)["note"]})
        weaker = kr.pair_kernels({"_Z18kernel_random_warpImEvPT_mmPyPmmmm": {"REG": 30, "SHARED": 0}}, shim)
        self.assertEqual(kr.recommend(weaker)[kr.ENV_REGS], 0)

    def test_match_pairs_renamed_templates_through_the_demangler(self):
        real = {"_Z9real_pcIiEv": {"REG": 40, "SHARED": 0}}
        shim = {"_Z9shim_pcIiEv": {"REG": 20, "SHARED": 0}, "_Z8other_pcIiEv": {"REG": 20, "SHARED": 0}}
        names = {"_Z9real_pcIiEv": "void kernel_pc<int>(int)", "_Z9shim_pcIiEv": "void kernel_pc<int>(int)",
                 "_Z8other_pcIiEv": "void other_pc<int>(int)"}
        with mock.patch.object(kr, "demangle", lambda items, tool="c++filt": {n: names[n] for n in items}):
            rows = kr.pair_kernels(real, shim, match="kernel_pc")
        self.assertEqual(rows[0]["shim_kernel"], "_Z9shim_pcIiEv")
        self.assertEqual(rows[0]["regs_delta"], 20)
        self.assertEqual(rows[0]["demangled"], "void kernel_pc<int>(int)")
        # Two candidates with the same demangled prefix leave the kernel unpaired.
        names["_Z9third_pcIiEv"] = "void kernel_pc<int>(int)"
        with mock.patch.object(kr, "demangle", lambda items, tool="c++filt": {n: names[n] for n in items}):
            ambiguous = kr.pair_kernels(real, {**shim, "_Z9third_pcIiEv": {"REG": 1, "SHARED": 0}}, match="kernel_pc")
        self.assertIsNone(ambiguous[0]["shim_kernel"])

    def test_measure_runs_end_to_end_on_dump_files(self):
        with tempfile.TemporaryDirectory(prefix="gids-kernel-res-") as temporary:
            root = Path(temporary)
            (root / "real.txt").write_text(CUOBJDUMP_REAL)
            (root / "shim.txt").write_text(CUOBJDUMP_SHIM)
            out = root / "delta.json"
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                code = kr.main(["--real-cuobjdump", str(root / "real.txt"), "--shim-cuobjdump", str(root / "shim.txt"),
                                "--arch", "sm_90", "--kernel", "random_warp_pc", "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text())
            self.assertEqual(json.loads(printed.getvalue()), report)
        self.assertEqual(report["arch"], "sm_90")
        self.assertEqual(report["recommendation"][kr.ENV_REGS], 64)
        self.assertEqual(report["recommendation"][kr.ENV_SHMEM], 1024)
        self.assertEqual([row["kernel"] for row in report["kernels"]], [PATTERN["name"]])

    @unittest.skipUnless(shutil.which("cuobjdump") or Path("/usr/local/cuda-12.3/bin/cuobjdump").exists(),
                         "cuobjdump required")
    def test_shim_binary_dump_matches_the_simulator_ptxas_count(self):
        binary = GIDS.parent / "gpu_benchmark/benchmarks/prepare/bin/bam_pattern"
        if not binary.exists():
            self.skipTest("shim-built bam_pattern not built")
        tool = shutil.which("cuobjdump") or "/usr/local/cuda-12.3/bin/cuobjdump"
        kernels = kr.parse_cuobjdump_resource_usage(kr.run_cuobjdump(binary, tool))
        arch = kr.select_arch(kernels, None)
        self.assertIn(PATTERN["name"], kernels[arch])
        self.assertEqual(kernels[arch][PATTERN["name"]]["REG"], PATTERN["regs"])  # the demo's regs=28
        self.assertEqual(kernels[arch][PATTERN["name"]]["SHARED"], 0)


class CompiledResourceLimitsTests(unittest.TestCase):
    """The shipped shader_core_config::gids_cta_resource_limits(threads, regs,
    smem, dynamic_smem, extra_regs, extra_smem) and gids_grid_clamped_max_cta
    bodies are compiled verbatim into a harness with a stand-in
    shader_core_config carrying the h100 canonical config's SM resources (2048
    threads, 65536 registers, 233472 B shared memory, 32 CTAs, 26 shaders, no
    shared-memory reserve), and the A100 canonical config's (167936 B, a 1 KB
    reserve per CTA that uses shared memory, 128 B units: CUDA 12.3's
    cuda_occupancy.h counts for the occupancy/dynamic_shared probe's cases),
    so the arithmetic under test is the simulator's."""

    HARNESS = r"""
#include <algorithm>
#include <climits>
#include <cstdio>
#define gs_min2(a, b) (((a) < (b)) ? (a) : (b))
struct shader_core_config {
  unsigned warp_size;
  unsigned n_thread_per_shader;
  unsigned gpgpu_shader_registers;
  unsigned gpgpu_shmem_size;
  unsigned gpgpu_shmem_reserved_per_cta;
  unsigned gpgpu_shmem_alloc_granularity;
  unsigned max_cta_per_core;
  unsigned shaders;
  unsigned num_shader() const { return shaders; }
  struct gids_cta_resource_limits_t {
    unsigned padded_cta_size;
    unsigned regs_per_thread;
    unsigned effective_regs_per_thread;
    unsigned regs_per_cta;
    unsigned smem_per_cta;
    unsigned dynamic_smem_per_cta;
    unsigned reserved_smem_per_cta;
    unsigned effective_smem_per_cta;
    unsigned limit_threads;
    unsigned limit_shmem;
    unsigned limit_regs;
    unsigned limit_cta;
    unsigned max_cta;
  };
  gids_cta_resource_limits_t gids_cta_resource_limits(unsigned threads_per_cta, int regs, int smem,
                                                      unsigned dynamic_smem, unsigned extra_regs,
                                                      unsigned extra_smem) const;
  unsigned gids_grid_clamped_max_cta(unsigned max_cta, unsigned num_blocks) const;
};
%(bodies)s
static int failures = 0;
static void expect(unsigned long long actual, unsigned long long wanted, const char *label) {
  if (actual != wanted) { ++failures; std::printf("FAIL %%s: got %%llu wanted %%llu\n", label, actual, wanted); }
}
int main() {
  const unsigned NONE = (unsigned)-1;
  shader_core_config sm;
  sm.warp_size = 32; sm.n_thread_per_shader = 2048; sm.gpgpu_shader_registers = 65536;
  sm.gpgpu_shmem_size = 233472; sm.gpgpu_shmem_reserved_per_cta = 0; sm.gpgpu_shmem_alloc_granularity = 0;
  sm.max_cta_per_core = 32; sm.shaders = 26;
  typedef shader_core_config::gids_cta_resource_limits_t L;

  // pattern kernel_random_warp_pc: 64 threads, 28 regs, no smem (the demo).
  L p0 = sm.gids_cta_resource_limits(64, 28, 0, 0, 0, 0);
  expect(p0.padded_cta_size, 64, "pattern_padded");
  expect(p0.regs_per_thread, 28, "pattern_regs");
  expect(p0.effective_regs_per_thread, 28, "pattern_effective_regs_default");
  expect(p0.regs_per_cta, 64 * 28, "pattern_regs_per_cta");
  expect(p0.limit_threads, 32, "pattern_limit_threads");
  expect(p0.limit_shmem, NONE, "pattern_no_shmem_limit");
  expect(p0.limit_regs, 36, "pattern_limit_regs_65536_over_1792");
  expect(p0.limit_cta, 32, "pattern_limit_cta");
  expect(p0.max_cta, 32, "pattern_max_cta_historical");
  expect(sm.gids_grid_clamped_max_cta(p0.max_cta, 8), 1, "pattern_grid_clamp_8_blocks_26_shaders");
  // + 64 registers: 92 per thread, 5888 per CTA, 65536 / 5888 = 11 (the demo's CTA/core = 11).
  L p64 = sm.gids_cta_resource_limits(64, 28, 0, 0, 64, 0);
  expect(p64.effective_regs_per_thread, 92, "pattern_effective_regs_64");
  expect(p64.regs_per_cta, 5888, "pattern_regs_per_cta_64");
  expect(p64.limit_regs, 11, "pattern_limit_regs_64");
  expect(p64.max_cta, 11, "pattern_max_cta_64");
  expect(sm.gids_grid_clamped_max_cta(p64.max_cta, 8), 1, "pattern_grid_clamp_unchanged_by_extras");
  // The round-up to a multiple of 4 follows the addition: 28 + 1 = 29 -> 32 per thread.
  L p1 = sm.gids_cta_resource_limits(64, 28, 0, 0, 1, 0);
  expect(p1.regs_per_cta, 64 * 32, "round4_after_addition");
  expect(p1.limit_regs, 32, "limit_regs_after_round4");

  // bfs kernel_coalesce_pc: 128 threads, 24 regs (the demo): threads bind at 16.
  L b0 = sm.gids_cta_resource_limits(128, 24, 0, 0, 0, 0);
  expect(b0.limit_threads, 16, "bfs_limit_threads");
  expect(b0.limit_regs, 21, "bfs_limit_regs_65536_over_3072");
  expect(b0.max_cta, 16, "bfs_max_cta_threads_bound");
  expect(sm.gids_grid_clamped_max_cta(b0.max_cta, 1024), 16, "bfs_grid_larger_than_capacity");
  // + 64 registers: 88 per thread, 11264 per CTA, 65536 / 11264 = 5 (the demo's CTA/core = 5).
  L b64 = sm.gids_cta_resource_limits(128, 24, 0, 0, 64, 0);
  expect(b64.regs_per_cta, 11264, "bfs_regs_per_cta_64");
  expect(b64.limit_regs, 5, "bfs_limit_regs_64");
  expect(b64.max_cta, 5, "bfs_max_cta_64");
  // + 65536 B shared memory on an smem-free kernel: 233472 / 65536 = 3 (the demo's CTA/core = 3).
  L bs = sm.gids_cta_resource_limits(128, 24, 0, 0, 0, 65536);
  expect(bs.smem_per_cta, 0, "bfs_smem_ptxas_zero");
  expect(bs.effective_smem_per_cta, 65536, "bfs_effective_smem");
  expect(bs.limit_shmem, 3, "bfs_limit_shmem");
  expect(bs.limit_regs, 21, "bfs_limit_regs_unchanged_by_smem_extra");
  expect(bs.max_cta, 3, "bfs_max_cta_shmem_bound");
  // ptxas smem plus the extra add.
  L both = sm.gids_cta_resource_limits(128, 24, 1024, 0, 0, 1024);
  expect(both.effective_smem_per_cta, 2048, "smem_plus_extra");
  expect(both.limit_shmem, 114, "limit_shmem_233472_over_2048");

  // Unknown ptxas counts (0 or negative) impose no limit of their own; an extra does.
  L none = sm.gids_cta_resource_limits(32, 0, 0, 0, 0, 0);
  expect(none.limit_regs, NONE, "zero_regs_no_limit");
  expect(none.limit_shmem, NONE, "zero_smem_no_limit");
  expect(none.max_cta, 32, "zero_regs_cta_bound");
  L neg = sm.gids_cta_resource_limits(32, -1, -1, 0, 0, 0);
  expect(neg.regs_per_thread, 0, "negative_regs_read_as_zero");
  expect(neg.smem_per_cta, 0, "negative_smem_read_as_zero");
  expect(neg.limit_regs, NONE, "negative_regs_no_limit");
  L only_extra = sm.gids_cta_resource_limits(32, 0, 0, 0, 4, 0);
  expect(only_extra.effective_regs_per_thread, 4, "extra_on_zero_regs");
  expect(only_extra.limit_regs, 65536 / (32 * 4), "extra_alone_limits");

  // Padding: 33 threads occupy two warps; the gate fixture's 32-thread, 13-register kernel.
  L pad = sm.gids_cta_resource_limits(33, 13, 0, 0, 0, 0);
  expect(pad.padded_cta_size, 64, "padded_to_two_warps");
  L fixture = sm.gids_cta_resource_limits(32, 13, 0, 0, 0, 0);
  expect(fixture.regs_per_cta, 512, "fixture_regs_per_cta_13_rounds_to_16");
  expect(fixture.limit_regs, 128, "fixture_limit_regs");
  expect(fixture.limit_threads, 64, "fixture_limit_threads");
  expect(fixture.max_cta, 32, "fixture_max_cta");
  expect(sm.gids_grid_clamped_max_cta(fixture.max_cta, 1), 1, "fixture_grid_clamp_one_block");

  // Grid clamp: exact multiple, remainder, and no clamp.
  expect(sm.gids_grid_clamped_max_cta(32, 52), 2, "clamp_exact_multiple");
  expect(sm.gids_grid_clamped_max_cta(32, 53), 3, "clamp_rounds_up");
  expect(sm.gids_grid_clamped_max_cta(32, 832), 32, "clamp_none_at_capacity");
  expect(sm.gids_grid_clamped_max_cta(32, 833), 32, "clamp_none_above_capacity");

  // The launch's dynamic bytes count with ptxas's static bytes; no reserve or unit here.
  L dyn = sm.gids_cta_resource_limits(128, 24, 1024, 2048, 0, 0);
  expect(dyn.smem_per_cta, 1024, "dynamic_static_kept");
  expect(dyn.dynamic_smem_per_cta, 2048, "dynamic_recorded");
  expect(dyn.reserved_smem_per_cta, 0, "no_reserve_configured");
  expect(dyn.effective_smem_per_cta, 3072, "static_plus_dynamic");
  expect(dyn.limit_shmem, 76, "limit_shmem_233472_over_3072");
  L dyn_only = sm.gids_cta_resource_limits(128, 24, 0, 65536, 0, 0);
  expect(dyn_only.limit_shmem, 3, "dynamic_alone_limits");
  expect(dyn_only.max_cta, 3, "dynamic_alone_max_cta");
  L dyn_extra = sm.gids_cta_resource_limits(128, 24, 0, 1000, 0, 24);
  expect(dyn_extra.effective_smem_per_cta, 1024, "dynamic_plus_extra");
  // A launch asking for more than 4 GiB cannot wrap around to a small footprint.
  L huge = sm.gids_cta_resource_limits(128, 24, 1024, UINT_MAX, 0, 0);
  expect(huge.effective_smem_per_cta, UINT_MAX, "huge_dynamic_saturates");
  expect(huge.limit_shmem, 0, "huge_dynamic_fits_no_sm");
  expect(huge.max_cta, 0, "huge_dynamic_max_cta_0");

  // The A100 canonical config: 164 KB per SM, 1 KB reserved per CTA that uses shared memory, 128 B units
  // (cuda_occupancy.h); 128-thread CTAs of 12 registers, the occupancy probe's cases.
  shader_core_config a100 = sm;
  a100.gpgpu_shmem_size = 167936; a100.gpgpu_shmem_reserved_per_cta = 1024; a100.gpgpu_shmem_alloc_granularity = 128;
  a100.shaders = 108;
  L none_a = a100.gids_cta_resource_limits(128, 12, 0, 0, 0, 0);
  expect(none_a.reserved_smem_per_cta, 0, "a100_no_shared_no_reserve");
  expect(none_a.effective_smem_per_cta, 0, "a100_no_shared_holds_none");
  expect(none_a.limit_shmem, NONE, "a100_no_shared_no_limit");
  expect(none_a.max_cta, 16, "a100_no_shared_threads_bind");
  L d100 = a100.gids_cta_resource_limits(128, 12, 0, 100, 0, 0);
  expect(d100.reserved_smem_per_cta, 1024, "a100_reserve_with_dynamic");
  expect(d100.effective_smem_per_cta, 1152, "a100_100_plus_1024_rounds_to_1152");
  expect(d100.limit_shmem, 145, "a100_limit_shmem_1152");
  expect(d100.max_cta, 16, "a100_100_threads_bind");
  L d20k = a100.gids_cta_resource_limits(128, 12, 0, 20480, 0, 0);
  expect(d20k.effective_smem_per_cta, 21504, "a100_20480");
  expect(d20k.max_cta, 7, "a100_20480_max_cta");
  L d32520 = a100.gids_cta_resource_limits(128, 12, 0, 32520, 0, 0);
  expect(d32520.effective_smem_per_cta, 33664, "a100_33544_rounds_to_33664");
  expect(d32520.max_cta, 4, "a100_32520_max_cta_rounding_binds");
  L d32k = a100.gids_cta_resource_limits(128, 12, 0, 32768, 0, 0);
  expect(d32k.effective_smem_per_cta, 33792, "a100_32768");
  expect(d32k.max_cta, 4, "a100_32768_max_cta_reserve_binds");
  L d41k = a100.gids_cta_resource_limits(128, 12, 0, 41984, 0, 0);
  expect(d41k.max_cta, 3, "a100_41984_max_cta");
  L d48k = a100.gids_cta_resource_limits(128, 12, 0, 49152, 0, 0);
  expect(d48k.effective_smem_per_cta, 50176, "a100_49152");
  expect(d48k.max_cta, 3, "a100_49152_max_cta");
  L s8k = a100.gids_cta_resource_limits(128, 12, 8192, 0, 0, 0);
  expect(s8k.reserved_smem_per_cta, 1024, "a100_reserve_with_static");
  expect(s8k.effective_smem_per_cta, 9216, "a100_static_8192");
  expect(s8k.limit_shmem, 18, "a100_static_8192_limit");
  expect(s8k.max_cta, 16, "a100_static_8192_threads_bind");
  L s8k_d24k = a100.gids_cta_resource_limits(128, 12, 8192, 24576, 0, 0);
  expect(s8k_d24k.effective_smem_per_cta, 33792, "a100_static_plus_dynamic");
  expect(s8k_d24k.max_cta, 4, "a100_static_plus_dynamic_max_cta");
  // GIDS_BAM_EXTRA_SHMEM_PER_CTA comes on top of the rounded allocation; alone it gets no reserve.
  L extra_a = a100.gids_cta_resource_limits(128, 12, 8192, 0, 0, 1000);
  expect(extra_a.effective_smem_per_cta, 10216, "a100_extra_after_rounding");
  L extra_only = a100.gids_cta_resource_limits(128, 12, 0, 0, 0, 4096);
  expect(extra_only.reserved_smem_per_cta, 0, "a100_extra_alone_no_reserve");
  expect(extra_only.effective_smem_per_cta, 4096, "a100_extra_alone");
  if (!failures) std::printf("kernel_resources_unit: ok\n");
  return failures ? 1 : 0;
}
"""

    def shipped_bodies(self) -> str:
        source = read("shader.cc")
        return "\n".join(function_body(source, signature) for signature in (
            "shader_core_config::gids_cta_resource_limits_t\n"
            "shader_core_config::gids_cta_resource_limits(unsigned threads_per_cta,",
            "unsigned shader_core_config::gids_grid_clamped_max_cta(",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_compiled_limit_arithmetic(self):
        with tempfile.TemporaryDirectory(prefix="gids-kernel-res-") as temporary:
            harness = Path(temporary) / "kernel_resources_unit.cc"
            harness.write_text(self.HARNESS % {"bodies": self.shipped_bodies()})
            binary = Path(temporary) / "kernel_resources_unit"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("kernel_resources_unit: ok", result.stdout)


class CompiledStrictParseTests(unittest.TestCase):
    """gids_backend_t::bam_extra_regs_per_thread / bam_extra_shmem_per_cta are
    compiled verbatim with the shipped env_u32 / env_u64 and gids_env_parse.h:
    unset / empty -> 0, decimal / hex / leading-0 octal accepted, trailing
    text ("64MiB", "8 regs") aborts with the helper's message, one parse per
    process.  (A leading minus is strtoull's wrap, the shared helper's rule
    for every GIDS u32 knob; the launch then aborts on a kernel that fits no
    SM.)"""

    HARNESS = r"""
#include <cstdio>
#include <cstdlib>
#include "gids_env_parse.h"
struct gids_backend_t {
  static unsigned bam_extra_regs_per_thread();
  static unsigned bam_extra_shmem_per_cta();
  static unsigned env_u32(const char *name, unsigned default_value);
  static unsigned long long env_u64(const char *name, unsigned long long default_value);
};
%s
int main() {
  const unsigned regs = gids_backend_t::bam_extra_regs_per_thread();
  const unsigned smem = gids_backend_t::bam_extra_shmem_per_cta();
  setenv("GIDS_BAM_EXTRA_REGS_PER_THREAD", "1", 1);
  setenv("GIDS_BAM_EXTRA_SHMEM_PER_CTA", "1", 1);
  const bool cached = gids_backend_t::bam_extra_regs_per_thread() == regs &&
                      gids_backend_t::bam_extra_shmem_per_cta() == smem;
  std::printf("%%u %%u %%s\n", regs, smem, cached ? "cached" : "reparsed");
  return 0;
}
"""

    def shipped_bodies(self) -> str:
        source = read("gids_backend.cc")
        return "\n".join(function_body(source, signature) for signature in (
            "unsigned gids_backend_t::bam_extra_regs_per_thread() {",
            "unsigned gids_backend_t::bam_extra_shmem_per_cta() {",
            "unsigned gids_backend_t::env_u32(const char *name, unsigned default_value) {",
            "unsigned long long gids_backend_t::env_u64(\n    const char *name, unsigned long long default_value) {",
        ))

    @unittest.skipUnless(shutil.which("g++"), "g++ required for the compiled harness")
    def test_parse_matrix(self):
        with tempfile.TemporaryDirectory(prefix="gids-kernel-res-") as temporary:
            harness = Path(temporary) / "kernel_resources_parse.cc"
            harness.write_text(self.HARNESS % self.shipped_bodies())
            binary = Path(temporary) / "kernel_resources_parse"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", f"-I{CORE}",
                            str(harness), "-o", str(binary)], check=True, capture_output=True, text=True)
            cases = {(None, None): "0 0 cached", ("", ""): "0 0 cached", ("64", None): "64 0 cached",
                     ("0x40", "4096"): "64 4096 cached", (None, "65536"): "0 65536 cached", ("010", "0"): "8 0 cached"}
            for (regs, smem), wanted in cases.items():
                env = {"PATH": "/usr/bin:/bin"}
                if regs is not None:
                    env["GIDS_BAM_EXTRA_REGS_PER_THREAD"] = regs
                if smem is not None:
                    env["GIDS_BAM_EXTRA_SHMEM_PER_CTA"] = smem
                result = subprocess.run([str(binary)], env=env, capture_output=True, text=True)
                self.assertEqual((result.returncode, result.stdout.strip()), (0, wanted), (regs, smem))
            for name in ("GIDS_BAM_EXTRA_REGS_PER_THREAD", "GIDS_BAM_EXTRA_SHMEM_PER_CTA"):
                for value in ("64MiB", "8 regs", "abc", "1e3", "true", "64,0"):
                    result = subprocess.run([str(binary)], env={"PATH": "/usr/bin:/bin", name: value},
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0, (name, value))
                    self.assertIn(f"GIDS: {name}={value} is not an unsigned integer", result.stderr)


if __name__ == "__main__":
    unittest.main()
