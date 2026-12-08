import re
import unittest

from run_stage1_ptx_atomic_probe import ATOMIC_PROBE, CORE, validate_output, validate_ptx
from run_stage1_ptx_intrinsic_probe import (FRONT_END, INTRINSIC_PROBE, REQUIRED_CASES,
                                            REQUIRED_PTX)
from test_stage1_ptx_atomic_probe import probe_stdout

CUDA_SIM = CORE.parent
PROBE_SOURCE = INTRINSIC_PROBE.source


def function_body(source, signature):
    start = source.index(signature)
    return source[start:source.index("\n}\n", start)]


class IntrinsicProbeValidationTests(unittest.TestCase):
    def valid(self):
        return probe_stdout(INTRINSIC_PROBE)

    def test_complete_regression_passes(self):
        cases, errors = validate_output(self.valid(), INTRINSIC_PROBE)
        self.assertEqual(len(cases), len(REQUIRED_CASES))
        self.assertEqual(errors, [])

    def test_atomic_output_does_not_satisfy_intrinsic_spec(self):
        self.assertTrue(validate_output(probe_stdout(ATOMIC_PROBE), INTRINSIC_PROBE)[1])

    def test_shiftamt_case_failure_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "name=bfind_shiftamt_u32 status=PASS", "name=bfind_shiftamt_u32 status=FAIL"),
            INTRINSIC_PROBE)[1])

    def test_missing_leader_case_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "GIDS_PTX_INTRINSIC_PROBE_CASE name=leader_top_lane_only status=PASS expected=1 actual=1\n",
            ""), INTRINSIC_PROBE)[1])

    def test_final_fail_marker_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            f"GIDS_PTX_INTRINSIC_PROBE PASS cases={len(REQUIRED_CASES)} failures=0",
            f"GIDS_PTX_INTRINSIC_PROBE FAIL cases={len(REQUIRED_CASES)} failures=1"),
            INTRINSIC_PROBE)[1])

    def test_case_names_are_unique(self):
        self.assertEqual(len(set(REQUIRED_CASES)), len(REQUIRED_CASES))

    def test_front_end_sources_are_tracked_for_drift(self):
        # The probe depends on the lexer/parser accepting `.shiftamt`, so the
        # front end is part of the recorded evidence, not only instructions.cc.
        for path in (CORE, *FRONT_END):
            self.assertIn(path, INTRINSIC_PROBE.tracked_sources)
            self.assertTrue(path.exists(), path)


class IntrinsicProbePtxTests(unittest.TestCase):
    PTX = "\n".join((
        "\tactivemask.b32 %r10;",
        "\tbrev.b32 \t%r11, %r10;",
        "\tbfind.shiftamt.u32 \t%r12, %r11;",
        "\tatom.global.add.u64 \t%rd22, [%rd7], %rd8;",
        "\tshfl.sync.idx.b32 \t%r18|%p26, %r16, %r6, %r19, %r12;",
        "\tshfl.sync.idx.b32 \t%r17|%p27, %r15, %r6, %r19, %r12;",
        "\tbrev.b64 \t%rd23, %rd10;",
        "\tclz.b32 \t%r18, %r8;",
        "\tclz.b64 \t%r24, %rd19;",
        "\tpopc.b32 \t%r13, %r10;",
        "\tpopc.b64 \t%r28, %rd10;",
        "\tneg.s64 \t%rd18, %rd10;",
        "\tand.b64  \t%rd19, %rd10, %rd18;",
        "\t// begin inline asm",
        "\tbfind.u32 %r7, %r8;",
        "\tbfind.s32 %r9, %r8;",
        "\tbfind.u64 %r20, %rd10;",
        "\tbfind.s64 %r21, %rd10;",
        "\tbfind.shiftamt.s32 %r13, %r8;",
        "\tbfind.shiftamt.u64 %r22, %rd10;",
        "\tbfind.shiftamt.s64 %r23, %rd10;",
        "\tst.relaxed.gpu.global.u64 [%rd30], %rd31;",
        "\tfence.acq_rel.gpu;",
        "\tld.acquire.gpu.global.u64 %rd32, [%rd30];",
        "\tst.release.gpu.global.u32 [%rd33], %r40;",
        "\tld.relaxed.gpu.global.u32 %r41, [%rd33];",
        "\tst.relaxed.gpu.global.v2.u64 [%rd34], {%rd31, %rd35};",
        "\tld.relaxed.gpu.global.v2.u64 {%rd36, %rd37}, [%rd34];",
        "\t// end inline asm",
    )) + "\n"

    def test_scoped_memory_order_forms_are_required(self):
        ptx = self.PTX.replace("\tld.relaxed.gpu.global.v2.u64 {%rd36, %rd37}, [%rd34];\n", "")
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"ld\.relaxed\.gpu\.global\.v2\.u64"])
        ptx = self.PTX.replace("\tfence.acq_rel.gpu;\n", "\tmembar.gl;\n")
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"fence\.acq_rel\.gpu"])

    def test_nvcc_lowering_covers_every_required_form(self):
        self.assertEqual(validate_ptx(self.PTX, REQUIRED_PTX), [])

    def test_shiftamt_form_is_required_separately_from_plain_bfind(self):
        ptx = self.PTX.replace("bfind.shiftamt.u32 \t%r12, %r11;", "bfind.u32 \t%r12, %r11;")
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"bfind\.shiftamt\.u32"])

    def test_plain_bfind_is_not_satisfied_by_the_shiftamt_form(self):
        ptx = self.PTX.replace("\tbfind.u32 %r7, %r8;\n", "")
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"bfind\.u32"])

    def test_missing_activemask_detected(self):
        ptx = self.PTX.replace("\tactivemask.b32 %r10;\n", "")
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"activemask\.b32"])

    def test_missing_shfl_sync_idx_detected(self):
        # A non-sync `shfl.idx` or a `shfl.sync.bfly` must not satisfy the
        # broadcast form BaM's frontier compaction is lowered to.
        ptx = self.PTX.replace("shfl.sync.idx.b32", "shfl.sync.bfly.b32")
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"shfl\.sync\.idx\.b32"])
        ptx = self.PTX.replace("shfl.sync.idx.b32", "shfl.idx.b32")
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"shfl\.sync\.idx\.b32"])

    def test_missing_u64_atomic_add_detected(self):
        ptx = "".join(line + "\n" for line in self.PTX.splitlines() if "atom.global.add.u64" not in line)
        self.assertEqual(validate_ptx(ptx, REQUIRED_PTX), [r"atom\.global\.add\.u64"])

    def test_probe_source_emits_every_required_form_on_the_documented_paths(self):
        # The intrinsics nvcc lowers to the required forms, and the inline PTX
        # for the forms no intrinsic reaches, must stay in the kernel source.
        source = PROBE_SOURCE.read_text()
        for intrinsic in ("__ffs(", "__ffsll(", "__clz(", "__clzll(", "__brev(", "__brevll(",
                          "__popc(", "__popcll(", "__activemask()"):
            self.assertIn(intrinsic, source, intrinsic)
        for form in ("bfind.u32", "bfind.s32", "bfind.u64", "bfind.s64",
                     "bfind.shiftamt.u32", "bfind.shiftamt.s32",
                     "bfind.shiftamt.u64", "bfind.shiftamt.s64"):
            self.assertIn(f'asm("{form} %0, %1;"', source, form)

    def test_probe_uses_the_bam_leader_election_idiom_under_a_divergent_branch(self):
        body = function_body(PROBE_SOURCE.read_text(), "__global__ void leader_election_kernel(")
        self.assertIn("if (lane_active(warp_pattern(warp), lane)) {", body)
        self.assertIn("unsigned mask = __activemask();", body)
        self.assertIn("int leader = __ffs(mask) - 1;", body)
        self.assertLess(body.index("if (lane_active("), body.index("__activemask()"))

    def test_probe_replays_bam_frontier_compaction_under_the_divergent_mask(self):
        # bfs/main.cu kernel_frontier_coalesce_pc: leader-only atomicAdd of
        # popc(mask), 64-bit __shfl_sync broadcast of the returned base under
        # the divergent mask (pos undefined on the other lanes, as in BaM), a
        # 32-bit broadcast, and base + rank slots. The same lane_active()
        # patterns as the leader election keep the masks sparse.
        body = function_body(PROBE_SOURCE.read_text(), "__global__ void frontier_compaction_kernel(")
        self.assertIn("if (lane_active(warp_pattern(warp), lane)) {", body)
        self.assertIn("uint32_t mask = __activemask();", body)
        self.assertIn("uint32_t leader = __ffs(mask) - 1;", body)
        self.assertIn("unsigned long long pos;", body)
        self.assertIn("if (lane == leader) pos = atomicAdd(&results->counter, "
                      "static_cast<unsigned long long>(__popc(mask)));", body)
        self.assertIn("pos = __shfl_sync(mask, pos, leader);", body)
        self.assertIn("__shfl_sync(mask, lane * 100u + 7u, leader)", body)
        self.assertIn("const unsigned rank = __popc(mask & ((1u << lane) - 1u));", body)
        self.assertIn("const unsigned long long slot = pos + rank;", body)
        self.assertLess(body.index("if (lane_active("), body.index("__activemask()"))
        self.assertLess(body.index("atomicAdd("), body.index("__shfl_sync(mask, pos, leader)"))

    def test_compaction_cases_are_required_after_the_leader_cases(self):
        names = list(REQUIRED_CASES)
        self.assertLess(names.index("leader_inactive_lanes_untouched"),
                        names.index("shfl_broadcast_u32_from_leader"))
        for name in ("shfl_broadcast_u32_from_leader", "shfl_broadcast_u64_base_uniform",
                     "compaction_ranks_are_dense", "compaction_slots_are_a_permutation",
                     "compaction_inactive_lanes_untouched"):
            self.assertIn(name, names)
            self.assertIn(f'"{name}"', PROBE_SOURCE.read_text(), name)


class FrontEndShiftamtContracts(unittest.TestCase):
    """Pins the `.shiftamt` modifier through the PTX front end.

    nvcc lowers __ffs(x) to `brev.b32; bfind.shiftamt.u32`. Without a lexer
    rule the token reached the parser as an error, and because ptx.y has no
    error recovery the whole module stopped parsing: every BaM benchmark
    aborted in CUctx_st::add_ptxinfo ('Assertion s != NULL').
    """

    def test_lexer_returns_the_option_token(self):
        self.assertRegex((CUDA_SIM / "ptx.l").read_text(),
                         re.compile(r"^\\\.shiftamt\s+TC;\s+return SHIFTAMT_OPTION;$", re.M))

    def test_parser_declares_and_accepts_the_option(self):
        grammar = (CUDA_SIM / "ptx.y").read_text()
        self.assertRegex(grammar, re.compile(r"^%token\s+SHIFTAMT_OPTION$", re.M))
        self.assertIn("| SHIFTAMT_OPTION { recognizer->add_option(SHIFTAMT_OPTION); }", grammar)

    def test_instruction_records_the_option(self):
        header = (CUDA_SIM / "ptx_ir.h").read_text()
        self.assertIn("bool is_shiftamt() const { return m_shiftamt; }", header)
        self.assertIn("bool m_shiftamt;", header)
        ctor = (CUDA_SIM / "ptx_ir.cc").read_text()
        self.assertIn("m_shiftamt = false;", ctor)
        self.assertIn("case SHIFTAMT_OPTION:\n        m_shiftamt = true;\n        break;", ctor)


class BfindImplContracts(unittest.TestCase):
    """Pins bfind_impl to the PTX ISA semantics and its 64-bit hardening.

    The upstream loop `for (uint32_t i = msb; i >= 0; i--)` never terminated
    on a zero input, and `(1 << i)` was a 32-bit shift for the 64-bit forms.
    """

    def bfind_body(self):
        return function_body(CORE.read_text(), "void bfind_impl(")

    def test_shiftamt_is_applied_only_when_a_bit_was_found(self):
        self.assertIn("if (pI->is_shiftamt() && d != 0xffffffffu) d = static_cast<unsigned>(msb) - d;",
                      self.bfind_body())

    def test_loop_index_is_signed_and_masks_are_64_bit(self):
        body = self.bfind_body()
        self.assertIn("for (int i = msb; i >= 0; --i)", body)
        self.assertIn("(a >> i) & 1ULL", body)
        self.assertNotIn("uint32_t i = msb", body)
        self.assertNotIn("(1 << i)", body)
        self.assertNotIn("(1 << msb)", body)

    def test_negative_signed_inputs_are_complemented_within_their_width(self):
        body = self.bfind_body()
        self.assertIn("if (is_signed && ((a >> msb) & 1ULL)) a = ~a & type_mask;", body)
        self.assertIn("(msb == 31) ? 0xffffffffULL : ~0ULL", body)

    def test_result_is_always_a_u32(self):
        self.assertIn("thread->set_operand_value(dst, ptx_reg_t(d), U32_TYPE, thread, pI);",
                      self.bfind_body())

    def test_brev_b64_uses_64_bit_masks(self):
        body = function_body(CORE.read_text(), "void brev_impl(")
        self.assertIn("data.u64 |= 1ULL << (63 - i)", body)
        self.assertIn("(src1_data.u64 >> i) & 1ULL", body)
        self.assertNotIn("1 << (msb - i)", body)

    def test_generated_instruction_header_regex_does_not_pick_up_comments(self):
        # cuda-sim/CMakeLists.txt builds instructions.h from every line of
        # instructions.cc containing `_impl(`; the new comments must not add
        # bogus prototypes.
        body = self.bfind_body()
        for line in body.splitlines()[1:]:
            self.assertNotIn("_impl(", line, line)


class ShflImplContracts(unittest.TestCase):
    """Pins shfl_impl to the PTX `shfl.sync` destination form and lane mapping.

    nvcc lowers `__shfl_sync(mask, v, lane)` to `shfl.sync.idx.b32 d|p, a, b,
    c, membermask`. The parser records `d|p` as a double destination and the
    generic set_operand_value path writes it in the ptxplus `p|r` order, so d
    received the zero/sign flags of the shuffled value (every broadcast read
    back as 0 or 1) and p the value. The warp-level dispatch also derived the
    executing lane from the number of lanes already executed, which is only
    the lane id while the active lanes are 0..n-1; under a divergent mask the
    result landed in inactive lanes and the active ones read an unwritten
    register (an assertion in get_vector_operand_values for the 64-bit form).
    BaM's bfs frontier kernels (impl_type 7/8/9) therefore stopped after the
    second frontier without any error.
    """

    def shfl_body(self):
        return function_body(CORE.read_text(), "void shfl_impl(")

    def test_executing_lane_is_the_kth_active_lane_not_the_execution_count(self):
        body = self.shfl_body()
        self.assertIn("const unsigned done = warp_info->get_done_threads();", body)
        self.assertIn("if (!inst.active(t)) continue;", body)
        self.assertIn("if (seen++ == done) {", body)
        self.assertIn("thread = core->get_thread_info()[tid + lane];", body)
        self.assertNotIn("int lane = warp_info->get_done_threads();", body)

    def test_register_first_predicate_second_for_the_double_destination(self):
        body = self.shfl_body()
        self.assertIn("if (dst.get_double_operand_type() == -2) {", body)
        self.assertIn("thread->set_reg(dst.vec_symbol(0), data);", body)
        self.assertIn("thread->set_reg(dst.vec_symbol(1), pred_value);", body)
        self.assertLess(body.index("set_reg(dst.vec_symbol(0), data)"),
                        body.index("set_reg(dst.vec_symbol(1), pred_value)"))
        # The plain `d` form still goes through the generic path.
        self.assertIn("} else {\n    thread->set_operand_value(dst, data, i_type, thread, pI);\n  }", body)

    def test_predicate_uses_the_ptxplus_zero_flag_convention(self):
        # setp_impl stores `t == 0`, i.e. 0 means true; p is true when the
        # source lane was in range.
        self.assertIn("pred_value.pred = p ? 0 : 1;", self.shfl_body())

    def test_generated_instruction_header_regex_does_not_pick_up_comments(self):
        for line in self.shfl_body().splitlines()[1:]:
            self.assertNotIn("_impl(", line, line)


class AtomicProbeU64CandidateContract(unittest.TestCase):
    """The u64 candidates must separate unsigned from signed 64-bit min/max."""

    def test_one_u64_candidate_carries_the_top_bit(self):
        source = ATOMIC_PROBE.source.read_text()
        self.assertIn("constexpr unsigned kU64TopBitThread = kThreads / 2;", source)
        body = function_body(source, "__host__ __device__ inline unsigned long long u64_value(")
        self.assertIn("(i == kU64TopBitThread ? 0x80000000ull : 0ull)", body)

    def test_u64_candidate_set_distinguishes_unsigned_from_signed_extrema(self):
        # Python re-implementation of u64_value over the probe's thread count.
        source = ATOMIC_PROBE.source.read_text()
        blocks = int(re.search(r"constexpr unsigned kBlocks = (\d+);", source).group(1))
        per_block = int(re.search(r"constexpr unsigned kThreadsPerBlock = (\d+);", source).group(1))
        threads = blocks * per_block
        top = threads // 2

        def u64_value(i):
            hi = (0x80000000 if i == top else 0) | (1000 + i)
            return (hi << 32) | (0xffffffff - i)

        def as_signed(v):
            return v - (1 << 64) if v >> 63 else v

        values = [u64_value(i) for i in range(threads)]
        self.assertNotEqual(max(values), max(values, key=as_signed))
        self.assertNotEqual(min(values), min(values, key=as_signed))
        self.assertEqual(max(values), u64_value(top))


if __name__ == "__main__":
    unittest.main()
