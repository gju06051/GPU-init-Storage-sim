import unittest

from run_stage1_cudart_api_probe import CUDART_API_PROBE
from run_stage1_ptx_atomic_probe import (ATOMIC_PROBE, CORE, REQUIRED_CASES, REQUIRED_PTX,
                                         validate_output, validate_ptx)


def probe_stdout(spec):
    return ("".join(f"{spec.marker}_CASE name={name} status=PASS expected=1 actual=1\n"
                    for name in spec.required_cases) +
            f"{spec.marker} PASS cases={len(spec.required_cases)} failures=0\n" +
            "GPGPU-Sim: *** exit detected ***\n")


class AtomicProbeValidationTests(unittest.TestCase):
    def valid(self):
        return probe_stdout(ATOMIC_PROBE)

    def test_complete_regression_passes(self):
        cases, errors = validate_output(self.valid())
        self.assertEqual(len(cases), len(REQUIRED_CASES))
        self.assertEqual(errors, [])

    def test_red_value_failure_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "name=red_min_u64_value status=PASS", "name=red_min_u64_value status=FAIL"))[1])

    def test_missing_u64_atom_case_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "GIDS_PTX_ATOMIC_PROBE_CASE name=atom_min_u64_returned status=PASS expected=1 actual=1\n", ""))[1])

    def test_duplicate_case_rejected(self):
        self.assertTrue(validate_output(self.valid() +
            "GIDS_PTX_ATOMIC_PROBE_CASE name=red_add_f32_value status=PASS expected=1 actual=1\n")[1])

    def test_final_fail_marker_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            f"GIDS_PTX_ATOMIC_PROBE PASS cases={len(REQUIRED_CASES)} failures=0",
            f"GIDS_PTX_ATOMIC_PROBE FAIL cases={len(REQUIRED_CASES)} failures=1"))[1])

    def test_timeout_without_exit_rejected(self):
        self.assertTrue(validate_output(self.valid().replace("GPGPU-Sim: *** exit detected ***\n", ""))[1])

    def test_duplicate_final_marker_rejected(self):
        self.assertTrue(validate_output(self.valid() +
            f"GIDS_PTX_ATOMIC_PROBE PASS cases={len(REQUIRED_CASES)} failures=0\n")[1])


class CudartApiProbeValidationTests(unittest.TestCase):
    def valid(self):
        return probe_stdout(CUDART_API_PROBE)

    def test_complete_regression_passes(self):
        cases, errors = validate_output(self.valid(), CUDART_API_PROBE)
        self.assertEqual(len(cases), len(CUDART_API_PROBE.required_cases))
        self.assertEqual(errors, [])

    def test_atomic_output_does_not_satisfy_cudart_spec(self):
        self.assertTrue(validate_output(probe_stdout(ATOMIC_PROBE), CUDART_API_PROBE)[1])

    def test_aliasing_snapshot_failure_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "name=kernel_reads_registered_snapshot status=PASS",
            "name=kernel_reads_registered_snapshot status=FAIL"), CUDART_API_PROBE)[1])

    def test_missing_unregister_case_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "GIDS_CUDART_API_PROBE_CASE name=host_unregister_twice_rejected status=PASS expected=1 actual=1\n",
            ""), CUDART_API_PROBE)[1])

    def test_case_names_are_unique_within_each_spec(self):
        for spec in (ATOMIC_PROBE, CUDART_API_PROBE):
            self.assertEqual(len(set(spec.required_cases)), len(spec.required_cases), spec.name)


class AtomicProbePtxTests(unittest.TestCase):
    PTX = "\n".join((
        "\tatom.global.min.u64 \t%rd12, [%rd4], %rd7;",
        "\tatom.global.max.u64 \t%rd16, [%rd15], %rd7;",
        "\tred.global.min.u64 \t[%rd17], %rd7;",
        "\tred.global.max.u64 \t[%rd19], %rd7;",
        "\tatom.global.min.s64 \t%rd22, [%rd21], %rd11;",
        "\tred.global.max.s64 \t[%rd23], %rd11;",
        "\tred.global.add.f32 \t[%rd25], 0f3E800000;",
        "\tred.global.min.u32 \t[%rd26], %r8;",
        "\tred.global.max.u32 \t[%rd27], %r8;",
        "\tred.global.add.u32 \t[%rd28], 1;",
        "\tatom.global.add.u32 \t%r12, [%rd29], 1;",
    )) + "\n"

    def test_nvcc_lowering_covers_every_required_form(self):
        self.assertEqual(validate_ptx(self.PTX), [])

    def test_missing_result_less_form_detected(self):
        ptx = self.PTX.replace("red.global.min.u64", "atom.global.min.u64")
        self.assertEqual(validate_ptx(ptx), [r"red\.global\.min\.u64"])

    def test_type_suffix_must_match_exactly(self):
        # `.u64` must not satisfy a `.u32` requirement or vice versa.
        ptx = self.PTX.replace("red.global.min.u32", "red.global.min.u64")
        self.assertIn(r"red\.global\.min\.u32", validate_ptx(ptx))

    def test_form_inside_comment_or_operand_not_counted(self):
        ptx = "// red.global.add.f32 appears only in a comment\n"
        self.assertEqual(set(validate_ptx(ptx)), set(REQUIRED_PTX))

    def test_spec_without_required_ptx_skips_inspection(self):
        self.assertEqual(CUDART_API_PROBE.required_ptx, ())
        self.assertEqual(validate_ptx("", CUDART_API_PROBE.required_ptx), [])


class FunctionalModelSourceContracts(unittest.TestCase):
    """Pins simulator fixes the probe depends on but does not name in a case.

    nvcc lowers the probe's u64 candidate `(hi << 32) | lo` to
    `bfi.b64 d, hi, lo, 32, 32`; the upstream bfi_impl used 32-bit masks for
    every type, so the host's shift-count masking (1 << 32 == 1) reduced the
    insert to `hi` and every .u64 min/max case failed with actual == hi.
    """

    def bfi_body(self):
        source = CORE.read_text()
        start = source.index("void bfi_impl(")
        end = source.index("void bfind_impl(", start)
        return source[start:end]

    def test_bfi_uses_64_bit_masks(self):
        body = self.bfi_body()
        self.assertIn("1ULL << (pos + i)", body)
        self.assertIn("data.u64 &= ~bit;", body)
        self.assertIn("(src1_data.u64 >> i) & 1ULL", body)

    def test_bfi_has_no_32_bit_shift_of_the_insert_position(self):
        body = self.bfi_body()
        self.assertNotIn("(0x00000001) << (pos + i)", body)
        self.assertNotIn("data.u32 =", body)

    # `trap` (nvcc's lowering of __trap(), which the bam_compat shim uses for
    # its bounds and read-only guards) has no scalar type; the pre-decode
    # classifiers called get_type() on it and asserted at the first kernel
    # launch of every BaM benchmark, before any instruction executed.
    def classifier_body(self, name):
        source = (CORE.parent / "cuda-sim.cc").read_text()
        start = source.index(f"void ptx_instruction::{name}()")
        end = source.index("\n}\n", start)
        return source[start:end]

    def test_trap_is_typeless_for_both_pre_decode_classifiers(self):
        self.assertIn("(m_opcode == TRAP_OP)", self.classifier_body("set_fp_or_int_archop"))
        self.assertIn("(m_opcode != TRAP_OP)", self.classifier_body("set_mul_div_or_other_archop"))

    def test_trap_aborts_loudly_when_executed(self):
        source = CORE.read_text()
        start = source.index("void trap_impl(")
        body = source[start:source.index("\n}\n", start)]
        self.assertNotIn("inst_not_implemented", body)
        self.assertIn("trap executed at %s:%u", body)
        self.assertIn("abort();", body)


if __name__ == "__main__":
    unittest.main()
