import unittest

from run_stage1_ptx_address_width import REQUIRED_CASES, validate_output


class AddressWidthValidationTests(unittest.TestCase):
    def valid(self):
        return ("PTX_ADDRESS_WIDTH_LAYOUT low_input=0xc0000000 low_output=0xc0000200 "
                "high_input=0x100000000 high_output=0x100000200 padding_bytes=1073740800\n" +
                "".join(f"PTX_ADDRESS_WIDTH_CASE name={name} status=PASS\n" for name in REQUIRED_CASES) +
                "PTX_ADDRESS_WIDTH_RESULT status=PASS cases=8 failures=0\n" +
                "GPGPU-Sim: *** exit detected ***\n")

    def test_complete_value_regression_passes(self):
        cases, errors = validate_output(self.valid())
        self.assertEqual(len(cases), 8)
        self.assertEqual(errors, [])

    def test_high_address_failure_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "name=high_scalar32 status=PASS", "name=high_scalar32 status=FAIL"))[1])

    def test_missing_32_bit_compatibility_case_rejected(self):
        self.assertTrue(validate_output(self.valid().replace(
            "PTX_ADDRESS_WIDTH_CASE name=low_address32 status=PASS\n", ""))[1])

    def test_duplicate_case_rejected(self):
        self.assertTrue(validate_output(self.valid() +
            "PTX_ADDRESS_WIDTH_CASE name=high_scalar32 status=PASS\n")[1])

    def test_low_only_layout_rejected(self):
        self.assertTrue(validate_output(self.valid().replace("high_input=0x100000000", "high_input=0xc0001000"))[1])

    def test_timeout_without_exit_rejected(self):
        self.assertTrue(validate_output(self.valid().replace("GPGPU-Sim: *** exit detected ***\n", ""))[1])

    def test_duplicate_final_marker_rejected(self):
        self.assertTrue(validate_output(self.valid() +
            "PTX_ADDRESS_WIDTH_RESULT status=PASS cases=8 failures=0\n")[1])


if __name__ == "__main__":
    unittest.main()
