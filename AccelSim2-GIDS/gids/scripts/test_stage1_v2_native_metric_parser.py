#!/usr/bin/env python3
"""Scalar parsing tests; these are not simulator or hardware validation."""
import unittest

from stage1_v2_native_metric_parser import METRICS, parse_native_scalars


class NativeScalarTests(unittest.TestCase):
    def test_catalog_has_exact_unique_keys_and_definitions(self):
        self.assertEqual(len(METRICS), 9)
        self.assertEqual(len({metric["id"] for metric in METRICS}), len(METRICS))
        self.assertEqual(len({metric["key"] for metric in METRICS}), len(METRICS))
        for metric in METRICS:
            self.assertTrue(metric["definition"])
            self.assertTrue(metric["population"])
            self.assertEqual(metric["window"], "kernel")
            self.assertIn(metric["role"], {"hardware_candidate", "mechanism"})

    def test_native_source_labels_and_units(self):
        text = """gpu_occupancy = 12.3355%
gpgpu_n_tot_w_icount = 704
gpgpu_n_tot_thrd_icount = 22528
\tL1D_total_cache_accesses = 96
\tL1D_total_cache_misses = 96
\tL1D_total_cache_pending_hits = 0
\tL1D_total_cache_reservation_fails = 19
Req_Network_injected_packets_num = 352
Reply_Network_injected_packets_num = 352
"""
        values = parse_native_scalars(text)
        self.assertEqual(set(values), {metric["key"] for metric in METRICS})
        self.assertEqual(values["gpu_occupancy"], 12.3355)
        self.assertEqual(values["gpgpu_n_tot_w_icount"], 704)
        self.assertEqual(values["gpgpu_n_tot_thrd_icount"], 22528)
        self.assertEqual(values["L1D_total_cache_pending_hits"], 0)
        self.assertEqual(values["Req_Network_injected_packets_num"], 352)

    def test_missing_is_not_observed_zero(self):
        self.assertEqual(parse_native_scalars(""), {})
        self.assertEqual(parse_native_scalars("L1D_total_cache_pending_hits = 0\n"),
                         {"L1D_total_cache_pending_hits": 0})

    def test_each_duplicate_key_is_ambiguous_even_when_identical(self):
        for metric in METRICS:
            with self.subTest(key=metric["key"]):
                value = "0%" if metric["unit"] == "percent" else "0"
                line = metric["key"] + " = " + value + "\n"
                with self.assertRaisesRegex(ValueError, "duplicate_native_scalar"):
                    parse_native_scalars(line + line)

    def test_nonfinite_negative_fractional_and_wrong_unit_counts_rejected(self):
        for value in ("nan", "inf", "-1", "1.0", "1e3", "1 packets", "1%", "", "1 2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_native_scalars("Req_Network_injected_packets_num = " + value)

    def test_percent_requires_percent_not_implicit_fraction(self):
        for value in ("0.5", "nan%", "inf%", "-1%", "100.001%", "50 percent", "50%%", "1e999%"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_native_scalars("gpu_occupancy = " + value)
        self.assertEqual(parse_native_scalars("gpu_occupancy = 100 %")["gpu_occupancy"], 100.0)

    def test_large_integer_is_not_rounded_through_float(self):
        value = (1 << 64) - 1
        self.assertEqual(parse_native_scalars("gpgpu_n_tot_w_icount = " + str(value)),
                         {"gpgpu_n_tot_w_icount": value})

    def test_unrelated_config_and_legacy_counters_do_not_alias(self):
        text = """-gpgpu_occupancy_sm_number 80
gpu_tot_occupancy = 20.0%
icnt_total_pkts_simt_to_mem=96
L1D_cache_total_accesses = 123
Req_Network_injected_packets_per_cycle = 0.5
n_ref_event=99509539930400
"""
        self.assertEqual(parse_native_scalars(text), {})

    def test_text_type_is_explicit(self):
        with self.assertRaises(TypeError):
            parse_native_scalars(b"gpu_occupancy = 1%")


if __name__ == "__main__":
    unittest.main()
