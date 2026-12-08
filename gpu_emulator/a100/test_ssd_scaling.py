"""Checks for rate rounding, fixed latency, and preserving independent timed passes."""
import unittest

from analyze_ssd_scaling import check_service, timed_phases
from run_ssd_scaling import envelope


class ScalingTests(unittest.TestCase):
    def test_optane_rounding_is_reported_not_hidden(self):
        for factor, byte in ((1, 163), (2, 82), (4, 41), (8, 20)):
            e = envelope("optane", factor)
            self.assertEqual(e["ps_per_byte"], byte)
            self.assertEqual(e["latency_ns"], 11000)
            self.assertEqual(e["miops_option"], 5.1 * factor)
            self.assertEqual(e["actual_bandwidth_factor"], 163 / byte)
        self.assertEqual(envelope("optane", 8)["actual_bandwidth_factor"], 8.15)

    def test_samsung_keeps_its_own_profile(self):
        for factor, byte in ((1, 305), (2, 153), (4, 76), (8, 38)):
            e = envelope("samsung980", factor)
            self.assertEqual(e["ps_per_byte"], byte)
            self.assertEqual(e["latency_ns"], 324000)
            self.assertAlmostEqual(e["miops_option"], 0.8 * factor)

    def test_service_check_rejects_accidental_latency_change(self):
        e = envelope("optane", 4)
        actual = dict(e, latency_ns=1100)
        with self.assertRaisesRegex(ValueError, "latency_ns"):
            check_service(actual, e)

    def test_write_path_must_inherit_the_scaled_read_envelope(self):
        e = envelope("optane", 8)
        actual = dict(e, **{"write_" + k: e[k] for k in ("latency_ns", "ps_per_cmd", "ps_per_byte")})
        check_service(actual, e)
        actual["write_ps_per_byte"] = 163
        with self.assertRaisesRegex(ValueError, "write service"):
            check_service(actual, e)

    def test_cache_cold_and_warm_remain_separate(self):
        record = {"name": "cache", "metrics": {"runs": [{"itr": 0, "us": 1000}, {"itr": 1, "us": 10}]}}
        self.assertEqual(timed_phases(record), {"itr0": 1, "itr1": 0.01})

    def test_graph_runs_and_microseconds_keep_units(self):
        record = {"name": "graph", "metrics": {"runs": [{"run": 0, "ms": 2}, {"run": 1, "ms": 3}]}}
        self.assertEqual(timed_phases(record), {"run0": 2, "run1": 3})
        record["metrics"]["runs"] = [{"elapsed_us": 250}]
        self.assertEqual(timed_phases(record), {"run0": 0.25})


if __name__ == "__main__":
    unittest.main()
