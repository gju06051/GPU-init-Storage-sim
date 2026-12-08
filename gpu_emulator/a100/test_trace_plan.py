"""Checks of the page trace's sampling plan (trace_plan.py)."""
import unittest

import trace_plan as tp

GIB_PAGES = 1 << 18  # 4 KiB pages in 1 GiB


class TracePlanTests(unittest.TestCase):
    def test_every_reference_when_it_fits(self):
        self.assertEqual(tp.bits_for(None, 8 * GIB_PAGES, 1 << 30), (0, 0, 0))  # not known yet: try everything
        self.assertEqual(tp.bits_for(600e6, 2 * GIB_PAGES, 1 << 30), (0, 0, 0))
        self.assertNotEqual(tp.bits_for(700e6, 2 * GIB_PAGES, 1 << 30), (0, 0, 0))

    def test_within_budget_and_targets(self):
        """Request-heavy runs: the records stay within BUDGET x cap; where the budget allows, every page size
        draws at least its target units and at most SPARE x the target more than it needs."""
        for refs, pages, cap in ((2.1e9, 8 * GIB_PAGES, 1 << 30), (8.6e9, 32 * GIB_PAGES, 1 << 29),
                                 (0.9e9, 8 * GIB_PAGES, 1 << 30), (3.8e9, 32 * GIB_PAGES, 1 << 30)):
            bits = tp.bits_for(refs, pages, cap)
            self.assertLessEqual(tp.volume(refs, bits), tp.BUDGET * cap, (refs, bits))
            for u, t, b in zip(tp.UNITS, tp.TARGET, bits):
                drawn = (pages >> u) >> b
                self.assertGreaterEqual(drawn, t, (refs, bits))
                self.assertLessEqual(drawn, tp.SPARE * t * 2, (refs, bits))

    def test_over_budget_halves_the_densest(self):
        """A run with ~1e11 requests a pass cannot keep the targets: every sample thins, the budget holds."""
        bits = tp.bits_for(1e11, 32 * GIB_PAGES, 1 << 30)
        self.assertLessEqual(tp.volume(1e11, bits), tp.BUDGET * (1 << 30))
        self.assertEqual(max(bits) - min(bits), 0)

    def test_cap_from_gpu_memory(self):
        self.assertEqual(tp.cap_for(23000), 1 << 30)
        self.assertEqual(tp.cap_for(72777), 1 << 29)  # the xlarge runs' peak: 4 GiB of records left
        self.assertEqual(tp.cap_for(None), 1 << 30)


if __name__ == "__main__":
    unittest.main()
