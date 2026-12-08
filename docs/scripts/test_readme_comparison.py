"""Arithmetic and evidence selection for the README calibration chain (A100 emulator, 108-SM simulator)."""
import math
import unittest

from render_readme_comparison import GROUPS, build_snapshot, figure, plt, relative_mse


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_snapshot()

    def test_normalization_and_equal_case_weights(self):
        pairs = [(2, 3), (100, 50)]
        self.assertEqual(relative_mse(pairs), .25)
        self.assertEqual(relative_mse([(2000, 3000), (100, 50)]), .25)
        self.assertNotEqual(relative_mse(pairs), math.sqrt(.25))
        self.assertEqual(relative_mse([(2, 2)]), 0)
        for pairs in ([], [(0, 1)], [(1, float('nan'))], [(1, -1)]):
            with self.assertRaises(ValueError):
                relative_mse(pairs)

    def test_emulator_against_artifact_uses_one_configuration(self):
        section = self.data['emulator_vs_artifact']
        rows = section['rows']
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({r['emulator_row'] for r in rows}), 8)
        self.assertEqual(rows[0]['artifact'], 53459.9)
        # Pattern times come from the log's IOs / IOPS, not a printed elapsed time.
        self.assertAlmostEqual(rows[5]['artifact'], 67108864 / 797566000.672973 * 1e6)
        for key in ('emulator', 'emulator_artifact_bam'):
            for group, expected in (('SSD rate', 6), ('SSD latency', 2), ('GPU hit path', 2), ('All cases', 10)):
                selected = [r for r in rows if group == 'All cases' or r['bound'] == group]
                self.assertEqual(section['relative_mse'][key][group]['n'], expected)
                self.assertEqual(section['relative_mse'][key][group]['relative_mse'],
                                 relative_mse([(r['artifact'], r[key]) for r in selected]))
        # Nine runs a row (three sessions, the emulator of 2026-10-11): the A100 runs the artifact's BaM within
        # 1.5 % relative MSE, the repository's copy within 3 % (its warm pattern pass, 1.48, moves day to day).
        for r in rows:
            self.assertEqual((r['emulator_runs'], r['emulator_artifact_bam_runs']), (9, 9))
        self.assertLess(section['relative_mse']['emulator_artifact_bam']['All cases']['relative_mse'], .015)
        self.assertLess(section['relative_mse']['emulator']['All cases']['relative_mse'], .03)

    def test_simulator_against_emulator_groups(self):
        section = self.data['simulator_vs_emulator']
        points = section['points']
        self.assertEqual(set(section['groups']), set(GROUPS))
        counts = {g: s['n'] for g, s in section['groups'].items()}
        self.assertEqual(counts, {"Frameworks, direct": 47, "Frameworks, BaM device code": 47,
                                  "Raw queues, BaM device code": 4})
        self.assertEqual(len(points), 98)
        self.assertEqual(len({(p['group'], p['row']) for p in points}), 98)
        own = section['groups']["Frameworks, BaM device code"]
        # Without the stock launch latency (docs/validation/launch_latency_20261026.md) BaM's device code runs
        # 12 % under the A100's kernel time; m13's runs (0.928, .039196) carried 5,000 cycles a kernel. With the
        # atomic units refitted per operation (docs/validation/atomic_units_20261103.md; .878051, .042334 before)
        # .877970, .043285; on the A100 store path and stack lines (docs/validation/storepath_20261130.md):
        self.assertAlmostEqual(own['median_ratio'], .874751, places=5)
        self.assertAlmostEqual(own['relative_mse'], .044551, places=5)
        # A group name alone does not establish execution provenance: suite rows
        # in this source use the abstract model and must never enter this figure.
        self.assertFalse(any(p['group'].startswith('BaM programs') for p in points))
        for group, stats in section['groups'].items():
            selected = [p for p in points if p['group'] == group]
            self.assertEqual(stats['n'], len(selected))
            self.assertEqual(stats['relative_mse'],
                             relative_mse([(p['emulator_us'], p['simulator_us']) for p in selected]))

    def test_left_panel_plots_every_selected_benchmark_pair(self):
        # Keeping points in the JSON is insufficient: every group must actually be drawn.
        fig = figure(self.data)
        try:
            left = fig.axes[0]
            self.assertEqual((left.get_xscale(), left.get_yscale()), ('log', 'log'))
            self.assertEqual(len(left.collections), len(GROUPS))
            points = self.data['simulator_vs_emulator']['points']
            for group, artist in zip(GROUPS, left.collections):
                expected = [(p['emulator_us'], p['simulator_us']) for p in points if p['group'] == group]
                self.assertEqual([tuple(p) for p in artist.get_offsets()], expected)
        finally:
            plt.close(fig)

    def test_final_components_preserve_measured_ratios(self):
        rows = self.data['components']
        self.assertGreaterEqual(len(rows), 15)
        for r in rows:
            self.assertGreater(r['ratio'], 0)
            self.assertNotIn('before', r)
            self.assertNotIn('sim_before', r)
            if 'a100' in r:
                self.assertAlmostEqual(r['ratio'], r['simulator'] / r['a100'])
        self.assertTrue(any('cached hit' in r['label'] and r['ratio'] < .9 for r in rows))


if __name__ == '__main__':
    unittest.main()
