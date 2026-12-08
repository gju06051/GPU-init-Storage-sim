"""Fail-closed result gates and native handoff contracts, not timing evidence."""
from pathlib import Path
import unittest

import run_native_writeback_validation as gate
from test_stage1_v2_native_validation import fixture


class ResultGate(unittest.TestCase):
    def setUp(self):
        self.summary, text = fixture()
        self.summary.update(backend_enabled_partitions='1',
                            gids_total_storage_writeback_requests='3',
                            gids_total_storage_writeback_completions='3')
        counters = dict(dirty_l2_writeback_requests=3, dirty_l2_writeback_completions=3,
                        dirty_l2_writeback_bytes=96, dirty_l2_writeback_completed_bytes=96,
                        dirty_l2_writeback_pending=0, dirty_l2_writeback_wait_cycles=600,
                        dirty_writeback_l2_drops=0)
        snapshot = text + ''.join(f'gids_native_sidecar[0]_{k} = {v}\n' for k, v in counters.items())
        self.text = snapshot * 3 + 'writeback_probe sectors=1 pages=3 flush_scheduled=1 errors=0\n'

    def verdict(self, text=None):
        return gate.validate(self.summary, self.text if text is None else text, 1, 4096)

    def test_complete(self):
        self.assertEqual(self.verdict()['status'], 'PASS')

    def test_missing_counter(self):
        self.assertEqual(self.verdict(self.text.replace('gids_native_sidecar[0]_dirty_l2_writeback_bytes = 96\n', ''))['status'], 'FAIL')

    def test_pending_and_dropped_and_wrong_bytes(self):
        for key, old, new in [('pending', '0', '1'), ('completed_bytes', '96', '32'),
                              ('requests', '3', '6'), ('wait_cycles', '600', '0')]:
            with self.subTest(key=key):
                text = self.text.replace(f'dirty_l2_writeback_{key} = {old}', f'dirty_l2_writeback_{key} = {new}')
                self.assertEqual(self.verdict(text)['status'], 'FAIL')
        self.assertEqual(self.verdict(self.text.replace('dirty_writeback_l2_drops = 0', 'dirty_writeback_l2_drops = 1'))['status'], 'FAIL')

    def test_no_fallback_to_prior_snapshot(self):
        self.assertEqual(self.verdict(self.text + 'gids_native_sidecar[0]_traffic_accounting_version = 2\n')['status'], 'FAIL')

    def test_functional_failure(self):
        self.assertEqual(self.verdict(self.text.replace('errors=0', 'errors=1'))['status'], 'FAIL')

    def test_missing_partition(self):
        self.summary['backend_enabled_partitions'] = '2'
        self.assertEqual(self.verdict()['status'], 'FAIL')

    def test_truncated_run(self):
        self.summary['timed_out'] = '1'
        self.assertEqual(self.verdict()['status'], 'FAIL')


class NativeHandoff(unittest.TestCase):
    def test_native_queue_and_completion_not_tag_drop(self):
        core = Path(__file__).resolve().parents[2] / 'gpu-simulator/gpgpu-sim/src/gpgpu-sim'
        l2 = (core / 'l2cache.cc').read_text()
        body = l2[l2.index('mem_fetch *l2_cache::gids_writeback_line'):l2.index('void l2_cache::cycle')]
        for token in ('gids_line_has_mshr(addr)', 'gids_writeback_info(addr, dirty)',
                      'data_port_free()', 'miss_queue_full(0)', 'L2_WRBK_ACC',
                      'dirty.m_byte_mask', 'dirty.m_sector_mask', 'dirty.m_modified_size',
                      'send_write_request(wb', 'use_data_port(wb, HIT, events)'):
            self.assertIn(token, body)
        self.assertLess(body.index('send_write_request(wb'), body.rindex('invalidate_addr(addr)'))
        self.assertIn('m_gids_pending_l2_writeback_lines.count(line)', l2)
        self.assertIn('m_L2cache->gids_queued_writeback(addr)', l2)
        self.assertIn('account_native_l2_writeback(mf->get_data_size(), true)', l2)


if __name__ == '__main__':
    unittest.main()
