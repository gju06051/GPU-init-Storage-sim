import unittest
import run_async_api_validation as async_test


class AsyncEvidenceTests(unittest.TestCase):
    def fixture(self):
        summary = dict(status='OK', tot_sim_cycles='100', backend_enabled_partitions='1',
                       gids_total_shader_completion_tokens='0')
        for key in (*async_test.native.ZERO_FIELDS, 'exit_code', 'timed_out', 'max_cycle_hit',
                    'gids_completion_drain_limit_hit', 'summary_recovered_from_logs'):
            summary[key] = '0'
        for key in ('final_sim_stats_present', 'backend_runtime_stats_present', 'gids_runtime_stats_present'):
            summary[key] = '1'
        text = ('GIDS async API: submitted=1 completed=1 consumed=1 live=0 pending=0 '
                'invalid=1 leaks=0 reaped=0 cancelled=0 conflicts=0 dma_issued_bytes=512 dma_completed_bytes=512 pending_polls=1\n'
                'async_probe mode=1 work=0 errors=0 independent=0\n'
                'gids_native_sidecar[0]_async_completion_tokens = 1\n'
                'gids_native_sidecar[0]_traffic_ssd_dma_completed_bytes = 512\n')
        return summary, text

    def test_accept_complete_fixture(self):
        row, text = self.fixture()
        self.assertEqual(async_test.validate(row, text, 1, 1)['status'], 'PASS')

    def test_reject_missing_duplicate_corrupt_or_proxy_evidence(self):
        row, text = self.fixture()
        for bad in ('', text + text, text.replace('consumed=1', 'consumed=0'),
                    text.replace('pending=0', 'pending=1'), text.replace('errors=0', 'errors=1'),
                    text.replace('independent=0', 'independent=7'),
                    text.replace('dma_completed_bytes=512', 'dma_completed_bytes=256'),
                    text.replace('_traffic_ssd_dma_completed_bytes = 512', '_traffic_ssd_dma_completed_bytes = 1024')):
            with self.subTest(text=bad):
                self.assertEqual(async_test.validate(row, bad, 1, 1)['status'], 'FAIL')
        row['gids_total_shader_completion_tokens'] = '1'
        self.assertEqual(async_test.validate(row, text, 1, 1)['status'], 'FAIL')


if __name__ == '__main__':
    unittest.main()
