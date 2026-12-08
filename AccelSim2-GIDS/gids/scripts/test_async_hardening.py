import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import signal
import run_async_hardening_validation as hardening
import run_async_stage1_campaign as campaign
import run_bam_benchmark as bam


class Hardening(unittest.TestCase):
    def fixture(self, name):
        expected=dict(leaks=0,reaped=0,cancelled=0,conflicts=0,invalid=0,live=0,pending=0,busy=1)
        expected.update(hardening.CASES[name]); n=expected['submitted']
        expected.update(completed=n,dma_issued_bytes=n*512,dma_completed_bytes=n*512)
        row={k:'0' for k in (*hardening.native.ZERO_FIELDS,'exit_code','timed_out','max_cycle_hit',
                            'gids_completion_drain_limit_hit','summary_recovered_from_logs')}
        row['status']='OK'
        row.update(tot_sim_cycles='123',final_sim_stats_present='1',backend_runtime_stats_present='1',gids_runtime_stats_present='1')
        text='GIDS async API: '+' '.join(f'{k}={v}' for k,v in expected.items())+'\n'
        text+='async_probe mode=2 work=0 errors=0 independent=0\n'
        for phase in ('prepare','dma','admission','device','cq','ready','total'):
            text+='GIDS async histogram: phase='+phase+' bins_log2='+','.join(map(str,[n]+[0]*63))+'\n'
        return row,text

    def test_expected_leak_is_negative_fixture_not_performance_success(self):
        row,text=self.fixture('leak')
        r=hardening.validate(row,text,'leak')
        self.assertEqual(r['status'],'PASS'); self.assertTrue(r['negative_fixture'])
        self.assertTrue(bam.validate_async_completion(text,512))

    def test_phase_histogram_and_terminal_conservation(self):
        for name in hardening.CASES:
            row,text=self.fixture(name)
            self.assertEqual(hardening.validate(row,text,name)['status'],'PASS')
            for bad in (text.replace('live=0','live=1'),text.replace('pending=0','pending=1'),
                        text.replace('bins_log2=','missing='),text.replace('errors=0','errors=1')):
                self.assertEqual(hardening.validate(row,bad,name)['status'],'FAIL')

    def test_campaign_shape_and_product_separation(self):
        rows=campaign.async_rows(Path('/tmp/unexecuted'))
        self.assertEqual(len(rows),72)
        self.assertEqual(len(campaign.async_rows(Path('/tmp/unexecuted'),True)),24)
        self.assertEqual(len({r['id'] for r in rows}),72)
        for row in rows:
            self.assertEqual(row['producers'],262144)
            self.assertEqual(row['qp'] % row['ssds'],0)
            if row['product']=='bam_samsung_4kb_read': self.assertIn(row['ssds'],(1,2))
            command=campaign.async_command(row)
            self.assertEqual(command[command.index('--timeout')+1],'0')
            self.assertIn('GIDS_STORAGE_DEVICE_MODEL=per_device',command)
            self.assertIn('GIDS_PROGRESS_DETAIL_EVERY=60',command)
            self.assertNotIn('GIDS_PROGRESS_DETAIL_EVERY=0',command)
            self.assertEqual(command[command.index('-k')+1],str(row['ssds']))

    def test_nested_pilot_restores_signal_handlers(self):
        previous={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
        def nested(*args):
            for sig in previous: signal.signal(sig,lambda *_:None)
            return 0
        with patch.object(campaign.remediation,'run',side_effect=nested):
            self.assertEqual(campaign.run_integrated_pilot(Path('/tmp/not-executed'),64),0)
        self.assertEqual({sig:signal.getsignal(sig) for sig in previous},previous)

    def test_quantiles_are_bounds_not_fabricated_exact_latencies(self):
        bins=[0]*64; bins[0]=1; bins[10]=99
        self.assertEqual(campaign.quantile_bounds(bins,0.99),[1024,2047])
        self.assertEqual(campaign.quantile_bounds(bins,0.01),[0,1])
        self.assertIsNone(campaign.quantile_bounds([0]*64,0.5))


if __name__=='__main__': unittest.main()
