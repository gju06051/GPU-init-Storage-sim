import tempfile
import unittest
from pathlib import Path
import prepare_stage1_out_of_core as planner


class OutOfCorePlanTests(unittest.TestCase):
    def test_work_not_just_address_reservation_exceeds_fixed_cache(self):
        for size in (512,4096):
            for ratio in (2,4):
                g=planner.geometry(size,ratio)
                self.assertEqual(g['cache_bytes'],1<<30)
                self.assertEqual(g['producers'],262144)
                self.assertEqual(g['requests_per_pass']*size,ratio*g['cache_bytes'])
                self.assertEqual(g['total_requests'],g['requests_per_pass']*2)

    def test_preparation_never_claims_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'plan'
            plan=planner.prepare(out)
            self.assertEqual(plan['status'],'PREPARED_NOT_LAUNCHED')
            self.assertEqual(len(plan['rows']),8)
            for row in plan['rows']:
                for name in ('GIDS_SCADA_THREADS','GIDS_SCADA_READS_PER_THREAD','GIDS_SCADA_PASSES'):
                    self.assertEqual(sum(t.startswith(name+'=') for t in row['command']),1)
                self.assertIn('positive_evictions',row['required_gates'])


if __name__=='__main__': unittest.main()
