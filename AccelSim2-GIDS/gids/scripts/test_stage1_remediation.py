"""Plan/negative-evidence tests; integrated execution is separate."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_stage1_remediation as remediation


class RemediationTests(unittest.TestCase):
    def test_gate_pair_preserves_traffic_and_geometry(self):
        flags = remediation.VARIANTS['gate_off'][1]
        self.assertEqual(flags, {'GIDS_METADATA_ATOMIC_SERIALIZATION':'0'})
        self.assertEqual(remediation.CONTRACT['GIDS_METADATA_ATOMIC_TRAFFIC'],'read_write')

    def test_single_is_not_legacy(self):
        self.assertEqual(remediation.VARIANTS['single'][1]['GIDS_METADATA_ATOMIC_TRAFFIC'],'single')

    def test_raw_summary_without_runner_command_uses_recorded_argv(self):
        left={'review_id':'a','feature':'legacy','summary':{'sim_cycles':'100'},
              'command':['/usr/bin/time','-f','format','-o','time.txt','python','runner.py',
                         '--extra-env','GIDS_METADATA_ATOMIC_TRAFFIC=legacy'],
              'counters':{'gids_native_sidecar[0]_metadata_atomic_traffic':'legacy'}}
        right=copy.deepcopy(left); right.update(review_id='b',feature='read_write')
        right['command'][-1]='GIDS_METADATA_ATOMIC_TRAFFIC=read_write'
        right['counters']['gids_native_sidecar[0]_metadata_atomic_traffic']='read_write'
        self.assertTrue(remediation.compare_pair(left,right,True)['equal'])

    def test_invalid_reuse_disposition_rejected(self):
        with self.assertRaisesRegex(ValueError,'reuse disposition'):
            remediation.validate_reuse({'review_id':'x'}, {'status':'FAIL','runner_exit':0,'review_id':'x'})

    def test_reuse_rejects_changed_external_config_environment_and_binary(self):
        old=dict(source_files=[],binary_files=[],inherited_environment={},
                 config_files=[dict(path='/shared/gpu.config',sha256='same'),
                               dict(path='/old/manifests/a.json',sha256='same')])
        new=copy.deepcopy(old); new['config_files'][1]['path']='/new/manifests/a.json'
        remediation.validate_reuse_inputs(old,new,Path('/old'),Path('/new'))
        for field,value in (('binary_files',[{}]),('inherited_environment',{'GIDS_X':'1'})):
            bad=copy.deepcopy(new); bad[field]=value
            with self.assertRaises(ValueError):
                remediation.validate_reuse_inputs(old,bad,Path('/old'),Path('/new'))
        new['config_files'][0]['sha256']='changed'
        with self.assertRaisesRegex(ValueError,'configuration mismatch'):
            remediation.validate_reuse_inputs(old,new,Path('/old'),Path('/new'))

    def test_smoke_is_staged_and_has_both_products_and_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'new'
            with patch.object(remediation,'inputs',return_value={'source_files':[], 'binary_files':[]}):
                plan=remediation.prepare(out,'smoke',64)
            self.assertEqual(len(plan['rows']),40)
            self.assertEqual({r['stage'] for r in plan['rows']},set(remediation.STAGES))
            self.assertEqual({r['plan_row']['profile'] for r in plan['rows']},{'bam_a100_pcie4','h100_pcie5'})
            self.assertEqual(len({r['plan_row']['product'] for r in plan['rows']}),2)
            self.assertEqual(len({r['review_id'] for r in plan['rows']}),40)
            for row in plan['rows']:
                command,_=remediation.review.command_for(row,remediation.review.v2.read_frozen(Path(row['manifest'])))
                self.assertIn('GIDS_METADATA_ATOMIC_TRAFFIC='+row['feature_environment']['GIDS_METADATA_ATOMIC_TRAFFIC'],command)
            with self.assertRaisesRegex(ValueError,'already exists'):
                remediation.prepare(out,'smoke',64)

    def test_full_cannot_run_without_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'PASS smoke'):
                remediation.prepare(Path(directory)/'new','full',262144)

    def test_comparator_keeps_modeled_timing_and_only_exempts_host_scans_for_wakeup(self):
        left={'review_id':'a','feature':'read_write','summary':{'runner_command':'run','sim_cycles':'100'},
              'counters':{'gids_native_sidecar[0]_control_event_scan_visits':'100',
                          'gids_native_sidecar[0]_metadata_atomic_wait_cycles':'25'}}
        right=copy.deepcopy(left); right.update(review_id='b',feature='wakeup')
        right['counters']['gids_native_sidecar[0]_control_event_scan_visits']='50'
        self.assertTrue(remediation.compare_pair(left,right)['equal'])
        right['summary']['sim_cycles']='99'
        self.assertFalse(remediation.compare_pair(left,right)['equal'])
        right['summary']['sim_cycles']='100'; right['feature']='compact'
        self.assertFalse(remediation.compare_pair(left,right)['equal'])


if __name__=='__main__': unittest.main()
