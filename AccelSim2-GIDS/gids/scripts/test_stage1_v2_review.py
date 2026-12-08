#!/usr/bin/env python3
"""Bounded review invariants, fixed windows and causal eligibility; no GPU."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_stage1_v2_review as review
import analyze_stage1_v2_review as analysis
import run_stage1_fidelity_v2 as v2
import run_stage1_ssd_scaling_matrix as scaling


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.parent, cls.base = review.load_inputs()
        cls.root = Path('/tmp/not-created-review-test')

    def plan(self, **kwargs):
        return review.build_plan(self.spec, self.parent, self.base, self.root, **kwargs)

    def manifest(self, item):
        row = item['plan_row']
        return review.derived_manifest(self.spec, self.parent, self.base, row['product'], row['ssd_count'])

    def record(self, item, cycles=10000):
        return dict(copy.deepcopy(item), cycles=cycles, whole_run_miops=item['requests'] * 1410 / cycles,
                    completion_window_miops=20, source_digest='same-source', binaries=[{'sha256':'same-binary'}],
                    layout_fingerprint={'0':123}, full_size=item['requests']==262144,
                    io_ledger={}, summary={'sim_cycles':str(cycles),
                    'gids_total_pcie_fabric_queue_delay':'100',
                    'gids_total_control_admission_wait_cycles':'0',
                    'gids_total_bam_sq_admission_blocks':'0',
                    'gids_total_bam_cq_admission_blocks':'0',
                    'gids_total_bam_cid_admission_blocks':'0',
                    'gids_native_hbm_issue_rejections':'0'})

    def test_default84_and_optional87(self):
        self.assertEqual(len(self.plan()),84)
        self.assertEqual(len(self.plan(include_4096_pilot=True)),87)
        self.assertEqual(len(self.plan(include_ssd16=True)),90)

    def test_suite_counts(self):
        expected={'causal_focus':12,'remainder':72,'scaling':42,'feature_ablation':16,'relief':14,'size_ladder':12,'pilot4096':3}
        for suite,count in expected.items():
            self.assertEqual(len(self.plan(suite=suite)),count,suite)

    def test_focus_and_remainder_are_disjoint_complete(self):
        def ids(rows):return {row['review_id'] for row in rows}
        focus,rest=ids(self.plan(suite='causal_focus')),ids(self.plan(suite='remainder'))
        self.assertFalse(focus & rest)
        self.assertEqual(focus|rest,ids(self.plan()))

    def test_all_paths_and_gpu_families_present(self):
        rows=self.plan(suite='scaling')
        self.assertEqual({r['plan_row']['profile'] for r in rows},set(self.spec['profiles']))
        self.assertEqual({r['plan_row']['product'] for r in rows},set(self.spec['products']))
        for profile in self.spec['profiles']:
            for product,selection in self.spec['products'].items():
                for count in selection['default_ssd_counts']:
                    group=[r for r in rows if r['plan_row']['profile']==profile and r['plan_row']['product']==product and r['plan_row']['ssd_count']==count]
                    self.assertEqual({r['plan_row']['mode'] for r in group},scaling.VALID_MODES)

    def test_causal_contrasts_one_valid_flag(self):
        for contrast in self.spec['feature_contrasts']:
            before=review.feature_environment(self.spec,contrast['reference'])
            after=review.feature_environment(self.spec,contrast['changed'])
            self.assertEqual({key for key in before if before[key]!=after[key]},{contrast['only_environment_change']})
        self.assertEqual(review.feature_environment(self.spec,'shared_off_atomic_off')['GIDS_METADATA_ATOMIC_SERIALIZATION'],'0')

    def test_every_row_explicit_geometry_and_second_read_off(self):
        for item in self.plan(include_4096_pilot=True,include_ssd16=True):
            self.assertEqual(item['feature_environment']['GIDS_CONTROL_LAYOUT_RESERVE_DEPTH'],'4096')
            self.assertEqual(item['feature_environment']['GIDS_BAM_IO_CONSISTENCY_SECOND_READ'],'0')
            self.assertEqual((item['plan_row']['total_queue_pairs'],item['plan_row']['queue_depth_per_qp']),(128,1024))

    def test_fixed_page_universe_covers_exact_distribution_count10_and16(self):
        for item in self.plan(include_4096_pilot=True,include_ssd16=True):
            row,w=item['plan_row'],item['workload_window']
            distribution=scaling.replicated_round_robin_requests_per_ssd(item['requests'],128,row['ssd_count'])
            self.assertGreaterEqual(w['locality_pages_per_ssd'],max(distribution))
            self.assertLessEqual(w['replicated_window_bytes'],w['cache_capacity_bytes'])
            self.assertEqual(w['cache_capacity_bytes'],16*1024*1024)
            self.assertEqual(w['logical_universe_requests'],4096)

    def test_ladder_only_changes_work_not_cache_locality(self):
        rows=[r for r in self.plan(include_4096_pilot=True) if r['plan_row']['profile']=='bam_a100_pcie4' and r['plan_row']['product']=='bam_optane_512b_read' and r['plan_row']['ssd_count']==10 and r['plan_row']['mode']=='full_cold_storage' and r['kind'] in {'scaling','size_ladder','pilot4096'}]
        self.assertEqual({r['requests'] for r in rows},{256,1024,4096})
        self.assertEqual(len({v2.digest(r['workload_window']) for r in rows}),1)
        for item in rows:
            command,budget=review.command_for(item,self.manifest(item))
            self.assertEqual(command[command.index('--gids-cache-capacity')+1],'16777216')
            self.assertIn('GIDS_SCADA_LOCALITY_PAGES=416',command)
            self.assertIn('GIDS_STORAGE_PAGES_PER_SSD=416',command)
            self.assertIn('GIDS_SCADA_THREADS='+str(item['requests']),command)
            self.assertEqual(command[command.index('--timeout')+1],'0')
            self.assertEqual(budget['timeout_seconds'],0)

    def test_1024_is_executed_command_not_plan_only_annotation(self):
        for item in self.plan(suite='size_ladder'):
            self.assertEqual(item['requests'],1024)
            command,_=review.command_for(item,self.manifest(item))
            self.assertIn('GIDS_SCADA_THREADS=1024',command)

    def test_full_explicit_separate_cache_series(self):
        with self.assertRaises(ValueError):self.plan(full=True)
        for item in self.plan(full=True,suite='scaling',include_ssd16=True):
            self.assertEqual(item['requests'],262144)
            self.assertEqual(item['workload_window']['series'],'full')
            self.assertEqual(item['workload_window']['cache_capacity_bytes'],1024**3)
            self.assertEqual(item['workload_window']['logical_universe_requests'],262144)
            self.assertLessEqual(item['workload_window']['replicated_window_bytes'],1024**3)

    def test_observation_changes_do_not_change_service_commands(self):
        item=self.plan(suite='causal_focus')[0]
        before=self.manifest(item)
        altered=copy.deepcopy(self.parent)
        altered['system_observations']=[{'value':1e12,'target_miops':1}]
        row=item['plan_row']
        after=review.derived_manifest(self.spec,altered,self.base,row['product'],row['ssd_count'])
        self.assertEqual(before,after)
        self.assertEqual(review.command_for(item,before),review.command_for(item,after))
        self.assertEqual(row['target_miops'],51.0)

    def test_samsung_count_projection_not_silent(self):
        with self.assertRaises(ValueError):self.plan(products={'bam_samsung_4kb_read'},counts={4})
        with self.assertRaises(ValueError):self.plan(counts={16})
        self.assertTrue(self.plan(counts={16},include_ssd16=True))

    def test_prior_v2_manifest_and_lock_preserved(self):
        before=v2.DEFAULT_MANIFEST.read_bytes()
        lock=v2.DEFAULT_MANIFEST.with_suffix('.lock.json').read_bytes()
        self.plan(include_4096_pilot=True,include_ssd16=True)
        self.assertEqual(before,v2.DEFAULT_MANIFEST.read_bytes())
        self.assertEqual(lock,v2.DEFAULT_MANIFEST.with_suffix('.lock.json').read_bytes())
        self.assertEqual(v2.digest(json.loads(before)),self.spec['parent_manifest_digest'])

    def test_unknown_feature_and_suite_fail(self):
        with self.assertRaises(ValueError):review.feature_environment(self.spec,'approximate')
        with self.assertRaises(ValueError):self.plan(suite='auto_full')

    def test_geometry_change_invalidates_relief(self):
        rows=self.plan(suite='relief',profiles={'bam_a100_pcie4'})
        before=self.record(next(r for r in rows if r['plan_row']['variation']=='reference'))
        after=self.record(next(r for r in rows if r['plan_row']['variation']=='pcie_bw_double'),9000)
        after['summary']['gids_total_pcie_fabric_queue_delay']='10'
        effect=analysis.resource_effects([before,after])[0]
        self.assertTrue(effect['causal_pair_valid'])
        self.assertEqual(effect['claim'],'resource_sensitivity_with_pressure')
        after['layout_fingerprint']={'0':456}
        self.assertFalse(analysis.resource_effects([before,after])[0]['causal_pair_valid'])

    def test_zero_capacity_pressure_is_negative_control(self):
        rows=self.plan(suite='relief',profiles={'bam_a100_pcie4'})
        before=self.record(next(r for r in rows if r['plan_row']['variation']=='reference'))
        after=self.record(next(r for r in rows if r['plan_row']['variation']=='sq_depth_4096'),9000)
        self.assertEqual(analysis.resource_effects([before,after])[0]['claim'],'inactive_resource_negative_control')

    def test_changed_cache_invalidates_startup_contrast(self):
        rows=[self.record(r) for r in self.plan(include_4096_pilot=True) if r['plan_row']['profile']=='bam_a100_pcie4' and r['plan_row']['product']=='bam_optane_512b_read' and r['plan_row']['ssd_count']==10 and r['plan_row']['mode']=='full_cold_storage' and r['kind'] in {'scaling','size_ladder','pilot4096'}]
        self.assertTrue(analysis.startup_ladder(rows)[0]['fixed_cache_window'])
        rows[-1]['workload_window']['cache_capacity_bytes']*=2
        result=analysis.startup_ladder(rows)[0]
        self.assertEqual(result['claim'],'invalid_mixed_cache_or_runtime_series')
        self.assertIsNone(result['whole_run_throughput_ratio_last_over_first'])

    def test_full_is_not_a_point_on_bounded_startup_ladder(self):
        bounded=[self.record(r) for r in self.plan(include_4096_pilot=True) if r['plan_row']['profile']=='bam_a100_pcie4' and r['plan_row']['product']=='bam_optane_512b_read' and r['plan_row']['ssd_count']==10 and r['plan_row']['mode']=='full_cold_storage' and r['kind'] in {'scaling','size_ladder','pilot4096'}]
        full=self.record(next(r for r in self.plan(suite='scaling',full=True) if r['plan_row']['profile']=='bam_a100_pcie4' and r['plan_row']['product']=='bam_optane_512b_read' and r['plan_row']['ssd_count']==10 and r['plan_row']['mode']=='full_cold_storage'))
        result=analysis.startup_ladder(bounded+[full])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['cache_series'],'bounded')
        self.assertEqual({r['requests'] for r in result[0]['samples']},{256,1024,4096})

    def test_invalid_startup_ladder_prevents_report_pass(self):
        rows=[self.record(r) for r in self.plan(include_4096_pilot=True) if r['plan_row']['profile']=='bam_a100_pcie4' and r['plan_row']['product']=='bam_optane_512b_read' and r['plan_row']['ssd_count']==10 and r['plan_row']['mode']=='full_cold_storage' and r['kind'] in {'scaling','size_ladder','pilot4096'}]
        rows[-1]['workload_window']['cache_capacity_bytes']*=2
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'analysis.json'
            with patch.object(analysis,'load_campaigns',return_value=(rows,self.spec,[{'expected_rows':3}],[],[])), \
                 patch('sys.argv',['analyze','--campaign',temporary,'--out',str(output)]):
                self.assertEqual(analysis.main(),1)
                self.assertEqual(json.loads(output.read_text())['status'],'INCOMPLETE_OR_INVALID')

    def test_feature_pair_requires_single_flag_and_same_source(self):
        rows=self.plan(suite='causal_focus')
        before=self.record(next(r for r in rows if r['kind']=='scaling'))
        after=self.record(next(r for r in rows if r['feature']=='atomic_off'))
        self.assertEqual(analysis.feature_effects([before,after],self.spec)[0]['claim'],'isolated_model_feature_effect_at_this_workload')
        after['source_digest']='changed'
        self.assertEqual(analysis.feature_effects([before,after],self.spec)[0]['claim'],'invalid_pair')

    def test_no_rows_no_hardware_mse(self):
        report=analysis.describe([],self.spec)
        self.assertIsNone(report['hardware_mse'])
        self.assertFalse(report['hardware_accuracy_eligibility']['eligible'])

    def test_missing_runtime_counter_is_not_zero(self):
        self.assertTrue(review.semantic_errors(self.plan(suite='causal_focus')[0],{}))

    def test_page_size_is_explicit_for_optane_and_samsung_gate(self):
        import stage1_v2_review_validation as gate
        for product,expected_bytes in [('bam_optane_512b_read',512),('bam_samsung_4kb_read',4096)]:
            item=next(r for r in self.plan(suite='scaling',products={product}) if r['plan_row']['mode']=='full_cold_storage')
            with tempfile.TemporaryDirectory() as temporary:
                stdout=Path(temporary)/'stdout.log'
                stdout.touch()
                with patch.object(scaling,'semantic_check',return_value='ok'), \
                     patch.object(v2,'io_ledger',return_value={'errors':[]}), \
                     patch.object(gate,'review_feature_errors',return_value=[]) as check:
                    self.assertEqual(review.semantic_errors(item,{'stdout':str(stdout)}),[])
                    self.assertEqual(check.call_args.kwargs['expected_page_bytes'],expected_bytes)

    def test_dry_run_writes_canonical_plan_without_simulator(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(review.subprocess,'run',side_effect=AssertionError('simulator must not run')):
            self.assertEqual(review.main(['--out-dir',temporary,'--suite','causal_focus','--dry-run']),0)
            plan=json.loads((Path(temporary)/'plan.json').read_text())
            self.assertEqual(plan['expected_rows'],12)


if __name__=='__main__':unittest.main()
