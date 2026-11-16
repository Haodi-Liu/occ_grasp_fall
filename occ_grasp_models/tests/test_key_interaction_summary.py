"""Fixed-denominator aggregation and offline rescoring, without simulator imports."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from omegaconf import OmegaConf

import eval_key_interaction as evaluate
from helpers.key_interaction import (
    CALIBRATION_RULE, EXECUTION_RULE, KRPE_METRICS, composite_krpe, summarize, write_json, write_npz)
from tools.prepare_key_interaction import calibration_id, calibration_output


SCORING = dict(position_scale_m=.03, rotation_scale_deg=3., position_weight=2 / 3)


def completed(value, **metadata):
    return dict(complete=True, scores=dict.fromkeys(KRPE_METRICS, value), **metadata)


class AggregationTest(unittest.TestCase):
    def test_three_functions_are_equal_and_position_has_twice_the_normalized_weight(self):
        # A unit error in creation alone contributes half a unit to assist.
        creation = dict(assist_pos_m=.015, assist_rot_deg=0., grasp_pos_m=0., grasp_rot_deg=0.)
        grasp = dict(assist_pos_m=0., assist_rot_deg=0., grasp_pos_m=.03, grasp_rot_deg=0.)
        orientation = dict(assist_pos_m=0., assist_rot_deg=0., grasp_pos_m=0., grasp_rot_deg=3.)
        self.assertAlmostEqual(composite_krpe(creation, SCORING), 2 / 9)
        self.assertAlmostEqual(composite_krpe(grasp, SCORING), 2 / 9)
        self.assertAlmostEqual(composite_krpe(orientation, SCORING), 1 / 9)
        unit = dict(assist_pos_m=.03, assist_rot_deg=3., grasp_pos_m=.03, grasp_rot_deg=3.)
        self.assertAlmostEqual(composite_krpe(unit, SCORING), 1.)
        self.assertIsNone(composite_krpe(None, SCORING))

    def test_invalid_scales_and_weights_are_rejected(self):
        for key, value in [('position_scale_m', 0), ('rotation_scale_deg', float('nan')),
                           ('position_weight', 1.1)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'KRPE requires'):
                composite_krpe(completed(1)['scores'], dict(SCORING, **{key: value}))

    def test_episode_then_task_means_and_excluded_references(self):
        entries = [dict(task=t, episode_id=e) for t, e in [('a', 0), ('a', 1), ('b', 0)]]
        results = {('a', 0): completed(2, task_success_seen=False), ('a', 1): completed(4),
                   ('b', 0): completed(9), ('a', 25): completed(1000)}
        report = summarize(entries, results, dict(original=['a', 'b']), SCORING)
        self.assertEqual(report['per_task']['a']['reference_count'], 2)
        self.assertEqual(report['per_task']['a']['full_reference_mean']['assist_pos_m'], 3)
        self.assertEqual(report['groups']['original']['full_reference_macro']['assist_pos_m'], 6)
        self.assertAlmostEqual(report['groups']['original']['full_reference_macro']['krpe'], 134.)
        self.assertEqual(report['per_task']['a']['complete_count'], 2)
        self.assertEqual(report['per_task']['a']['task_success_count'], 0)

    def test_missing_and_partial_results_never_become_zero_or_a_smaller_denominator(self):
        entries = [dict(task=t, episode_id=e) for t, e in [('a', 0), ('a', 1), ('a', 2), ('b', 0)]]
        results = {('a', 0): completed(2), ('a', 1): dict(complete=False, scores=None,
                    stop_reason='technical_interruption'), ('b', 0): completed(8)}
        report = summarize(entries, results, dict(original=['a', 'b'], held_out=['c']), SCORING)
        a = report['per_task']['a']
        self.assertEqual((a['reference_count'], a['complete_count'], a['incomplete_count'],
                          a['missing_result_count'], a['technical_failure_count']), (3, 1, 1, 1, 1))
        self.assertEqual(a['coverage'], 1 / 3)
        self.assertIsNone(a['full_reference_mean'])
        self.assertEqual(a['complete_subset_mean']['assist_pos_m'], 2)
        self.assertAlmostEqual(a['complete_subset_mean']['krpe'], 134 / 3)
        self.assertIsNone(report['groups']['original']['full_reference_macro'])
        self.assertEqual(report['groups']['original']['complete_subset_macro']['assist_pos_m'], 5)
        self.assertIsNone(report['groups']['held_out']['complete_subset_macro'])
        del results[('b', 0)]
        report = summarize(entries, results, dict(original=['a', 'b']), SCORING)
        self.assertIsNone(report['groups']['original']['complete_subset_macro'])


class OfflineSummaryTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        steps = np.array([0, 1, 2, 22, 23, 24])
        poses = np.tile([0., 0., 0., 0., 0., 0., 1.], (len(steps), 1))
        self.reference = dict(physics_step=steps, tip_pose=np.stack([poses, poses], axis=1),
                              contact_pose=poses.copy(), grasp_pose=poses.copy(),
                              mask_1star=np.array([0, 1, 1, 0, 0, 0], dtype=bool),
                              mask_2=np.array([0, 0, 0, 1, 1, 1], dtype=bool),
                              mask_2star=np.array([0, 0, 0, 0, 1, 1], dtype=bool))
        write_npz(self.root / 'reference.npz', self.reference)
        bounds = {key: dict(physics_step=int(steps[j]), effective_node=j)
                  for key, j in [('n0', 1), ('f1', 2), ('b2', 3), ('g2', 4), ('nf', 5)]}
        self.entries = []
        for task, episode in [('a', 0), ('a', 1), ('b', 0)]:
            entry = dict(task=task, episode_id=episode, reference=str(self.root / 'reference.npz'),
                         reference_sha256=evaluate.file_digest(self.root / 'reference.npz'),
                         source_sha256={'source': 'not_needed_for_offline_scoring'},
                         windows=dict(bounds=bounds, budget_steps=23), roles=dict(pusher='left', grasper='right'),
                         execution_rule=EXECUTION_RULE, settle_steps=0, sim_dt=.05,
                         recovery_status='pass', window_status='included')
            identity = {k: entry[k] for k in ('source_sha256', 'reference_sha256', 'windows',
                                              'execution_rule', 'settle_steps')}
            entry['reference_id'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            self.entries.append(entry)
        manifest = self.root / 'manifest.json'
        write_json(manifest, dict(entries=self.entries))
        self.config = OmegaConf.create(dict(output_root=str(self.root), data_root=str(self.root / 'no_demos'),
            reference_manifest=str(manifest), runtime=dict(manifest_sha256=evaluate.file_digest(manifest)),
            tasks=['a'], episodes=[0], task_groups=dict(original=['a'], held_out=['b']),
            scoring=SCORING,
            protocol=dict(alignment='executor_calibrated', sampling='effective_nodes', weighting='uniform', exclude_handover_frame=True),
            policies={p: dict(checkpoint='/unused/' + p) for p in ('act', 'dp', 'peract2', 'ppi', 'pi05', 'dp3')}))
        self.config_path = self.root / 'config.yaml'
        OmegaConf.save(self.config, self.config_path)
        self.trace = {k: v[1:].copy() for k, v in self.reference.items() if k.endswith('_pose')}
        schedule = dict(effective_node=np.arange(1, 6), gt_physics_step=steps[1:],
                        elapsed_physics_steps=np.array([0, 5, 29, 35, 40]))
        self.trace.update(schedule)
        self.calibrations = {}
        for entry in self.entries:
            for executor in ('ee', 'joint'):
                out = calibration_output(self.config, executor, entry)
                out.mkdir(parents=True)
                write_npz(out / 'schedule.npz', schedule)
                write_npz(out / 'trace.npz', self.trace)
                record = dict(reference_id=entry['reference_id'], executor=executor, calibration_rule=CALIBRATION_RULE,
                              calibration_status='complete', schedule_sha256=evaluate.file_digest(out / 'schedule.npz'),
                              expected_physics_steps=40, executed_physics_steps=40, executed_physical_seconds=2.)
                record['calibration_id'] = calibration_id(record)
                write_json(out / 'result.json', record)
                self.calibrations[(entry['task'], entry['episode_id'], executor)] = record
        self.trace['tip_pose'][:, 0, 0] = .2
        self.trace['tip_pose'][:, 1, 0] = .4
        self.trace['tip_pose'][0, :, 0] = 999  # Handover never enters a mean.
        self.out = evaluate.episode_output(self.config, 'act', self.entries[0])
        self.out.mkdir(parents=True)
        write_npz(self.out / 'trace.npz', self.trace)
        self.result = dict(completed(999), task='a', episode_id=0, policy='act',
                           reference_id=self.entries[0]['reference_id'],
                           calibration_id=self.calibrations[('a', 0, 'ee')]['calibration_id'],
                           manifest_sha256=self.config.runtime.manifest_sha256,
                           stop_reason='window_finished', executed_physics_steps=40,
                           task_success_seen=False, success_steps=[], errors=[], video_status='not_requested')
        write_json(self.out / 'result.json', self.result)
        write_json(self.out / 'runtime_identity.json', dict(checkpoint='/unused/act', weight_branch='actor_state_dict',
                   manifest_sha256=self.config.runtime.manifest_sha256, files={'task_ttm': {'sha256': 'saved_at_rollout'}}))

    def test_cli_rescores_all_references_without_model_imports_or_changing_episode_evidence(self):
        # A partial trace with no result is still useful, but cannot claim a full run.
        partial_dir = evaluate.episode_output(self.config, 'act', self.entries[1])
        partial_dir.mkdir(parents=True)
        write_npz(partial_dir / 'trace.npz', {k: v[:3] for k, v in self.trace.items()})
        write_json(partial_dir / 'handover.json', dict(reference_id=self.entries[1]['reference_id'],
                   calibration_id=self.calibrations[('a', 1, 'ee')]['calibration_id']))
        before = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        code = '''
import importlib.abc, runpy, sys
class NoRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'pyrep', 'rlbench', 'yarr') or fullname in (
                'helpers.key_interaction_runtime', 'helpers.key_interaction_policies'):
            raise AssertionError('Offline summary imported ' + fullname)
sys.meta_path.insert(0, NoRuntimeImports())
sys.argv = ['eval_key_interaction.py'] + sys.argv[1:]
runpy.run_module('eval_key_interaction', run_name='__main__')
'''
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(Path(evaluate.__file__).parent))
        process = subprocess.run([sys.executable, '-c', code, '--config', str(self.config_path), '--summarize-only'],
                                 env=env, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        for path, content in before.items():
            self.assertEqual(Path(path).read_bytes(), content)
        root = self.root / 'results' / 'act'
        report = json.loads((root / 'summary.json').read_text())
        a = report['per_task']['a']
        self.assertEqual((a['reference_count'], a['complete_count'], a['incomplete_count'], a['trace_only_count']),
                         (2, 1, 1, 1))
        self.assertAlmostEqual(a['complete_subset_mean']['assist_pos_m'], .2)
        self.assertAlmostEqual(a['complete_subset_mean']['grasp_pos_m'], .4)
        self.assertAlmostEqual(a['complete_subset_mean']['krpe'], 160 / 27)
        self.assertEqual(report['scoring'], SCORING)
        self.assertEqual(report['krpe_unit'], 'dimensionless')
        self.assertIsNone(a['full_reference_mean'])
        self.assertEqual(report['per_task']['b']['missing_result_count'], 1)
        self.assertIsNone(report['groups']['held_out']['complete_subset_macro'])
        with (root / 'episodes.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)  # Ignores config's trial tasks=['a'], episodes=[0].
        self.assertEqual(rows[1]['complete'], 'False')
        self.assertEqual(rows[1]['executed_physics_steps'], '')
        self.assertEqual(rows[1]['last_confirmed_physics_steps'], '29')
        self.assertEqual(rows[1]['expected_physics_steps'], '40')
        self.assertEqual(rows[1]['expected_physical_seconds'], '2.0')
        self.assertEqual(rows[1]['2_observed_nodes'], '1')
        self.assertAlmostEqual(float(rows[1]['2_partial_pos_m']), .2)
        self.assertEqual(rows[1]['2star_partial_pos_m'], '')
        self.assertEqual(rows[1]['assist_pos_m'], '')
        self.assertEqual(rows[1]['krpe'], '')
        self.assertEqual(rows[2]['krpe'], '')
        self.assertAlmostEqual(float(rows[0]['krpe']), 160 / 27)
        self.assertEqual(rows[2]['1star_coverage'], '0.0')
        for policy in self.config.policies:
            p = json.loads((self.root / 'results' / policy / 'summary.json').read_text())
            self.assertEqual(sum(t['reference_count'] for t in p['per_task'].values()), 3)
            if policy != 'act':
                self.assertEqual(sum(t['missing_result_count'] for t in p['per_task'].values()), 3)
                self.assertIsNone(p['groups']['original']['complete_subset_macro'])
        controls = json.loads((self.root / 'calibration' / 'ee' / 'summary.json').read_text())
        self.assertEqual(controls['per_task']['a']['complete_count'], 2)
        self.assertEqual(controls['per_task']['a']['full_reference_mean']['assist_pos_m'], 0.)
        self.assertEqual(controls['per_task']['a']['full_reference_mean']['krpe'], 0.)
        self.assertEqual(controls['scoring'], SCORING)

    def test_resummarizing_with_new_scales_changes_only_the_composite(self):
        result_before = (self.out / 'result.json').read_bytes()
        report = evaluate.summarize_results(self.config, self.entries, ['act'])['act']
        before = report['per_task']['a']['complete_subset_mean']
        self.config.scoring.position_scale_m *= 2
        report = evaluate.summarize_results(self.config, self.entries, ['act'])['act']
        after = report['per_task']['a']['complete_subset_mean']
        self.assertAlmostEqual(after['krpe'], before['krpe'] / 2)  # This trace has zero rotation error.
        for name in KRPE_METRICS:
            self.assertEqual(after[name], before[name])
        self.assertEqual((self.out / 'result.json').read_bytes(), result_before)
        with (self.root / 'results' / 'act' / 'per_task.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertAlmostEqual(float(rows[0]['complete_subset_mean_krpe']), after['krpe'])
        self.assertEqual(rows[0]['full_reference_mean_krpe'], '')

    def test_stale_scores_cannot_replace_a_missing_trace(self):
        (self.out / 'trace.npz').unlink()
        result = evaluate.rescore_saved_episode(self.config, 'act', self.entries[0], self.reference)
        self.assertFalse(result['complete'])
        self.assertIsNone(result['scores'])
        self.assertEqual(result['windows']['2']['coverage'], 0)

    def test_one_policy_command_covers_all_configured_references_and_summarizes_only_that_policy(self):
        self.config.tasks = ['a', 'b']
        self.config.episodes = None
        OmegaConf.save(self.config, self.config_path)
        with mock.patch.object(evaluate, 'run_children') as run:
            evaluate.main(['--config', str(self.config_path), '--policy', 'act', '--record-video', '--summarize'])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[1], 'act')
        self.assertEqual([(r['task'], r['episode_id']) for r in run.call_args.args[2]],
                         [('a', 0), ('a', 1), ('b', 0)])
        self.assertTrue(run.call_args.args[-1])
        report = json.loads((self.root / 'results' / 'act' / 'summary.json').read_text())
        self.assertEqual(sum(r['reference_count'] for r in report['per_task'].values()), 3)
        self.assertTrue((self.root / 'calibration' / 'ee' / 'summary.json').exists())
        for policy in self.config.policies:
            if policy != 'act':
                self.assertFalse((self.root / 'results' / policy).exists())

    def test_missing_calibration_keeps_reference_and_has_no_guessed_budget(self):
        entry = self.entries[-1]
        out = calibration_output(self.config, 'joint', entry)
        (out / 'result.json').unlink()
        evaluate.summarize_calibrations(self.config, self.entries)
        report = json.loads((self.root / 'calibration' / 'joint' / 'summary.json').read_text())
        self.assertEqual(report['per_task']['b']['reference_count'], 1)
        self.assertEqual(report['per_task']['b']['missing_result_count'], 1)
        self.assertIsNone(report['per_task']['b']['full_reference_mean'])
        self.assertIsNone(evaluate.calibration_metadata(entry, None)['expected_physics_steps'])
        with self.assertRaisesRegex(ValueError, 'Missing complete joint calibration'):
            evaluate.load_calibration(self.config, entry, 'joint')

    def test_changed_time_table_cannot_silently_rescore_an_old_policy_run(self):
        out = calibration_output(self.config, 'ee', self.entries[0])
        with np.load(out / 'schedule.npz') as data:
            schedule = {k: data[k] for k in data.files}
        schedule['elapsed_physics_steps'][1] += 1
        write_npz(out / 'schedule.npz', schedule)
        with self.assertRaisesRegex(ValueError, 'schedule changed'):
            evaluate.rescore_saved_episode(self.config, 'act', self.entries[0], self.reference)

    def test_mismatched_result_identity_and_duplicate_manifest_are_rejected(self):
        for field, value in [('reference_id', 'wrong'), ('episode_id', 1), ('manifest_sha256', 'wrong'),
                             ('calibration_id', 'wrong')]:
            with self.subTest(field=field):
                write_json(self.out / 'result.json', dict(self.result, **{field: value}))
                with self.assertRaisesRegex(ValueError, 'mismatch|different reference manifest'):
                    evaluate.rescore_saved_episode(self.config, 'act', self.entries[0], self.reference)
        manifest = Path(self.config.reference_manifest)
        write_json(manifest, dict(entries=self.entries + [self.entries[0]]))
        self.config.runtime.manifest_sha256 = evaluate.file_digest(manifest)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            evaluate.read_manifest(self.config)


if __name__ == '__main__':
    unittest.main()
