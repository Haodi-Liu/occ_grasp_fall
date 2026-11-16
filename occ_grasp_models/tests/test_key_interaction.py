"""Reference preparation tests; no simulator, model, or external dataset required."""

from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from omegaconf import OmegaConf

from helpers.key_interaction import (
    build_effective_index,
    clean_phases,
    extract_windows,
    reference_arrays,
    select_phases,
    validate_phase_runs,
)
from tools import prepare_key_interaction as prepare
from tools.prepare_key_interaction import main


class FakeDemo(list):
    """Pickleable sequence with the metadata attributes used by the loader."""


def phases(*runs):
    return np.concatenate([np.full(length, phase, dtype=np.int64) for phase, length in runs])


def make_demo(steps, labels=None):
    dt = float(np.float32(0.05))
    demo = FakeDemo()
    for i, step in enumerate(steps):
        misc = dict(physics_step=step, sim_time=float(np.float32(45.6 + step * dt)),
                    sim_dt=dt, phase_type=int(labels[i]) if labels is not None else 1)
        for side in ('left', 'right'):
            misc[side + '_executed_demo_joint_position_action'] = np.zeros(7)
            misc[side + '_commanded_gripper_state'] = 1
        demo.append(SimpleNamespace(misc=misc))
    return demo


class EffectiveIndexTest(unittest.TestCase):
    def test_zero_time_uses_last_state_first_command_and_retains_positive_spans(self):
        demo = make_demo([0, 0, 1, 1, 21, 22], [1, 1, 1, 2, 3, 4])
        index = build_effective_index(demo)
        np.testing.assert_array_equal(index['raw_observation_row'], [1, 3, 4, 5])
        np.testing.assert_array_equal(index['raw_command_row'], [0, 2, 4, 5])
        np.testing.assert_array_equal(index['physics_step'], [0, 1, 21, 22])
        np.testing.assert_array_equal(index['delta_physics_steps'], [0, 1, 20, 1])
        # Identical commands at distinct times do not collapse; the phase update survives.
        self.assertEqual([demo[int(i)].misc['phase_type'] for i in index['raw_observation_row']],
                         [1, 2, 3, 4])

    def test_conflicting_commands_at_one_time_are_rejected(self):
        demo = make_demo([0, 1, 1])
        demo[-1].misc['right_commanded_gripper_state'] = 0
        with self.assertRaisesRegex(ValueError, 'Conflicting commands at physics_step=1'):
            build_effective_index(demo)

    def test_missing_physics_step_does_not_fall_back_to_row_numbers(self):
        demo = make_demo([0, 20])
        del demo[1].misc['physics_step']
        with self.assertRaisesRegex(KeyError, 'physics_step'):
            build_effective_index(demo)

    def test_invalid_step_sequences_are_rejected(self):
        for steps in ([1, 2], [0, 2, 1], [0, 0], [0, 1.0], [0, True]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                build_effective_index(make_demo(steps))

    def test_clock_must_match_steps_with_constant_positive_dt(self):
        demo = make_demo([0, 1, 21])
        for key, value in (('sim_time', demo[-1].misc['sim_time'] + 0.025),
                           ('sim_dt', 0.1), ('sim_dt', 0.0)):
            changed = deepcopy(demo)
            changed[-1].misc[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                build_effective_index(changed)


class PhaseCleaningTest(unittest.TestCase):
    def test_five_frame_flicker_is_suppressed_and_six_frames_are_backdated(self):
        raw = phases((1, 10), (2, 5), (1, 10), (2, 6), (3, 6), (4, 6))
        clean = clean_phases(raw, 6)
        np.testing.assert_array_equal(clean, phases((1, 25), (2, 6), (3, 6), (4, 6)))
        self.assertEqual([r['start'] for r in validate_phase_runs(clean, 6)], [0, 25, 31, 37])

    def test_candidate_must_be_continuous_and_same_label(self):
        raw = phases((1, 6), (2, 3), (3, 2), (2, 3), (1, 6))
        np.testing.assert_array_equal(clean_phases(raw, 6), np.ones(len(raw)))

    def test_valid_automatic_result_keeps_its_boundary_after_early_flicker(self):
        raw = phases((1, 10), (2, 1), (1, 8), (2, 6), (3, 6), (4, 6))
        result = select_phases(raw, 6)
        self.assertEqual(result['phase_source'], 'persistence')
        self.assertIs(result['clean_phase'], result['auto_phase'])
        self.assertIsNone(result['repair_boundaries'])
        np.testing.assert_array_equal(result['clean_phase'], phases((1, 19), (2, 6), (3, 6), (4, 6)))

    def test_regression_is_repaired_from_original_adjacent_transitions(self):
        raw = phases((1, 10), (2, 6), (1, 6), (2, 10), (3, 10), (4, 10))
        original = raw.copy()
        result = select_phases(raw, 6)
        self.assertEqual(result['phase_source'], 'first_adjacent_transitions')
        self.assertEqual(result['repair_boundaries'], [10, 32, 42])
        self.assertIsNotNone(result['auto_reason'])
        np.testing.assert_array_equal(result['auto_phase'], raw)
        np.testing.assert_array_equal(result['clean_phase'], phases((1, 10), (2, 22), (3, 10), (4, 10)))
        np.testing.assert_array_equal(raw, original)

    def test_repair_does_not_require_six_frames_at_the_first_transition(self):
        raw = phases((1, 10), (2, 1), (1, 10), (2, 6), (3, 6), (2, 6), (3, 6), (4, 6))
        result = select_phases(raw, 6)
        self.assertEqual(result['phase_source'], 'first_adjacent_transitions')
        self.assertEqual(result['repair_boundaries'], [10, 27, 45])
        np.testing.assert_array_equal(result['clean_phase'], phases((1, 10), (2, 17), (3, 18), (4, 6)))

    def test_missing_adjacent_transition_is_not_replaced_by_first_occurrence(self):
        cases = [
            (phases((1, 10), (2, 10), (1, 10), (3, 10), (4, 10)), '2->3'),
            (phases((1, 6), (2, 6), (3, 6), (2, 6), (4, 6)), '3->4'),
            (phases((1, 10), (2, 5), (1, 10)), '2->3'),
        ]
        for raw, transition in cases:
            with self.subTest(transition=transition):
                result = select_phases(raw, 6)
                self.assertIsNone(result['clean_phase'])
                self.assertEqual(result['exclusion_reason'], 'Missing adjacent %s transition' % transition)

    def test_out_of_order_first_transitions_cannot_use_later_boundaries(self):
        raw = phases((2, 6), (3, 6), (1, 6), (2, 6), (3, 6), (4, 6))
        result = select_phases(raw, 6)
        self.assertIsNone(result['clean_phase'])
        self.assertEqual(result['exclusion_reason'], 'First adjacent transitions are out of order')

    def test_repair_does_not_move_boundaries_to_satisfy_minimum_length(self):
        raw = phases((1, 5), (2, 10), (1, 6), (2, 6), (3, 6), (4, 6))
        result = select_phases(raw, 6)
        self.assertIsNone(result['clean_phase'])
        self.assertEqual(result['repair_boundaries'], [5, 27, 33])
        self.assertEqual(result['exclusion_reason'], 'A final phase is shorter than min_frames')

    def test_persistence_is_configurable(self):
        raw = phases((1, 3), (2, 3), (3, 3), (4, 3))
        np.testing.assert_array_equal(select_phases(raw, 3)['clean_phase'], raw)
        self.assertIsNone(select_phases(raw, 6)['clean_phase'])

    def test_invalid_labels_and_noninteger_persistence_are_rejected(self):
        for raw, persistence in (([], 6), ([1.0, 2.0], 6), ([0, 1], 6),
                                 ([True, False], 6), ([1, 2], 0), ([1, 2], 1.5)):
            with self.subTest(raw=raw, persistence=persistence), self.assertRaises(ValueError):
                clean_phases(raw, persistence)


class CleanCommandTest(unittest.TestCase):
    def test_cli_selection_audit_and_source_preservation(self):
        good = phases((1, 6), (2, 6), (3, 6), (4, 6))
        repair = phases((1, 10), (2, 6), (1, 6), (2, 10), (3, 10), (4, 10))
        exclude = phases((1, 10), (2, 10), (1, 10), (3, 10), (4, 10))
        with tempfile.TemporaryDirectory(prefix='key_interaction_test_') as temporary:
            root = Path(temporary)
            data_root, output_root = root / 'data', root / 'output'
            for task in ('task_b', 'task_a'):
                for episode_id in (1, 10, 2):
                    labels = good if task == 'task_a' or episode_id == 1 else (
                        repair if episode_id == 2 else exclude)
                    directory = data_root / task / 'all_variations' / 'episodes' / ('episode%d' % episode_id)
                    directory.mkdir(parents=True)
                    files = {
                        'low_dim_obs.pkl': make_demo(list(range(len(labels))), labels),
                        'variation_number.pkl': 3,
                        'variation_descriptions.pkl': ['Instruction from the source.'],
                        'scheme_info_test.pkl': {'active_scheme': 'right_grasper',
                                                 'role_assignment': {'grasper': 'right', 'pusher': 'left'}},
                    }
                    for name, value in files.items():
                        with (directory / name).open('wb') as stream:
                            pickle.dump(value, stream)
            original_files = {p: p.read_bytes() for p in data_root.rglob('*.pkl')}
            config_path = root / 'config.yaml'
            OmegaConf.save(OmegaConf.create(dict(data_root=str(data_root), output_root=str(root / 'unused'),
                                                tasks=['task_b', 'task_a'],
                                                protocol=dict(persistence_frames=6))), config_path)
            with redirect_stdout(io.StringIO()):
                main(['clean', '--config', str(config_path), '--tasks', 'task_a', 'task_b',
                      '--episodes', '10', '2', '--set', 'output_root=' + str(output_root)])
            reference_root = output_root / 'references'
            records = json.loads((reference_root / 'phases.json').read_text())
            self.assertEqual([(r['task'], r['episode_id']) for r in records],
                             [('task_b', 2), ('task_b', 10), ('task_a', 2), ('task_a', 10)])
            self.assertEqual([r['phase_status'] for r in records],
                             ['included', 'excluded', 'included', 'included'])
            self.assertEqual(records[0]['repair_boundaries'], [10, 32, 42])
            self.assertEqual(records[0]['roles'], {'grasper': 'right', 'pusher': 'left'})
            self.assertEqual(records[0]['variation'], 3)
            self.assertEqual(records[0]['instruction'], 'Instruction from the source.')
            self.assertEqual(records[1]['exclusion_reason'], 'Missing adjacent 2->3 transition')
            for record in records:
                with np.load(record['phase_index'], allow_pickle=False) as arrays:
                    self.assertEqual(len(arrays['raw_phase']), record['effective_count'])
                    self.assertEqual('clean_phase' in arrays, record['phase_status'] == 'included')
                    if record['final_boundaries'] is not None:
                        for boundary in record['final_boundaries']:
                            node = boundary['effective_node']
                            for key in ('raw_observation_row', 'raw_command_row', 'physics_step'):
                                self.assertEqual(boundary[key], arrays[key][node])
            with (reference_root / 'phase_summary.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(records))
            self.assertEqual(rows[0]['repair_23_physics_step'], '32')
            self.assertEqual(rows[1]['exclusion_reason'], records[1]['exclusion_reason'])
            resolved = OmegaConf.load(output_root / 'resolved_config.yaml')
            self.assertEqual(list(resolved.tasks), ['task_b', 'task_a'])
            self.assertEqual(list(resolved.episodes), [2, 10])
            self.assertEqual(resolved.output_root, str(output_root))
            self.assertFalse((root / 'unused').exists())
            self.assertEqual({p: p.read_bytes() for p in data_root.rglob('*.pkl')}, original_files)


class WindowsTest(unittest.TestCase):
    def setUp(self):
        n = np.asarray([0, 1, 2, 3, 23, 24, 40, 41])
        pose = np.tile([0., 0., 0., 0., 0., 0., 1.], (len(n), 1))
        self.reference = dict(physics_step=n, raw_observation_row=np.arange(len(n)) * 2 + 1,
                              raw_command_row=np.arange(len(n)) * 2,
                              clean_phase=np.asarray([1, 1, 1, 2, 2, 2, 3, 4]),
                              tip_pose=np.stack([pose.copy(), pose.copy()], axis=1),
                              contact_pose=pose.copy(), grasp_pose=pose.copy())
        self.reference['tip_pose'][:, :, 0] = 0.5
        self.reference['tip_pose'][1, 0, 0] = 0.15
        self.reference['tip_pose'][4, 1, 0] = 0.15
        self.roles = dict(pusher='left', grasper='right')

    def test_boundary_equality_latch_sparse_steps_and_single_handover_exclusion(self):
        windows, masks = extract_windows(self.reference, self.roles, .15)
        self.assertEqual({k: v['physics_step'] for k, v in windows['bounds'].items()},
                         dict(n0=1, b2=3, g2=23, f1=2, nf=24))
        self.assertEqual(windows['budget_steps'], 23)
        np.testing.assert_array_equal(np.flatnonzero(masks['mask_1star']), [1, 2])
        np.testing.assert_array_equal(np.flatnonzero(masks['mask_2']), [3, 4, 5])
        np.testing.assert_array_equal(np.flatnonzero(masks['mask_2star']), [4, 5])
        self.assertEqual([np.count_nonzero(m & (self.reference['physics_step'] > 1)) for m in masks.values()],
                         [1, 3, 2])
        self.assertEqual(windows['bounds']['g2']['raw_observation_row'], 9)
        # nf is the last recorded phase-2 node, not one step before phase 3.
        self.assertNotEqual(windows['bounds']['nf']['physics_step'], 39)

    def test_missing_entry_or_empty_one_star_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'No star entry'):
            extract_windows(self.reference, self.roles, .1)
        self.reference['tip_pose'][1, 0, 0] = .5
        self.reference['tip_pose'][2, 0, 0] = .15
        with self.assertRaisesRegex(ValueError, 'Empty scoring window'):
            extract_windows(self.reference, self.roles, .15)

    def test_roles_choose_arms_instead_of_task_names(self):
        self.reference['tip_pose'] = self.reference['tip_pose'][:, ::-1].copy()
        windows, _ = extract_windows(self.reference, dict(pusher='right', grasper='left'), .15)
        self.assertEqual(windows['bounds']['n0']['effective_node'], 1)
        self.assertEqual(windows['bounds']['g2']['effective_node'], 4)

    def test_reference_uses_measured_last_observation_and_optional_affordance(self):
        demo = make_demo([0, 1, 1])
        for i, obs in enumerate(demo):
            pose = np.asarray([float(i), 0, 0, 0, 0, 0, 1])
            for side in ('left', 'right'):
                setattr(obs, side, SimpleNamespace(gripper_pose=pose.copy(), joint_positions=np.zeros(7),
                                                   gripper_joint_positions=np.zeros(2), gripper_open=float(i == 0)))
                obs.misc[side + '_joint_target_fk_pose'] = np.full(7, 99.)
            obs.misc.update(has_affordance=False, contact_source='test_contact', affordance_source=None,
                            contact_position=pose[:3], contact_quaternion=pose[3:],
                            grasp_position=pose[:3], grasp_quaternion=pose[3:])
            obs.object_6d_pose = dict(position=pose[:3], quaternion=pose[3:])
        index = build_effective_index(demo)
        arrays, sources = reference_arrays(demo, index, np.asarray([1, 2]))
        np.testing.assert_array_equal(arrays['tip_pose'][:, 0, 0], [0, 2])
        np.testing.assert_array_equal(arrays['raw_command_row'], [0, 1])
        np.testing.assert_array_equal(arrays['gripper_open'], [[1., 1.], [0., 0.]])
        self.assertNotIn('affordance_pose', arrays)
        self.assertEqual(sources['contact_source'], 'test_contact')
        demo[-1].misc['contact_source'] = 'changed_contact'
        with self.assertRaisesRegex(ValueError, 'sources changed'):
            reference_arrays(demo, index, np.asarray([1, 2]))


class RecoveryPreparationTest(unittest.TestCase):
    def setUp(self):
        self.config = OmegaConf.create(dict(replay=dict(settle_candidates=[0, 20], task_settle_candidates={})))
        self.entry = dict(task='sample_task', episode_id=2, window_status='included', recovery_status='pending')

    def test_pending_does_not_trigger_fallback_or_automatic_admission(self):
        pending = dict(self.entry, reason='Review n0', settle_steps=0)
        with mock.patch.object(prepare, 'load_recovery', side_effect=[pending, None]), \
                mock.patch.object(prepare, 'run_replay_child') as child:
            result = prepare.chosen_recovery(self.entry, self.config, Path('resolved.yaml'))
        self.assertEqual(result['recovery_status'], 'pending')
        child.assert_not_called()

    def test_failure_tries_next_setting_and_confirmed_setting_is_reused(self):
        failed = dict(self.entry, recovery_status='fail', reason='Lost support', settle_steps=0)
        pending = dict(self.entry, reason='Review n0', settle_steps=20)
        with mock.patch.object(prepare, 'load_recovery', side_effect=[failed, None]), \
                mock.patch.object(prepare, 'run_replay_child', return_value=pending) as child:
            result = prepare.chosen_recovery(self.entry, self.config, Path('resolved.yaml'))
        self.assertEqual(result['settle_steps'], 20)
        self.assertEqual(child.call_args[0][2], 20)
        passed = dict(pending, recovery_status='pass', reason='Functional evidence checked')
        with mock.patch.object(prepare, 'load_recovery', side_effect=[None, passed]), \
                mock.patch.object(prepare, 'run_replay_child') as child:
            result = prepare.chosen_recovery(self.entry, self.config, Path('resolved.yaml'))
        self.assertEqual(result['recovery_status'], 'pass')
        child.assert_not_called()

    def test_finalize_preserves_pending_and_excluded_entries(self):
        pending = dict(self.entry, reason='Review n0')
        failed = dict(self.entry, episode_id=3, recovery_status='fail', reason='Failed restore')
        excluded = dict(task='sample_task', episode_id=4, window_status='not_applicable',
                        recovery_status='not_applicable', reason='Missing phase transition')
        result = prepare.finalize_manifest([pending, failed, excluded])
        self.assertEqual(result['entries'], [])
        self.assertEqual(result['excluded'], [pending, failed, excluded])

    def test_transient_worker_error_can_retry_after_environment_is_fixed(self):
        error = dict(self.entry, recovery_status='fail', replay_status='error', reason='Display unavailable', settle_steps=0)
        pending = dict(self.entry, replay_status='complete', reason='Review n0', settle_steps=0)
        with mock.patch.object(prepare, 'load_recovery', side_effect=[error, None]), \
                mock.patch.object(prepare, 'run_replay_child', return_value=pending) as child:
            result = prepare.chosen_recovery(self.entry, self.config, Path('resolved.yaml'))
        self.assertEqual(result['recovery_status'], 'pending')
        self.assertEqual(child.call_args[0][2], 0)

    def test_changed_identity_does_not_reuse_a_pass(self):
        with tempfile.TemporaryDirectory(prefix='key_interaction_identity_') as temporary:
            entry = dict(self.entry, reference=str(Path(temporary) / 'reference.npz'), source_sha256={'demo': 'a'},
                         phase_index_sha256='b', reference_sha256='c', windows={'n0': 10}, roles={'grasper': 'right'}, sim_dt=.05)
            path = prepare.recovery_path(entry, 0)
            prepare.write_json(path, dict(recovery_status='pass', reason='Reviewed',
                                          recovery_identity=prepare.recovery_identity(entry, 0)))
            entry['reference_sha256'] = 'changed'
            self.assertIsNone(prepare.load_recovery(entry, 0))


if __name__ == '__main__':
    unittest.main()
