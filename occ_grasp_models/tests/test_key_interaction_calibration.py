"""Measured-target calibration, independent clocks and failure coverage."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from helpers.key_interaction import score_episode, validate_schedule
from helpers import key_interaction_runtime as runtime
import test_key_interaction_eval as fixtures


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.reference, self.entry = fixtures.case()
        self.reference['joint_positions'] = np.arange(84).reshape(6, 2, 7) / 100.
        self.reference['gripper_open'] = np.array([[1, 1], [1, 0], [0, 1], [1, 1], [0, 0], [0, 1]])
        self.reference['commanded_joint16'] = np.full((6, 16), 99.)

    def run_calibration(self, action, executor='ee', recorder=None):
        scene = fixtures.PolicyScene()
        mode = fixtures.PolicyWindowTest.simple_mode(action)
        env = SimpleNamespace(_task=SimpleNamespace(_scene=scene, _action_mode=mode),
                              _update_phase_evaluation=scene.update_phase)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
                runtime, 'read_physical_state', side_effect=scene.state):
            trace, schedule, report = runtime.run_calibration_window(
                env, self.reference, self.entry, executor, {}, {}, directory, recorder)
            with np.load(Path(directory) / 'schedule.npz') as saved:
                np.testing.assert_array_equal(saved['elapsed_physics_steps'], schedule['elapsed_physics_steps'])
        self.assertIsNone(scene._step_callback)
        self.assertIsNone(scene._before_step_callback)
        self.assertIsNone(mode.gripper_action_mode.budget)
        return trace, schedule, report, scene

    def test_natural_durations_measured_targets_and_post_step_attachment(self):
        original = deepcopy(self.reference)
        actions = []
        durations = iter([2, 4, 1, 3])

        def action(scene, target):
            actions.append(target)
            for _ in range(next(durations)):
                scene.step()
            scene.robot.right_gripper.attached.append('target')

        trace, schedule, report, scene = self.run_calibration(action)
        np.testing.assert_array_equal(schedule['effective_node'], [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(schedule['elapsed_physics_steps'], [0, 2, 6, 7, 10])
        self.assertEqual(validate_schedule(self.reference, self.entry['windows'], schedule), 10)
        self.assertEqual(report['completed_targets'], 4)
        self.assertEqual(scene.evaluations, 10)
        self.assertEqual(report['stop_reason'], 'calibration_finished')
        self.assertTrue(json.loads(str(trace['attached_objects_json'][1]))['right'])
        for action, node in zip(actions, range(2, 6)):
            np.testing.assert_allclose(action[:7], self.reference['tip_pose'][node, 1])
            np.testing.assert_allclose(action[9:16], self.reference['tip_pose'][node, 0])
            np.testing.assert_array_equal(action[[7, 16]], self.reference['gripper_open'][node, ::-1])
            np.testing.assert_array_equal(action[[8, 17]], [1., 1.])
        for key in original:
            np.testing.assert_array_equal(self.reference[key], original[key])
        # Scoring uses the original geometry, even if the replay deviates.
        trace['tip_pose'][:, :, 0] = .3
        scored, _ = score_episode(self.reference, self.entry['windows'], self.entry['roles'], trace, schedule)
        self.assertAlmostEqual(scored['scores']['grasp_pos_m'], .3)

    def test_joint_targets_are_observed_and_video_does_not_change_clock(self):
        for recorder in (None, mock.Mock()):
            actions = []

            def action(scene, target):
                actions.append(target)
                scene.step()

            trace, schedule, report, _ = self.run_calibration(action, 'joint', recorder)
            np.testing.assert_array_equal(schedule['elapsed_physics_steps'], [0, 1, 2, 3, 4])
            for target, node in zip(actions, range(2, 6)):
                np.testing.assert_array_equal(target[:7], self.reference['joint_positions'][node, 1])
                np.testing.assert_array_equal(target[8:15], self.reference['joint_positions'][node, 0])
                np.testing.assert_array_equal(target[[7, 15]], self.reference['gripper_open'][node, ::-1])
            self.assertEqual(report['phase_updates'], 4)
            if recorder:
                self.assertEqual(recorder.capture.call_count, 5)

    def test_failed_or_zero_progress_target_cannot_create_a_complete_schedule(self):
        for fails_with_steps in (False, True):
            calls = []

            def action(scene, target):
                calls.append(target)
                if len(calls) == 1:
                    scene.step()
                elif fails_with_steps:
                    scene.step()
                    raise RuntimeError('executor interrupted')

            trace, schedule, report, scene = self.run_calibration(action)
            self.assertEqual(len(calls), 2)
            self.assertEqual(report['stop_reason'], 'technical_interruption')
            self.assertEqual(report['completed_targets'], 1)
            self.assertEqual(scene.steps, 2 if fails_with_steps else 1)
            np.testing.assert_array_equal(schedule['elapsed_physics_steps'], [0, 1])
            with self.assertRaises(ValueError):
                validate_schedule(self.reference, self.entry['windows'], schedule)


if __name__ == '__main__':
    unittest.main()
