"""Replay control tests using the real Scene hook and fake robot/physics."""

from collections import Counter
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from omegaconf import OmegaConf
from rlbench.backend.scene import Scene

from helpers.key_interaction import PhysicsStepBudget, WindowFinished
from helpers import key_interaction_runtime as runtime


class FakeScene(Scene):
    def __init__(self):
        self.steps = 0
        self.evaluations = 0
        self.calls = []
        self._step_callback = None
        self._before_step_callback = None
        self.pyrep = SimpleNamespace(step=self.physics, get_simulation_timestep=lambda: .05)
        self.task = SimpleNamespace(step=lambda: None, get_role_assignment=lambda: dict(grasper='right', pusher='left'),
                                    get_graspable_objects=lambda: ['target'], evaluate_phase_and_get_labels=self.evaluate)
        self.robot = SimpleNamespace(release_gripper=self.release, actutate_gripper=self.actuate, grasp=self.grasp)
        for side in runtime.SIDES:
            arm = mock.Mock()
            gripper = mock.Mock(joints=[None, None], _prev_positions=[1, 1], _prev_vels=[1, 1])
            setattr(self.robot, side + '_arm', arm)
            setattr(self.robot, side + '_gripper', gripper)

    def physics(self):
        self.steps += 1

    def evaluate(self):
        self.evaluations += 1

    def release(self, side):
        self.calls.append(('release', side, self.steps))

    def actuate(self, target, velocity, side):
        self.calls.append(('actuate', side, self.steps, target, velocity))
        return True

    def grasp(self, obj, side):
        self.calls.append(('grasp', side, self.steps, obj))


def command(left=1, right=1):
    value = np.zeros(16)
    value[7], value[15] = left, right
    return value


class ExpertReplayTest(unittest.TestCase):
    def test_initialization_does_not_step_and_clears_gripper_history(self):
        scene = FakeScene()
        control = runtime.initialize_control(scene, command())
        self.assertEqual(scene.steps, 0)
        self.assertEqual(control.previous, dict(left=1., right=1.))
        for side in runtime.SIDES:
            gripper = getattr(scene.robot, side + '_gripper')
            self.assertEqual(gripper._prev_positions, [None, None])
            self.assertEqual(gripper._prev_vels, [None, None])
            gripper.set_joint_target_velocities.assert_called_once_with([0., 0.])

    def test_open_latches_across_commands_close_continues_and_only_grasper_attaches(self):
        scene = FakeScene()
        control = runtime.initialize_control(scene, command())
        for span in (20, 2):
            runtime.execute_expert_command(scene, command(), control, span, 'right')
        self.assertEqual(scene.steps, 22)
        self.assertEqual(Counter(c[1] for c in scene.calls if c[0] == 'actuate'), Counter(left=1, right=1))
        scene.calls.clear()
        runtime.execute_expert_command(scene, command(0, 0), control, 3, 'right')
        self.assertEqual(Counter(c[1] for c in scene.calls if c[0] == 'actuate'), Counter(left=3, right=3))
        self.assertEqual([c[1:3] for c in scene.calls if c[0] == 'grasp'], [('right', 23), ('right', 24), ('right', 25)])
        scene.calls.clear()
        runtime.execute_expert_command(scene, command(), control, 2, 'right')
        self.assertEqual(Counter(c[1] for c in scene.calls if c[0] == 'actuate'), Counter(left=1, right=1))

    def test_settle_precedes_node_zero_and_prefix_uses_gt_deltas(self):
        scene = FakeScene()
        reference = dict(commanded_joint16=np.stack([command(), command(0, 1), command(0, 1)]),
                         physics_step=np.asarray([0, 20, 21]), delta_physics_steps=np.asarray([0, 20, 1]))
        nodes = []
        scene.register_step_callback(lambda: self.fail('Stale callback must be cleared'))
        with mock.patch.object(runtime.sim, 'simGetSimulationTime', side_effect=lambda: scene.steps * .05):
            control = runtime.replay_prefix(scene, reference, dict(grasper='right', pusher='left'), 2, 20, .05,
                                            lambda j: nodes.append((j, scene.steps, scene.evaluations)))
        self.assertEqual(nodes, [(0, 20, 0), (1, 40, 1), (2, 41, 2)])
        self.assertTrue(all(c[2] >= 20 for c in scene.calls))
        self.assertEqual(control.previous['left'], 0)

    def test_budget_commits_after_attachment_and_stops_before_extra_physics(self):
        scene = FakeScene()
        committed = []
        budget = PhysicsStepBudget(2, lambda n: committed.append((n, len([c for c in scene.calls if c[0] == 'grasp']))))
        scene.register_before_step_callback(budget.before_step)
        scene.register_step_callback(budget.after_step)
        control = runtime.initialize_control(scene, command(0, 0))
        runtime.execute_expert_command(scene, command(0, 0), control, 2, 'right')
        budget.flush()
        self.assertEqual(committed, [(1, 1), (2, 2)])
        with self.assertRaises(WindowFinished):
            scene.step()
        self.assertEqual(scene.steps, 2)
        # A newly requested gripper sub-action must not release after exhaustion.
        gripper = runtime.KeyInteractionGripper()
        gripper.budget = budget
        calls = list(scene.calls)
        with self.assertRaises(WindowFinished):
            gripper.action(scene, np.ones(2))
        self.assertEqual(scene.calls, calls)

    def test_video_resamples_existing_frames_and_preserves_endpoint(self):
        recorder = runtime.KeyInteractionRecorder.__new__(runtime.KeyInteractionRecorder)
        recorder._fps = 30
        recorder.times = [0., .05, .10]
        frames = [object(), object(), object()]
        recorder._current_snaps = frames
        with mock.patch.object(runtime.TaskRecorder, 'save') as save:
            recorder.save_aligned('unused.mp4', 'Instruction')
        self.assertEqual(recorder._current_snaps, [frames[0], frames[0], frames[1], frames[2]])
        self.assertEqual(recorder.times, [])
        save.assert_called_once_with('unused.mp4', 'Instruction', reward=0)


class VideoAnnotationTest(unittest.TestCase):
    def test_gt_window_is_independent_of_policy_phase_and_physical_arm_labels(self):
        env = runtime.KeyInteractionEnv.__new__(runtime.KeyInteractionEnv)
        env._task = SimpleNamespace(_task=SimpleNamespace(STRATEGY_TYPE=1))
        env.overlay_state = {}
        cam = mock.Mock()
        cam.capture_rgb.return_value = np.zeros((72, 128, 3))
        cam.get_resolution.return_value = [128, 72]
        cam.get_matrix.return_value = np.eye(4)
        cam.get_intrinsic_matrix.return_value = np.eye(3)
        motion = mock.Mock(cam=cam)
        recorder = runtime.KeyInteractionRecorder.__new__(runtime.KeyInteractionRecorder)
        overlay = OmegaConf.create(dict(overlay_enabled=True, overlay_source='env'))
        runtime.TaskRecorder.__init__(recorder, env, motion, fps=30, overlay_cfg=overlay)
        recorder.reference = dict(physics_step=np.array([10, 11, 12]),
                                  mask_2=np.array([False, True, True]),
                                  mask_2star=np.array([False, False, True]))
        recorder.entry = dict(task='example', roles=dict(grasper='left', pusher='right'), sim_dt=.05,
                              windows=dict(bounds=dict(n0=dict(physics_step=10))))
        recorder.policy_id, recorder.times = 'act', []
        recorder.schedule = dict(effective_node=np.array([0, 1, 2]), elapsed_physics_steps=np.array([0, 2, 5]))
        state = dict(policy_phase=4, contact_pose=np.array([0, 0, 1, 0, 0, 0, 1]),
                     grasp_pose=np.array([1, 0, 1, 0, 0, 0, 1]),
                     tip_pose=np.array([[1, 1, 1, 0, 0, 0, 1], [2, 2, 1, 0, 0, 0, 1]]))
        windows = []
        with mock.patch.object(recorder, '_draw_text_with_shadow') as text:
            for step in range(6):
                recorder.capture(step, state)
                windows.append(env.overlay_state['window'])
            labels = [call.args[1] for call in text.call_args_list]
        self.assertEqual(windows, ['1*', '1*', '2', '2', '2', '2 + 2*'])
        self.assertIn('GT window: 2 + 2* | Policy phase: 4 | t=0.25 s', labels)
        self.assertTrue(any('GT: L grasp' in label for label in labels))
        self.assertIn('left', labels)
        self.assertIn('right', labels)
        self.assertNotIn('affordance', env.overlay_state['points_3d'])
        np.testing.assert_array_equal(env.overlay_state['points_3d']['left_tip'], state['tip_pose'][0, :3])
        np.testing.assert_array_equal(env.overlay_state['points_3d']['right_tip'], state['tip_pose'][1, :3])
        self.assertEqual(motion.step.call_count, 5)  # No rotation at n0; none at GT-only boundaries.
        self.assertEqual(cam.handle_explicitly.call_count, 6)
        self.assertEqual(len(recorder._current_snaps), 6)
        np.testing.assert_allclose(recorder.times, np.arange(6) * .05)
        state['affordance_pose'] = state['contact_pose']
        state['policy_phase'] = 5
        with mock.patch.object(recorder, '_draw_text_with_shadow') as text:
            recorder.capture(6, state)
        self.assertIn('affordance', env.overlay_state['points_3d'])
        self.assertTrue(any('Policy phase: Complete' in call.args[1] for call in text.call_args_list))

    def test_partial_video_uses_actual_duration_and_off_grid_endpoint(self):
        recorder = runtime.KeyInteractionRecorder.__new__(runtime.KeyInteractionRecorder)
        recorder._fps, recorder.times = 30, [0., .05, .10, .15]
        frames = [object() for _ in recorder.times]
        recorder._current_snaps = frames
        with mock.patch.object(runtime.TaskRecorder, 'save'):
            recorder.save_aligned('unused.mp4', 'Instruction')
        self.assertEqual(recorder._current_snaps, [frames[0], frames[0], frames[1], frames[2], frames[3]])
        self.assertLessEqual(len(recorder._current_snaps) / 30 - .15, 1 / 30)


if __name__ == '__main__':
    unittest.main()
