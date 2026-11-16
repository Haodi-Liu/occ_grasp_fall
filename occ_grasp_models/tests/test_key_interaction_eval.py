"""Step-4 timing, handover and partial-result regressions, without a model service."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from omegaconf import OmegaConf
from rlbench.backend.scene import Scene
from rlbench.backend.exceptions import InvalidActionError
from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper
from rlbench.action_modes.arm_action_modes import BimanualEndEffectorPoseViaPlanning
from yarr.agents.agent import ActResult

from helpers.key_interaction import score_episode, write_npz
from helpers import key_interaction_runtime as runtime
from helpers.key_interaction_policies import OCCAdapter
from agents.openpi_policy.agent import OpenPIPolicyAgent
import eval_key_interaction as evaluate


def case():
    n = np.asarray([0, 1, 2, 22, 23, 24])
    pose = np.tile([0., 0., 0., 0., 0., 0., 1.], (len(n), 1))
    reference = dict(physics_step=n, raw_observation_row=np.arange(len(n)),
                     raw_command_row=np.arange(len(n)), clean_phase=np.asarray([1, 1, 1, 2, 2, 2]),
                     tip_pose=np.stack([pose.copy(), pose.copy()], axis=1),
                     contact_pose=pose.copy(), grasp_pose=pose.copy(),
                     mask_1star=np.asarray([False, True, True, False, False, False]),
                     mask_2=np.asarray([False, False, False, True, True, True]),
                     mask_2star=np.asarray([False, False, False, False, True, True]))
    bounds = {k: dict(physics_step=int(n[j]), effective_node=j) for k,j in
              [('n0',1), ('f1',2), ('b2',3), ('g2',4), ('nf',5)]}
    entry = dict(task='sample_task', episode_id=4, reference_id='test_reference', sim_dt=.05,
                 roles=dict(grasper='right', pusher='left'), windows=dict(bounds=bounds,budget_steps=23))
    return reference, entry


def calibrated_case(reference, entry):
    # Deliberately different from the original GT elapsed times [0, 1, 21, 22, 23].
    schedule = dict(effective_node=np.arange(1, 6), gt_physics_step=reference['physics_step'][1:],
                    elapsed_physics_steps=np.array([0, 3, 18, 21, 23]))
    record = dict(executor='ee', calibration_id='fixed_clock', calibration_status='complete', expected_physics_steps=23)
    return record, schedule


class Gripper:
    def __init__(self, close_steps=1):
        self.close_steps = close_steps
        self.calls, self.attached = [], []
        self.joints = [None, None]

    def get_open_amount(self):
        return [1., 1.]

    def actuate(self, target, velocity):
        self.calls.append(target)
        return len(self.calls) >= self.close_steps

    def release(self):
        self.calls.append('release')
        self.attached.clear()

    def grasp(self, target):
        self.attached.append(target)

    def get_grasped_objects(self):
        return self.attached

    def set_joint_target_velocities(self, values):
        self.velocities = values


class PolicyScene(Scene):
    def __init__(self, close_steps=1):
        self.steps = self.evaluations = 0
        self._before_step_callback = self._step_callback = None
        self.pyrep = SimpleNamespace(step=self.physics)
        self.task = SimpleNamespace(step=lambda: None, success=lambda: (True, True),
                                    get_graspable_objects=lambda: ['target'])
        self.robot = SimpleNamespace(right_gripper=Gripper(close_steps), left_gripper=Gripper(close_steps))
        for side in runtime.SIDES:
            setattr(self.robot, side+'_arm', mock.Mock(get_joint_positions=lambda: np.zeros(7)))

    def physics(self):
        self.steps += 1

    def update_phase(self):
        self.evaluations += 1

    def state(self, *args):
        return dict(tip_pose=np.tile([0.,0.,0.,0.,0.,0.,1.],(2,1)),
                    contact_pose=np.asarray([0.,0.,0.,0.,0.,0.,1.]),
                    grasp_pose=np.asarray([0.,0.,0.,0.,0.,0.,1.]),
                    policy_phase=1 if self.steps % 2 else 2,
                    attached_objects_json=json.dumps({s:getattr(self.robot,s+'_gripper').attached for s in runtime.SIDES}))


class PolicyWindowTest(unittest.TestCase):
    def run_window(self, scene, mode, adapter=None, recorder=None, schedule=None):
        reference, entry = case()
        schedule = schedule if schedule is not None else calibrated_case(reference, entry)[1]
        obs = mock.Mock(return_value=object())
        env = SimpleNamespace(_task=SimpleNamespace(_scene=scene,_action_mode=mode,get_observation=obs),
                              _update_phase_evaluation=scene.update_phase)
        adapter = adapter or mock.Mock(act=mock.Mock(return_value=ActResult(np.zeros(mode.action_shape(scene)))))
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(runtime,'read_physical_state',side_effect=scene.state):
            trace, result = runtime.run_policy_window(env,adapter,reference,entry,schedule,{}, {},directory,recorder)
            with np.load(Path(directory)/'trace.npz',allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['elapsed_physics_steps'],trace['elapsed_physics_steps'])
        self.assertIsNone(scene._before_step_callback)
        self.assertIsNone(scene._step_callback)
        self.assertIsNone(mode.gripper_action_mode.budget)
        return trace, result, adapter, obs

    @staticmethod
    def simple_mode(action):
        return SimpleNamespace(gripper_action_mode=runtime.KeyInteractionGripper(),action=action,action_shape=lambda scene:1)

    def test_sparse_gt_times_ignore_action_boundaries_and_video_does_not_change_clock(self):
        outputs=[]
        for video in (None,mock.Mock()):
            scene=PolicyScene()
            def action(s,a):
                for _ in range(7): s.step()
            trace,result,adapter,obs=self.run_window(scene,self.simple_mode(action),recorder=video)
            np.testing.assert_array_equal(trace['gt_physics_step'],[1,2,22,23,24])
            np.testing.assert_array_equal(trace['elapsed_physics_steps'],[0,3,18,21,23])
            np.testing.assert_array_equal(trace['score'],[False,True,True,True,True])
            self.assertEqual(scene.steps,23)
            self.assertEqual(scene.evaluations,23)
            self.assertEqual(result['phase_updates'],23)
            self.assertTrue(result['task_success_seen'])
            self.assertEqual(adapter.act.call_count,4)
            self.assertEqual(obs.call_count,4)
            self.assertEqual(result['stop_reason'],'window_finished')
            if video is not None:
                self.assertEqual([call.args[0] for call in video.capture.call_args_list],list(range(24)))
            outputs.append(trace)
        for key in outputs[0]: np.testing.assert_array_equal(outputs[0][key],outputs[1][key])

    def test_zero_progress_and_recoverable_errors_hold_once_without_resetting_agent(self):
        scene=PolicyScene()
        def action(s,a):
            if s.steps%2: raise InvalidActionError('unreachable')
        trace,result,adapter,_=self.run_window(scene,self.simple_mode(action))
        self.assertEqual(scene.steps,23)
        self.assertEqual(result['policy_action_calls'],23)
        self.assertEqual(sum(e['kind']=='zero_progress' for e in result['errors']),23)
        self.assertEqual(sum(e['kind']=='recoverable_action_error' for e in result['errors']),11)
        adapter.reset.assert_not_called()
        self.assertEqual(scene.robot.left_gripper.calls,[])
        self.assertEqual(scene.robot.left_gripper.velocities,[0.,0.])

    def test_technical_interruption_keeps_actual_partial_nodes(self):
        scene=PolicyScene()
        def action(s,a):
            for _ in range(5): s.step()
            raise ConnectionError('service lost')
        trace,result,_,_=self.run_window(scene,self.simple_mode(action))
        self.assertEqual(result['stop_reason'],'technical_interruption')
        self.assertEqual(result['executed_physics_steps'],5)
        np.testing.assert_array_equal(trace['gt_physics_step'],[1,2])
        np.testing.assert_array_equal(trace['elapsed_physics_steps'],[0,3])
        self.assertEqual(scene.evaluations,5)

    def test_real_planner_and_gripper_boundary_cases(self):
        for path_steps,close_steps,attached in [(100,1,False),(23,1,False),(20,10,False),(20,3,True)]:
            with self.subTest(path_steps=path_steps,close_steps=close_steps):
                scene=PolicyScene(close_steps)
                arm=BimanualEndEffectorPoseViaPlanning(stop_on_task_success=False)
                def path(*args):
                    calls=[0]
                    def step():
                        calls[0]+=1
                        return calls[0]>=path_steps
                    return SimpleNamespace(step=step)
                arm.get_path=path
                mode=BimanualMoveArmThenGripper(arm,runtime.KeyInteractionGripper())
                action=np.tile([0.,0.,0.,0.,0.,0.,1.,0.,1.],2)
                adapter=mock.Mock(act=mock.Mock(return_value=ActResult(action)))
                with mock.patch('torch.cuda.synchronize'):
                    trace,result,_,_=self.run_window(scene,mode,adapter)
                self.assertEqual(scene.steps,23)
                self.assertEqual(scene.evaluations,23)
                self.assertEqual(result['policy_action_calls'],1)
                last=json.loads(str(trace['attached_objects_json'][-1]))
                self.assertEqual(bool(last['right']),attached)
                if path_steps>=23:
                    self.assertEqual(scene.robot.right_gripper.calls,[])

    def test_ordinary_planner_still_stops_on_task_success(self):
        scene=PolicyScene()
        arm=BimanualEndEffectorPoseViaPlanning()
        arm.get_path=lambda *args:SimpleNamespace(step=lambda:False)
        action=np.tile([0.,0.,0.,0.,0.,0.,1.],2)
        with mock.patch('torch.cuda.synchronize'):
            arm.action(scene,action,[True,True])
        self.assertEqual(scene.steps,1)

    def test_video_error_preserves_numeric_trace(self):
        scene=PolicyScene()
        def action(s,a): s.step()
        recorder=mock.Mock(capture=mock.Mock(side_effect=RuntimeError('camera')))
        trace,result,_,_=self.run_window(scene,self.simple_mode(action),recorder=recorder)
        self.assertEqual(result['executed_physics_steps'],23)
        self.assertIn('camera',result['video_error'])
        self.assertEqual(recorder.capture.call_count,1)

    def test_calibration_can_extend_budget_without_changing_gt_nodes(self):
        reference, entry = case()
        schedule = calibrated_case(reference, entry)[1]
        schedule['elapsed_physics_steps'] = np.array([0, 7, 31, 40, 47])
        scene = PolicyScene()
        trace, result, _, _ = self.run_window(scene, self.simple_mode(lambda s, a: s.step()), schedule=schedule)
        self.assertEqual(scene.steps, 47)
        self.assertEqual(result['expected_physics_steps'], 47)
        np.testing.assert_array_equal(trace['effective_node'], np.arange(1, 6))
        score, _ = score_episode(reference, entry['windows'], entry['roles'], trace, schedule)
        self.assertTrue(score['complete'])
        bad = dict(trace, elapsed_physics_steps=np.array([0, 1, 21, 22, 23]))
        with self.assertRaisesRegex(ValueError, 'fixed calibration'):
            score_episode(reference, entry['windows'], entry['roles'], bad, schedule)


class ScoringAndFailureTest(unittest.TestCase):
    def setUp(self):
        self.reference,self.entry=case()
        self.calibration, self.schedule = calibrated_case(self.reference, self.entry)
        self.trace={k:v[1:].copy() for k,v in self.reference.items() if k.endswith('_pose')}
        self.trace.update(self.schedule)

    def test_window_means_are_equal_weighted_and_handover_is_excluded_once(self):
        self.trace['tip_pose'][0,:,0]=100
        self.trace['tip_pose'][1,0,0]=1
        self.trace['tip_pose'][2:,0,0]=3
        self.trace['tip_pose'][3:,1,0]=2
        result,_=score_episode(self.reference,self.entry['windows'],self.entry['roles'],self.trace)
        self.assertEqual(result['scores']['assist_pos_m'],2.)
        self.assertEqual(result['scores']['grasp_pos_m'],2.)
        self.assertEqual([w['expected_nodes'] for w in result['windows'].values()],[1,3,2])

    def test_world_transform_and_quaternion_sign_do_not_change_relative_error(self):
        from scipy.spatial.transform import Rotation
        rotation=Rotation.from_euler('xyz',[.1,.4,-.6])
        for key,value in self.trace.items():
            if not key.endswith('_pose'): continue
            value[...,:3]=rotation.apply(value[...,:3].reshape(-1,3)).reshape(value[...,:3].shape)+[.2,-.5,1.]
            value[...,3:]=-(rotation*Rotation.from_quat(value[...,3:].reshape(-1,4))).as_quat().reshape(value[...,3:].shape)
        result,_=score_episode(self.reference,self.entry['windows'],self.entry['roles'],self.trace)
        np.testing.assert_allclose(list(result['scores'].values()),0.,atol=1e-12)

    def test_missing_trace_has_no_scores_and_crash_reports_only_confirmed_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            entry=dict(self.entry,reference=str(path/'reference.npz'))
            write_npz(entry['reference'],self.reference)
            result=evaluate.interrupted_result(entry,path/'missing.npz',-11,'act', self.calibration, self.schedule)
            self.assertIsNone(result['scores'])
            self.assertIsNone(result['executed_physics_steps'])
            self.assertEqual(result['last_confirmed_physics_steps'],0)
            trace={k:v[:2] for k,v in self.trace.items()}
            write_npz(path/'trace.npz',trace)
            result=evaluate.interrupted_result(entry,path/'trace.npz',-11,'act', self.calibration, self.schedule)
            self.assertEqual(result['last_confirmed_physics_steps'],3)
            self.assertIsNone(result['scores'])
            self.assertEqual(result['windows']['1star']['coverage'],1.)
            self.assertEqual(result['windows']['2']['coverage'],0.)

    def test_invalid_times_and_measured_quaternions_are_not_repaired(self):
        for steps in ([1,2,2,23,24],[1,2,21,23,24],[1,2,22,23,24.5]):
            with self.subTest(steps=steps),self.assertRaises(ValueError):
                score_episode(self.reference,self.entry['windows'],self.entry['roles'],dict(self.trace,gt_physics_step=np.asarray(steps)))
        self.trace['tip_pose'][1,0,3:]=0
        with self.assertRaises(ValueError):
            score_episode(self.reference,self.entry['windows'],self.entry['roles'],self.trace)

    def test_child_failure_retains_manifest_entry_and_does_not_reuse_old_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            config=OmegaConf.create(dict(output_root=directory,runtime=dict(manifest_sha256='frozen')))
            entry=dict(self.entry,reference=str(Path(directory)/'reference.npz'))
            write_npz(entry['reference'],self.reference)
            out=evaluate.episode_output(config,'act',entry)
            out.mkdir(parents=True)
            (out/'result.json').write_text('{"complete": true}')
            write_npz(out/'trace.npz',self.trace)
            (out/'key_interaction.mp4').write_bytes(b'stale')
            with mock.patch.object(evaluate.subprocess,'run',return_value=SimpleNamespace(returncode=-11)), \
                    mock.patch.object(evaluate, 'load_calibration', return_value=(self.calibration, self.schedule)):
                results=evaluate.run_children(config,'act',[entry],Path(directory)/'resolved.yaml',False)
            self.assertEqual(len(results),1)
            self.assertIsNone(results[0]['scores'])
            self.assertEqual(results[0]['last_confirmed_physics_steps'],0)
            self.assertFalse((out/'key_interaction.mp4').exists())

    def test_child_crash_after_numeric_save_preserves_scores_and_marks_unfinished_video(self):
        with tempfile.TemporaryDirectory() as directory:
            config=OmegaConf.create(dict(output_root=directory,runtime=dict(manifest_sha256='frozen')))
            entry=dict(self.entry,reference=str(Path(directory)/'reference.npz'))
            write_npz(entry['reference'],self.reference)
            scores,_=score_episode(self.reference,entry['windows'],entry['roles'],self.trace)
            saved=dict(scores,stop_reason='window_finished',executed_physics_steps=23,
                       expected_physics_steps=23,video_status='pending')
            def child(*args,**kwargs):
                out=evaluate.episode_output(config,'act',entry)
                evaluate.write_json(out/'result.json',saved)
                return SimpleNamespace(returncode=-11)
            with mock.patch.object(evaluate.subprocess,'run',side_effect=child), \
                    mock.patch.object(evaluate, 'load_calibration', return_value=(self.calibration, self.schedule)):
                result=evaluate.run_children(config,'act',[entry],Path(directory)/'resolved.yaml',True)[0]
            self.assertEqual(result['scores'],saved['scores'])
            self.assertTrue(result['complete'])
            self.assertEqual(result['executed_physics_steps'],23)
            self.assertEqual(result['video_status'],'error')


class HandoverInputTest(unittest.TestCase):
    def test_occ_history_repeats_n0_and_uses_policy_action_index(self):
        adapter=OCCAdapter.__new__(OCCAdapter)
        adapter.torch,adapter.device,adapter.policy_id=torch,torch.device('cpu'),'act'
        adapter.agent=mock.Mock()
        adapter.timesteps,adapter.history=2,None
        env=mock.Mock(policy_observation=mock.Mock(side_effect=[dict(state=np.array([4.]),lang_goal='test'),
                                                               dict(state=np.array([5.]),lang_goal='test')]))
        adapter.act(object(),env,0)
        first=adapter.agent.act.call_args.args[1]['state'].clone()
        adapter.act(object(),env,1)
        second=adapter.agent.act.call_args.args[1]['state']
        np.testing.assert_array_equal(first.numpy(),[[[4.],[4.]]])
        np.testing.assert_array_equal(second.numpy(),[[[4.],[5.]]])
        self.assertEqual([call.args[1] for call in env.policy_observation.call_args_list],[0,1])
        adapter.reset(dict(left=0.,right=1.))
        self.assertIsNone(adapter.history)

    def test_policy_input_drops_oracle_and_openpi_reset_primes_hysteresis(self):
        env=runtime.KeyInteractionEnv.__new__(runtime.KeyInteractionEnv)
        env._lang_goal='instruction'
        env.extract_obs=mock.Mock(return_value=dict(oracle_phase_state=np.ones(4),task_id=3,low_dim_state=np.zeros(4)))
        obs=env.policy_observation(object(),0)
        self.assertNotIn('oracle_phase_state',obs)
        self.assertEqual(obs['task_id'],0)
        self.assertEqual(obs['lang_goal'],'instruction')
        agent=OpenPIPolicyAgent.__new__(OpenPIPolicyAgent)
        agent._client=None
        agent.reset()
        agent.prime_gripper_state(0.,1.)
        self.assertEqual((agent._last_gripper_left,agent._last_gripper_right),(0.,1.))
        with self.assertRaises(ValueError): agent.prime_gripper_state(.4,1.)


if __name__=='__main__':
    unittest.main()
