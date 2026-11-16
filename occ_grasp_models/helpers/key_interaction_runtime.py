"""Expert restoration and bounded policy execution; imported only in workers."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf
from pyrep.backend import sim
from pyrep.const import RenderMode
from pyrep.errors import IKError, ConfigurationPathError
from pyrep.objects import Dummy, VisionSensor
from rlbench.action_modes.gripper_action_modes import BimanualDiscrete
from rlbench.backend.exceptions import InvalidActionError
from yarr.envs.rlbench_env import RLBenchEnv
from yarr.utils.video_utils import CircleCameraMotion, TaskRecorder

from helpers.custom_rlbench_env import CustomRLBenchEnv, STRATEGY_NAMES
from helpers.key_interaction import (
    SIDES, PhysicsStepBudget, WindowFinished, executor_for_policy, pose_array,
    validate_schedule, write_npz)


class KeyInteractionGripper(BimanualDiscrete):
    def __init__(self):
        super().__init__()
        self.budget = None

    def action(self, scene, action):
        if self.budget is not None:
            self.budget.before_gripper_action()
        return super().action(scene, action)


class KeyInteractionEnv(CustomRLBenchEnv):
    def launch(self):
        # Ordinary Custom callbacks/cameras must not advance replay evaluation.
        RLBenchEnv.launch(self)
        self.overlay_state = {}

    def restore_reference(self, demo, instruction):
        descriptions, obs = self._task.reset_to_demo(demo, restore_scene=True)
        if descriptions[0] != instruction:
            raise ValueError('Source/live task instruction mismatch')
        self._lang_goal = instruction
        self._i = 0
        self._reset_oracle_phase_state()
        return obs

    def get_env_overlay_state(self, include_phase=True):
        return dict(self.overlay_state)

    def policy_observation(self, obs, action_step):
        result = self.extract_obs(obs, t=action_step)
        result.pop('oracle_phase_state', None)
        result['lang_goal'] = self._lang_goal
        # The existing PPI prompt lookup uses the single-task configuration.
        result['task_id'] = np.int32(0)
        return result


def make_action_mode(executor):
    """Calibration and policy rollouts use the same execution chain."""
    from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper, BimanualJointPositionActionMode
    from rlbench.action_modes.arm_action_modes import BimanualEndEffectorPoseViaPlanning, BimanualJointPosition
    gripper = KeyInteractionGripper()
    if executor == 'joint':
        return BimanualJointPositionActionMode(BimanualJointPosition(), gripper)
    if executor != 'ee':
        raise ValueError('Unknown executor: ' + executor)
    arm = BimanualEndEffectorPoseViaPlanning(stop_on_task_success=False)
    arm.set_callable_each_step(None)
    return BimanualMoveArmThenGripper(arm, gripper)


def make_reference_environment(entry, config, executor='joint'):
    from rlbench.backend.utils import task_file_to_task_class
    from rlbench.observation_config import ObservationConfig
    return KeyInteractionEnv(
        task_class=task_file_to_task_class(entry['task'], bimanual=True),
        observation_config=ObservationConfig(camera_configs={}, gripper_joint_positions=True,
                                             task_low_dim_state=False, record_bimanual_action_commands=False),
        action_mode=make_action_mode(executor), episode_length=entry['windows']['budget_steps'] + 1,
        headless=config.runtime.headless, record_every_n=0, time_in_state=False)


def make_environment(policy_id, model_cfg, task_name, config, budget_steps):
    from rlbench.backend.utils import task_file_to_task_class
    from rlbench.observation_config import ObservationConfig, CameraConfig
    from helpers.observation_utils import create_obs_config
    action_mode = make_action_mode(executor_for_policy(policy_id))
    if policy_id == 'dp3':
        prep = model_cfg.preprocessing
        cameras = {name: CameraConfig(rgb=False, depth=True, point_cloud=True, mask=False,
                                      image_size=list(prep.image_size), depth_in_meters=False)
                   for name in prep.cameras}
        observation = ObservationConfig(camera_configs=cameras, joint_positions=True,
                                        gripper_pose=True, gripper_open=True, gripper_joint_positions=True,
                                        task_low_dim_state=False, record_ignore_collisions=True,
                                        record_bimanual_action_commands=False)
        encoding_length, time_in_state, language = budget_steps + 1, False, False
    else:
        observation = create_obs_config(model_cfg.rlbench.cameras, model_cfg.rlbench.camera_resolution,
                                        model_cfg.method.name, model_cfg.method.robot_name)
        observation.record_bimanual_action_commands = False
        encoding_length = int(model_cfg.rlbench.episode_length)
        time_in_state = bool(OmegaConf.select(model_cfg, 'rlbench.time_in_state', default=True))
        language = bool(model_cfg.rlbench.include_lang_goal_in_obs)
    return KeyInteractionEnv(
        task_class=task_file_to_task_class(task_name, bimanual=True), observation_config=observation,
        action_mode=action_mode, episode_length=encoding_length, dataset_root=config.data_root,
        channels_last=False, headless=config.runtime.headless, time_in_state=time_in_state,
        include_lang_goal_in_obs=language, record_every_n=0, aux_eval_cfg=None, dagger_collect_cfg=None)


def save_trace(path, rows):
    # Checkpoint each observed GT node; native crashes retain partial coverage.
    arrays = ({k: np.asarray([row[k] for row in rows]) for k in rows[0]}
              if rows else {'effective_node': np.empty(0, dtype=np.int64),
                            'gt_physics_step': np.empty(0, dtype=np.int64),
                            'elapsed_physics_steps': np.empty(0, dtype=np.int64)})
    write_npz(path, arrays)
    return arrays


def hold_current_state_one_step(scene):
    for side in SIDES:
        arm = getattr(scene.robot, side + '_arm')
        arm.set_joint_target_positions(arm.get_joint_positions())
        gripper = getattr(scene.robot, side + '_gripper')
        gripper.set_joint_target_velocities([0.0] * len(gripper.joints))
    scene.step()


def sampled_state(state, reference, entry, node, elapsed_steps):
    return dict(state, effective_node=node, gt_physics_step=int(reference['physics_step'][node]),
                elapsed_physics_steps=elapsed_steps, elapsed_s=elapsed_steps * entry['sim_dt'],
                raw_observation_row=int(reference['raw_observation_row'][node]),
                raw_command_row=int(reference['raw_command_row'][node]), score=(elapsed_steps > 0),
                gt_phase=int(reference['clean_phase'][node]),
                **{key: bool(reference[key][node]) for key in ('mask_1star', 'mask_2', 'mask_2star')})


def measured_target_action(reference, node, executor):
    """Right-first actions; EE collision flags match ACT's current interface."""
    parts = []
    for side in (1, 0):
        opened = float(reference['gripper_open'][node, side])
        if opened not in (0., 1.):
            raise ValueError('Expected recorded binary gripper_open')
        if executor == 'ee':
            pose = reference['tip_pose'][node, side].copy()
            pose[3:] /= np.linalg.norm(pose[3:])
            parts.append(np.r_[pose, opened, 1.0])
        elif executor == 'joint':
            parts.append(np.r_[reference['joint_positions'][node, side], opened])
        else:
            raise ValueError('Unknown executor: ' + executor)
    return np.concatenate(parts)


def run_calibration_window(env, reference, entry, executor, points, handles, output_dir, recorder=None):
    """Finish each measured GT target naturally; record time, never replace GT geometry."""
    scene = env._task._scene
    mode = env._task._action_mode
    j0, jf = (entry['windows']['bounds'][k]['effective_node'] for k in ('n0', 'nf'))
    rows, errors = [], []
    node, phase_updates, video_error = j0, 0, None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def capture(step, advance=True):
        nonlocal recorder, video_error, phase_updates
        if advance:
            env._update_phase_evaluation()
            phase_updates += 1
        if recorder is not None:
            try:
                recorder.capture(step, read_physical_state(scene, points, handles), gt_node=node)
            except Exception as exc:
                video_error, recorder = repr(exc), None

    def checkpoint():
        state = read_physical_state(scene, points, handles)
        rows.append(sampled_state(state, reference, entry, node, clock.completed))
        trace = save_trace(output_dir / 'trace.npz', rows)
        schedule = {key: trace[key] for key in ('effective_node', 'gt_physics_step', 'elapsed_physics_steps')}
        write_npz(output_dir / 'schedule.npz', schedule)

    # No guessed time multiplier: the current executor determines target durations.
    clock = PhysicsStepBudget(None, capture)
    mode.gripper_action_mode.budget = clock
    stop_reason = 'calibration_finished'
    try:
        checkpoint()
        capture(0, advance=False)
        scene.register_before_step_callback(clock.before_step)
        scene.register_step_callback(clock.after_step)
        for node in range(j0 + 1, jf + 1):
            before = clock.completed
            mode.action(scene, measured_target_action(reference, node, executor))
            if clock.completed == before:
                raise RuntimeError('GT target completed without physical advancement')
            clock.flush()  # Includes attachments performed after the last physics step.
            checkpoint()
    except Exception as exc:
        stop_reason = 'technical_interruption'
        errors.append(dict(effective_node=node, physics_step=clock.completed, error=repr(exc)))
    finally:
        try:
            clock.flush()
        finally:
            scene.register_step_callback(None)
            scene.register_before_step_callback(None)
            mode.gripper_action_mode.budget = None
    trace = save_trace(output_dir / 'trace.npz', rows)
    schedule = {key: trace[key] for key in ('effective_node', 'gt_physics_step', 'elapsed_physics_steps')}
    return trace, schedule, dict(stop_reason=stop_reason, executed_physics_steps=clock.completed,
        executed_physical_seconds=clock.completed * entry['sim_dt'], phase_updates=phase_updates,
        completed_targets=len(rows) - 1, expected_targets=jf - j0, errors=errors, video_error=video_error)


def run_policy_window(env, adapter, reference, entry, schedule, points, handles, output_dir, recorder=None):
    scene = env._task._scene
    windows = entry['windows']
    budget_steps = validate_schedule(reference, windows, schedule)
    sample_nodes = {int(step): int(j) for step, j in
                    zip(schedule['elapsed_physics_steps'], schedule['effective_node'])}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, errors, success_steps = [], [], []
    video_error = None
    phase_updates = 0

    def capture(step, advance=True):
        nonlocal recorder, video_error, phase_updates
        if advance:
            env._update_phase_evaluation()
            phase_updates += 1
        state = read_physical_state(scene, points, handles)
        # The supported tasks use a read-only height condition for ordinary success.
        if scene.task.success()[0]:
            success_steps.append(step)
        if step in sample_nodes:
            j = sample_nodes[step]
            rows.append(sampled_state(state, reference, entry, j, step))
            save_trace(output_dir / 'trace.npz', rows)
        if recorder is not None:
            try:
                recorder.capture(step, state)
            except Exception as exc:
                video_error = repr(exc)
                recorder = None

    budget = PhysicsStepBudget(budget_steps, capture)
    action_mode = env._task._action_mode
    gripper = action_mode.gripper_action_mode
    gripper.budget = budget
    action_step = policy_calls = 0
    stop_reason = 'window_finished'
    try:
        capture(0, advance=False)
        scene.register_before_step_callback(budget.before_step)
        scene.register_step_callback(budget.after_step)
        obs = env._task.get_observation()
        while not budget.exhausted:
            before = budget.completed
            policy_calls += 1
            try:
                act = adapter.act(obs, env, action_step)
                action = np.asarray(act.action)
                if action.shape != (action_mode.action_shape(scene),) or not np.isfinite(action).all():
                    raise InvalidActionError('Invalid policy action shape or non-finite values')
                # Skip ordinary env.step's exception -> terminal conversion and extra observation.
                action_mode.action(scene, action)
            except (IKError, ConfigurationPathError, InvalidActionError) as exc:
                errors.append(dict(action_step=action_step, physics_step=budget.completed,
                                   kind='recoverable_action_error', error=repr(exc)))
            if budget.completed == before:
                errors.append(dict(action_step=action_step, physics_step=before, kind='zero_progress'))
                hold_current_state_one_step(scene)
            budget.flush()
            action_step += 1
            if not budget.exhausted:
                obs = env._task.get_observation()
    except WindowFinished:
        pass
    except Exception as exc:
        stop_reason = 'technical_interruption'
        errors.append(dict(action_step=action_step, physics_step=budget.completed,
                           kind='technical_interruption', error=repr(exc)))
    finally:
        try:
            budget.flush()
        except Exception as exc:
            stop_reason = 'technical_interruption'
            errors.append(dict(kind='final_sample_error', error=repr(exc)))
        finally:
            scene.register_step_callback(None)
            scene.register_before_step_callback(None)
            gripper.budget = None
    trace = save_trace(output_dir / 'trace.npz', rows)
    return trace, dict(stop_reason=stop_reason, executed_physics_steps=budget.completed,
                      expected_physics_steps=budget_steps, policy_action_calls=policy_calls,
                      executed_physical_seconds=budget.completed * entry['sim_dt'],
                      expected_physical_seconds=budget_steps * entry['sim_dt'],
                      phase_updates=phase_updates, task_success_seen=bool(success_steps),
                      success_steps=success_steps, errors=errors, video_error=video_error)


@dataclass
class ControlState:
    previous: dict
    open_done: dict = field(default_factory=lambda: dict.fromkeys(SIDES, False))


def initialize_control(scene, command):
    """OpenPI v3 holding targets and gripper history, without physical advancement."""
    for side, offset in (('left', 0), ('right', 8)):
        getattr(scene.robot, side + '_arm').set_joint_target_positions(command[offset:offset + 7])
        gripper = getattr(scene.robot, side + '_gripper')
        gripper._prev_positions = [None] * len(gripper.joints)
        gripper._prev_vels = [None] * len(gripper.joints)
        gripper.set_joint_target_velocities([0.0] * len(gripper.joints))
    return ControlState(previous={'left': float(command[7]), 'right': float(command[15])})


def execute_expert_command(scene, command, control, physics_steps, grasper):
    """Transplant OpenPI enablement_sim_worker.execute_command's v3 ordering."""
    sides = {'left': command[:8], 'right': command[8:]}
    for side in ('right', 'left'):
        getattr(scene.robot, side + '_arm').set_joint_target_positions(sides[side][:7])
        target = float(sides[side][7])
        if target != control.previous[side]:
            control.open_done[side] = False
        control.previous[side] = target
    for _ in range(physics_steps):
        ready_to_grasp = False
        for side in ('right', 'left'):
            target = float(sides[side][7])
            if target == 1.0:
                scene.robot.release_gripper(side)
                if not control.open_done[side]:
                    control.open_done[side] = bool(scene.robot.actutate_gripper(target, 0.04, side))
            else:
                done = scene.robot.actutate_gripper(target, 0.04, side)
                if side == grasper and done:
                    ready_to_grasp = True
        scene.step()
        if ready_to_grasp:
            for obj in scene.task.get_graspable_objects():
                scene.robot.grasp(obj, grasper)
    return physics_steps


def replay_prefix(scene, reference, roles, stop_node, settle_steps, sim_dt, on_node=None):
    if (isinstance(settle_steps, bool) or not isinstance(settle_steps, (int, np.integer))
            or settle_steps < 0):
        raise ValueError('settle_steps must be a nonnegative integer')
    if scene.task.get_role_assignment() != roles:
        raise ValueError('Restored roles differ from source Scheme')
    dt = float(scene.pyrep.get_simulation_timestep())
    if not np.isclose(dt, sim_dt, rtol=1e-6, atol=0):
        raise ValueError('Source/simulator timestep mismatch')
    scene.register_step_callback(None)
    scene.register_before_step_callback(None)
    commands = reference['commanded_joint16']
    control = initialize_control(scene, commands[0])
    before_settle = float(sim.simGetSimulationTime())
    for _ in range(settle_steps):
        scene.step()  # No actuate, attachment or evaluator update during settling.
    origin = float(sim.simGetSimulationTime())
    if not np.isclose(origin - before_settle, settle_steps * dt, rtol=0,
                      atol=max(1e-5, settle_steps * dt * 1e-6)):
        raise RuntimeError('Initial settling advanced an unexpected amount of time')
    executed = 0
    if on_node is not None:
        on_node(0)
    for node in range(1, stop_node + 1):
        executed += execute_expert_command(scene, commands[node], control,
                                          int(reference['delta_physics_steps'][node]), roles['grasper'])
        scene.task.evaluate_phase_and_get_labels()
        expected = int(reference['physics_step'][node] - reference['physics_step'][0])
        elapsed = float(sim.simGetSimulationTime()) - origin
        if executed != expected or not np.isclose(
                elapsed, expected * dt, rtol=0, atol=max(1e-5, expected * dt * 1e-6)):
            raise RuntimeError('Expert physical clock mismatch at node %d' % node)
        if on_node is not None:
            on_node(node)
    return control  # Preserve controller state at n0; no second settle/reset.


def resolve_points(scene, point_sources, has_affordance):
    objects = {obj.get_name(): obj for obj, _ in scene.task._initial_objs_in_scene}
    names = {'contact': point_sources['contact_source'], 'grasp': 'grasp_pt'}
    if has_affordance:
        names['affordance'] = point_sources['affordance_source']
    return {key: objects[name] for key, name in names.items()}


def robot_contact_handles(scene):
    # As in OpenPI: DualPanda has a shared model root, so use each first joint.
    result = {}
    for side in SIDES:
        handles = set()
        arm = getattr(scene.robot, side + '_arm')
        for component in (arm.joints[0], getattr(scene.robot, side + '_gripper')):
            handles.add(component.get_handle())
            handles.update(obj.get_handle() for obj in component.get_objects_in_tree())
        result[side] = handles
    if result['left'] & result['right']:
        raise ValueError('Overlapping robot contact handles')
    return result


def read_physical_state(scene, points, contact_handles):
    target = scene.task.target_object
    contacts = target.get_contact()
    progress = scene.task.get_phase_progress()  # Cached; never advances conditions.
    attached = {s: [o.get_name() for o in getattr(scene.robot, s + '_gripper').get_grasped_objects()]
                for s in SIDES}
    state = dict(
        tip_pose=pose_array([getattr(scene.robot, s + '_arm').get_tip().get_pose() for s in SIDES], (2, 7)),
        joint_positions=np.asarray([getattr(scene.robot, s + '_arm').get_joint_positions() for s in SIDES]),
        finger=np.asarray([getattr(scene.robot, s + '_gripper').get_joint_positions() for s in SIDES]),
        target_pose=pose_array(target.get_pose(), (7,)), target_velocity=np.asarray(target.get_velocity()),
        attached_target=np.asarray([target.get_name() in attached[s] for s in SIDES]),
        attached_objects_json=json.dumps(attached, sort_keys=True),
        contact_counts=np.asarray([sum(bool(set(c['contact_handles']) & contact_handles[s])
                                       for c in contacts) for s in SIDES]),
        policy_phase=int(progress['current_phase']),
        condition_status=np.asarray([progress['condition_status'][i] for i in range(1, 5)]),
        grasp_held=bool(progress['grasp_held']))
    state.update({name + '_pose': pose_array(point.get_pose(), (7,)) for name, point in points.items()})
    return state


class KeyInteractionRecorder(TaskRecorder):
    def __init__(self, env, reference, entry, policy_id, config, schedule=None):
        placeholder = Dummy('cam_cinematic_placeholder')
        camera = VisionSensor.create(list(config.resolution))
        camera.set_pose(placeholder.get_pose())
        camera.set_parent(placeholder)
        camera.set_explicit_handling(True)
        camera.set_render_mode(RenderMode.OPENGL)
        motion = CircleCameraMotion(camera, Dummy('cam_cinematic_base'), config.rotate_speed,
                                    init_rotation=np.deg2rad(config.initial_rotation_deg))
        overlay = OmegaConf.create(dict(overlay_enabled=True, overlay_source='env',
                                       overlay_draw_phase=True, overlay_draw_keypoints=True,
                                       overlay_draw_grippers=True, overlay_draw_xyz_table=False,
                                       save_video=True, save_every=1, save_start_frame=0))
        super().__init__(env, motion, fps=config.fps, overlay_cfg=overlay)
        self.reference, self.entry, self.policy_id = reference, entry, policy_id
        self.schedule = schedule
        self.times = []

    def capture(self, step, state, gt_node=None):
        if gt_node is not None:
            j = gt_node
        elif self.schedule is not None:
            i = int(np.searchsorted(self.schedule['elapsed_physics_steps'], step, side='right') - 1)
            j = int(self.schedule['effective_node'][i])
        else:  # Original-command expert tail retains its original physical clock.
            n0 = self.entry['windows']['bounds']['n0']['physics_step']
            j = int(np.searchsorted(self.reference['physics_step'], n0 + step, side='right') - 1)
        if self.reference['mask_2star'][j]:
            window = '2 + 2*'
        elif self.reference['mask_2'][j]:
            window = '2'
        else:
            window = '1*'
        points = {name: state[name + '_pose'][:3] for name in ('contact', 'grasp')}
        if 'affordance_pose' in state:
            points['affordance'] = state['affordance_pose'][:3]
        points.update(left_tip=state['tip_pose'][0, :3], right_tip=state['tip_pose'][1, :3])
        self._env.overlay_state = dict(
            points_3d=points, window=window, policy_phase=state['policy_phase'], elapsed_s=step * self.entry['sim_dt'],
            strategy_name=STRATEGY_NAMES[self._env._task._task.STRATEGY_TYPE],
            gt_arm_roles=self.entry['roles'], gt_arm_scheme=self.entry['roles']['grasper'] + '_grasper')
        if step > 0:
            self._cam_motion.step()
        self._cam_motion.cam.handle_explicitly()
        frame = (self._cam_motion.cam.capture_rgb() * 255).astype(np.uint8)
        self._current_snaps.append(self._apply_overlay(frame, None))
        self.times.append(step * self.entry['sim_dt'])

    def _draw_state_text(self, frame, state):
        phase = state['policy_phase']
        label = 'Complete' if phase == 5 else str(phase)
        actor = 'Expert' if self.policy_id == 'expert' else ('Calibration' if self.policy_id.startswith('gt_') else 'Policy')
        lines = [
            '%s | %s | %s | %s' % (self.policy_id, self.entry['task'], state['strategy_name'],
                                   self._format_gt_arm_scheme_label(state)),
            'GT window: %s | %s phase: %s | t=%.2f s' %
            (state['window'], actor, label, state['elapsed_s'])]
        scale = frame.shape[1] / 1280.0
        for i, text in enumerate(lines):
            self._draw_text_with_shadow(frame, text, (int(20 * scale), int((35 + 35 * i) * scale)),
                                        cv2.FONT_HERSHEY_DUPLEX, .65 * scale, (255, 255, 255), 2)

    def save_aligned(self, path, instruction):
        if not self.times:
            return
        duration = self.times[-1]
        count = int(np.floor(duration * self._fps + 1e-8)) + 1
        targets = np.arange(count) / self._fps
        targets[-1] = duration
        rows = np.searchsorted(self.times, targets, side='right') - 1
        frames = self._current_snaps
        self._current_snaps = [frames[int(row)] for row in rows]
        self._current_frame_indices = list(range(count))
        super().save(str(path), instruction, reward=0)
        self.times = []
