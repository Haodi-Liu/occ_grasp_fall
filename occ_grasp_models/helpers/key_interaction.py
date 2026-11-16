"""Pure helpers for key-interaction references, recovery, KRPE and summaries."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np


SIDES = ('left', 'right')
EXECUTION_RULE = 'joint16_gt_spans_gt_grasper_open_latch_settle_v3'
CALIBRATION_RULE = 'observed_targets_current_executor_v1'
EXECUTORS = ('ee', 'joint')
KRPE_METRICS = ('assist_pos_m', 'assist_rot_deg', 'grasp_pos_m', 'grasp_rot_deg')
SUMMARY_METRICS = ('krpe',) + KRPE_METRICS


def executor_for_policy(policy_id):
    return 'joint' if policy_id == 'pi05' else 'ee'


def validate_schedule(reference, windows, schedule):
    """A fixed time for every original GT node, including the unscored handover."""
    j0, jf = (windows['bounds'][k]['effective_node'] for k in ('n0', 'nf'))
    nodes = np.arange(j0, jf + 1)
    steps = np.asarray(schedule['elapsed_physics_steps'])
    if (not np.array_equal(schedule['effective_node'], nodes)
            or not np.array_equal(schedule['gt_physics_step'], reference['physics_step'][nodes])
            or steps.shape != nodes.shape or steps.dtype.kind not in 'iu'
            or steps[0] != 0 or np.any(np.diff(steps) <= 0)):
        raise ValueError('Calibration must map every GT node to strictly increasing physical time')
    return int(steps[-1])


def load_reference_demo(episode_dir):
    """Read low-dimensional source files without launching a simulator."""
    directory = Path(episode_dir)

    def read(name):
        with (directory / name).open('rb') as stream:
            return pickle.load(stream)

    scheme_files = list(directory.glob('scheme_info_*.pkl'))
    if len(scheme_files) != 1:
        raise ValueError('Expected one scheme_info file: %s' % directory)
    scheme = read(scheme_files[0].name)
    roles = scheme['role_assignment']
    if (set(roles) != {'grasper', 'pusher'}
            or set(roles.values()) != set(SIDES)
            or scheme['active_scheme'] != roles['grasper'] + '_grasper'):
        raise ValueError('Invalid Scheme/role assignment')
    demo = read('low_dim_obs.pkl')
    if len(demo) == 0:
        raise ValueError('Empty demo')
    demo.variation_number = int(read('variation_number.pkl'))
    # Match RLBench's stored-demo loading metadata; never write back to source.
    demo.initial_observation = deepcopy(demo[0])
    demo.initial_arm_scheme = scheme
    descriptions = read('variation_descriptions.pkl')
    if not descriptions:
        raise ValueError('Empty variation descriptions')
    return demo, dict(roles), descriptions[0]


def command_from_misc(misc):
    """Build the left-first joint16 command, as in the OpenPI exporter."""
    parts = []
    for side in SIDES:
        joints = np.asarray(misc[side + '_executed_demo_joint_position_action'],
                            dtype=np.float64)
        opened = np.asarray(misc[side + '_commanded_gripper_state']).reshape(-1)
        if (joints.shape != (7,) or not np.isfinite(joints).all()
                or opened.shape != (1,) or opened[0] not in (0, 1)):
            raise ValueError('Invalid commanded action: ' + side)
        parts.extend((joints, opened))
    return np.concatenate(parts)


def build_effective_index(demo):
    """Merge only zero-time records: last observation, first command row."""
    values = [obs.misc['physics_step'] for obs in demo]
    if len(values) < 2 or any(isinstance(x, (bool, np.bool_)) or
                             not isinstance(x, (int, np.integer)) for x in values):
        raise ValueError('Missing integer physics_step')
    steps = np.asarray(values, dtype=np.int64)
    times = np.asarray([obs.misc['sim_time'] for obs in demo], dtype=np.float64)
    dts = np.asarray([obs.misc['sim_dt'] for obs in demo], dtype=np.float64)
    if (times.shape != steps.shape or dts.shape != steps.shape
            or steps[0] != 0 or np.any(np.diff(steps) < 0)
            or not np.isfinite(times).all() or np.any(times < 0)
            or not np.isfinite(dts).all() or np.any(dts <= 0)
            or not np.all(dts == dts[0])):
        raise ValueError('Invalid physical clock')
    # Local-delta tolerance from dataset_generator_bimanual._add_physics_steps:
    # the recorded clock is float32 and its precision depends on absolute uptime.
    tolerance = max(1e-6, float(np.spacing(np.float32(times.max()))))
    if (tolerance >= dts[0] / 4 or np.any(np.diff(times) < 0)
            or not np.allclose(np.diff(times), np.diff(steps) * dts[0],
                               rtol=0, atol=tolerance)):
        raise ValueError('sim_time disagrees with physics_step')
    commands = np.stack([command_from_misc(obs.misc) for obs in demo])
    starts = np.r_[0, np.flatnonzero(np.diff(steps) > 0) + 1]
    ends = np.r_[starts[1:], len(demo)]
    if len(starts) < 2:
        raise ValueError('No physical advancement')
    for start, end in zip(starts, ends):
        if not np.all(commands[start:end] == commands[start]):
            raise ValueError('Conflicting commands at physics_step=%d' % steps[start])
    effective_steps = steps[starts]
    return dict(raw_observation_row=ends - 1, raw_command_row=starts,
                physics_step=effective_steps,
                delta_physics_steps=np.r_[0, np.diff(effective_steps)])


def phase_runs(phase):
    """Run-length encode a nonempty phase sequence using half-open intervals."""
    starts = np.r_[0, np.flatnonzero(np.diff(phase) != 0) + 1]
    ends = np.r_[starts[1:], len(phase)]
    return [dict(phase=int(phase[s]), start=int(s), end=int(e))
            for s, e in zip(starts, ends)]


def clean_phases(raw_phase, persistence_frames):
    """Confirm consecutive candidates and backdate, following OpenPI's sidecar."""
    raw = np.asarray(raw_phase)
    if (raw.ndim != 1 or len(raw) == 0 or raw.dtype.kind not in 'iu'
            or not np.isin(raw, [1, 2, 3, 4]).all()
            or isinstance(persistence_frames, (bool, np.bool_))
            or not isinstance(persistence_frames, (int, np.integer))
            or persistence_frames < 1):
        raise ValueError('Expected nonempty integer phases 1..4 and positive integer persistence')
    stable, candidate, start, count = int(raw[0]), None, 0, 0
    clean = np.full(len(raw), stable, dtype=np.int8)
    for i in range(1, len(raw)):
        value = int(raw[i])
        clean[i] = stable
        if value == stable:
            candidate, count = None, 0
            continue
        if value != candidate:
            candidate, start, count = value, i, 0
        count += 1
        if count >= persistence_frames:
            clean[start:i + 1] = value
            stable, candidate, count = value, None, 0
    return clean


def validate_phase_runs(phase, min_frames):
    runs = phase_runs(phase)
    if [r['phase'] for r in runs] != [1, 2, 3, 4]:
        raise ValueError('Phase path is not exactly 1->2->3->4')
    if any(r['end'] - r['start'] < min_frames for r in runs):
        raise ValueError('A final phase is shorter than min_frames')
    return runs


def repair_from_first_transitions(raw_phase):
    """Find all three first adjacent transitions before relabeling anything."""
    raw = np.asarray(raw_phase)
    boundaries = []
    for old, new in ((1, 2), (2, 3), (3, 4)):
        hits = np.flatnonzero((raw[:-1] == old) & (raw[1:] == new)) + 1
        if len(hits) == 0:
            raise ValueError('Missing adjacent %d->%d transition' % (old, new))
        boundaries.append(int(hits[0]))
    if not 0 < boundaries[0] < boundaries[1] < boundaries[2] < len(raw):
        raise ValueError('First adjacent transitions are out of order')
    clean = np.searchsorted(boundaries, np.arange(len(raw)), side='right') + 1
    return clean.astype(np.int8), boundaries


def select_phases(raw_phase, persistence_frames):
    """Keep valid automatic cleaning; repair only failures, without moving boundaries."""
    auto = clean_phases(raw_phase, persistence_frames)
    result = dict(auto_phase=auto, clean_phase=None, phase_source=None,
                  auto_reason=None, exclusion_reason=None, repair_boundaries=None)
    try:
        validate_phase_runs(auto, persistence_frames)
    except ValueError as exc:
        result['auto_reason'] = str(exc)
    else:
        result.update(clean_phase=auto, phase_source='persistence')
        return result
    try:
        repaired, boundaries = repair_from_first_transitions(raw_phase)
        result['repair_boundaries'] = boundaries
        validate_phase_runs(repaired, persistence_frames)
    except ValueError as exc:
        result['exclusion_reason'] = str(exc)
    else:
        result.update(clean_phase=repaired, phase_source='first_adjacent_transitions')
    return result


def write_json(path, value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    default=convert, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def source_identity(directory):
    directory = Path(directory)
    files = [directory / name for name in
             ('low_dim_obs.pkl', 'variation_number.pkl', 'variation_descriptions.pkl')]
    files += sorted(directory.glob('scheme_info_*.pkl'))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def write_npz(path, arrays):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def pose_array(values, shape):
    array = np.asarray(values, dtype=np.float64)
    if (array.shape != shape or not np.isfinite(array).all()
            or np.any(np.linalg.norm(array[..., 3:], axis=-1) == 0)):
        raise ValueError('Invalid finite xyz/xyzw pose array; expected %s' % (shape,))
    return array


def reference_arrays(demo, index, clean_phase):
    """Read measured GT poses and persistent commands, following OpenPI's exporter."""
    obs = [demo[int(row)] for row in index['raw_observation_row']]
    length = len(obs)

    def point(name):
        return pose_array([np.r_[o.misc[name + '_position'],
                                  o.misc[name + '_quaternion']] for o in obs], (length, 7))

    has = np.asarray([o.misc['has_affordance'] for o in obs], dtype=bool)
    names = {key: obs[0].misc[key] for key in ('contact_source', 'affordance_source')}
    if (not np.all(has == has[0]) or any(
            o.misc[key] != value for o in obs for key, value in names.items())):
        raise ValueError('Keypoint sources changed within episode')
    arrays = dict(index)
    arrays.update(
        clean_phase=np.asarray(clean_phase),
        tip_pose=pose_array([[getattr(o, s).gripper_pose for s in SIDES] for o in obs],
                            (length, 2, 7)),
        joint_positions=np.asarray([[getattr(o, s).joint_positions for s in SIDES] for o in obs]),
        gripper_open=np.asarray([[getattr(o, s).gripper_open for s in SIDES] for o in obs]),
        finger=np.asarray([[getattr(o, s).gripper_joint_positions for s in SIDES] for o in obs]),
        contact_pose=point('contact'), grasp_pose=point('grasp'),
        target_pose=pose_array([np.r_[o.object_6d_pose['position'],
                                     o.object_6d_pose['quaternion']] for o in obs], (length, 7)),
        commanded_joint16=np.stack([command_from_misc(demo[int(row)].misc)
                                   for row in index['raw_command_row']]),
        has_affordance=has)
    if has[0]:
        arrays['affordance_pose'] = point('affordance')
    return arrays, names


def extract_windows(reference, roles, entry_radius_m):
    """Latch first entries in cleaned phases; bounds are recorded physical steps."""
    if not np.isfinite(entry_radius_m) or entry_radius_m <= 0:
        raise ValueError('entry_radius_m must be finite and positive')
    phase, n = reference['clean_phase'], reference['physics_step']
    assist, grasp = (SIDES.index(roles[r]) for r in ('pusher', 'grasper'))

    def first_hit(phase_id, side, point):
        distance = np.linalg.norm(reference['tip_pose'][:, side, :3] -
                                  reference[point][:, :3], axis=1)
        hits = np.flatnonzero((phase == phase_id) & (distance <= entry_radius_m))
        if not len(hits):
            raise ValueError('No star entry in phase %d' % phase_id)
        return int(hits[0])

    j0 = first_hit(1, assist, 'contact_pose')
    jg = first_hit(2, grasp, 'grasp_pose')
    j2 = int(np.flatnonzero(phase == 2)[0])
    jf1 = int(np.flatnonzero(phase == 1)[-1])
    jf = int(np.flatnonzero(phase == 2)[-1])
    rows = np.arange(len(n))
    masks = dict(mask_1star=(phase == 1) & (rows >= j0),
                 mask_2=(phase == 2), mask_2star=(phase == 2) & (rows >= jg))
    if any(not np.any(mask & (n > n[j0])) for mask in masks.values()):
        raise ValueError('Empty scoring window after excluding handover')

    def coordinate(j):
        return dict(effective_node=j, raw_observation_row=int(reference['raw_observation_row'][j]),
                    raw_command_row=int(reference['raw_command_row'][j]), physics_step=int(n[j]))

    bounds = {k: coordinate(j) for k, j in
              (('n0', j0), ('b2', j2), ('g2', jg), ('f1', jf1), ('nf', jf))}
    return dict(bounds=bounds, budget_steps=int(n[jf] - n[j0])), masks


def relative_pose(key, tip):
    """Express measured tip in keypoint coordinates (xyz/xyzw), as in OpenPI."""
    from scipy.spatial.transform import Rotation
    key, tip = np.asarray(key), np.asarray(tip)
    if key.shape != tip.shape:
        raise ValueError('Mismatched key/tip shapes')
    shape = key.shape
    key = pose_array(key, shape).reshape(-1, 7)
    tip = pose_array(tip, shape).reshape(-1, 7)
    inv = Rotation.from_quat(key[:, 3:]).inv()
    position = inv.apply(tip[:, :3] - key[:, :3])
    rotation = inv * Rotation.from_quat(tip[:, 3:])
    return np.c_[position, rotation.as_quat()].reshape(shape)


def pose_errors(actual, expected):
    """Return position metres and orientation degrees for recovery diagnostics."""
    from scipy.spatial.transform import Rotation
    pos = np.linalg.norm(actual[..., :3] - expected[..., :3], axis=-1)
    shape = actual.shape[:-1]
    rp = Rotation.from_quat(actual[..., 3:].reshape(-1, 4))
    rg = Rotation.from_quat(expected[..., 3:].reshape(-1, 4))
    rot = np.rad2deg((rg.inv() * rp).magnitude()).reshape(shape)
    return np.stack([pos, rot], axis=-1)


def score_episode(reference, windows, roles, trace, schedule=None):
    """Compare sampled actual states with original GT geometry at explicit nodes."""
    n = reference['physics_step']
    n0, nf = (windows['bounds'][k]['physics_step'] for k in ('n0', 'nf'))
    j0, jf = (windows['bounds'][k]['effective_node'] for k in ('n0', 'nf'))
    rows = np.asarray(trace['effective_node'])
    if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or np.any(np.diff(rows) <= 0)
            or np.any((rows < j0) | (rows > jf))):
        raise ValueError('Trace has duplicate, unordered or unexpected GT nodes')
    if len(rows):
        elapsed = np.asarray(trace['elapsed_physics_steps'])
        if (not np.array_equal(trace['gt_physics_step'], n[rows])
                or elapsed.shape != rows.shape or elapsed.dtype.kind not in 'iu'
                or np.any(elapsed < 0) or np.any(np.diff(elapsed) <= 0)):
            raise ValueError('Trace has invalid GT coordinates or elapsed physical time')
    if schedule is not None:
        validate_schedule(reference, windows, schedule)
        if len(rows) and not np.array_equal(elapsed, schedule['elapsed_physics_steps'][rows - j0]):
            raise ValueError('Trace sample times differ from the fixed calibration')
    errors = {key: np.full((len(n), 2), np.nan) for key in ('contact', 'grasp')}
    if len(rows):
        tips = pose_array(trace['tip_pose'], (len(rows), 2, 7))
        for name, role in (('contact', 'pusher'), ('grasp', 'grasper')):
            side = SIDES.index(roles[role])
            pr = relative_pose(pose_array(trace[name + '_pose'], (len(rows), 7)), tips[:, side])
            gt = relative_pose(reference[name + '_pose'][rows], reference['tip_pose'][rows, side])
            errors[name][rows] = pose_errors(pr, gt)
    windows_out = {}
    for name, key in (('1star', 'contact'), ('2', 'contact'), ('2star', 'grasp')):
        mask = reference['mask_' + name] & (n > n0) & (n <= nf)
        seen = mask & np.isfinite(errors[key]).all(axis=1)
        expected, count = int(mask.sum()), int(seen.sum())
        if not expected:
            raise ValueError('Reference contains an empty scoring window')
        mean = errors[key][seen].mean(axis=0).tolist() if count else None
        windows_out[name] = dict(expected_nodes=expected, observed_nodes=count,
                                 coverage=count / expected,
                                 mean=mean if count == expected else None,
                                 partial_mean=mean if count < expected else None)
    complete = all(w['mean'] is not None for w in windows_out.values())
    scores = None
    if complete:
        assist = (np.array(windows_out['1star']['mean']) + windows_out['2']['mean']) / 2
        scores = dict(assist_pos_m=float(assist[0]), assist_rot_deg=float(assist[1]),
                      grasp_pos_m=windows_out['2star']['mean'][0],
                      grasp_rot_deg=windows_out['2star']['mean'][1])
    return dict(complete=complete, windows=windows_out, scores=scores), errors


def composite_krpe(scores, scoring):
    """Normalize the four components, giving each interaction equal weight."""
    p0, theta0, weight = (float(scoring[k]) for k in
                         ('position_scale_m', 'rotation_scale_deg', 'position_weight'))
    if (not np.isfinite([p0, theta0, weight]).all() or p0 <= 0 or theta0 <= 0
            or not 0 <= weight <= 1):
        raise ValueError('KRPE requires positive finite scales and position_weight in [0, 1]')
    if scores is None:
        return None
    # assist already averages creation and maintenance; grasp is the third window.
    position = (2 * scores['assist_pos_m'] + scores['grasp_pos_m']) / 3
    rotation = (2 * scores['assist_rot_deg'] + scores['grasp_rot_deg']) / 3
    return float(weight * position / p0 + (1 - weight) * rotation / theta0)


def summarize(expected_entries, results_by_key, task_groups, scoring):
    """Average episodes, then tasks; missing runs never shrink the reference set."""
    per_task = {}
    for task in dict.fromkeys(e['task'] for e in expected_entries):
        expected = [e for e in expected_entries if e['task'] == task]
        records = [results_by_key.get((task, e['episode_id'])) for e in expected]
        present = [r for r in records if r is not None]
        complete = [r for r in present if r['complete']]
        scores = [dict(r['scores'], krpe=composite_krpe(r['scores'], scoring)) for r in complete]
        subset = {m: float(np.mean([s[m] for s in scores]))
                  if scores else None for m in SUMMARY_METRICS}
        per_task[task] = dict(
            reference_count=len(expected), complete_count=len(complete),
            missing_result_count=sum(r is None for r in records),
            incomplete_count=len(present) - len(complete),
            trace_only_count=sum(r.get('trace_only', False) for r in present),
            technical_failure_count=sum(bool(r.get('returncode') or r.get('worker_error') or
                r.get('stop_reason') in ('technical_interruption', 'child_process_error')) for r in present),
            task_success_count=sum(r.get('task_success_seen') is True for r in present),
            video_error_count=sum(bool(r.get('video_error') or r.get('video_status') == 'error') for r in present),
            coverage=len(complete) / len(expected), complete_subset_mean=subset,
            full_reference_mean=subset if len(complete) == len(expected) else None)
    groups = {}
    for group, tasks in task_groups.items():
        if not tasks or len(tasks) != len(set(tasks)):
            raise ValueError('Task groups must contain distinct tasks: ' + group)
        rows = [per_task.get(task) for task in tasks]
        full = all(r is not None and r['full_reference_mean'] is not None for r in rows)
        have_subset = all(r is not None and r['complete_count'] > 0 for r in rows)
        groups[group] = dict(
            tasks=list(tasks),
            full_reference_macro={m: float(np.mean([r['full_reference_mean'][m] for r in rows]))
                                  for m in SUMMARY_METRICS} if full else None,
            complete_subset_macro={m: float(np.mean([r['complete_subset_mean'][m] for r in rows]))
                                   for m in SUMMARY_METRICS} if have_subset else None)
    return dict(per_task=per_task, groups=groups)


class WindowFinished(Exception):
    """Normal completion of the calibrated physical-time budget."""


class PhysicsStepBudget:
    def __init__(self, limit, commit):
        if limit is not None and limit <= 0:
            raise ValueError('Expected a positive physical-step budget')
        self.limit = int(limit) if limit is not None else None
        self.completed = 0
        self.pending = False
        self.commit = commit

    @property
    def exhausted(self):
        return self.limit is not None and self.completed >= self.limit

    def after_step(self):
        self.completed += 1
        self.pending = True

    def flush(self):
        if self.pending:
            self.pending = False
            self.commit(self.completed)

    def before_step(self):
        self.flush()
        if self.exhausted:
            raise WindowFinished()

    def before_gripper_action(self):
        if self.exhausted:
            self.before_step()
