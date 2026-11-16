"""Prepare GT windows, expert recovery evidence and executor-calibrated clocks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

from helpers.key_interaction import (
    EXECUTION_RULE,
    CALIBRATION_RULE,
    EXECUTORS,
    PhysicsStepBudget,
    SIDES,
    build_effective_index,
    extract_windows,
    load_reference_demo,
    phase_runs,
    pose_errors,
    reference_arrays,
    relative_pose,
    select_phases,
    score_episode,
    source_identity,
    write_json,
    write_npz,
    validate_schedule,
)


def boundary_coordinates(index, boundaries):
    if boundaries is None:
        return None
    return [dict(effective_node=int(b),
                 raw_observation_row=int(index['raw_observation_row'][b]),
                 raw_command_row=int(index['raw_command_row'][b]),
                 physics_step=int(index['physics_step'][b]))
            for b in boundaries]


def clean_one(task, episode_dir, reference_root, persistence_frames):
    episode_dir = Path(episode_dir)
    out = Path(reference_root) / task / episode_dir.name
    record = dict(task=task, episode_id=int(episode_dir.name[len('episode'):]),
                  source_dir=str(episode_dir.resolve()), source_sha256=None,
                  variation=None, roles=None, instruction=None, sim_dt=None,
                  raw_count=None, effective_count=None, duplicate_count=None,
                  physics_steps=None, multi_step_count=None, command_spans=None,
                  raw_runs=None, auto_runs=None, final_runs=None, phase_index=None,
                  phase_status='excluded', phase_source=None, auto_reason=None,
                  repair_boundaries=None, repair_boundary_coordinates=None,
                  final_boundaries=None, exclusion_reason=None)
    try:
        record['source_sha256'] = source_identity(episode_dir)
        demo, roles, instruction = load_reference_demo(episode_dir)
        record.update(variation=demo.variation_number, roles=roles,
                      instruction=instruction, raw_count=len(demo))
        index = build_effective_index(demo)
        raw = np.asarray([demo[int(j)].misc['phase_type']
                          for j in index['raw_observation_row']])
        decision = select_phases(raw, persistence_frames)
    except (ValueError, KeyError, OSError, EOFError, pickle.UnpicklingError) as exc:
        record['exclusion_reason'] = 'source_error: ' + str(exc)
        return record

    arrays = dict(index, raw_phase=raw, auto_phase=decision['auto_phase'])
    if decision['clean_phase'] is not None:
        arrays['clean_phase'] = decision['clean_phase']
    out.mkdir(parents=True, exist_ok=True)
    # Output failures must stop the command, not masquerade as source exclusions.
    write_npz(out / 'phase_index.npz', arrays)
    spans, counts = np.unique(index['delta_physics_steps'][1:], return_counts=True)
    record.update(sim_dt=float(demo[0].misc['sim_dt']), effective_count=len(raw),
                  duplicate_count=len(demo) - len(raw),
                  physics_steps=int(index['physics_step'][-1]),
                  multi_step_count=int(np.count_nonzero(index['delta_physics_steps'] > 1)),
                  command_spans={str(int(span)): int(count) for span, count in zip(spans, counts)},
                  raw_runs=phase_runs(raw), auto_runs=phase_runs(decision['auto_phase']),
                  phase_index=str(out / 'phase_index.npz'),
                  phase_source=decision['phase_source'], auto_reason=decision['auto_reason'],
                  repair_boundaries=decision['repair_boundaries'],
                  repair_boundary_coordinates=boundary_coordinates(index, decision['repair_boundaries']),
                  exclusion_reason=decision['exclusion_reason'])
    if decision['clean_phase'] is not None:
        runs = phase_runs(decision['clean_phase'])
        record.update(phase_status='included', final_runs=runs,
                      final_boundaries=boundary_coordinates(index, [r['start'] for r in runs[1:]]))
    return record


def summary_row(record):
    keys = ('task', 'episode_id', 'variation', 'phase_status', 'phase_source',
            'auto_reason', 'exclusion_reason', 'raw_count', 'effective_count',
            'duplicate_count', 'sim_dt', 'physics_steps', 'multi_step_count',
            'command_spans', 'repair_boundaries', 'raw_runs', 'auto_runs',
            'final_runs', 'source_dir', 'phase_index')
    row = {key: record[key] for key in keys}
    roles = record['roles'] or {}
    row.update(grasper=roles.get('grasper'), pusher=roles.get('pusher'))
    for key, value in row.items():
        if isinstance(value, (dict, list)):
            row[key] = json.dumps(value, ensure_ascii=False)
    for prefix, coordinates in (('final', record['final_boundaries']),
                                ('repair', record['repair_boundary_coordinates'])):
        for i, transition in enumerate(('12', '23', '34')):
            boundary = coordinates[i] if coordinates is not None else {}
            for coordinate in ('effective_node', 'raw_observation_row',
                               'raw_command_row', 'physics_step'):
                row['%s_%s_%s' % (prefix, transition, coordinate)] = boundary.get(coordinate)
    return row


def selected_episodes(config):
    """Keep configured task order and numeric original episode order."""
    selected = []
    requested = config.get('episodes')
    for task in config.tasks:
        directory = Path(config.data_root) / task / 'all_variations' / 'episodes'
        episodes = sorted((p for p in directory.glob('episode*')
                           if p.is_dir() and p.name[len('episode'):].isdigit()),
                          key=lambda p: int(p.name[len('episode'):]))
        if not episodes:
            raise FileNotFoundError('No episode directories: %s' % directory)
        if requested is not None:
            missing = set(requested) - {int(p.name[len('episode'):]) for p in episodes}
            if missing:
                raise ValueError('Missing episodes for %s: %s' % (task, sorted(missing)))
            episodes = [p for p in episodes if int(p.name[len('episode'):]) in requested]
        selected.extend((task, episode) for episode in episodes)
    if not selected:
        raise ValueError('No episodes selected')
    return selected


def run_clean(config):
    persistence = config.protocol.persistence_frames
    if type(persistence) is not int or persistence < 1:
        raise ValueError('protocol.persistence_frames must be a positive integer')
    episodes = selected_episodes(config)
    reference_root = Path(config.output_root) / 'references'
    reference_root.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, Path(config.output_root) / 'resolved_config.yaml', resolve=True)
    records = [clean_one(task, episode, reference_root, persistence)
               for task, episode in episodes]
    write_json(reference_root / 'phases.json', records)
    rows = [summary_row(record) for record in records]
    with (reference_root / 'phase_summary.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for task in config.tasks:
        task_records = [r for r in records if r['task'] == task]
        auto = sum(r['phase_source'] == 'persistence' for r in task_records)
        repaired = sum(r['phase_source'] == 'first_adjacent_transitions' for r in task_records)
        print('%s: total=%d auto=%d repaired=%d included=%d excluded=%d' %
              (task, len(task_records), auto, repaired, auto + repaired,
               len(task_records) - auto - repaired))
    for record in records:
        label = '%s/episode%d' % (record['task'], record['episode_id'])
        if record['phase_status'] == 'excluded':
            print('EXCLUDED %s: %s' % (label, record['exclusion_reason']))
        elif record['phase_source'] == 'first_adjacent_transitions':
            print('REPAIRED %s: %s' % (label, record['repair_boundaries']))
    print('Wrote %d phase records to %s' % (len(records), reference_root))
    return records


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def windows_one(record, radius):
    if record['phase_status'] != 'included':
        return dict(record, window_status='not_applicable')
    result = dict(record, recovery_status='pending')
    try:
        if source_identity(record['source_dir']) != record['source_sha256']:
            raise ValueError('Source changed since clean; regenerate references')
        demo, roles, _ = load_reference_demo(record['source_dir'])
        with np.load(record['phase_index'], allow_pickle=False) as data:
            index = {k: data[k] for k in ('raw_observation_row', 'raw_command_row',
                                         'physics_step', 'delta_physics_steps')}
            arrays, sources = reference_arrays(demo, index, data['clean_phase'])
        windows, masks = extract_windows(arrays, roles, radius)
    except (ValueError, KeyError, OSError, EOFError, pickle.UnpicklingError) as exc:
        return dict(result, window_status='excluded', exclusion_reason=str(exc))
    arrays.update(masks, grasper_side=np.asarray(roles['grasper']), pusher_side=np.asarray(roles['pusher']))
    path = Path(record['phase_index']).with_name('reference.npz')
    write_npz(path, arrays)
    result.update(window_status='included', reference=str(path), reference_sha256=file_digest(path),
                  phase_index_sha256=file_digest(record['phase_index']), windows=windows, point_sources=sources)
    return result


def read_records(config, name):
    path = Path(config.output_root) / 'references' / name
    records = json.loads(path.read_text(encoding='utf-8'))
    keys = [(r['task'], r['episode_id']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate task/episode entries in %s' % path)
    return records


def filter_records(records, config):
    selected = [r for r in records if r['task'] in config.tasks and
                (config.get('episodes') is None or r['episode_id'] in config.episodes)]
    for task in config.tasks:
        available = {r['episode_id'] for r in selected if r['task'] == task}
        if not available or (config.get('episodes') is not None and set(config.episodes) - available):
            raise ValueError('Requested task/episodes absent from prepared records: %s' % task)
    order = {task: i for i, task in enumerate(config.tasks)}
    return sorted(selected, key=lambda r: (order[r['task']], r['episode_id']))


def run_windows(config):
    records = filter_records(read_records(config, 'phases.json'), config)
    results = [windows_one(r, config.protocol.entry_radius_m) for r in records]
    write_json(Path(config.output_root) / 'references' / 'windows.json', results)
    for task in config.tasks:
        rows = [r for r in results if r['task'] == task]
        print('%s: total=%d candidate_windows=%d' %
              (task, len(rows), sum(r['window_status'] == 'included' for r in rows)))
    return results


def recovery_diagnostics(reference, entry, state):
    j = entry['windows']['bounds']['n0']['effective_node']
    roles = entry['roles']
    report = dict(recovery_status='pending', reason='Awaiting functional check of prefix evidence',
                  tip_world_error=pose_errors(state['tip_pose'], reference['tip_pose'][j]).tolist(),
                  target_world_error=pose_errors(state['target_pose'], reference['target_pose'][j]).tolist(),
                  joint_position_error_rad=(state['joint_positions'] - reference['joint_positions'][j]).tolist(),
                  finger_position_error_m=(state['finger'] - reference['finger'][j]).tolist(),
                  target_velocity=state['target_velocity'].tolist(),
                  target_height_delta_m=float(state['target_pose'][2] - reference['target_pose'][j, 2]),
                  evaluator_phase=int(state['policy_phase']), condition_status=state['condition_status'].tolist())
    for name, role in (('contact', 'pusher'), ('grasp', 'grasper')):
        side = SIDES.index(roles[role])
        actual = relative_pose(state[name + '_pose'], state['tip_pose'][side])
        gt = relative_pose(reference[name + '_pose'][j], reference['tip_pose'][j, side])
        report[name + '_relative_error'] = pose_errors(actual, gt).tolist()
        report[name + '_world_error'] = pose_errors(state[name + '_pose'], reference[name + '_pose'][j]).tolist()
        report[name + '_distance_m'] = float(np.linalg.norm(actual[:3]))
        report[name + '_gt_distance_m'] = float(np.linalg.norm(gt[:3]))
    if 'affordance_pose' in state:
        report['affordance_world_error'] = pose_errors(state['affordance_pose'], reference['affordance_pose'][j]).tolist()
    report['attached_objects'] = json.loads(state['attached_objects_json'])
    report['contact_counts'] = state['contact_counts'].tolist()
    if report['attached_objects'][roles['pusher']]:
        report.update(recovery_status='fail', reason='Expert assistant has an artificial attachment')
    return report


def check_reference_identity(entry):
    if source_identity(entry['source_dir']) != entry['source_sha256']:
        raise ValueError('Source changed since window preparation')
    if file_digest(entry['phase_index']) != entry['phase_index_sha256']:
        raise ValueError('Phase index changed since window preparation')
    if file_digest(entry['reference']) != entry['reference_sha256']:
        raise ValueError('Reference file changed after preparation')


def recovery_identity(entry, settle_steps):
    identity = {k: entry[k] for k in ('source_sha256', 'phase_index_sha256', 'reference_sha256',
                                     'windows', 'roles', 'sim_dt')}
    identity.update(execution_rule=EXECUTION_RULE, settle_steps=settle_steps)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def recovery_path(entry, settle_steps):
    return Path(entry['reference']).parent / ('replay_settle%d' % settle_steps) / 'recovery.json'


def load_recovery(entry, settle_steps):
    path = recovery_path(entry, settle_steps)
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding='utf-8'))
    if report.get('recovery_identity') != recovery_identity(entry, settle_steps):
        return None
    if report.get('recovery_status') not in ('pass', 'fail', 'pending') or not report.get('reason'):
        raise ValueError('Expected pass/fail/pending and a nonempty reason: %s' % path)
    if report['recovery_status'] != 'fail':
        if report.get('replay_status') != 'complete' or not Path(report['recovery_evidence']).is_file():
            return None
        with np.load(report['recovery_evidence'], allow_pickle=False) as state:
            n0 = entry['windows']['bounds']['n0']
            if int(state['effective_node']) != n0['effective_node'] or int(state['physics_step']) != n0['physics_step']:
                return None
    return dict(report, recovery_file=str(path))


def settle_candidates(config, task):
    values = list(config.replay.task_settle_candidates.get(task, config.replay.settle_candidates))
    if not values or any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
        raise ValueError('Expected distinct nonnegative integer settle candidates')
    return values


def replay_one(config, entry, settle_steps, record_video=False):
    # Keep simulation dependencies out of clean/windows/finalize and the parent.
    from helpers.key_interaction_runtime import (
        make_reference_environment, KeyInteractionRecorder, replay_prefix,
        execute_expert_command, resolve_points, robot_contact_handles, read_physical_state)

    check_reference_identity(entry)
    demo, roles, instruction = load_reference_demo(entry['source_dir'])
    with np.load(entry['reference'], allow_pickle=False) as data:
        reference = {k: data[k] for k in data.files}
    out = recovery_path(entry, settle_steps).parent
    out.mkdir(parents=True, exist_ok=True)
    env = make_reference_environment(entry, config)
    try:
        env.launch()
        env.restore_reference(demo, instruction)
        scene = env._task._scene
        points = resolve_points(scene, entry['point_sources'], bool(reference['has_affordance'][0]))
        handles = robot_contact_handles(scene)
        j0 = entry['windows']['bounds']['n0']['effective_node']
        prefix = []

        def completed_node(j):
            prefix.append(dict(read_physical_state(scene, points, handles), effective_node=j,
                               physics_step=int(reference['physics_step'][j])))

        control = replay_prefix(scene, reference, roles, j0, settle_steps, entry['sim_dt'], completed_node)
        write_npz(out / 'prefix.npz', {k: np.asarray([row[k] for row in prefix]) for k in prefix[0]})
        state = prefix[-1]
        report = dict(entry, **recovery_diagnostics(reference, entry, state))
        report.update(execution_rule=EXECUTION_RULE, settle_steps=settle_steps, replay_status='complete',
                      recovery_identity=recovery_identity(entry, settle_steps),
                      recovery_evidence=str(out / 'handover.npz'), prefix=str(out / 'prefix.npz'),
                      executed_prefix_steps=int(reference['physics_step'][j0] - reference['physics_step'][0]),
                      video_status='pending' if record_video else 'not_requested')
        write_npz(out / 'handover.npz', state)
        write_json(out / 'recovery.json', report)
        if record_video:
            budget = None
            try:
                recorder = KeyInteractionRecorder(env, reference, entry, 'expert', config.video)
                recorder.capture(0, state)

                def capture(step):
                    recorder.capture(step, read_physical_state(scene, points, handles))

                budget = PhysicsStepBudget(entry['windows']['budget_steps'], capture)
                scene.register_before_step_callback(budget.before_step)
                scene.register_step_callback(budget.after_step)
                jf = entry['windows']['bounds']['nf']['effective_node']
                for j in range(j0 + 1, jf + 1):
                    execute_expert_command(scene, reference['commanded_joint16'][j], control,
                                           int(reference['delta_physics_steps'][j]), roles['grasper'])
                    scene.task.evaluate_phase_and_get_labels()
                    budget.flush()
                if budget.completed != entry['windows']['budget_steps']:
                    raise RuntimeError('Expert tail did not finish at nf')
                recorder.save_aligned(out / 'expert_tail.mp4', instruction)
                report.update(video_status='complete', expert_video=str(out / 'expert_tail.mp4'))
            except Exception as exc:
                report.update(video_status='error', video_error='%s: %s' % (type(exc).__name__, exc))
            finally:
                scene.register_before_step_callback(None)
                scene.register_step_callback(None)
                report['tail_physics_steps'] = budget.completed if budget is not None else 0
                write_json(out / 'recovery.json', report)
        return report
    finally:
        env.shutdown()


def failed_recovery(entry, settle_steps, reason):
    return dict(entry, recovery_status='fail', reason=reason, replay_status='error',
                execution_rule=EXECUTION_RULE, settle_steps=settle_steps,
                recovery_identity=recovery_identity(entry, settle_steps))


def run_replay_child(config_path, entry, settle_steps, record_video):
    path = recovery_path(entry, settle_steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, str(Path(__file__).resolve()), 'replay', '--config', str(config_path),
            '--single-episode', entry['task'], str(entry['episode_id']), '--settle-steps', str(settle_steps)]
    if record_video:
        argv.append('--record-video')
    with (path.parent / 'replay.log').open('w', encoding='utf-8') as log:
        completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    report = load_recovery(entry, settle_steps)
    if report is None:
        report = failed_recovery(entry, settle_steps,
                                 'Replay child exited %d without matching evidence; see replay.log' % completed.returncode)
    report['returncode'] = completed.returncode
    if completed.returncode and report.get('replay_status') == 'complete':
        # A native crash during optional tail recording must retain the saved n0 evidence.
        report['worker_error'] = 'Child interrupted after saving handover evidence'
        if record_video and report.get('video_status') != 'complete':
            report.update(video_status='error', video_error=report['worker_error'])
    write_json(path, report)
    return report


def chosen_recovery(entry, config, config_path=None, record_video=False):
    """A pending review stops retries; only explicit failures try the next setting."""
    candidates = settle_candidates(config, entry['task'])
    cached = {n: load_recovery(entry, n) for n in candidates}
    passed = next((r for r in cached.values() if r and r['recovery_status'] == 'pass'), None)
    if passed is not None:
        candidates = [passed['settle_steps']]
    for settle_steps in candidates:
        report = cached[settle_steps]
        # A launch/worker error has no functional failure evidence to reuse.
        if config_path is not None and report is not None and report.get('replay_status') == 'error':
            report = None
        needs_video = (record_video and report is not None and report['recovery_status'] != 'fail'
                       and (report.get('video_status') != 'complete'
                            or not Path(report.get('expert_video', '')).is_file()))
        if config_path is not None and (report is None or needs_video):
            print('REPLAY %s/episode%d settle=%d' % (entry['task'], entry['episode_id'], settle_steps), flush=True)
            report = run_replay_child(config_path, entry, settle_steps, record_video)
        if report is None:
            return dict(entry, recovery_status='pending', reason='No matching recovery evidence',
                        settle_steps=settle_steps)
        if report['recovery_status'] != 'fail':
            return dict(entry, **{k: v for k, v in report.items() if k not in entry or k == 'recovery_status'})
    return report


def finalize_manifest(records):
    included, excluded = [], []
    for record in records:
        if record.get('window_status') != 'included' or record.get('recovery_status') != 'pass':
            excluded.append(record)
            continue
        check_reference_identity(record)
        identity = dict(source_sha256=record['source_sha256'], reference_sha256=record['reference_sha256'],
                        windows=record['windows'], execution_rule=record['execution_rule'],
                        settle_steps=record['settle_steps'])
        row = dict(record, reference_id=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest())
        included.append(row)
    return dict(entries=included, excluded=excluded)


def run_replay(config, config_path, finalize_only=False, record_video=False):
    records = read_records(config, 'windows.json')
    selected = {(r['task'], r['episode_id']) for r in filter_records(records, config)}
    results = []
    for entry in records:
        if entry['window_status'] != 'included':
            results.append(dict(entry, recovery_status='not_applicable', reason=entry['exclusion_reason']))
            continue
        run = not finalize_only and (entry['task'], entry['episode_id']) in selected
        try:
            check_reference_identity(entry)
            report = chosen_recovery(entry, config, config_path if run else None, record_video if run else False)
        except (ValueError, KeyError, OSError) as exc:
            report = dict(entry, recovery_status='fail', reason=str(exc))
        results.append(report)
        if run:
            print('%s/episode%d: %s (%s)' %
                  (entry['task'], entry['episode_id'], report['recovery_status'], report['reason']), flush=True)
    if finalize_only:
        manifest = finalize_manifest(results)
        write_json(Path(config.output_root) / 'references' / 'manifest.json', manifest)
        print('Manifest: %d admitted, %d excluded/pending' % (len(manifest['entries']), len(manifest['excluded'])))
    return results


def review_recoveries(config, status, reason):
    """Record an explicit review of existing evidence; never rerun or auto-admit."""
    for entry in filter_records(read_records(config, 'windows.json'), config):
        if entry['window_status'] != 'included':
            continue
        check_reference_identity(entry)
        report = chosen_recovery(entry, config)
        if (report.get('replay_status') != 'complete'
                or not Path(report.get('recovery_evidence', '')).is_file()):
            raise ValueError('Review requires completed recovery evidence: %s/episode%d' %
                             (entry['task'], entry['episode_id']))
        report.update(recovery_status=status, reason=reason)
        write_json(recovery_path(entry, report['settle_steps']), report)
        print('REVIEW %s/episode%d: %s' % (entry['task'], entry['episode_id'], status))


def calibration_output(config, executor, entry):
    return Path(config.output_root) / 'calibration' / executor / entry['task'] / ('episode%d' % entry['episode_id'])


def calibration_id(record):
    identity = {k: record[k] for k in ('reference_id', 'executor', 'calibration_rule', 'schedule_sha256')}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def load_calibration(config, entry, executor, required=True):
    """Read a reusable schedule, bound to this reference and its measured-target rule."""
    out = calibration_output(config, executor, entry)
    path = out / 'result.json'
    record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    if record is not None and any(record.get(k) != v for k, v in dict(
            reference_id=entry['reference_id'], executor=executor, calibration_rule=CALIBRATION_RULE).items()):
        record = None
    if record is None or record.get('calibration_status') != 'complete':
        if required:
            raise ValueError('Missing complete %s calibration for %s/episode%d; run prepare calibrate' %
                             (executor, entry['task'], entry['episode_id']))
        return record, None
    if file_digest(out / 'schedule.npz') != record['schedule_sha256'] or calibration_id(record) != record['calibration_id']:
        raise ValueError('Calibration schedule changed: %s' % out)
    with np.load(out / 'schedule.npz', allow_pickle=False) as data:
        schedule = {k: data[k] for k in data.files}
    with np.load(entry['reference'], allow_pickle=False) as data:
        budget = validate_schedule(data, entry['windows'], schedule)
    if budget != record['expected_physics_steps']:
        raise ValueError('Calibration budget differs from schedule: %s' % out)
    return record, schedule


def calibrate_one(config, entry, executor, record_video=False):
    from helpers.key_interaction_runtime import (
        make_reference_environment, replay_prefix, resolve_points, robot_contact_handles,
        read_physical_state, run_calibration_window, KeyInteractionRecorder)
    check_reference_identity(entry)
    demo, roles, instruction = load_reference_demo(entry['source_dir'])
    with np.load(entry['reference'], allow_pickle=False) as data:
        reference = {k: data[k] for k in data.files}
    out = calibration_output(config, executor, entry)
    out.mkdir(parents=True, exist_ok=True)
    env = make_reference_environment(entry, config, executor)
    recorder, video_error = None, None
    try:
        env.launch()
        env.restore_reference(demo, instruction)
        scene = env._task._scene
        points = resolve_points(scene, entry['point_sources'], bool(reference['has_affordance'][0]))
        handles = robot_contact_handles(scene)
        replay_prefix(scene, reference, roles, entry['windows']['bounds']['n0']['effective_node'],
                      entry['settle_steps'], entry['sim_dt'])
        state = read_physical_state(scene, points, handles)
        diagnostics = recovery_diagnostics(reference, entry, state)
        write_json(out / 'handover.json', dict(reference_id=entry['reference_id'], state=state, diagnostics=diagnostics))
        if diagnostics['recovery_status'] == 'fail':
            raise ValueError('Live recovery failed: ' + diagnostics['reason'])
        if record_video:
            try:
                recorder = KeyInteractionRecorder(env, reference, entry, 'gt_' + executor, config.video)
            except Exception as exc:
                video_error = repr(exc)
        trace, schedule, runtime = run_calibration_window(
            env, reference, entry, executor, points, handles, out, recorder)
        complete = runtime['stop_reason'] == 'calibration_finished'
        budget = validate_schedule(reference, entry['windows'], schedule) if complete else None
        scores, _ = score_episode(reference, entry['windows'], roles, trace, schedule if complete else None)
        nodes = trace['effective_node'][1:]
        tracking = pose_errors(trace['tip_pose'][1:], reference['tip_pose'][nodes]) if len(nodes) else None
        report = dict(scores, **runtime, task=entry['task'], episode_id=entry['episode_id'],
            reference_id=entry['reference_id'], executor=executor, calibration_rule=CALIBRATION_RULE,
            calibration_status='complete' if complete else 'technical_interruption',
            expected_physics_steps=budget, expected_physical_seconds=budget * entry['sim_dt'] if complete else None,
            gt_budget_steps=entry['windows']['budget_steps'],
            schedule=str(out / 'schedule.npz'), schedule_sha256=file_digest(out / 'schedule.npz'),
            mean_tip_tracking_error=tracking.mean(axis=(0, 1)).tolist() if len(nodes) else None,
            final_phase=int(trace['policy_phase'][-1]) if len(trace['effective_node']) else None,
            video_status='pending' if record_video else 'not_requested')
        report['video_error'] = report['video_error'] or video_error
        report['calibration_id'] = calibration_id(report)
        write_json(out / 'result.json', report)
        if record_video:
            try:
                if report['video_error'] is None:
                    recorder.save_aligned(out / 'calibration.mp4', instruction)
                    report['video_status'] = 'complete'
                else:
                    report['video_status'] = 'error'
            except Exception as exc:
                report.update(video_status='error', video_error=repr(exc))
            write_json(out / 'result.json', report)
        return report
    finally:
        env.shutdown()


def run_calibration_child(config, config_path, entry, executor, record_video):
    out = calibration_output(config, executor, entry)
    out.mkdir(parents=True, exist_ok=True)
    for name in ('schedule.npz', 'trace.npz', 'result.json', 'handover.json', 'calibration.mp4'):
        path = out / name
        if path.exists():
            path.unlink()
    argv = [sys.executable, str(Path(__file__).resolve()), 'calibrate', '--config', str(config_path),
            '--single-episode', entry['task'], str(entry['episode_id']), '--executors', executor]
    if record_video:
        argv.append('--record-video')
    with (out / 'replay.log').open('w', encoding='utf-8') as log:
        child = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    path = out / 'result.json'
    if path.exists():
        report = json.loads(path.read_text(encoding='utf-8'))
        if child.returncode:
            report['worker_error'] = 'Child interrupted after numeric result; see replay.log'
            if report.get('video_status') == 'pending':
                report.update(video_status='error', video_error=report['worker_error'])
    else:
        report = dict(task=entry['task'], episode_id=entry['episode_id'], reference_id=entry['reference_id'],
                      executor=executor, calibration_rule=CALIBRATION_RULE,
                      calibration_status='technical_interruption', complete=False, scores=None,
                      error='Child exited without a calibration result; see replay.log')
    report['returncode'] = child.returncode
    write_json(path, report)
    return report


def run_calibrate(config, config_path, executors=EXECUTORS, record_video=False):
    entries = json.loads(Path(config.reference_manifest).read_text(encoding='utf-8'))['entries']
    for entry in filter_records(entries, config):
        check_reference_identity(entry)
        for executor in executors:
            cached, schedule = load_calibration(config, entry, executor, required=False)
            needs_video = record_video and (cached is None or cached.get('video_status') != 'complete'
                                            or not (calibration_output(config, executor, entry) / 'calibration.mp4').is_file())
            if schedule is None or needs_video:
                print('CALIBRATE %s %s/episode%d' % (executor, entry['task'], entry['episode_id']), flush=True)
                cached = run_calibration_child(config, config_path, entry, executor, record_video)
            print('%s %s/episode%d: %s, steps=%s' % (executor, entry['task'], entry['episode_id'],
                  cached['calibration_status'], cached.get('expected_physics_steps')), flush=True)
    # This overview retains every reference, including missing/failed calibrations.
    records = []
    for entry in entries:
        for executor in EXECUTORS:
            record, _ = load_calibration(config, entry, executor, required=False)
            records.append(record or dict(task=entry['task'], episode_id=entry['episode_id'],
                reference_id=entry['reference_id'], executor=executor, calibration_status='pending'))
    write_json(Path(config.output_root) / 'calibration' / 'manifest.json', dict(
        calibration_rule=CALIBRATION_RULE, reference_manifest=config.reference_manifest, entries=records))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, help_text in (('clean', 'Index time and clean phase labels'),
                            ('windows', 'Extract original GT windows'),
                            ('replay', 'Restore expert prefixes or finalize existing recovery decisions'),
                            ('calibrate', 'Time measured GT targets through both current executors')):
        command = commands.add_parser(name, help=help_text)
        command.add_argument('--config', required=True, help='OmegaConf YAML configuration')
        command.add_argument('--tasks', nargs='+', help='Select tasks, preserving their configured order')
        command.add_argument('--episodes', type=int, nargs='+', help='Select original episode IDs per task')
        command.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE',
                             help='OmegaConf dotlist overrides. Use a separate output_root for subset clean/windows runs.')
        if name in ('replay', 'calibrate'):
            command.add_argument('--record-video', action='store_true', help='Record the reference continuation')
            command.add_argument('--single-episode', nargs=2, metavar=('TASK', 'NUMBER'), help='Internal: run in this process')
        if name == 'calibrate':
            command.add_argument('--executors', choices=EXECUTORS, nargs='+', default=list(EXECUTORS))
        if name == 'replay':
            command.add_argument('--finalize-only', action='store_true', help='Build manifest for all windows from existing decisions; no simulation')
            command.add_argument('--review-status', choices=('pass', 'fail', 'pending'), help='Record a review of selected existing recovery evidence; no simulation')
            command.add_argument('--reason', help='Reason for --review-status')
            command.add_argument('--settle-steps', type=int, help='Internal: selected initial settle setting')
    args = parser.parse_args(argv)
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.set))
    if args.tasks is not None:
        unknown = set(args.tasks) - set(config.tasks)
        if unknown:
            parser.error('Tasks absent from config: %s' % sorted(unknown))
        config.tasks = [task for task in config.tasks if task in args.tasks]
    if args.episodes is not None:
        config.episodes = sorted(set(args.episodes))
    OmegaConf.resolve(config)
    config.data_root = str(Path(config.data_root).expanduser().resolve())
    config.output_root = str(Path(config.output_root).expanduser().resolve())
    if args.command == 'replay' and (args.review_status is not None or args.reason is not None):
        if (args.review_status is None or not args.reason or not args.reason.strip()
                or args.finalize_only or args.single_episode or args.settle_steps is not None or args.record_video):
            parser.error('--review-status requires --reason and cannot be combined with replay/finalize flags')
        review_recoveries(config, args.review_status, args.reason.strip())
        return
    if args.command == 'calibrate':
        if args.single_episode is not None:
            if len(args.executors) != 1:
                parser.error('Calibration worker requires one executor')
            task, number = args.single_episode
            records = json.loads(Path(config.reference_manifest).read_text(encoding='utf-8'))['entries']
            entry = next(r for r in records if r['task'] == task and r['episode_id'] == int(number))
            calibrate_one(config, entry, args.executors[0], args.record_video)
        else:
            config_path = Path(config.output_root) / 'calibration' / 'resolved_config.yaml'
            config_path.parent.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(config, config_path, resolve=True)
            run_calibrate(config, config_path, args.executors, args.record_video)
        return
    if args.command == 'replay' and args.single_episode is not None:
        if args.finalize_only or args.settle_steps is None or args.settle_steps < 0:
            parser.error('--single-episode requires nonnegative --settle-steps and cannot finalize')
        task, episode = args.single_episode
        entry = next(r for r in read_records(config, 'windows.json')
                     if r['task'] == task and r['episode_id'] == int(episode))
        if entry['window_status'] != 'included':
            parser.error('Selected episode has no valid reference window')
        try:
            replay_one(config, entry, args.settle_steps, args.record_video)
        except Exception as exc:
            report = load_recovery(entry, args.settle_steps)
            reason = '%s: %s' % (type(exc).__name__, exc)
            if report is not None and report.get('replay_status') == 'complete':
                report['worker_error'] = reason
            else:
                report = failed_recovery(entry, args.settle_steps, reason)
            write_json(recovery_path(entry, args.settle_steps), report)
            raise
        return
    if args.command == 'replay' and args.settle_steps is not None:
        parser.error('--settle-steps is only used with --single-episode; configure replay.settle_candidates otherwise')
    if args.command == 'clean':
        run_clean(config)
    else:
        config_path = Path(config.output_root) / 'resolved_config.yaml'
        # Input records must exist before any output is created.
        read_records(config, 'phases.json' if args.command == 'windows' else 'windows.json')
        OmegaConf.save(config, config_path, resolve=True)
        if args.command == 'windows':
            run_windows(config)
        else:
            run_replay(config, config_path, args.finalize_only, args.record_video)


if __name__ == '__main__':
    main()
