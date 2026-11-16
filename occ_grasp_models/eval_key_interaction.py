"""Evaluate fixed key-interaction references, or rescore saved traces offline.

--summarize adds reports for the selected policy after its evaluation completes.
--summarize-only reports the full manifest for all configured policies (or --policy).
It never launches a model or simulator, and leaves episode evidence unchanged.
"""

import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

from helpers.key_interaction import (
    EXECUTION_RULE, EXECUTORS, KRPE_METRICS, SUMMARY_METRICS, composite_krpe,
    executor_for_policy, score_episode, summarize, write_json, write_npz)
from tools.prepare_key_interaction import (
    calibration_output, check_reference_identity, file_digest, filter_records, load_calibration)


def read_manifest(config):
    path = Path(config.reference_manifest)
    digest = file_digest(path)
    expected = config.runtime.get('manifest_sha256')
    if expected is not None and expected != digest:
        raise ValueError('Reference manifest changed during this run')
    records = json.loads(path.read_text(encoding='utf-8'))['entries']
    keys = [(r['task'], r['episode_id']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate task/episode entries in reference manifest')
    for row in records:
        if row['recovery_status'] != 'pass' or row['window_status'] != 'included':
            raise ValueError('Manifest entries must be admitted references')
        if row['execution_rule'] != EXECUTION_RULE:
            raise ValueError('Manifest uses a different expert replay rule')
        identity = {k: row[k] for k in ('source_sha256', 'reference_sha256', 'windows',
                                        'execution_rule', 'settle_steps')}
        if row['reference_id'] != hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest():
            raise ValueError('Invalid reference_id in manifest')
    return records, digest


def episode_output(config, policy_id, entry):
    return Path(config.output_root) / 'results' / policy_id / entry['task'] / ('episode%d' % entry['episode_id'])


def reset_episode_outputs(out):
    # A retry must not attribute an older trace/video to a failed new child.
    out.mkdir(parents=True, exist_ok=True)
    for name in ('trace.npz', 'result.json', 'handover.json', 'key_interaction.mp4',
                 'model_config.yaml', 'runtime_identity.json'):
        path = out / name
        if path.exists():
            path.unlink()


def read_trace(path):
    if not Path(path).exists():
        return {'effective_node': np.empty(0, dtype=np.int64)}
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def calibration_metadata(entry, record):
    steps = record.get('expected_physics_steps') if record else None
    return dict(alignment='executor_calibrated', executor=record.get('executor') if record else None,
                calibration_id=record.get('calibration_id') if record else None,
                calibration_status=record.get('calibration_status') if record else 'pending',
                expected_physics_steps=steps,
                expected_physical_seconds=steps * entry['sim_dt'] if steps is not None else None,
                gt_budget_steps=entry['windows']['budget_steps'],
                gt_physical_seconds=entry['windows']['budget_steps'] * entry['sim_dt'])


def last_confirmed_steps(trace):
    return int(trace['elapsed_physics_steps'][-1]) if len(trace['effective_node']) else 0


def interrupted_result(entry, trace_path, returncode, policy_id, calibration, schedule, reason=None):
    with np.load(entry['reference'], allow_pickle=False) as data:
        reference = {k: data[k] for k in data.files}
    trace = read_trace(trace_path)
    scores, _ = score_episode(reference, entry['windows'], entry['roles'], trace, schedule)
    return dict(scores, task=entry['task'], episode_id=entry['episode_id'], policy=policy_id,
                reference_id=entry['reference_id'], stop_reason='child_process_error',
                returncode=returncode, error=reason or 'Worker exited without a result; see replay.log',
                executed_physics_steps=None, executed_physical_seconds=None,
                last_confirmed_physics_steps=last_confirmed_steps(trace), bounds=entry['windows']['bounds'],
                **calibration_metadata(entry, calibration))


def rescore_saved_episode(config, policy_id, entry, reference):
    """Return None only when neither a result nor a trace exists."""
    out = episode_output(config, policy_id, entry)
    result_path, trace_path = out / 'result.json', out / 'trace.npz'
    if not result_path.exists() and not trace_path.exists():
        return None
    calibration, schedule = load_calibration(config, entry, executor_for_policy(policy_id))
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding='utf-8'))
        for key, expected in dict(task=entry['task'], episode_id=entry['episode_id'],
                                   policy=policy_id, reference_id=entry['reference_id'],
                                   calibration_id=calibration['calibration_id']).items():
            if result.get(key) != expected:
                raise ValueError('Result %s mismatch: %s' % (key, result_path))
        if result.get('manifest_sha256', config.runtime.manifest_sha256) != config.runtime.manifest_sha256:
            raise ValueError('Result uses a different reference manifest: %s' % result_path)
    else:
        # A killed worker may leave only its checkpointed trace. Handover binds it
        # to a reference without guessing execution length or task success.
        handover = json.loads((out / 'handover.json').read_text(encoding='utf-8'))
        if handover['reference_id'] != entry['reference_id']:
            raise ValueError('Trace handover uses a different reference: %s' % out)
        if handover['calibration_id'] != calibration['calibration_id']:
            raise ValueError('Trace handover uses a different calibration: %s' % out)
        result = dict(stop_reason='child_process_error', error='Missing result.json; rescored saved trace')
    trace = read_trace(trace_path)
    scores, _ = score_episode(reference, entry['windows'], entry['roles'], trace, schedule)
    result.update(scores)
    result.update(result_present=result_path.exists(), trace_present=trace_path.exists(),
                  trace_only=not result_path.exists(), **calibration_metadata(entry, calibration))
    result['last_confirmed_physics_steps'] = last_confirmed_steps(trace)
    return result


def episode_summary_row(policy_id, entry, result, identity_path, identity, scoring):
    row = dict(policy=policy_id, task=entry['task'], episode_id=entry['episode_id'],
               reference_id=entry['reference_id'], checkpoint=identity.get('checkpoint'),
               weight_branch=identity.get('weight_branch'), runtime_identity=identity_path)
    for key in ('complete', 'result_present', 'trace_present', 'trace_only', 'stop_reason', 'returncode',
                'expected_physics_steps', 'executed_physics_steps', 'last_confirmed_physics_steps',
                'expected_physical_seconds', 'executed_physical_seconds', 'gt_budget_steps', 'gt_physical_seconds',
                'alignment', 'executor', 'calibration_id', 'calibration_status',
                'policy_action_calls', 'task_success_seen', 'success_steps', 'errors', 'error',
                'worker_error', 'video_status', 'video_error'):
        row[key] = result.get(key)
    for boundary in ('n0', 'nf'):
        row[boundary + '_physics_step'] = entry['windows']['bounds'][boundary]['physics_step']
    row['krpe'] = composite_krpe(result['scores'], scoring)
    row.update({m: (result['scores'] or {}).get(m) for m in KRPE_METRICS})
    for name, window in result['windows'].items():
        for key in ('expected_nodes', 'observed_nodes', 'coverage'):
            row[name + '_' + key] = window[key]
        for prefix, values in (('', window['mean']), ('partial_', window['partial_mean'])):
            for i, unit in enumerate(('pos_m', 'rot_deg')):
                row[name + '_' + prefix + unit] = values[i] if values is not None else None
    return row


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def summarize_results(config, entries, policy_ids):
    """Read each reference once; export reports without rewriting rollout evidence."""
    keys = [(e['task'], e['episode_id']) for e in entries]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('Summary requires a nonempty manifest with unique task/episode entries')
    results = {p: {} for p in policy_ids}
    episode_rows = {p: [] for p in policy_ids}
    identity_files = {p: [] for p in policy_ids}
    for entry in entries:
        if file_digest(entry['reference']) != entry['reference_sha256']:
            raise ValueError('Reference file changed after preparation: ' + entry['reference'])
        with np.load(entry['reference'], allow_pickle=False) as data:
            reference = {k: data[k] for k in data.files}
        empty, _ = score_episode(reference, entry['windows'], entry['roles'],
                                 {'effective_node': np.empty(0, dtype=np.int64)})
        key = (entry['task'], entry['episode_id'])
        for policy_id in policy_ids:
            result = rescore_saved_episode(config, policy_id, entry, reference)
            results[policy_id][key] = result
            if result is not None:
                row_result = result
            else:
                calibration, _ = load_calibration(config, entry, executor_for_policy(policy_id), required=False)
                row_result = dict(empty, stop_reason='missing_result', result_present=False, trace_present=False,
                                  trace_only=False, **calibration_metadata(entry, calibration))
            path = episode_output(config, policy_id, entry) / 'runtime_identity.json'
            identity = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            if identity:
                if identity['manifest_sha256'] != config.runtime.manifest_sha256:
                    raise ValueError('Runtime identity uses a different manifest: %s' % path)
                identity_files[policy_id].append(str(path))
            episode_rows[policy_id].append(episode_summary_row(
                policy_id, entry, row_result, str(path) if identity else None, identity, config.scoring))
    reports = {}
    for policy_id in policy_ids:
        report = summarize(entries, results[policy_id], config.task_groups, config.scoring)
        report.update(policy=policy_id, manifest_path=config.reference_manifest,
                      manifest_sha256=config.runtime.manifest_sha256, scope='full_reference_manifest',
                      configured_checkpoint=config.policies[policy_id].checkpoint,
                      runtime_identity_files=identity_files[policy_id],
                      scoring_source='trace.npz', position_unit='m', rotation_unit='deg',
                      scoring=OmegaConf.to_container(config.scoring, resolve=True), krpe_unit='dimensionless',
                      interaction_weighting='equal_creation_maintenance_grasp',
                      alignment='executor_calibrated', executor=executor_for_policy(policy_id),
                      calibration_summary=str(Path(config.output_root) / 'calibration' / executor_for_policy(policy_id) / 'summary.json'),
                      scoring_code={name: dict(path=str(path), sha256=file_digest(path)) for name, path in
                          (('entrypoint', Path(__file__).resolve()),
                           ('helper', Path(inspect.getfile(score_episode)).resolve()))})
        task_rows = []
        for task, values in report['per_task'].items():
            row = dict(policy=policy_id, task=task,
                       **{k: v for k, v in values.items() if not k.endswith('_mean')})
            for name in ('full_reference_mean', 'complete_subset_mean'):
                row.update({name + '_' + m: (values[name] or {}).get(m) for m in SUMMARY_METRICS})
            task_rows.append(row)
        out = Path(config.output_root) / 'results' / policy_id
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, out / 'resolved_config.yaml', resolve=True)
        write_csv(out / 'episodes.csv', episode_rows[policy_id])
        write_csv(out / 'per_task.csv', task_rows)
        write_json(out / 'summary.json', report)
        complete = sum(row['complete_count'] for row in report['per_task'].values())
        print('SUMMARY %s: complete=%d/%d -> %s' % (policy_id, complete, len(entries), out), flush=True)
        reports[policy_id] = report
    return reports


def summarize_calibrations(config, entries):
    """Report the two GT-target controls separately; never subtract them from KRPE."""
    for executor in EXECUTORS:
        results, rows = {}, []
        for entry in entries:
            if file_digest(entry['reference']) != entry['reference_sha256']:
                raise ValueError('Reference file changed after preparation: ' + entry['reference'])
            with np.load(entry['reference'], allow_pickle=False) as data:
                reference = {k: data[k] for k in data.files}
            record, schedule = load_calibration(config, entry, executor, required=False)
            out = calibration_output(config, executor, entry)
            trace = read_trace(out / 'trace.npz') if record else {'effective_node': np.empty(0, dtype=np.int64)}
            scores, _ = score_episode(reference, entry['windows'], entry['roles'], trace, schedule)
            result = dict(record or {}, **scores)
            result.update(calibration_metadata(entry, record), last_confirmed_physics_steps=last_confirmed_steps(trace))
            results[(entry['task'], entry['episode_id'])] = result if record else None
            row = episode_summary_row('gt_' + executor, entry, result, None, {}, config.scoring)
            row.update(mean_tip_tracking_error=result.get('mean_tip_tracking_error'), final_phase=result.get('final_phase'))
            rows.append(row)
        report = summarize(entries, results, config.task_groups, config.scoring)
        report.update(executor=executor, alignment='executor_calibrated', scope='full_reference_manifest',
                      manifest_sha256=config.runtime.manifest_sha256, scoring_source='original_GT_vs_calibration_trace',
                      position_unit='m', rotation_unit='deg', krpe_unit='dimensionless',
                      scoring=OmegaConf.to_container(config.scoring, resolve=True),
                      interaction_weighting='equal_creation_maintenance_grasp')
        out = Path(config.output_root) / 'calibration' / executor
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / 'episodes.csv', rows)
        write_json(out / 'summary.json', report)


def runtime_identity(adapter, env, config, policy_id):
    import pyrep
    import rlbench
    from rlbench.backend.scene import Scene
    from helpers import key_interaction, key_interaction_policies, key_interaction_runtime
    metadata = adapter.metadata()
    task = env._task._task
    modules = dict(pyrep=pyrep.__file__, rlbench=rlbench.__file__,
                   scene=inspect.getfile(Scene), task=inspect.getfile(type(task)),
                   arm=inspect.getfile(type(env._task._action_mode.arm_action_mode)),
                   gripper=inspect.getfile(type(env._task._action_mode.gripper_action_mode).__bases__[0]),
                   policy=metadata['agent_module'], helper=key_interaction.__file__,
                   runtime=key_interaction_runtime.__file__, adapter=key_interaction_policies.__file__,
                   entrypoint=__file__)
    files = {name: dict(path=str(Path(path).resolve()), sha256=file_digest(path))
             for name, path in modules.items()}
    ttm = Path(rlbench.__file__).parent / 'task_ttms' / (task.get_name() + '.ttm')
    files['task_ttm'] = dict(path=str(ttm.resolve()), sha256=file_digest(ttm))
    return dict(metadata, files=files, checkpoint=config.policies[policy_id].checkpoint,
                manifest_path=config.reference_manifest, manifest_sha256=config.runtime.manifest_sha256,
                policy_seed=config.runtime.policy_seed)


def evaluate_one(config, policy_id, entry, record_video):
    import torch
    from helpers.key_interaction import load_reference_demo
    from helpers.key_interaction_policies import load_occ_config, OCCAdapter, DP3Adapter
    from helpers.key_interaction_runtime import (
        make_environment, replay_prefix, resolve_points, robot_contact_handles,
        read_physical_state, run_policy_window, KeyInteractionRecorder)
    from tools.prepare_key_interaction import recovery_diagnostics

    out = episode_output(config, policy_id, entry)
    reset_episode_outputs(out)
    check_reference_identity(entry)
    demo, roles, instruction = load_reference_demo(entry['source_dir'])
    if roles != entry['roles'] or instruction != entry['instruction']:
        raise ValueError('Manifest roles/instruction differ from the source demo')
    with np.load(entry['reference'], allow_pickle=False) as data:
        reference = {k: data[k] for k in data.files}
    calibration, schedule = load_calibration(config, entry, executor_for_policy(policy_id))
    spec = config.policies[policy_id]
    budget_steps = calibration['expected_physics_steps']
    if policy_id == 'dp3':
        adapter = DP3Adapter(spec, config.external, config.runtime.device, instruction,
                             Path(config.output_root) / 'results' / 'dp3' / 'language')
        model_cfg = adapter.cfg
    else:
        model_cfg = load_occ_config(policy_id, spec, entry['task'])
        adapter = OCCAdapter(policy_id, spec, model_cfg, config.runtime.device, budget_steps)
    OmegaConf.save(model_cfg, out / 'model_config.yaml', resolve=True)
    env = make_environment(policy_id, model_cfg, entry['task'], config, budget_steps)
    recorder, video_error = None, None
    try:
        env.launch()
        env.restore_reference(demo, instruction)
        write_json(out / 'runtime_identity.json', dict(runtime_identity(adapter, env, config, policy_id),
                                                       **calibration_metadata(entry, calibration)))
        scene = env._task._scene
        points = resolve_points(scene, entry['point_sources'], bool(reference['has_affordance'][0]))
        handles = robot_contact_handles(scene)
        control = replay_prefix(scene, reference, roles, entry['windows']['bounds']['n0']['effective_node'],
                                entry['settle_steps'], entry['sim_dt'])
        handover = read_physical_state(scene, points, handles)
        diagnostics = recovery_diagnostics(reference, entry, handover)
        write_json(out / 'handover.json', dict(state=handover,
                    diagnostics={k: v for k, v in diagnostics.items() if k not in ('recovery_status', 'reason')},
                    reference_recovery_status=entry['recovery_status'],
                    reference_id=entry['reference_id'], settle_steps=entry['settle_steps'],
                    calibration_id=calibration['calibration_id'],
                    n0=entry['windows']['bounds']['n0'], previous_gripper_commands=control.previous))
        if diagnostics['recovery_status'] == 'fail':
            raise ValueError('Live recovery failed: ' + diagnostics['reason'])
        # Keep the demo-restored NumPy/planner RNG. Remote OpenPI RNG is not reset here.
        torch.manual_seed(config.runtime.policy_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.runtime.policy_seed)
        adapter.reset(control.previous)
        if record_video:
            try:
                recorder = KeyInteractionRecorder(env, reference, entry, policy_id, config.video, schedule)
            except Exception as exc:
                video_error = repr(exc)
        trace, runtime = run_policy_window(env, adapter, reference, entry, schedule, points, handles, out, recorder)
        scores, errors = score_episode(reference, entry['windows'], roles, trace, schedule)
        sampled_rows = trace['effective_node']
        trace.update({name + '_error': values[sampled_rows] for name, values in errors.items()})
        write_npz(out / 'trace.npz', trace)
        runtime['video_error'] = runtime['video_error'] or video_error
        result = dict(scores, **runtime, task=entry['task'], episode_id=entry['episode_id'],
                      policy=policy_id, reference_id=entry['reference_id'], bounds=entry['windows']['bounds'],
                      manifest_sha256=config.runtime.manifest_sha256,
                      policy_rng=adapter.metadata()['policy_rng'], policy_seed=config.runtime.policy_seed,
                      video_status='pending' if record_video else 'not_requested')
        result.update(calibration_metadata(entry, calibration))
        if policy_id == 'dp3':
            result['invalid_predictions'] = adapter.invalid_predictions
        write_json(out / 'result.json', result)
        if record_video:
            try:
                if result['video_error'] is None:
                    recorder.save_aligned(out / 'key_interaction.mp4', instruction)
                    result['video_status'] = 'complete'
                else:
                    result['video_status'] = 'error'
            except Exception as exc:
                result.update(video_status='error', video_error=repr(exc))
            write_json(out / 'result.json', result)
        return result
    finally:
        env.shutdown()


def run_children(config, policy_id, entries, config_path, record_video):
    # Fail before launching models when a selected reference has no fixed clock.
    calibrations = [load_calibration(config, entry, executor_for_policy(policy_id)) for entry in entries]
    results = []
    for entry, (calibration, schedule) in zip(entries, calibrations):
        out = episode_output(config, policy_id, entry)
        reset_episode_outputs(out)
        argv = [sys.executable, str(Path(__file__).resolve()), '--config', str(config_path),
                '--policy', policy_id, '--single-episode', entry['task'], str(entry['episode_id'])]
        if record_video:
            argv.append('--record-video')
        print('EVAL %s %s/episode%d' % (policy_id, entry['task'], entry['episode_id']), flush=True)
        with (out / 'replay.log').open('w', encoding='utf-8') as log:
            completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
        path = out / 'result.json'
        if path.exists():
            result = json.loads(path.read_text(encoding='utf-8'))
            if completed.returncode:
                result['worker_error'] = 'Worker exited after saving its result; see replay.log'
                if result.get('video_status') == 'pending':
                    result.update(video_status='error', video_error=result['worker_error'])
        else:
            result = interrupted_result(entry, out / 'trace.npz', completed.returncode, policy_id, calibration, schedule)
        result['returncode'] = completed.returncode
        result['manifest_sha256'] = config.runtime.manifest_sha256
        write_json(path, result)
        print('%s/episode%d: %s, steps=%s/%d, coverage_complete=%s' %
              (entry['task'], entry['episode_id'], result['stop_reason'],
               result['executed_physics_steps'], result['expected_physics_steps'], result['complete']), flush=True)
        results.append(result)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--policy', choices=('act', 'dp', 'peract2', 'ppi', 'pi05', 'dp3'))
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--episodes', type=int, nargs='+')
    parser.add_argument('--record-video', action='store_true')
    reporting = parser.add_mutually_exclusive_group()
    reporting.add_argument('--summarize', action='store_true',
                           help='After evaluation, summarize this policy and the shared GT controls')
    reporting.add_argument('--summarize-only', action='store_true', help='Rescore the full manifest without models or simulation')
    parser.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE')
    parser.add_argument('--single-episode', nargs=2, metavar=('TASK', 'NUMBER'), help='Internal worker entry')
    args = parser.parse_args(argv)
    if not args.summarize_only and args.policy is None:
        parser.error('--policy is required for evaluation')
    if args.summarize_only and (args.tasks or args.episodes or args.single_episode or args.record_video):
        parser.error('--summarize-only uses the full manifest; omit task/episode and recording flags')
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.set))
    if args.tasks is not None:
        unknown = set(args.tasks) - set(config.tasks)
        if unknown:
            parser.error('Tasks absent from config: %s' % sorted(unknown))
        config.tasks = [task for task in config.tasks if task in args.tasks]
    if args.episodes is not None:
        config.episodes = sorted(set(args.episodes))
    OmegaConf.resolve(config)
    for key in ('data_root', 'output_root', 'reference_manifest'):
        config[key] = str(Path(config[key]).expanduser().resolve())
    if (config.protocol.sampling != 'effective_nodes' or config.protocol.weighting != 'uniform'
            or config.protocol.exclude_handover_frame is not True
            or config.protocol.alignment != 'executor_calibrated'):
        parser.error('This protocol requires executor_calibrated, effective_nodes, uniform weights and exclusion of t=0')
    records, config.runtime.manifest_sha256 = read_manifest(config)
    if args.summarize_only:
        policies = [args.policy] if args.policy else list(config.policies)
        summarize_results(config, records, policies)
        summarize_calibrations(config, records)
        return
    entries = filter_records(records, config)
    if args.single_episode is not None:
        task, number = args.single_episode
        entry = next((r for r in entries if r['task'] == task and r['episode_id'] == int(number)), None)
        if entry is None:
            parser.error('Worker reference absent from the selected manifest entries')
        try:
            evaluate_one(config, args.policy, entry, args.record_video)
        except Exception as exc:
            out = episode_output(config, args.policy, entry)
            if (out / 'result.json').exists():
                result = json.loads((out / 'result.json').read_text())
                result['worker_error'] = repr(exc)
            else:
                calibration, schedule = load_calibration(config, entry, executor_for_policy(args.policy))
                result = interrupted_result(entry, out / 'trace.npz', 1, args.policy, calibration, schedule, repr(exc))
            write_json(out / 'result.json', result)
            raise
        return
    out = Path(config.output_root) / 'results' / args.policy
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'resolved_config.yaml'
    OmegaConf.save(config, config_path, resolve=True)
    run_children(config, args.policy, entries, config_path, args.record_video)
    if args.summarize:
        summarize_results(config, records, [args.policy])
        summarize_calibrations(config, records)


if __name__ == '__main__':
    main()
