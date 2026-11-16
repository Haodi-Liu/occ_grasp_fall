"""Thin adapters around the existing OCC and DP3 inference implementations."""

from collections import deque
from pathlib import Path
import json
import sys

import numpy as np
from omegaconf import OmegaConf


def load_occ_config(policy_id, spec, task_name):
    if policy_id in ('ppi', 'pi05'):
        from hydra import compose, initialize_config_dir
        path = Path(spec.eval_config).resolve()
        with initialize_config_dir(config_dir=str(path.parent), version_base='1.1'):
            cfg = compose(config_name=path.stem)
        OmegaConf.set_struct(cfg, False)
        if policy_id == 'ppi':
            policy = OmegaConf.to_container(OmegaConf.load(spec.train_config).policy, resolve=True)
            policy.pop('_target_', None)
            cfg.method.policy = OmegaConf.merge(cfg.method.policy, policy)
    else:
        cfg = OmegaConf.load(spec.train_config)
    cfg = OmegaConf.merge(cfg, spec.get('overrides', {}),
                          spec.get('task_overrides', {}).get(task_name, {}))
    cfg.rlbench.tasks = [task_name]
    if policy_id == 'ppi':
        cfg.method.policy.text_prompts = [spec.task_prompts[task_name]]
        cfg.method.policy.text_prompt = spec.task_prompts[task_name]
        cfg.method.policy.enable_eval_visualization = False
        checkpoint = Path(spec.checkpoint)
        cfg.framework.weightsdir = str(checkpoint.parents[2])
        cfg.framework.weight_name = checkpoint.parents[1].name
        cfg.framework.ckpt_name = checkpoint.name[:-len('.pth.tar')]
    if policy_id == 'pi05':
        cfg.method.oracle_phase_enabled = False
    OmegaConf.resolve(cfg)
    return cfg


class OCCAdapter:
    def __init__(self, policy_id, spec, cfg, device, budget_steps):
        import torch
        from agents.agent_factory import create_agent
        self.torch, self.device, self.policy_id = torch, torch.device(device), policy_id
        self.agent = create_agent(cfg)
        self.agent.build(training=False, device=self.device)
        if policy_id == 'ppi':
            weights = cfg.framework.weightsdir
        elif policy_id == 'pi05':
            weights = ''  # The existing loader connects to an already loaded service.
        else:
            path = Path(spec.checkpoint)
            weights = str(path.parent if path.is_file() else path)
        self.agent.load_weights(weights)
        if policy_id == 'act':
            inner = self.agent._pose_agent
            inner._episode_length = max(inner._episode_length, budget_steps)
        if policy_id == 'ppi':
            self.timesteps = int(cfg.method.policy.n_obs_steps)
        else:
            self.timesteps = int(OmegaConf.select(cfg, 'method.prev_action_horizon', default=
                                 OmegaConf.select(cfg, 'replay.timesteps', default=1)))
        self.history = None

    def reset(self, previous):
        self.agent.reset()
        self.history = None
        if self.policy_id == 'pi05':
            self.agent.prime_gripper_state(previous['left'], previous['right'])

    def act(self, raw_obs, env, action_step):
        obs = env.policy_observation(raw_obs, action_step)
        language = obs.pop('lang_goal')
        if self.history is None:
            self.history = {k: deque([np.asarray(v)] * self.timesteps, maxlen=self.timesteps)
                            for k, v in obs.items()}
        else:
            for key, value in obs.items():
                self.history[key].append(np.asarray(value))
        batch = {}
        for key, history in self.history.items():
            value = np.stack(history)[None]
            if value.dtype == np.float64:
                value = value.astype(np.float32)
            batch[key] = self.torch.as_tensor(value, device=self.device)
        batch['lang_goal'] = language
        with self.torch.no_grad():
            return self.agent.act(action_step, batch, deterministic=True)

    def metadata(self):
        import inspect
        inner = getattr(self.agent, '_pose_agent', self.agent)
        if self.policy_id == 'dp':
            branch = 'ema_model' if inner._ema_model is not None else 'policy'
        else:
            branch = {'act': 'actor_state_dict', 'ppi': 'model_state_dict',
                      'peract2': 'QAttentionAgent', 'pi05': 'remote_service'}[self.policy_id]
        result = dict(weight_branch=branch, agent_module=inspect.getfile(type(inner)),
                      policy_rng='server_continuous' if self.policy_id == 'pi05' else 'local_torch_per_episode')
        if self.policy_id == 'pi05':
            result['server_metadata'] = self.agent._server_metadata
        return result


def dp3_instruction_feature(payload, instruction, checkpoint, cache_dir):
    from diffusion_policy_3d.common.rlbench_language import encode_instructions, text_hash
    for row in payload['language']['instructions']:
        if row['text'] == instruction:
            return np.asarray(payload['language']['embeddings'][row['row']], dtype=np.float32)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (text_hash(instruction) + '.npz')
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if (str(cache['text']) != instruction or
                    json.loads(str(cache['encoder'])) != payload['language']['encoder']):
                raise ValueError('Language cache/encoder mismatch')
            return cache['feature'].copy()
    _, vectors, metadata = encode_instructions([instruction], checkpoint)
    if metadata != payload['language']['encoder']:
        raise ValueError('Evaluation language encoder differs from training')
    np.savez(path, feature=vectors[0], text=instruction, encoder=json.dumps(metadata, sort_keys=True))
    return vectors[0]


class DP3Adapter:
    def __init__(self, spec, external, device, instruction, language_cache):
        import torch
        # Keep the current OCC simulator paths ahead of the external snapshot.
        sys.path.append(str(Path(external.dp3_root) / '3D-Diffusion-Policy'))
        from diffusion_policy_3d.common.rlbench_bimanual_workflow import load_policy
        from diffusion_policy_3d.common.rlbench_bimanual_utils import encode_observation, decode_action
        from diffusion_policy_3d.common.rlbench_pointcloud import observation_pointcloud
        self.policy, self.cfg, payload = load_policy(
            spec.checkpoint, external.dp3_cache_root, device, check_simulator=False)
        self.torch, self.device = torch, torch.device(device)
        self.encode_observation, self.decode_action = encode_observation, decode_action
        self.observation_pointcloud = observation_pointcloud
        self.preprocessing = OmegaConf.to_container(self.cfg.preprocessing, resolve=True)
        self.feature = dp3_instruction_feature(payload, instruction, external.dp3_clip_checkpoint, language_cache)
        self.invalid_predictions = {}
        self.history, self.actions = None, deque()

    def reset(self, previous):
        self.policy.reset()
        self.history, self.actions = None, deque()
        self.invalid_predictions = {}

    def act(self, raw_obs, env, action_step):
        from yarr.agents.agent import ActResult
        from rlbench.backend.exceptions import InvalidActionError
        depths = {name: raw_obs.perception_data[name + '_depth']
                  for name in self.preprocessing['cameras']}
        obs = dict(point_cloud=self.observation_pointcloud(depths, raw_obs.misc, self.preprocessing),
                   agent_pos=self.encode_observation(raw_obs))
        if self.history is None:
            self.history = deque([obs] * self.cfg.n_obs_steps, maxlen=self.cfg.n_obs_steps)
        else:
            self.history.append(obs)
        if not self.actions:
            batch = {k: self.torch.as_tensor(np.stack([o[k] for o in self.history]),
                                             device=self.device, dtype=self.torch.float32)[None]
                     for k in ('point_cloud', 'agent_pos')}
            batch['lang'] = self.torch.as_tensor(np.stack([self.feature] * self.cfg.n_obs_steps),
                                                 device=self.device)[None]
            with self.torch.no_grad():
                block = self.policy.predict_action(batch)['action'][0].cpu().numpy()
            if block.ndim != 2 or block.shape[1] != 16 or not 1 <= len(block) <= self.cfg.n_action_steps:
                raise ValueError('Invalid DP3 action block shape')
            self.actions.extend(block)
        try:
            action = self.decode_action(self.actions.popleft(), self.invalid_predictions)
        except ValueError as exc:
            raise InvalidActionError(str(exc)) from exc
        return ActResult(action)

    def metadata(self):
        import inspect
        return dict(weight_branch='ema_model', agent_module=inspect.getfile(type(self.policy)),
                    policy_rng='local_torch_per_episode', invalid_predictions=self.invalid_predictions)
