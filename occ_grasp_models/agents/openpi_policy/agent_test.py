import copy
from pathlib import Path
import unittest

import numpy as np
from omegaconf import OmegaConf

from agents.openpi_policy import agent as openpi_agent
from agents.openpi_policy import launch_utils


_TASK = "bimanual_pick_plate"


def _task_texts(label):
    return {
        "1": "%s phase 1" % label,
        "1_to_2": "%s transition 1 to 2" % label,
        "2": "%s phase 2" % label,
        "2_to_3": "%s transition 2 to 3" % label,
        "3": "%s phase 3" % label,
        "3_to_4": "%s transition 3 to 4" % label,
        "4": "%s phase 4" % label,
    }


def _metadata(action_horizon=20, replan_steps=10, protocol="protocol_a"):
    subtask_texts = {_TASK: _task_texts(protocol)}
    return {
        "action_layout": openpi_agent.EXPECTED_ACTION_LAYOUT,
        "language_condition": "oracle_text_%s" % protocol,
        "subtask_protocol": protocol,
        "action_horizon": action_horizon,
        "replan_steps": replan_steps,
        "subtask_texts": subtask_texts,
        "subtask_texts_sha256": openpi_agent._canonical_sha256(subtask_texts),
    }


def _oracle_agent(replan_steps=10):
    return openpi_agent.OpenPIPolicyAgent(
        replan_steps=replan_steps,
        oracle_phase_enabled=True,
        oracle_phase_task=_TASK,
    )


def _observation(phase_state=None):
    if phase_state is None:
        phase_state = [1, 0, 0, 0]
    return {
        "front_rgb": np.zeros((4, 4, 3), dtype=np.uint8),
        "wrist_left_rgb": np.zeros((4, 4, 3), dtype=np.uint8),
        "wrist_right_rgb": np.zeros((4, 4, 3), dtype=np.uint8),
        "left_joint_positions": np.zeros(7, dtype=np.float32),
        "left_gripper_open": np.ones(1, dtype=np.float32),
        "right_joint_positions": np.zeros(7, dtype=np.float32),
        "right_gripper_open": np.ones(1, dtype=np.float32),
        "lang_goal": "overall task prompt",
        "oracle_phase_state": np.asarray(phase_state, dtype=np.int64),
    }


class _FakeClient(object):
    def __init__(self, actions):
        self.actions = actions
        self.last_observation = None

    def infer(self, observation):
        self.last_observation = observation
        return {"actions": self.actions}


class OracleSelectorTest(unittest.TestCase):
    def test_initial_and_adjacent_forward_types(self):
        self.assertEqual(
            openpi_agent._select_oracle_subtask_type(2, 0, 0, 0, None),
            ("2", "initial_pure"),
        )
        for phase_pair, expected_type in (
            ((1, 2), "1_to_2"),
            ((2, 3), "2_to_3"),
            ((3, 4), "3_to_4"),
        ):
            old_phase, new_phase = phase_pair
            self.assertEqual(
                openpi_agent._select_oracle_subtask_type(
                    new_phase, 8, old_phase, new_phase, 7
                ),
                (expected_type, "single_adjacent_forward"),
            )

    def test_transition_is_one_shot_and_abnormal_changes_fall_back(self):
        fallback_cases = (
            (2, 8, 1, 2, 8),
            (2, 8, 3, 2, 7),
            (3, 8, 1, 3, 7),
            (3, 9, 2, 3, 7),
            (3, 8, 1, 2, 7),
        )
        for values in fallback_cases:
            with self.subTest(values=values):
                selected, reason = openpi_agent._select_oracle_subtask_type(*values)
                self.assertEqual(selected, str(values[0]))
                self.assertEqual(reason, "pure_current")

    def test_invalid_selector_state_fails(self):
        with self.assertRaisesRegex(ValueError, "Cannot replan from phase"):
            openpi_agent._select_oracle_subtask_type(5, 1, 4, 5, 0)
        with self.assertRaisesRegex(ValueError, "moved backwards"):
            openpi_agent._select_oracle_subtask_type(2, 3, 1, 2, 4)
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            openpi_agent._select_oracle_subtask_type(2.0, 3, 1, 2, 2)


class OracleStateTest(unittest.TestCase):
    def test_extracts_latest_integer_state(self):
        observation = {
            "oracle_phase_state": np.asarray(
                [[[1, 0, 0, 0], [2, 1, 1, 2]]], dtype=np.int64
            )
        }
        self.assertEqual(
            openpi_agent._extract_oracle_phase_state(observation),
            (2, 1, 1, 2),
        )

    def test_rejects_malformed_or_inconsistent_state(self):
        invalid_states = (
            np.asarray([1, 0, 0], dtype=np.int64),
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.asarray([1, 0, 1, 2], dtype=np.int64),
            np.asarray([2, 1, 2, 2], dtype=np.int64),
            np.asarray([6, 1, 4, 5], dtype=np.int64),
        )
        for state in invalid_states:
            with self.subTest(state=state), self.assertRaises(ValueError):
                openpi_agent._extract_oracle_phase_state(
                    {"oracle_phase_state": state}
                )


class OracleMetadataTest(unittest.TestCase):
    def test_accepts_protocol_independent_h_and_k(self):
        for action_horizon, replan_steps, protocol in (
            (20, 10, "protocol_a"),
            (8, 3, "protocol_b"),
        ):
            with self.subTest(protocol=protocol):
                agent = _oracle_agent(replan_steps)
                agent._validate_server_metadata(
                    _metadata(action_horizon, replan_steps, protocol)
                )
                self.assertEqual(agent._oracle_action_horizon, action_horizon)
                self.assertEqual(
                    agent._oracle_subtask_texts,
                    _task_texts(protocol),
                )

    def test_rejects_invalid_contract_fields(self):
        invalid_metadata = []

        metadata = _metadata()
        metadata["subtask_protocol"] = ""
        invalid_metadata.append(metadata)

        metadata = _metadata()
        metadata["action_horizon"] = True
        invalid_metadata.append(metadata)

        metadata = _metadata()
        metadata["replan_steps"] = True
        invalid_metadata.append(metadata)

        metadata = _metadata()
        metadata["replan_steps"] = 9
        invalid_metadata.append(metadata)

        metadata = _metadata(action_horizon=8, replan_steps=10)
        invalid_metadata.append(metadata)

        metadata = _metadata()
        metadata["subtask_texts_sha256"] = "sha256:wrong"
        invalid_metadata.append(metadata)

        metadata = _metadata()
        del metadata["subtask_texts"][_TASK]
        metadata["subtask_texts_sha256"] = openpi_agent._canonical_sha256(
            metadata["subtask_texts"]
        )
        invalid_metadata.append(metadata)

        metadata = _metadata()
        metadata["subtask_texts"][_TASK]["4"] = 4
        metadata["subtask_texts_sha256"] = openpi_agent._canonical_sha256(
            metadata["subtask_texts"]
        )
        invalid_metadata.append(metadata)

        metadata = _metadata()
        del metadata["subtask_texts"][_TASK]["3_to_4"]
        metadata["subtask_texts_sha256"] = openpi_agent._canonical_sha256(
            metadata["subtask_texts"]
        )
        invalid_metadata.append(metadata)

        metadata = _metadata()
        metadata["subtask_texts"][_TASK]["4"] = ""
        metadata["subtask_texts_sha256"] = openpi_agent._canonical_sha256(
            metadata["subtask_texts"]
        )
        invalid_metadata.append(metadata)

        for metadata in invalid_metadata:
            with self.subTest(metadata=metadata), self.assertRaises(RuntimeError):
                _oracle_agent()._validate_server_metadata(copy.deepcopy(metadata))

    def test_old_generated_subtask_metadata_has_no_compatibility_path(self):
        old_metadata = {
            "action_layout": openpi_agent.EXPECTED_ACTION_LAYOUT,
            "language_condition": "generated_subtask",
            "subtask_replan_steps": 10,
            "action_horizon": 20,
        }
        with self.assertRaises(RuntimeError):
            _oracle_agent()._validate_server_metadata(old_metadata)

    def test_act_uses_metadata_text_and_requires_exact_h_by_16_shape(self):
        for action_horizon, replan_steps, protocol in (
            (20, 10, "protocol_a"),
            (8, 3, "protocol_b"),
        ):
            with self.subTest(protocol=protocol):
                agent = _oracle_agent(replan_steps)
                agent._validate_server_metadata(
                    _metadata(action_horizon, replan_steps, protocol)
                )
                client = _FakeClient(
                    np.zeros((action_horizon, 16), dtype=np.float32)
                )
                agent._client = client

                result = agent.act(999, _observation(), deterministic=True)

                self.assertEqual(
                    client.last_observation["prompt"],
                    _task_texts(protocol)["1"],
                )
                self.assertEqual(result.info["pred_info"]["type"], "1")
                self.assertEqual(result.info["pred_info"]["episode_step"], 0)

        agent = _oracle_agent(3)
        agent._validate_server_metadata(_metadata(8, 3, "shape_check"))
        agent._client = _FakeClient(np.zeros((7, 16), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "metadata H"):
            agent.act(0, _observation(), deterministic=True)


class DeploymentStrategyTest(unittest.TestCase):
    def test_factory_gates_yaml_and_preserves_legacy_outputs(self):
        conf = Path(__file__).resolve().parents[2] / "conf"
        cfg = OmegaConf.load(conf / "eval_openpi.yaml")
        cfg.method = OmegaConf.load(conf / "method/OPENPI_POLICY.yaml")
        cfg.method.replan_steps = 2
        self.assertFalse(cfg.method.deploy_strategy_enabled)
        default = launch_utils.create_agent(cfg)
        cfg.method.deploy_strategy_enabled = True
        enabled = launch_utils.create_agent(cfg)
        self.assertEqual((enabled._overlap_blend_steps, enabled._max_joint_step_rad,
                          enabled._gripper_cooldown_steps, enabled._gripper_release_confirm_steps), (8, .08, 20, 2))
        cfg.method.max_joint_step_rad = None
        self.assertIsNone(launch_utils.create_agent(cfg)._max_joint_step_rad)
        for key in ("deploy_strategy_enabled", "overlap_blend_steps", "max_joint_step_rad",
                    "gripper_cooldown_steps", "gripper_release_confirm_steps"):
            del cfg.method[key]
        legacy = launch_utils.create_agent(cfg)
        # A fixed stream of server chunks reproduces the original right-first layout and 0.4/0.6 hysteresis.
        chunks = np.arange(2 * 4 * 16, dtype=np.float32).reshape(2, 4, 16)
        chunks[0, :2, 7] = [.3, .5]
        chunks[0, :2, 15] = [.5, .3]
        chunks[1, :2, 7] = [.7, .5]
        chunks[1, :2, 15] = [.5, .7]
        chunks.setflags(write=False)
        for agent in (default, legacy):
            agent._client = _FakeClient(chunks[0])
            for t, (left, right) in enumerate(((0, 1), (0, 0), (1, 0), (1, 1))):
                agent._client.actions = chunks[t // 2]
                row = chunks[t // 2, t % 2]
                expected = np.r_[row[8:15], right, row[:7], left]
                np.testing.assert_array_equal(agent.act(t, _observation(), True).action, expected)

    def test_overlap_uses_aligned_tail_and_only_blends_joints(self):
        old = np.repeat(np.array([[0], [1], [3], [6]], dtype=np.float32), 16, axis=1)
        new = np.full((3, 16), 12, dtype=np.float32)
        old[:, [7, 15]] = [1, 0]
        new[:, [7, 15]] = [0, 1]
        new.setflags(write=False)
        for k, expected in ((2, [(3 * 2 + 12) / 3, (6 + 12 * 2) / 3]), (4, [12, 12])):
            with self.subTest(k=k):
                agent = openpi_agent.OpenPIPolicyAgent(replan_steps=k, overlap_blend_steps=8)
                agent._client = _FakeClient(old)
                for step in range(k):
                    self.assertEqual(agent.act(step, _observation(), True).action[0], old[step, 8])
                agent._client.actions = new
                for target in expected:
                    row = agent.act(0, _observation(), True).action
                    np.testing.assert_allclose(np.r_[row[:7], row[8:15]], target)
                    np.testing.assert_array_equal(row[[7, 15]], [1, 0])
                agent.reset()
                self.assertEqual(agent.act(0, _observation(), True).action[0], 12)
        np.testing.assert_array_equal(new[:, 0], 12)

    def test_clamp_uses_current_observation_on_cached_steps_and_preserves_grippers(self):
        agent = openpi_agent.OpenPIPolicyAgent(replan_steps=2, max_joint_step_rad=.08)
        targets = np.arange(14, dtype=np.float32)
        row = np.r_[targets[:7], .3, targets[7:], .8].astype(np.float32)
        agent._client = _FakeClient(np.stack([row, row]))
        obs = _observation()
        for step, offsets in enumerate((np.linspace(-.3, .3, 14), np.linspace(.2, -.2, 14))):
            current = targets + offsets.astype(np.float32)
            obs.update(left_joint_positions=current[:7], right_joint_positions=current[7:])
            expected = np.clip(targets, current - .08, current + .08)
            np.testing.assert_array_equal(
                agent.act(step, obs, True).action, np.r_[expected[7:], 1., expected[:7], 0.],
            )
        np.testing.assert_array_equal(agent._action_cache, np.stack([row, row]))
        agent.reset()
        obs["right_joint_positions"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite observed"):
            agent.act(0, obs, True)
        agent.reset()
        agent._client.actions[0, 2] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite action"):
            agent.act(0, _observation(), True)

    def test_gripper_guard_cooldown_confirmation_replanning_and_handover(self):
        agent = openpi_agent.OpenPIPolicyAgent(
            replan_steps=2, gripper_cooldown_steps=20, gripper_release_confirm_steps=2,
        )
        agent._client = _FakeClient(None)
        obs = _observation()
        commands = [(0, 1)] + [(1, 0)] * 20 + [(1, 1), (.5, 1), (1, 1), (1, 0), (1, 0), (1, 1)]

        def step(t):
            if t % 2 == 0:
                pair = commands[t:t + 2]
                chunk = np.zeros((len(pair), 16), dtype=np.float32)
                chunk[:, [7, 15]] = pair
                agent._client.actions = chunk
            return tuple(agent.act(t, obs, True).action[[15, 7]])

        self.assertEqual(step(0), (0, 1))
        for t in range(1, 21):
            self.assertEqual(step(t), (0, 0))
        self.assertEqual(step(21), (0, 0))  # Earliest eligible left release sample.
        self.assertEqual(step(22), (0, 0))  # Interrupt left; right is now eligible.
        self.assertEqual(step(23), (0, 1))
        self.assertEqual(step(24), (1, 1))  # Left confirmation spans two chunks.
        agent.prime_gripper_state(0, 1)
        self.assertEqual(step(25), (0, 0))  # Right closes immediately after priming.
        agent.prime_gripper_state(0, 1)
        self.assertEqual(step(26), (0, 1))  # Pending left confirmation was cleared.
        agent.reset()
        commands = [(0, 0), (1, 1), (1, 1)] + [(0, 0)] * 21
        self.assertEqual(step(0), (0, 0))
        # With closed handover and a confirmed opening, the 21st following step may close again.
        agent.prime_gripper_state(0, 0)
        self.assertEqual(step(1), (0, 0))
        self.assertEqual(step(2), (1, 1))
        for t in range(3, 23):
            self.assertEqual(step(t), (1, 1))
        self.assertEqual(step(23), (0, 0))

    def test_deployment_parameter_ranges(self):
        for options in (dict(overlap_blend_steps=-1), dict(gripper_cooldown_steps=-1),
                        dict(gripper_release_confirm_steps=0), dict(max_joint_step_rad=0),
                        dict(max_joint_step_rad=np.nan)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                openpi_agent.OpenPIPolicyAgent(**options)


if __name__ == "__main__":
    unittest.main()
