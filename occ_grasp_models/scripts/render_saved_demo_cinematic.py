#!/usr/bin/env python3
"""Re-render a saved expert demonstration with the rollout camera and overlays.

Restore the original recorded scene, waypoints, robot state and arm roles, then
execute the task's expert demonstration with live physics. The video encoder
and point/text drawing come directly from the evaluation TaskRecorder.
"""

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / part) for part in
               ("repos/PyRep", "repos/RLBench", "repos/YARR", "occ_grasp_models")]

from pyrep.objects.dummy import Dummy
from pyrep.objects.vision_sensor import VisionSensor
from rlbench.action_modes.action_mode import BimanualMoveArmThenGripper
from rlbench.action_modes.arm_action_modes import BimanualJointPosition
from rlbench.action_modes.gripper_action_modes import BimanualDiscrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from yarr.utils.video_utils import CircleCameraMotion, TaskRecorder

STRATEGIES = {1: "EdgeHang", 2: "WallLever", 3: "PressTilt"}
PHASES = {1: "PreManipulation", 2: "Grasp", 3: "ClearPath", 4: "Lift"}


class CaptureComplete(Exception):
    pass


def read_demo(episode_dir):
    with (episode_dir / "low_dim_obs.pkl").open("rb") as stream:
        demo = pickle.load(stream)
    schemes = list(episode_dir.glob("scheme_info_*.pkl"))
    if len(schemes) != 1:
        raise ValueError(f"Expected one scheme file in {episode_dir}")
    with schemes[0].open("rb") as stream:
        scheme = pickle.load(stream)
    demo.initial_observation = demo[0]
    demo.initial_arm_scheme = scheme
    variation = episode_dir / "variation_number.pkl"
    if variation.exists():
        with variation.open("rb") as stream:
            demo.variation_number = int(pickle.load(stream))
    return demo, scheme


class SavedDemoOverlay:
    def __init__(self, scheme):
        self.scheme = scheme
        self.observation = None

    def get_env_overlay_state(self, include_phase=True):
        obs = self.observation
        misc = obs.misc
        points = {"contact": misc["contact_position"], "grasp": misc["grasp_position"]}
        if misc.get("has_affordance", False):
            points["affordance"] = misc["affordance_position"]
        points["left_tip"] = obs.left.gripper_pose[:3]
        points["right_tip"] = obs.right.gripper_pose[:3]
        phase = int(misc["phase_type"])
        strategy = int(misc["strategy_type"])
        return {
            "strategy_type": strategy,
            "strategy_name": STRATEGIES[strategy],
            "phase_progress": {"current_phase": phase, "current_phase_name": PHASES.get(phase, "Complete")},
            "gt_arm_scheme": self.scheme["active_scheme"],
            "gt_arm_roles": self.scheme["role_assignment"],
            "points_3d": points,
        }


class ReplayRecorder(TaskRecorder):
    def take_snap(self, obs):
        # An explicit sensor renders the restored state without a physics step.
        self._cam_motion.step()
        self._cam_motion.cam.handle_explicitly()
        frame = (self._cam_motion.cam.capture_rgb() * 255.0).astype(np.uint8)
        frame = self._apply_overlay(frame, obs)
        self._current_snaps.append(frame)
        self._current_frame_indices.append(self._frame_count)
        self._frame_count += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-json", type=Path, help="Sequential list of episode_dir/video records")
    parser.add_argument("--max-frames", type=int, default=0, help="Only for a rendering smoke check")
    parser.add_argument("--camera-offset-degrees", type=float, default=0.0)
    args = parser.parse_args()
    if args.batch_json:
        for row in json.loads(args.batch_json.read_text()):
            output = Path(row["video"])
            if output.exists():
                metadata = json.loads(output.with_suffix(".json").read_text())
                if not metadata.get("expert_success") or metadata.get("capped"):
                    raise ValueError(f"Existing video has not passed validation: {output}")
                print(f"Already rendered and validated: {output.name}", flush=True)
                continue
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()),
                            "--episode-dir", row["episode_dir"], "--output", str(output),
                            "--camera-offset-degrees", str(row.get("camera_offset_degrees", 0.0))], check=True)
        return
    if args.episode_dir is None or args.output is None:
        parser.error("Pass --episode-dir and --output, or --batch-json")
    episode = args.episode_dir.resolve()
    task_name = episode.parents[2].name.split(".")[0]
    demo, scheme = read_demo(episode)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing video: {output}")
    tmp_video = output.with_name(output.stem + ".partial.mp4")
    if tmp_video.exists():
        raise FileExistsError(tmp_video)
    cfg = ObservationConfig(camera_configs={}, robot_name="dual_panda")
    cfg.set_all_low_dim(True)
    cfg.record_gripper_closing = True
    env = Environment(
        action_mode=BimanualMoveArmThenGripper(BimanualJointPosition(), BimanualDiscrete()),
        obs_config=cfg, robot_setup="dual_panda", headless=True,
    )
    started = time.monotonic()
    frame_info = []
    try:
        print(f"Launching simulator for {task_name} {episode.name}", flush=True)
        env.launch()
        task_env = env.get_task(task_file_to_task_class(task_name, bimanual=True))
        descriptions, first_obs = task_env.reset_to_demo(demo, restore_scene=True)
        scene = task_env._scene
        initial_errors = {
            "object_m": float(np.linalg.norm(first_obs.object_6d_pose["position"]
                                              - demo[0].object_6d_pose["position"])),
            "contact_m": float(np.linalg.norm(np.asarray(first_obs.misc["contact_position"])
                                               - demo[0].misc["contact_position"])),
            "grasp_m": float(np.linalg.norm(np.asarray(first_obs.misc["grasp_position"])
                                             - demo[0].misc["grasp_position"])),
        }
        if max(initial_errors.values()) > 1e-4:
            raise ValueError(f"Saved initial layout was not restored: {initial_errors}")

        # Match CustomMultiTaskRLBenchEnv.launch and the evaluation runner.
        base = Dummy("cam_cinematic_base")
        base.rotate([0, 0, np.pi * 0.75])
        placeholder = Dummy("cam_cinematic_placeholder")
        camera = VisionSensor.create([1280, 720])
        camera.set_pose(placeholder.get_pose())
        camera.set_parent(placeholder)
        camera.set_explicit_handling(True)
        motion = CircleCameraMotion(camera, base, 0.005,
                                    init_rotation=np.pi + np.deg2rad(args.camera_offset_degrees))
        adapter = SavedDemoOverlay(scheme)
        overlay_cfg = SimpleNamespace(
            overlay_enabled=True, overlay_source="env", overlay_draw_keypoints=True,
            overlay_draw_grippers=True, overlay_draw_phase=True,
            overlay_draw_gt_arm_scheme=True, overlay_draw_xyz_table=False,
            save_video=True, save_frame_dir=None,
        )
        recorder = ReplayRecorder(adapter, motion, fps=30, overlay_cfg=overlay_cfg)
        camera_metadata = {
            "resolution": camera.get_resolution(), "fps": 30,
            "rotate_speed_radians_per_frame": 0.005,
            "camera_offset_degrees": args.camera_offset_degrees,
            "render_mode": str(camera.get_render_mode()),
            "perspective_angle": camera.get_perspective_angle(),
            "initial_matrix": np.asarray(camera.get_matrix()).tolist(),
            "intrinsics": np.asarray(camera.get_intrinsic_matrix()).tolist(),
            "marker_radius_px": 7, "marker_outline_radius_px": 9,
            "marker_outline_thickness_px": 1, "marker_font_scale": 0.48,
        }
        def capture(obs):
            index = len(frame_info)
            adapter.observation = obs
            recorder.take_snap(obs)
            frame_info.append({"frame": index, "phase": int(obs.misc["phase_type"]),
                               "object_z": float(obs.object_6d_pose["position"][2])})
            if index % 50 == 0:
                print(f"{task_name} {episode.name}: {index + 1} frames, phase {obs.misc['phase_type']}", flush=True)
            if args.max_frames and len(frame_info) >= args.max_frames:
                raise CaptureComplete()

        capped = False
        scene.robot.right_arm.set_control_loop_enabled(True)
        scene.robot.left_arm.set_control_loop_enabled(True)
        try:
            capture(first_obs)
            scene.get_demo(record=False, callable_each_step=capture, randomly_place=False)
        except CaptureComplete:
            capped = True
        success = None if capped else bool(scene.task.success()[0])
        if not capped and not success:
            raise RuntimeError("Expert demonstration did not complete successfully")
        count = len(frame_info)
        phases_seen = sorted(set(info["phase"] for info in frame_info))
        if not capped and not all(phase in phases_seen for phase in (1, 2, 3, 4)):
            raise RuntimeError(f"Expert demonstration did not show all four phases: {phases_seen}")
        target = scene.task.target_object
        grasper = getattr(scene.robot, scheme["role_assignment"]["grasper"] + "_gripper")
        pusher = getattr(scene.robot, scheme["role_assignment"]["pusher"] + "_gripper")
        final_state = {
            "target_position": np.asarray(target.get_position()).tolist(),
            "attached_to_grasper": any(obj.get_handle() == target.get_handle()
                                       for obj in grasper.get_grasped_objects()),
            "attached_to_pusher": any(obj.get_handle() == target.get_handle()
                                      for obj in pusher.get_grasped_objects()),
        }
        if not capped and (not final_state["attached_to_grasper"] or final_state["attached_to_pusher"]):
            raise RuntimeError(f"Unexpected expert final grasp: {final_state}")
        recorder.save(str(tmp_video), descriptions[0], None)
        metadata = {
            "task": task_name, "episode": int(episode.name[len("episode"):]),
            "source_episode": str(episode), "source_type": "saved_layout_expert_demonstration",
            "source_sha256": hashlib.sha256((episode / "low_dim_obs.pkl").read_bytes()).hexdigest(),
            "scheme": scheme, "frames": count, "original_observations": len(demo),
            "camera": camera_metadata, "initial_layout_error": initial_errors,
            "expert_success": success, "capped": capped, "phases_seen": phases_seen,
            "final_state": final_state,
            "phase_changes": [info for i, info in enumerate(frame_info)
                              if i == 0 or info["phase"] != frame_info[i - 1]["phase"]],
            "frame_info": frame_info, "seconds_elapsed": time.monotonic() - started,
            "renderer": str(Path(__file__).resolve()),
            "overlay_implementation": str(REPO_ROOT / "repos/YARR/yarr/utils/video_utils.py"),
        }
        tmp_video.replace(output)
        output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        print(f"Wrote {output}; {count} frames; expert_success={success}; phases={phases_seen}", flush=True)
    finally:
        env.shutdown()


if __name__ == "__main__":
    main()
