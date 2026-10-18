#!/usr/bin/env bash
set -euo pipefail

cd /home/hdliu/occ_grasp_fall/occ_grasp_models

CUDA_VISIBLE_DEVICES=0 python eval_ppi.py \
    framework.eval_from_eps_number=0 \
    framework.eval_episodes=30 \
    framework.csv_logging=true \
    framework.tensorboard_logging=false \
    framework.eval_save_metrics=true \
    framework.eval_type=0 \
    framework.weight_name="train_ppi_ddp_four_tasks_ppi_20260413_joint4_seed0" \
    'framework.ckpt_name="epoch=0340-val_loss=8.4984550"' \
    framework.jump_step=1 \
    framework.weightsdir="$(pwd)/eval_weights/bimanual_four_tasks" \
    framework.logdir="$(pwd)/eval_logs_new_objects/epoch0340" \
    framework.eval_envs=1 \
    framework.eval_processes=1 \
    rlbench.headless=true \
    rlbench.episode_length=450 \
    rlbench.task_name="new_four_tasks" \
    'rlbench.tasks=[bimanual_pick_spoon,bimanual_pick_tray,bimanual_edge_board,bimanual_pivot_calculator]' \
    rlbench.demo_path="$(pwd)/data/eval_raw" \
    'rlbench.cameras=[over_shoulder_left,over_shoulder_right,overhead,wrist_right,wrist_left,front]' \
    'rlbench.cameras_pcd=[over_shoulder_left,over_shoulder_right,overhead,wrist_right,wrist_left,front]' \
    'rlbench.camera_resolution=[256,256]' \
    rlbench.include_lang_goal_in_obs=true \
    rlbench.gripper_mode=BimanualDiscrete \
    rlbench.arm_action_mode=BimanualEndEffectorPoseViaPlanning \
    rlbench.action_mode=BimanualMoveArmThenGripper \
    rlbench.query_freq=15 \
    method.policy.horizon_keyframe=4 \
    method.policy.horizon_continuous=50 \
    method.policy.n_obs_steps=1 \
    method.policy.n_action_steps=54 \
    'method.policy.bounding_box=[[-0.5,-0.55,0.75],[1.1,0.55,1.98]]' \
    method.policy.fps_num=6144 \
    method.policy.prediction_type=keyframe_continuous \
    method.policy.what_condition=ppi \
    method.policy.predict_point_flow=true \
    method.policy.use_lang=true \
    method.policy.use_pc_color=false \
    method.policy.pointflow_num=200 \
    method.policy.text_prompt=spoon \
    'method.policy.text_prompts=[spoon,tray,brown,calculator]' \
    method.policy.prompt_type=box \
    method.policy.sample_type=rps \
    method.policy.num_inference_steps=1000 \
    'method.policy.sam_cameras=[front]' \
    method.policy.sam_checkpoint_path="$(pwd)/../pretrained_models/sam_vit_b_01ec64.pth" \
    method.policy.gdino_config_path="$(pwd)/../repos/GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg.py" \
    method.policy.gdino_checkpoint_path="$(pwd)/../pretrained_models/groundingdino_swinb_cogcoor.pth" \
    method.policy.instruction_embeddings_path="$(pwd)/data/training_processed/instruction_embeddings.pkl" \
    cinematic_recorder.enabled=true \
    cinematic_recorder.save_path="$(pwd)/eval_videos_new_objects/epoch0340" \
    hydra.job.chdir=false \
    "$@"
