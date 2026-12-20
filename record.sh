#!/usr/bin/env zsh

set -eu

script_dir=${0:A:h}
cd "$script_dir"

source .venv/bin/activate
source ./pipeline_config.zsh

# New default root: the existing v2 dataset was recorded at 30 fps and must not be appended to at LEGO_FPS.
dataset_root=${DATASET_ROOT:-outputs/lego_block_dataset_v3}
dataset_repo_id=${DATASET_REPO_ID:-local/lego_block_dataset_v3}
num_episodes=${NUM_EPISODES:-10}

# Camera fps is the camera hardware mode; it must be >= LEGO_FPS and is independent of it.
camera_fps=${CAMERA_FPS:-30}

lerobot-record \
  --teleop.type=lego_teleop \
  --teleop.transport=pybricks_ble \
  --robot.type=4_motor_lego_arm \
  --robot.transport=pybricks_ble \
  --robot.command_mode=observe_only \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, backend: 1200, width: 640, height: 480, fps: ${camera_fps}}}" \
  --dataset.repo_id="$dataset_repo_id" \
  --dataset.root="$dataset_root" \
  --dataset.fps="$LEGO_FPS" \
  --dataset.push_to_hub=false \
  --dataset.num_episodes="$num_episodes" \
  --dataset.single_task="Pick up the LEGO block from the yellow/teal brick layer and place it in the target area."
