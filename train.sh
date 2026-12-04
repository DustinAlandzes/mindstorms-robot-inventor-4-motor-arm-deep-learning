#!/usr/bin/env zsh

set -eu

script_dir=${0:A:h}
cd "$script_dir"

source .venv/bin/activate

dataset_root=${DATASET_ROOT:-outputs/lego_block_dataset_v2}
dataset_repo_id=${DATASET_REPO_ID:-local/lego_block_dataset_v2}
dataset_video_backend=${DATASET_VIDEO_BACKEND:-pyav}
policy_type=${POLICY_TYPE:-act}
job_name=${JOB_NAME:-lego_act_smoke_10ep_v2}
timestamp=$(date +"%Y%m%d_%H%M%S")
output_dir=${OUTPUT_DIR:-outputs/train/${timestamp}_${policy_type}_10ep_v2_smoke}
train_steps=${TRAIN_STEPS:-500}
batch_size=${BATCH_SIZE:-4}
num_workers=${NUM_WORKERS:-0}
log_freq=${LOG_FREQ:-20}
save_checkpoint=${SAVE_CHECKPOINT:-true}
save_freq=${SAVE_FREQ:-0}
eval_split=${EVAL_SPLIT:-0.0}
eval_steps=${EVAL_STEPS:-0}
wandb_enable=${WANDB_ENABLE:-false}
policy_push_to_hub=${POLICY_PUSH_TO_HUB:-false}

if [[ ! -d "$dataset_root" ]]; then
    echo "Dataset root not found: $dataset_root" >&2
    exit 1
fi

if [[ "$eval_steps" != "0" && "$eval_split" == "0.0" ]]; then
    echo "EVAL_STEPS requires EVAL_SPLIT > 0.0" >&2
    exit 1
fi

policy_device=${POLICY_DEVICE:-$(python - <<'PY'
import torch

if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    print("mps")
elif torch.cuda.is_available():
    print("cuda")
else:
    print("cpu")
PY
)}

echo "Dataset root: $dataset_root"
echo "Output dir:   $output_dir"
echo "Policy type:  $policy_type"
echo "Device:       $policy_device"
echo "Train steps:  $train_steps"

.venv/bin/lerobot-train \
  --dataset.repo_id="$dataset_repo_id" \
  --dataset.root="$dataset_root" \
    --dataset.video_backend="$dataset_video_backend" \
  --dataset.eval_split="$eval_split" \
  --policy.type="$policy_type" \
  --policy.device="$policy_device" \
  --policy.push_to_hub="$policy_push_to_hub" \
  --output_dir="$output_dir" \
  --job_name="$job_name" \
  --steps="$train_steps" \
  --batch_size="$batch_size" \
  --num_workers="$num_workers" \
  --log_freq="$log_freq" \
  --save_checkpoint="$save_checkpoint" \
  --save_freq="$save_freq" \
  --eval_steps="$eval_steps" \
  --wandb.enable="$wandb_enable"