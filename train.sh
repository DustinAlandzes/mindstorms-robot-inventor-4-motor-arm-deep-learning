#!/usr/bin/env zsh

set -eu

script_dir=${0:A:h}
cd "$script_dir"

source .venv/bin/activate

dataset_root=${DATASET_ROOT:-outputs/lego_block_dataset_v2}
dataset_repo_id=${DATASET_REPO_ID:-local/lego_block_dataset_v2}
dataset_video_backend=${DATASET_VIDEO_BACKEND:-pyav}
# POLICY_TYPE selects the policy class passed to `--policy.type`. Supported here:
#   diffusion  Diffusion Policy (default)
#   act        Action Chunking Transformer (the previous default)
#   pi0, pi05, smolvla  flow-matching VLA policies. These are meant to be fine-tuned from
#              pretrained weights: set POLICY_PATH (e.g. lerobot/smolvla_base) and they are
#              loaded with `--policy.path` instead of `--policy.type`.
policy_type=${POLICY_TYPE:-diffusion}
policy_path=${POLICY_PATH:-}
job_name=${JOB_NAME:-lego_${policy_type}}
timestamp=$(date +"%Y%m%d_%H%M%S")
output_dir=${OUTPUT_DIR:-outputs/train/${timestamp}_${policy_type}}
# The first dataset has about 3000 frames. 500 steps at batch 4 was ~0.66 epoch.
# 20000 steps at batch 8 is ~50 epochs of that dataset.
train_steps=${TRAIN_STEPS:-20000}
batch_size=${BATCH_SIZE:-8}
num_workers=${NUM_WORKERS:-0}
log_freq=${LOG_FREQ:-100}
save_checkpoint=${SAVE_CHECKPOINT:-true}
save_freq=${SAVE_FREQ:-5000}
# Hold out a fraction of episodes and report loss on them every EVAL_STEPS steps.
# With 10 episodes, 0.2 holds out 2. Set EVAL_SPLIT=0.0 EVAL_STEPS=0 to train on everything.
eval_split=${EVAL_SPLIT:-0.2}
eval_steps=${EVAL_STEPS:-1000}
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

case "$policy_type" in
    diffusion|act|pi0|pi05|smolvla) ;;
    *)
        echo "Unsupported POLICY_TYPE: $policy_type (expected diffusion, act, pi0, pi05 or smolvla)" >&2
        exit 1
        ;;
esac

if [[ -n "$policy_path" ]]; then
    policy_args=(--policy.path="$policy_path")
elif [[ "$policy_type" == pi0 || "$policy_type" == pi05 || "$policy_type" == smolvla ]]; then
    echo "POLICY_TYPE=$policy_type should be fine-tuned from pretrained weights; set POLICY_PATH." >&2
    exit 1
else
    policy_args=(--policy.type="$policy_type")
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
echo "Batch size:   $batch_size"
echo "Eval split:   $eval_split (every $eval_steps steps)"

.venv/bin/lerobot-train \
  --dataset.repo_id="$dataset_repo_id" \
  --dataset.root="$dataset_root" \
    --dataset.video_backend="$dataset_video_backend" \
  --dataset.eval_split="$eval_split" \
  "${policy_args[@]}" \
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