#!/usr/bin/env zsh

set -eu

script_dir=${0:A:h}
cd "$script_dir"

source .venv/bin/activate
source ./pipeline_config.zsh

policy_path=${POLICY_PATH:-}
if [[ -z "$policy_path" ]]; then
    checkpoint_candidates=(outputs/train/*/checkpoints/last/pretrained_model(N))
    if (( ${#checkpoint_candidates[@]} == 0 )); then
        echo "No rollout policy checkpoint found under outputs/train/*/checkpoints/last/pretrained_model" >&2
        exit 1
    fi
    policy_path=$(ls -dt ${checkpoint_candidates[@]} | head -n 1)
fi

robot_type=${ROBOT_TYPE:-4_motor_lego_arm}
robot_program_path=${ROBOT_PROGRAM_PATH:-gyro/hub_receiver.py}
robot_wait_for_first_packet_s=${ROBOT_WAIT_FOR_FIRST_PACKET_S:-10}
camera_index=${CAMERA_INDEX:-0}
camera_backend=${CAMERA_BACKEND:-1200}
camera_width=${CAMERA_WIDTH:-640}
camera_height=${CAMERA_HEIGHT:-480}
camera_fps=${CAMERA_FPS:-30}
camera_preflight=${CAMERA_PREFLIGHT:-true}
rollout_duration=${ROLLOUT_DURATION:-30}
# Must equal the fps the policy's training dataset was recorded at (see pipeline_config.zsh).
rollout_fps=${ROLLOUT_FPS:-$LEGO_FPS}
rollout_task=${ROLLOUT_TASK:-Pick up the LEGO block from the yellow/teal brick layer and place it in the target area.}
rollout_device=${ROLLOUT_DEVICE:-}
display_data=${DISPLAY_DATA:-false}
play_sounds=${PLAY_SOUNDS:-false}
return_to_initial_position=${RETURN_TO_INITIAL_POSITION:-false}
dry_run=${DRY_RUN:-false}

if [[ ! -d "$policy_path" ]]; then
    echo "Policy path not found: $policy_path" >&2
    exit 1
fi

if [[ "$camera_preflight" == "true" ]]; then
    camera_probe_output=$(CAMERA_INDEX="$camera_index" CAMERA_BACKEND="$camera_backend" CAMERA_WIDTH="$camera_width" CAMERA_HEIGHT="$camera_height" CAMERA_FPS="$camera_fps" python - <<'PY'
import os
import cv2

index = int(os.environ["CAMERA_INDEX"])
backend = int(os.environ["CAMERA_BACKEND"])
req_width = int(os.environ["CAMERA_WIDTH"])
req_height = int(os.environ["CAMERA_HEIGHT"])
req_fps = float(os.environ["CAMERA_FPS"])

cap = cv2.VideoCapture(index, backend)
if not cap.isOpened():
    raise SystemExit("camera preflight failed: could not open camera")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_width))
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_height))
cap.set(cv2.CAP_PROP_FPS, float(req_fps))

actual_width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
actual_height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
actual_fps = int(round(cap.get(cv2.CAP_PROP_FPS)))
cap.release()

print(actual_width, actual_height, actual_fps)
PY
)

    camera_probe_parts=(${=camera_probe_output})
    if (( ${#camera_probe_parts[@]} != 3 )); then
        echo "Unexpected camera preflight output: $camera_probe_output" >&2
        exit 1
    fi

    probed_width=${camera_probe_parts[1]}
    probed_height=${camera_probe_parts[2]}
    probed_fps=${camera_probe_parts[3]}

    if [[ "$probed_width" != "$camera_width" || "$probed_height" != "$camera_height" || "$probed_fps" != "$camera_fps" ]]; then
        echo "Camera preflight failed: requested ${camera_width}x${camera_height}@${camera_fps} but the camera reports ${probed_width}x${probed_height}@${probed_fps}." >&2
        echo "The policy was trained on a fixed image shape, so a different mode would break its input. Fix the camera setup, or set CAMERA_WIDTH/CAMERA_HEIGHT/CAMERA_FPS to the mode used for recording, or CAMERA_PREFLIGHT=false to skip this check." >&2
        exit 1
    fi
fi

camera_config="{ front: {type: opencv, index_or_path: ${camera_index}, backend: ${camera_backend}, width: ${camera_width}, height: ${camera_height}, fps: ${camera_fps}}}"

cmd=(
    .venv/bin/lerobot-rollout
    --strategy.type=base
    --policy.path="$policy_path"
    --robot.type="$robot_type"
    --robot.transport=pybricks_ble
    --robot.program_path="$robot_program_path"
    --robot.command_mode=packet_write
    --robot.wait_for_first_packet_s="$robot_wait_for_first_packet_s"
    --robot.cameras="$camera_config"
    --fps="$rollout_fps"
    --duration="$rollout_duration"
    --task="$rollout_task"
    --display_data="$display_data"
    --play_sounds="$play_sounds"
    --return_to_initial_position="$return_to_initial_position"
)

if [[ -n "$rollout_device" ]]; then
    cmd+=(--device="$rollout_device")
fi

echo "Policy path: $policy_path"
echo "Robot type:  $robot_type"
echo "Hub script:  $robot_program_path"
echo "Device:      ${rollout_device:-policy default}"
echo "Camera mode: ${camera_width}x${camera_height}@${camera_fps}"
echo "Duration:    ${rollout_duration}s"

if [[ "$dry_run" == "true" ]]; then
    printf 'Command:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    exit 0
fi

"${cmd[@]}"