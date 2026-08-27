#!/usr/bin/env zsh

set -u

script_dir=${0:A:h}
repo_dir=$script_dir
hub_name=${1:-Pybricks Hub}
program_path=${2:-gyro/gyro.py}
attempt=1
max_attempts=2

cd "$repo_dir" || exit 1
source .venv/bin/activate

while (( attempt <= max_attempts )); do
    pybricksdev run ble --stay-connected --name "$hub_name" "$program_path"
    exit_code=$?

    if [[ $exit_code -eq 0 || $exit_code -eq 130 ]]; then
        exit $exit_code
    fi

    if (( attempt == max_attempts )); then
        exit $exit_code
    fi

    echo "First BLE connection failed, retrying once..."
    attempt=$((attempt + 1))
done