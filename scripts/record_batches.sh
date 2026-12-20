#!/usr/bin/env zsh
# Record random-start instruction episodes in batches; each batch finalizes the dataset
# before the next starts, so an interruption loses at most one batch.
# Usage: scripts/record_batches.sh START_STAND BATCHES [EPISODES_PER_BATCH]
# Stop between episodes: touch /tmp/stop_recording
set -u
cd "${0:A:h}/.." || exit 1
stand=$1
batches=$2
per=${3:-20}
root=${ROOT:-outputs/lego_pick_place_instruct_v2}
repo=${REPO:-f0000/lego_pick_place_instruct_v2}
rm -f /tmp/stop_recording
for b in $(seq 1 "$batches"); do
    log=/tmp/record_batch_$b.log
    .venv/bin/python scripts/record_scripted.py --start "$stand" --episodes "$per" --instructions --random-start \
        --seed $((100 + b)) --root "$root" --repo-id "$repo" > "$log" 2>&1
    next=$(grep -oE "block is now on the [a-z]+ stand" "$log" | awk '{print $6}')
    saved=$(grep -c "saved episode" "$log")
    echo "batch $b: saved $saved, $(grep -c discard "$log") discarded, block on ${next:-?}; $(grep -E '^dataset' "$log")"
    if [[ -z "$next" || "$saved" -lt "$per" || -e /tmp/stop_recording ]]; then
        echo "stopping after batch $b"; grep -E "discard|stopping|Error" "$log" | tail -5; exit 1
    fi
    stand=$next
done
