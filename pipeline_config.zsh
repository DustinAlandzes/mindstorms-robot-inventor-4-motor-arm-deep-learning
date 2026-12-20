# Shared settings for record.sh, train.sh and rollout.sh. Source this file; do not execute it.
#
# LEGO_FPS is the control rate used for recording (--dataset.fps) and for rollout (--fps).
# A policy must run at the rate its training data was recorded at, so keep these equal.
#
# The hub program gyro/gyro.py sleeps UPDATE_INTERVAL_MS (50 ms) per loop, which caps fresh
# samples at about 20 Hz. Recording at a higher rate repeats rows (30 fps gave ~35% repeated
# action rows in the first dataset). If you lower UPDATE_INTERVAL_MS, raise LEGO_FPS to match.
LEGO_FPS=${LEGO_FPS:-20}
