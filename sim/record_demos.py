"""Record scripted-expert demonstrations.

    python -m sim.record_demos --episodes 2 --out /tmp/demos [--images] [--lerobot-repo-id user/name]
                               [--schema lerobot_real|default]

Writes one ``episode_XXXXXX.npz`` per episode plus ``meta.json``. Arrays use LeRobot
feature names: observation.state, observation.environment_state,
observation.images.<cam> (only with --images), action, timestamp, frame_index,
episode_index, next.reward, next.done.

``--schema lerobot_real`` (default) matches outputs/lego_block_dataset_v2/meta/info.json:
fps 30, names base_pan.pos / shoulder_tilt.pos / wrist_roll.pos / gripper.pos, a single
``observation.images.front`` camera (480x640 unless --image-size is given), robot_type
"4_motor_lego_arm" and the real task string. The env also emulates the 20 Hz hub update rate,
a 3 step action latency and integer-degree state. ``--schema default`` keeps the old 20 Hz,
two camera layout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import sim  # noqa: F401  (registers env)
from sim import teleop_mapping as tm
from sim.lego_arm_env import (
    ACTION_NAMES as REAL_ACTION_NAMES,
    CAMERAS,
    FPS as REAL_FPS,
    MOTOR_HIGH,
    MOTOR_LOW,
    REAL_ACTION_LATENCY_STEPS,
    REAL_HUB_RATE_HZ,
    ROBOT_TYPE as REAL_ROBOT_TYPE,
    TASK as REAL_TASK,
    to_lerobot_observation,
)
from sim.scripted_expert import ScriptedExpert

DEFAULT_TASK = "Pick up the block and place it on the red target zone."
DEFAULT_ROBOT_TYPE = "lego_arm_4_motor"
SCHEMAS = ("lerobot_real", "default")


def schema_info(schema: str) -> dict:
    """fps, action/state names, task and robot_type for a recording schema."""
    if schema == "lerobot_real":
        return {"fps": REAL_FPS, "names": list(REAL_ACTION_NAMES), "task": REAL_TASK, "robot_type": REAL_ROBOT_TYPE}
    return {
        "fps": 1000 // tm.UPDATE_INTERVAL_MS,
        "names": list(tm.ACTION_NAMES),
        "task": DEFAULT_TASK,
        "robot_type": DEFAULT_ROBOT_TYPE,
    }


def make_demo_env(size: int | None = None, schema: str = "lerobot_real"):
    """State env. Camera images are rendered on demand by record_episode.

    ``size`` is the square image side. ``None`` means 480x640 for lerobot_real (the camera
    shape of the real dataset) and 128x128 for the default schema.
    """
    kw = {"obs_type": "state"}
    if size is not None:
        kw.update(observation_width=size, observation_height=size)
    if schema == "lerobot_real":
        kw.update(
            schema="lerobot_real",
            hub_rate_hz=REAL_HUB_RATE_HZ,
            action_latency_steps=REAL_ACTION_LATENCY_STEPS,
            quantize_state=True,
        )
    return gym.make("LegoArm4Motor-v0", **kw)


def record_episode(
    env, seed: int, episode_index: int, images: bool = False, max_steps: int | None = None
) -> dict:
    base = env.unwrapped
    fps = round(1.0 / base.control_dt)
    if max_steps is None:
        max_steps = 450 if base.schema == "lerobot_real" else 300
    cam_names = base.cameras
    obs, _ = env.reset(seed=seed)
    expert = ScriptedExpert()
    rows: dict[str, list] = {k: [] for k in ("observation.state", "observation.environment_state", "action", "next.reward", "next.done")}
    cams: dict[str, list] = {c: [] for c in cam_names} if images else {}
    success = False
    for _ in range(max_steps):
        action = expert.act(obs)
        flat = obs if base.schema == "lerobot_real" else to_lerobot_observation(obs)
        rows["observation.state"].append(flat["observation.state"])
        rows["observation.environment_state"].append(flat["observation.environment_state"])
        for c in cams:
            cams[c].append(base._render_cam(c))
        rows["action"].append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        rows["next.reward"].append(reward)
        rows["next.done"].append(terminated or truncated)
        success = bool(info["is_success"])
        if terminated or truncated:
            break
    n = len(rows["action"])
    out = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}
    out["next.done"] = out["next.done"].astype(bool)
    for c, frames in cams.items():
        out[f"observation.images.{c}"] = np.asarray(frames, dtype=np.uint8)
    out["timestamp"] = (np.arange(n) / fps).astype(np.float32)
    out["frame_index"] = np.arange(n, dtype=np.int64)
    out["episode_index"] = np.full(n, episode_index, dtype=np.int64)
    out["success"] = np.array(success)
    return out


def export_lerobot(episodes: list[dict], repo_id: str, root: Path | None, schema: str = "lerobot_real") -> bool:
    """Best-effort LeRobotDataset export. Returns False if lerobot is not installed."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        return False
    ep0 = episodes[0]
    info = schema_info(schema)
    features = {
        "observation.state": {"dtype": "float32", "shape": (4,), "names": info["names"]},
        "action": {"dtype": "float32", "shape": (4,), "names": info["names"]},
    }
    for k, v in ep0.items():
        if k.startswith("observation.images."):
            features[k] = {"dtype": "video", "shape": v.shape[1:], "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(repo_id, fps=info["fps"], features=features, root=root, robot_type=info["robot_type"])
    for ep in episodes:
        for t in range(len(ep["action"])):
            frame = {"observation.state": ep["observation.state"][t], "action": ep["action"][t], "task": info["task"]}
            for k in ep:
                if k.startswith("observation.images."):
                    frame[k] = ep[k][t]
            ds.add_frame(frame)
        ds.save_episode()
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("outputs/demos"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--images", action="store_true", help="also render camera images (needs MuJoCo offscreen GL)")
    p.add_argument("--schema", choices=SCHEMAS, default="lerobot_real", help="recording schema (default: match the real dataset)")
    p.add_argument("--image-size", type=int, default=None, help="square image side (default 480x640 for lerobot_real, 128 otherwise)")
    p.add_argument("--keep-failures", action="store_true", help="save episodes where the expert failed")
    p.add_argument("--lerobot-repo-id", default=None, help="also export a LeRobotDataset if lerobot is installed")
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    info = schema_info(args.schema)
    env = make_demo_env(args.image_size, args.schema)
    saved: list[dict] = []
    attempts = 0
    while len(saved) < args.episodes and attempts < args.episodes * 5:
        ep = record_episode(env, args.seed + attempts, len(saved), images=args.images)
        attempts += 1
        if not ep["success"] and not args.keep_failures:
            continue
        np.savez_compressed(args.out / f"episode_{len(saved):06d}.npz", **ep)
        saved.append(ep)
    env.close()

    meta = {
        "schema": args.schema,
        "fps": info["fps"],
        "robot_type": info["robot_type"],
        "episodes": len(saved),
        "frames": [int(len(e["action"])) for e in saved],
        "action_names": info["names"],
        "state_names": info["names"],
        "action_low": MOTOR_LOW.tolist(),
        "action_high": MOTOR_HIGH.tolist(),
        "task": info["task"],
        "images": args.images,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {len(saved)} episodes to {args.out} ({attempts} attempts)")
    if args.lerobot_repo_id:
        if export_lerobot(saved, args.lerobot_repo_id, args.out / "lerobot", args.schema):
            print("exported LeRobotDataset", args.lerobot_repo_id)
        else:
            print("lerobot not installed; skipped LeRobotDataset export")
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
