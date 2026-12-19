"""MuJoCo + Gymnasium simulation of the LEGO Mindstorms 4-motor arm.

Importing this package registers ``LegoArm4Motor-v0`` (sim-native defaults, 20 Hz) and
``LegoArm4Motor-lerobot-v0`` (schema, fps and image shape of the real LeRobot dataset).
"""

import gymnasium as gym

ENV_ID = "LegoArm4Motor-v0"

if ENV_ID not in gym.registry:
    gym.register(
        id=ENV_ID,
        entry_point="sim.lego_arm_env:LegoArm4MotorEnv",
        max_episode_steps=300,
    )

LEROBOT_ENV_ID = "LegoArm4Motor-lerobot-v0"

if LEROBOT_ENV_ID not in gym.registry:
    gym.register(
        id=LEROBOT_ENV_ID,
        entry_point="sim.lego_arm_env:LegoArm4MotorEnv",
        max_episode_steps=450,  # 15 s at 30 fps
        kwargs={
            "schema": "lerobot_real",
            "obs_type": "pixels_agent_pos",
            "hub_rate_hz": 20.0,
            "action_latency_steps": 3,
            "quantize_state": True,
        },
    )
