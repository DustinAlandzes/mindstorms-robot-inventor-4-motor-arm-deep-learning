"""MuJoCo + Gymnasium simulation of the LEGO Mindstorms 4-motor arm.

Importing this package registers the ``LegoArm4Motor-v0`` environment.
"""

import gymnasium as gym

ENV_ID = "LegoArm4Motor-v0"

if ENV_ID not in gym.registry:
    gym.register(
        id=ENV_ID,
        entry_point="sim.lego_arm_env:LegoArm4MotorEnv",
        max_episode_steps=300,
    )
