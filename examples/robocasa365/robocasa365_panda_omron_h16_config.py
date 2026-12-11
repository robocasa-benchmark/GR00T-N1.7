"""Modality config for training GR00T N1.7 on RoboCasa365 v1.0 LeRobot datasets.

Same structure as the built-in ``robocasa_panda_omron`` config, but with a 16-step action
horizon and the key
names the v1.0 datasets use in meta/modality.json (camera-named videos, 5 state fields,
``annotation.human.task_description``). The RoboCasa365 eval wrapper
(gr00t/eval/sim/robocasa365/gymnasium_groot.py) emits these keys as well.

The built-in entry is replaced in place because ``register_modality_config`` refuses a tag
that is already registered, and the eval maps ``robocasa365_panda_omron/*`` envs to the
ROBOCASA_PANDA_OMRON tag.
"""
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig

robocasa365_panda_omron_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "robot0_agentview_left",
            "robot0_agentview_right",
            "robot0_eye_in_hand",
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "gripper_qpos",
            "base_position",
            "base_rotation",
            "end_effector_position_relative",
            "end_effector_rotation_relative",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=[
            "gripper_close",
            "end_effector_position",
            "end_effector_rotation",
            "base_motion",
            "control_mode",
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

MODALITY_CONFIGS[EmbodimentTag.ROBOCASA_PANDA_OMRON.value] = robocasa365_panda_omron_config
