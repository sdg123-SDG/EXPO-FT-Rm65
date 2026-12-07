import sys
from pathlib import Path

import numpy as np
from ml_collections import ConfigDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import CONTROL_HZ, PROMPT


def get_config():
    return ConfigDict(dict(
        env_type="insert_real",
        language_instruction=PROMPT,
        control_hz=CONTROL_HZ,
        example_action=np.array([0.0] * 6 + [-1.0], dtype=np.float32),
        edit_action_xyzg=False,
        critic_camera_keys=("base_0_rgb", "left_wrist_0_rgb"),
    ))
