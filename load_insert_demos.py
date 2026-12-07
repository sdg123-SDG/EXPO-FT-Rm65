"""Load the Insert LeRobot set into the EXPO replay schema used by LIBERO."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from protocol import PROMPT


def _decode_image(cell):
    raw = cell["bytes"] if isinstance(cell, dict) else None
    if not raw:
        raise ValueError("Insert frame is missing embedded image bytes")
    image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    if image.shape != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError(f"expected 224 RGB image, got {image.shape} {image.dtype}")
    return np.ascontiguousarray(image)


def _vector(values, name):
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.shape != (7,) or not np.isfinite(arr).all():
        raise ValueError(f"invalid Insert {name}")
    return arr


def load_insert_demos(path, prompt=PROMPT, num_data=0):
    """One transition per frame. Offline rows are successful demonstrations.

    Reward matches the LIBERO loader: 1 on the last frame of an episode, 0 otherwise.
    """
    if prompt != PROMPT:
        raise ValueError(f"Insert prompt must be {PROMPT!r}")
    root = Path(path)
    files = sorted((root / "data" / "chunk-000").glob("episode_*.parquet"))
    if num_data:
        files = files[: int(num_data)]
    if not files:
        raise ValueError(f"no Insert episodes in {root}")
    data = []
    for episode_path in files:
        table = pq.read_table(episode_path).to_pydict()
        count = len(table["actions"])
        if count < 2:
            raise ValueError(f"{episode_path.name} has no transitions")
        for index in range(count):
            done = index == count - 1
            data.append(dict(
                observations=dict(
                    image=_decode_image(table["image"][index]),
                    wrist_image=_decode_image(table["wrist_image"][index]),
                    state=_vector(table["state"][index], "state"),
                    prompt=prompt,
                ),
                actions=_vector(table["actions"][index], "action"),
                dones=done,
                rewards=float(done),
                masks=float(not done),
                is_expert=True,
                is_hil=False,
            ))
    return data
