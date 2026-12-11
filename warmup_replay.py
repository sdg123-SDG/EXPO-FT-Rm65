"""Read completed online Insert episodes from trusted local run directories."""
import pickle
import re
from pathlib import Path

import numpy as np


def load_warmup_replay(output_dir, sources, destination):
    if len(set(sources)) != len(sources):
        raise ValueError("Duplicate warmup source")
    episodes = []
    for source in sources:
        if source == destination or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", source):
            raise ValueError(f"Invalid warmup source: {source!r}")
        path = Path(output_dir, source, "checkpoints", "buffers")
        files = sorted(path.glob("*.pkl"))
        if not files:
            raise ValueError(f"No online replay in {path}")
        episode = []
        for file in files:
            with file.open("rb") as stream:
                row = pickle.load(stream)
            observations = row["observations"]
            if (row.get("is_expert") or np.shape(row["actions"]) != (7,)
                    or np.shape(observations["state"]) != (7,)
                    or any(np.shape(observations[key]) != (224, 224, 3)
                           for key in ("image", "wrist_image"))):
                raise ValueError(f"Invalid online Insert transition in {file}")
            episode.append(row)
            if row["dones"]:
                episodes.append(episode)
                episode = []
        if episode:
            raise ValueError(f"{source} ends with an incomplete episode")
    return episodes


def seed_warmup_replay(processor, checkpoint_dir, episodes):
    from expo_ft.data.replay_buffer import save_replay_buffer_transition

    step = 0
    for episode in episodes:
        processor.on_episode_start()
        for row in episode:
            processor.insert_transition(row)
            save_replay_buffer_transition(checkpoint_dir, row, step=step)
            step += 1
        processor.on_episode_done(float(episode[-1]["rewards"]) > 0.5)
    return step
