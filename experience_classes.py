"""Four mutually exclusive critic windows for Insert.

A window is the replan chunk: ``n_step`` transitions whose first ``n_step - 1``
are not terminal, and whose physical indices match what ``sample_jax`` reads
with ``(start + k) % capacity``. Expert rows stay expert even if an older
loader also marked them successful. An online window that contains a human
correction is human, whether or not that episode succeeded.
"""
from __future__ import annotations

import numpy as np

CLASS_ORDER = ("expert", "failure", "success", "human")


def chronological_indices(size, capacity, insert_index):
    size = int(size)
    capacity = int(capacity)
    if size <= 0:
        return np.zeros((0,), dtype=np.int64)
    if size < capacity:
        return np.arange(size, dtype=np.int64)
    start = int(insert_index)
    return np.concatenate((
        np.arange(start, capacity, dtype=np.int64),
        np.arange(0, start, dtype=np.int64),
    ))


def valid_window_starts(
    dones, is_expert, is_hil, is_success, size, capacity, insert_index, n_step, segment_id=None,
):
    dones = np.asarray(dones, dtype=bool)
    is_expert = np.asarray(is_expert, dtype=bool)
    is_hil = np.asarray(is_hil, dtype=bool)
    is_success = np.asarray(is_success, dtype=bool)
    n_step = int(n_step)
    chrono = chronological_indices(size, capacity, insert_index)
    pools = {name: [] for name in CLASS_ORDER}
    # The TD target reads s_{t+n_step}, one row after the action window.
    if n_step < 2 or len(chrono) < n_step + 1:
        return pools
    capacity = int(capacity)
    segments = None if segment_id is None else np.asarray(segment_id)
    for offset in range(len(chrono) - n_step):
        window = chrono[offset:offset + n_step]
        nxt = int(chrono[offset + n_step])
        start = int(window[0])
        if any(int((start + step) % capacity) != int(window[step]) for step in range(n_step)):
            continue
        if int((start + n_step) % capacity) != nxt:
            continue
        if np.any(dones[window[:-1]]):
            continue
        if segments is not None:
            if np.any(segments[window] != segments[start]):
                continue
            # A non-terminal window cannot bootstrap from another segment.
            if segments[nxt] != segments[start] and not bool(dones[window[-1]]):
                continue
        if np.all(is_expert[window]):
            pools["expert"].append(start)
        elif np.any(is_hil[window] & ~is_expert[window]):
            pools["human"].append(start)
        elif np.any(is_success[window]):
            pools["success"].append(start)
        else:
            pools["failure"].append(start)
    return pools


def draw_stratified(pools, per_class, repeats, rng):
    """``repeats`` independent minibatches, each with ``per_class`` from every class."""
    per_class = int(per_class)
    repeats = int(repeats)
    if per_class < 1 or repeats < 1:
        raise ValueError("stratified draw needs a positive class count and repeat count")
    missing = [name for name in CLASS_ORDER if len(pools[name]) == 0]
    if missing:
        raise ValueError(f"stratified draw is missing classes: {missing}")
    blocks = []
    stats = []
    for _ in range(repeats):
        pieces = []
        stat = {}
        for name in CLASS_ORDER:
            pool = np.asarray(pools[name], dtype=np.int64)
            replace = len(pool) < per_class
            pick = rng.choice(pool, size=per_class, replace=replace)
            pieces.append(pick)
            stat[name] = {
                "pool": int(len(pool)),
                "unique": int(len(set(pick.tolist()))),
                "resample_ratio": float(per_class / len(pool)),
            }
        blocks.append(np.concatenate(pieces))
        stats.append(stat)
    return np.concatenate(blocks), stats
