"""Four mutually exclusive critic windows for Insert.

A window is the replan chunk: ``n_step`` transitions whose first ``n_step - 1``
are not terminal, and whose physical indices match what ``sample_jax`` reads
with ``(start + k) % capacity``. Expert rows stay expert even if an older
loader also marked them successful. An online window that contains a human
correction is human, whether or not that episode succeeded.
"""
from __future__ import annotations

import logging
import time

import numpy as np

CLASS_ORDER = ("expert", "failure", "success", "human")


def commit_episode(sink, processor, buffer_lock, stats, episode, metrics, *, success, device_fault):
    """Commit only operator-labeled episodes to replay and task statistics."""
    if device_fault:
        sink._transitions.clear()
        metrics["hardware/aborted_episode"] = 1
        return
    sink.flush_transitions()
    # An immediate label counts as an episode with zero actions. Upstream
    # interprets an empty [start, end) success range as a full buffer wrap.
    if episode.ep_len:
        with buffer_lock:
            processor.on_episode_done(success)
    stats.on_episode_done(episode, success, metrics)


def save_labeled_replay(sink, number, episode, success):
    """Complete the upstream per-step writes before allowing reset or shutdown."""
    total = episode.policy_steps + episode.human_steps
    if len(sink._disk_saves) != total or sink._transitions:
        raise RuntimeError(f"Episode {number}: expected {total} labeled transitions queued for disk, "
                           f"found {len(sink._disk_saves)} ready and {len(sink._transitions)} pending")
    while sink._disk_saves:
        sink._flush_disk_saves()
        if sink._disk_saves:  # Upstream logs write errors and keeps the unsaved suffix.
            time.sleep(1)
    print(f"[replay] episode={number} result={'success' if success else 'failure'} "
          f"saved_steps={total} policy={episode.policy_steps} human={episode.human_steps}", flush=True)


def finish_insert_episode(*, sink, client, manager, save_checkpoint, agent, step, success,
                          device_fault, updates_completed, checkpoint_model):
    """Acknowledge a single real episode only after all its writes finish."""
    sink.flush_all()
    if device_fault:
        return
    if checkpoint_model and updates_completed:
        save_checkpoint(manager, agent, step)
        manager.wait_until_finished()
        if manager.latest_step() != step:
            raise RuntimeError(f"Missing Insert checkpoint at step {step}")
        logging.info("Saved Insert checkpoint at step %d", step)
    logging.info("Insert session complete at step %d, updates=%d", step, updates_completed)
    client._call_operation("finish_episode", {"success": bool(success)})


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


def _critic_window_fits(window, nxt, dones, segments, capacity):
    """An 8-step critic/edit window plus the bootstrap state after it."""
    start = int(window[0])
    n_step = int(len(window))
    if any(int((start + step) % capacity) != int(window[step]) for step in range(n_step)):
        return False
    if int((start + n_step) % capacity) != int(nxt):
        return False
    if np.any(dones[window[:-1]]):
        return False
    if segments is not None:
        if np.any(segments[window] != segments[start]):
            return False
        # A non-terminal window cannot bootstrap from another segment.
        if int(segments[int(nxt)]) != int(segments[start]) and not bool(dones[int(window[-1])]):
            return False
    return True


def _vla_chunk_fits(chrono, pos, dones, segments, actions, horizon, capacity):
    """Sixteen supervised actions, padded once the segment or the episode ends.

    The stored tail must be a repeat of the last in-segment action. A later
    segment's action is not a valid pad.
    """
    if pos >= len(chrono):
        return False
    start = int(chrono[pos])
    prefix = 1
    for step in range(1, int(horizon)):
        if pos + step >= len(chrono):
            break
        prev = int(chrono[pos + step - 1])
        nxt = int(chrono[pos + step])
        if int((prev + 1) % capacity) != nxt:
            break
        if bool(dones[prev]):
            break
        if segments is not None and int(segments[nxt]) != int(segments[start]):
            break
        prefix += 1
    if prefix >= int(horizon):
        return True
    chunk = np.asarray(actions[start])
    if chunk.shape[0] < int(horizon):
        return False
    return bool(np.allclose(chunk[prefix:int(horizon)], chunk[prefix - 1]))


def hold_splits_segment(state_now, hold_baseline, scene_adjusted):
    """Split after a hold only if the pause itself changed the arm, or the scene was marked.

    ``hold_baseline`` is the observation when the hold started, not the state
    from before the previous action.
    """
    if scene_adjusted:
        return True
    if hold_baseline is None:
        return False
    state_now = np.asarray(state_now, dtype=np.float64).reshape(-1)
    hold_baseline = np.asarray(hold_baseline, dtype=np.float64).reshape(-1)
    if state_now.shape != hold_baseline.shape:
        return False
    return bool(
        np.max(np.abs(state_now[:6] - hold_baseline[:6])) > np.deg2rad(1.0)
        or abs(float(state_now[6]) - float(hold_baseline[6])) > 0.5
    )


def continuous_starts(
    dones, segment_id, actions, size, capacity, insert_index, horizon, need_next,
):
    """Starts every sampler may use.

    ``need_next`` is the critic and edit rule: ``horizon`` actions and one real
    following state, all on one segment unless the window itself ends the episode.
    Without it, the VLA rule allows a shorter prefix and checks the padding.
    """
    dones = np.asarray(dones, dtype=bool)
    horizon = int(horizon)
    capacity = int(capacity)
    chrono = chronological_indices(size, capacity, insert_index)
    segments = None if segment_id is None else np.asarray(segment_id)
    starts = []
    if need_next:
        if horizon < 2 or len(chrono) < horizon + 1:
            return np.zeros((0,), dtype=np.int64)
        for offset in range(len(chrono) - horizon):
            window = chrono[offset:offset + horizon]
            nxt = int(chrono[offset + horizon])
            if _critic_window_fits(window, nxt, dones, segments, capacity):
                starts.append(int(window[0]))
    else:
        if horizon < 1 or len(chrono) < 1:
            return np.zeros((0,), dtype=np.int64)
        for pos in range(len(chrono)):
            if _vla_chunk_fits(chrono, pos, dones, segments, actions, horizon, capacity):
                starts.append(int(chrono[pos]))
    return np.asarray(starts, dtype=np.int64)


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
        if not _critic_window_fits(window, nxt, dones, segments, capacity):
            continue
        start = int(window[0])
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
