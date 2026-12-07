"""Critic minibatches with 16 expert, 16 failure, 16 success and 16 human windows.

The critic loss, VLA success batch and edit temperature are unchanged.
Until every class has a valid window, updates stay on the original uniform sampler.
The edit policy receives its own uniform 64-sample batch instead of the last
stratified critic minibatch.
"""
from __future__ import annotations

import inspect
import logging

import numpy as np

from expo_ft.data.batch_processor import BatchProcessor
from experience_classes import CLASS_ORDER, draw_stratified, valid_window_starts


class StratifiedBatchProcessor(BatchProcessor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.batch_size % len(CLASS_ORDER) != 0:
            raise ValueError("stratified batch_size must be divisible by 4")
        if "indices" not in inspect.signature(self.replay_buffer.sample_jax).parameters:
            raise RuntimeError(
                "PiReplayBuffer.sample_jax has no indices argument. "
                "Run patches/apply_expo_ft_insert.py before training."
            )
        if "is_expert" not in self.replay_buffer.dataset_dict or "segment_id" not in self.replay_buffer.dataset_dict:
            raise RuntimeError(
                "Replay buffer is missing is_expert or segment_id. "
                "Run patches/apply_expo_ft_insert.py before training."
            )

    def next_batch(self, combine_rng):
        import jax

        pools = self._pools()
        counts = {name: len(pools[name]) for name in CLASS_ORDER}
        if any(count == 0 for count in counts.values()):
            logging.info("stratified critic deferred; valid windows %s", counts)
            batch, actor_batch, new_rng = super().next_batch(combine_rng)
            return batch, actor_batch, new_rng, None

        key, new_rng = jax.random.split(combine_rng)
        seed = int(jax.random.randint(key, (), 0, np.iinfo(np.int32).max))
        indices, stats = draw_stratified(
            pools,
            self.batch_size // len(CLASS_ORDER),
            self.utd_ratio,
            np.random.default_rng(seed),
        )
        raw = self.replay_buffer.sample_jax(int(indices.shape[0]), indices=indices)
        batch = self.replay_buffer.apply_data_sharding(
            self.replay_buffer._convert_to_openpi_format(raw),
            self.data_sharding,
        )
        actor_batch = self._sample_success_actor_batch(new_rng)
        if actor_batch is not None:
            new_rng = jax.random.split(new_rng)[0]
            actor_batch = self.replay_buffer.apply_data_sharding(actor_batch, self.data_sharding)
        edit_raw = self._sample_buffer(self.replay_buffer, self.batch_size)
        edit_batch = None
        if edit_raw is not None:
            edit_batch = self.replay_buffer.apply_data_sharding(edit_raw, self.data_sharding)
        logging.info("stratified critic windows %s first minibatch %s", counts, stats[0])
        return batch, actor_batch, new_rng, edit_batch

    def _pools(self):
        buffer = self.replay_buffer
        return valid_window_starts(
            buffer.dataset_dict["dones"],
            buffer.dataset_dict["is_expert"],
            buffer.dataset_dict["is_hil"],
            buffer.dataset_dict["is_success"],
            len(buffer),
            buffer._capacity,
            buffer._insert_index,
            buffer._replan_steps,
            segment_id=buffer.dataset_dict["segment_id"],
        )
