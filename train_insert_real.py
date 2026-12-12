#! /usr/bin/env python
"""Insert real-robot online loop. Same episode protocol as train_pi_robo.py, with env_type insert_real."""
import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tqdm
from absl import app, flags

from ml_collections import config_flags

import jax
import etils.epath as epath

import wandb
from websockets.exceptions import ConnectionClosed
from expo_ft.agents import initialize_checkpoint_dir
from expo_ft.agents.alg.batch_utils import CRITIC_CAMERA_KEYS
from expo_ft.data.replay_buffer import create_replay_buffer, _critic_key_to_storage
from expo_ft.data.batch_processor import BatchProcessor
from expo_ft.env.env_client import EnvClient, EnvClientWrapper
from expo_ft.env.droid_utils import process_droid_dataset
from expo_ft.utils.log_utils import EpisodeState, TrainingStats
from expo_ft.utils.loop_utils import AsyncChunkSampler, EpisodeSink
from expo_ft.utils.timer import Timer
from expo_ft.utils.train_utils import (
    get_batch_info, init_logging, init_wandb, set_compilation_cache_dir,
)
from expo_ft.agents.vla.pi05 import build_pi05

import openpi.training.sharding as openpi_sharding

import warnings

from experience_classes import commit_episode, finish_insert_episode, hold_splits_segment, save_labeled_replay
warnings.filterwarnings("ignore", category=DeprecationWarning)

FLAGS = flags.FLAGS

flags.DEFINE_string("project_name", "expo-ft", "wandb project name.")
flags.DEFINE_string("run_name", None, "Optional wandb run name.")
flags.DEFINE_float("offline_ratio", 0.0, "Offline batch fraction; 0 inserts dataset into online replay buffer.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_enum("update_type", "episode", ["episode", "step", "batch"], "When to run gradient updates: per episode, per step, or per batch of episodes.")
flags.DEFINE_integer("num_batch", 1, "Number of episodes per update batch (only used when update_type=batch).")
flags.DEFINE_integer("num_updates", 0, "Upstream-style fixed number of gradient updates per trigger (episode/step/batch). 0 = derive the count from --step_interval instead.")
flags.DEFINE_integer("step_interval", 1, "One gradient update per this many collected transitions. update_type=step runs it every step_interval env steps; episode/batch runs the accumulated equivalent at the episode boundary (remainder carries over).")
flags.DEFINE_integer("batch_size", 64, "Mini batch size.")
flags.DEFINE_integer("warmup_episodes", 10, "Completed episodes required before updates.", lower_bound=0)
flags.DEFINE_boolean("prefetch_update_batches", True, "Stage the next update batch on device while the current update runs.")
flags.DEFINE_integer("replay_queue_size", 3, "Number of batches in each replay iterator.", lower_bound=1)
flags.DEFINE_boolean("stop_after_one_update", False, "Save and exit after one learner update at an episode boundary.")
flags.DEFINE_integer("max_steps", 500_000, "Number of training steps.")
flags.DEFINE_integer("num_data", 0, "Max number of offline demo episodes to load (0 = all).")
flags.DEFINE_boolean("tqdm", True, "Use tqdm progress bar.")
flags.DEFINE_boolean("checkpoint_model", False, "Save agent checkpoint during training.")
flags.DEFINE_integer("checkpoint_interval", 0, "Save agent checkpoint every N steps. When 0 and checkpoint_model=True, no interval saving (save at end only).")
flags.DEFINE_boolean("checkpoint_buffer", False, "Save agent replay buffer on evaluation.")
flags.DEFINE_integer("utd_ratio", 20, "Update to data ratio.")
flags.DEFINE_enum(
    "critic_sampling",
    "stratified",
    ["uniform", "stratified"],
    "Critic sampling. uniform keeps the original EXPO sampler; "
    "stratified draws 16 windows from each of the four Insert classes.",
)
flags.DEFINE_integer("keep_period", None, "Keep checkpoints every N steps.")
flags.DEFINE_boolean("overwrite", False, "Overwrite existing checkpoint directory.")
flags.DEFINE_boolean("resume", False, "Resume training from checkpoint.")
flags.DEFINE_list("warmup_from", [], "Existing Insert run names whose completed replay episodes seed this new run.")
flags.DEFINE_string("output_dir", "./logs", "Directory for logs and checkpoints.")
flags.DEFINE_integer("fsdp_devices", 1, "Number of FSDP devices for sharding.")

flags.DEFINE_string("client_host", "0.0.0.0", "Bind host to listen on; the rollout client dials in.")
flags.DEFINE_integer("client_port", 8102, "Bind port to listen on.")

flags.DEFINE_integer("replan_steps", 8, "Number of replan steps for evaluation.")
flags.DEFINE_integer(
    "delay", 0,
    "Simulated main-actor inference latency (env-steps) for RealTimeEXPOFTLearner. "
    "0 <= delay <= replan_steps. >0 enables the delayed + prefix-inpainted "
    "rollout and the matching delayed critic backup. Ignored by other learners.",
)
flags.DEFINE_float("sim_latency", 0.0, "Simulated extra inference latency in ms added to each sample_actions call; 0 disables.")

flags.DEFINE_string("dataset_path", "", "Path to the dataset.")
config_flags.DEFINE_config_file(
    "config",
    "configs/model/expo_ft_pi_config.py",
    "File path to the training hyperparameter configuration.",
    lock_config=False,
)

config_flags.DEFINE_config_file(
    "config_task",
    "configs/task/pick.py",
    "File path to the task configuration.",
    lock_config=False,
)


class InsertClient(EnvClient):
    motion_epoch = -1
    paused = False
    observation_log = None
    last_issue_ns = None
    frame_pair = None
    step_receipt = None
    pipeline = False
    continue_epoch = None
    pending_observation = None

    def _call_operation(self, operation, request, *, retry=False):
        if operation != "step":
            self.pending_observation = None
        if operation == "get_observation":
            request = dict(request, continue_epoch=self.continue_epoch if self.pipeline else None,
                           resume_from_epoch=self.motion_epoch,
                           wait_epoch=self.motion_epoch if self.paused else None)
            self.continue_epoch = None  # One observation only, including across pauses.
        if operation == "step":
            request = dict(request, motion_epoch=self.motion_epoch, frame_pair=self.frame_pair,
                           pipeline=self.pipeline)
            self.step_receipt = None
        recovering = False
        while True:
            try:
                if recovering:
                    super()._call_operation("hold_session", {}, retry=False)
                response = super()._call_operation(operation, request, retry=False)
                break
            except RuntimeError as exc:
                if not isinstance(exc.__cause__, (OSError, ConnectionClosed)):
                    raise
                if not recovering:
                    logging.warning("Rollout connection lost during %s; waiting for reconnection", operation)
                recovering = True
                if operation == "step":
                    request = dict(request, mode="hold", action=[])
                elif operation == "release_policy":
                    operation = "get_observation"
                elif operation == "get_observation":
                    request = dict(request, continue_epoch=None)
        if operation == "get_observation":
            if response.get("images_follow_step"):
                if not self.pipeline or response["motion_epoch"] != request.get("continue_epoch"):
                    raise RuntimeError("unrequested image deferral")
                self.pending_observation = response["observation"]
            self.frame_pair = response.get("frame_pair")
            self.motion_epoch = response["motion_epoch"]
            self.paused = response["paused"]
            issue = response.get("observation_issue")
            if issue and issue["time_ns"] != self.last_issue_ns:
                logging.warning("AGX observation: %s", issue)
                if self.observation_log:
                    try:
                        with open(self.observation_log, "a", encoding="utf-8") as stream:
                            stream.write(json.dumps(issue) + "\n")
                    except OSError:
                        logging.exception("Could not save the observation diagnostic")
                self.last_issue_ns = issue["time_ns"]
        if operation == "step":
            pending, self.pending_observation = self.pending_observation, None
            if response["action_type"] == "hold":
                return response
            receipt = response["step_receipt"]
            if not receipt or [receipt["image_ns"], receipt["wrist_ns"]] != self.frame_pair:
                raise RuntimeError("executed step does not match the learner's observation")
            if pending is not None:
                if response["action_type"] != "policy" or "step_images" not in response:
                    raise RuntimeError("missing images for a completed policy step")
                image, wrist = response["step_images"]
                pending.update(image=image, wrist_image=wrist)
            self.step_receipt = receipt
        return response


class InsertEnvironment(EnvClientWrapper):
    def __init__(self, env_creation_request, host, port):
        self.client = InsertClient(host=host, port=port)
        self.retry_motion = False
        self.env_id, self.task_description = self.client.create_env(env_creation_request)

    def _call(self, op_name, thunk):
        # The simulator recovery path implicitly resets and resumes the episode.
        # InsertClient fences the real arm before recovering the transport.
        return thunk()


def warm_insert_inference(agent, observation):
    """Compile the full policy before release. Discard outputs and the advanced RNG."""
    logging.info("Insert inference warmup before policy release. No warmup actions will be sent.")
    start = time.monotonic()
    actions, _, info = agent.sample_actions(observation)
    jax.block_until_ready((actions, info.get("candidate_q_values"), info.get("selected_candidate")))
    logging.info("Insert inference ready in %.2fs, discarding warmup actions", time.monotonic() - start)


def report_insert_timing(rows):
    """Use AGX completion times. Exclude pauses, teach samples and mode changes."""
    inner, boundaries = [], []
    for (prev_mode, prev), (mode, current) in zip(rows, rows[1:]):
        if mode != "policy" or prev_mode != "policy":
            continue
        if "motion_epoch" not in current or current["motion_epoch"] != prev.get("motion_epoch"):
            continue
        ms = current.get("interval_ms")
        if ms is not None and ms > 0:
            (inner if current["images_follow_step"] else boundaries).append(ms)
    if inner or boundaries:
        logging.info("Insert policy | within block median %s ms (n=%d) | replan median %s ms (n=%d) | "
                     "including replans %.2f Hz",
                     f"{np.median(inner):.1f}" if inner else "-", len(inner),
                     f"{np.median(boundaries):.1f}" if boundaries else "-", len(boundaries),
                     1000 / np.mean(inner + boundaries))


def main(_):
    init_logging()
    is_insert = FLAGS.config_task.env_type == "insert_real"
    is_libero90 = FLAGS.config_task.env_type in {"libero90_task1", "libero90_task2", "libero90_task21", "insert_real"}
    if FLAGS.stop_after_one_update and (FLAGS.update_type != "episode" or not FLAGS.checkpoint_model):
        raise ValueError("A one-update run requires episode updates and model checkpointing.")
    warmup_episodes = []
    if FLAGS.warmup_from:
        if not is_insert or FLAGS.resume or FLAGS.overwrite or not FLAGS.checkpoint_buffer:
            raise ValueError("--warmup_from requires a new Insert run with replay persistence")
        from warmup_replay import load_warmup_replay
        warmup_episodes = load_warmup_replay(FLAGS.output_dir, FLAGS.warmup_from, FLAGS.run_name)
    assert FLAGS.offline_ratio >= 0.0 and FLAGS.offline_ratio <= 1.0

    if FLAGS.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {FLAGS.batch_size} must be divisible by "
            f"the number of devices {jax.device_count()}"
        )
    set_compilation_cache_dir(f"sync-{FLAGS.config.model_cls}")

    mesh = openpi_sharding.make_mesh(FLAGS.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(openpi_sharding.DATA_AXIS)
    )
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    log_dir = os.path.join(FLAGS.output_dir, FLAGS.run_name)
    os.makedirs(log_dir, exist_ok=True)
    train_video_dir = os.path.join(log_dir, "train_videos")
    os.makedirs(train_video_dir, exist_ok=True)
    checkpoint_dir = os.path.join(log_dir, "checkpoints")

    checkpoint_dir_path = epath.Path(checkpoint_dir)
    checkpoint_manager, resuming = initialize_checkpoint_dir(
        checkpoint_dir_path,
        keep_period=FLAGS.keep_period,
        overwrite=FLAGS.overwrite,
        resume=FLAGS.resume,
        max_to_keep=2 if is_libero90 else 100,
    )
    if FLAGS.resume and not resuming:
        checkpoint_manager.close()
        raise FileNotFoundError(f"No saved learner checkpoint to resume in {checkpoint_dir}")

    profile_steps = int(os.environ.get("EXPO_PROFILE_UPDATES", "0"))
    resume_live_sim = os.environ.get("EXPO_RESUME_LIVE_SIM") == "1"
    if profile_steps:
        if not resuming or FLAGS.config.model_cls != "EXPOLearner" or FLAGS.prefetch_update_batches:
            raise ValueError("Profiling requires a saved EXPO checkpoint and the synchronous replay iterator")
    else:
        init_wandb(checkpoint_dir_path, resuming, FLAGS.project_name, FLAGS.run_name)
        wandb.config.update(FLAGS.flag_values_dict(), allow_val_change=resuming)

    if FLAGS.config_task.env_type == "droid":
        dataset = process_droid_dataset(
            FLAGS.dataset_path,
            FLAGS.config_task,
            num_data=FLAGS.num_data,
        )
    elif FLAGS.config_task.env_type == "insert_real":
        from load_insert_demos import load_insert_demos
        dataset = load_insert_demos(FLAGS.dataset_path, FLAGS.config_task.language_instruction, FLAGS.num_data)
    elif is_libero90:
        from expo_ft.env.libero90_demos import load_libero90_demos
        dataset = load_libero90_demos(FLAGS.dataset_path, FLAGS.config_task.language_instruction, FLAGS.num_data)
    else:
        raise ValueError(f"Unsupported dataset type: {FLAGS.config_task.env_type}")
    if not dataset:
        raise ValueError(f"No demos loaded from {FLAGS.dataset_path}.")
    example_action = dataset[0]['actions'][np.newaxis]

    model_cls = FLAGS.config.model_cls
    # BCLearner uses human-intervention chunks for the actor batch only (no critic).
    use_dagger_hil_sampling = model_cls == "BCLearner"
    if model_cls == "BCLearner":
        from expo_ft.agents.alg.bc import load_agent, restore_checkpoint, save_checkpoint
    elif model_cls == "EXPOLearner":
        from expo_ft.agents.alg.expo_ft import load_agent, restore_checkpoint, save_checkpoint
    elif model_cls == "RealTimeEXPOFTLearner":
        from expo_ft.agents.alg.realtime_expo_ft import load_agent, restore_checkpoint, save_checkpoint
    else:
        raise ValueError(f"Unsupported model class: {model_cls}")

    # Same string run_client returns as task_description, without needing the env yet.
    task_description = FLAGS.config_task.language_instruction

    actor, actor_train_state, target_actor_params, agent_kwargs, vla_metadata = build_pi05(
        FLAGS.config, FLAGS.seed, mesh, data_sharding, replicated_sharding,
        resuming, task_description,
    )

    critic_camera_keys = tuple(getattr(FLAGS.config_task, "critic_camera_keys", CRITIC_CAMERA_KEYS))
    rb_args = dict(
        config=FLAGS.config,
        example_action=example_action,
        capacity=FLAGS.max_steps,
        task_description=task_description,
        replan_steps=FLAGS.replan_steps,
        seed=FLAGS.seed,
        delay=FLAGS.delay,
        critic_camera_keys=critic_camera_keys,
    )
    replay_buffer = create_replay_buffer(**rb_args)
    offline_replay_buffer = create_replay_buffer(**rb_args)
    if FLAGS.config_task.env_type == "insert_real":
        # Uniform critic, VLA and edit samples share the segment check. LIBERO leaves this off.
        replay_buffer.enforce_segment_continuity = True
        offline_replay_buffer.enforce_segment_continuity = True

    actor_success_only = getattr(FLAGS.config, "actor_success_only", False)
    if FLAGS.critic_sampling == "stratified":
        if FLAGS.offline_ratio != 0.0 or use_dagger_hil_sampling:
            raise ValueError("stratified critic sampling requires offline_ratio 0 and the EXPO learner")
        from stratified_batch import StratifiedBatchProcessor
        processor_cls = StratifiedBatchProcessor
    else:
        processor_cls = BatchProcessor
    batch_processor = processor_cls(
        replay_buffer=replay_buffer,
        offline_replay_buffer=offline_replay_buffer,
        data_sharding=data_sharding,
        batch_size=FLAGS.batch_size,
        utd_ratio=FLAGS.utd_ratio,
        offline_ratio=FLAGS.offline_ratio,
        actor_success_only=actor_success_only,
        use_dagger_hil_sampling=use_dagger_hil_sampling,
        dataset=dataset,
        replay_queue_size=FLAGS.replay_queue_size,
    )

    example_buffer = offline_replay_buffer
    if is_libero90:
        example_buffer = replay_buffer if FLAGS.offline_ratio == 0 else offline_replay_buffer
        logging.info("%s demos=%d transitions, replay=%d", FLAGS.config_task.env_type, len(dataset), len(replay_buffer))
    critic_example = {
        _critic_key_to_storage(k): example_buffer.dataset_dict[_critic_key_to_storage(k)][0][np.newaxis]
        for k in critic_camera_keys
    }
    critic_example["state"] = example_buffer.dataset_dict['state'][0][np.newaxis]
    critic_example["actions"] = example_buffer.dataset_dict['actions'][0][np.newaxis]
    agent_example_observation, agent_example_state, agent_example_action = offline_replay_buffer.convert_to_critic_format(
        critic_example)
    actor.action_dim = agent_example_action.squeeze().shape[-1]
    actor.state_dim = agent_example_state.squeeze().shape[-1]

    if model_cls == "RealTimeEXPOFTLearner":
        agent_kwargs["delay"] = FLAGS.delay
    agent_kwargs["critic_camera_keys"] = critic_camera_keys

    agent = load_agent(
        seed=FLAGS.seed,
        example_observation=agent_example_observation.squeeze(),
        example_action=agent_example_action.squeeze(),
        example_state=agent_example_state.squeeze(),
        actor=actor,
        actor_train_state=actor_train_state,
        target_actor_params=target_actor_params,
        agent_kwargs=agent_kwargs,
        metadata=vla_metadata,
        mesh=mesh,
        data_sharding=data_sharding,
        replicated_sharding=replicated_sharding,
        resume=resuming,
        replan_steps=FLAGS.replan_steps,
        default_prompt=task_description,
        edit_action_xyzg=FLAGS.config_task.edit_action_xyzg,
    )

    start_step = 0
    warmup_outcomes = []
    if warmup_episodes:
        imported_steps = sum(map(len, warmup_episodes))
        if len(replay_buffer) + imported_steps >= FLAGS.max_steps:
            raise ValueError("Imported replay and expert data exceed the available replay capacity")
        from warmup_replay import seed_warmup_replay
        start_step = seed_warmup_replay(batch_processor, checkpoint_dir_path, warmup_episodes)
        warmup_outcomes = [float(episode[-1]["rewards"]) for episode in warmup_episodes]
        logging.info("Imported %d completed online warmup episodes (%d transitions) from %s",
                     len(warmup_outcomes), start_step, ", ".join(FLAGS.warmup_from))
        warmup_episodes.clear()
    if resuming:
        agent = restore_checkpoint(checkpoint_manager, agent)
        if hasattr(agent, "cache_infer_params"):
            agent = agent.cache_infer_params()
        steps = tuple(checkpoint_manager.all_steps())
        latest_step = max(steps) if steps else None
        if latest_step is not None:
            start_step = latest_step
            logging.info("Resuming from step %d", start_step)
        batch_processor.restore(checkpoint_dir_path, up_to_step=latest_step)
        if (profile_steps or resume_live_sim) and is_libero90:
            # This run draws one critic batch and one success-only actor batch
            # per completed update. Queue size one draws on demand.
            if FLAGS.replay_queue_size != 1 or FLAGS.prefetch_update_batches or FLAGS.offline_ratio != 0:
                raise ValueError("Unexpected replay schedule for restoring Task 1 sampling RNG")
            completed_updates = int(agent.actor_train_state.step)
            draws = completed_updates * (1 + int(actor_success_only))
            replay_buffer.rng = jax.lax.fori_loop(
                0, draws, lambda _, key: jax.random.split(key)[1],
                jax.random.PRNGKey(FLAGS.seed or 42),
            )
            logging.info("Restored replay sampler RNG after %d draws", draws)


    if is_insert and model_cls == "EXPOLearner":
        logging.info("Insert policy ready | step=%d edit_scale=%.4g replan_steps=%d",
                     start_step, agent.edit_scale, agent.replan_steps)

    if profile_steps:
        critic_stage = jax.jit(type(agent)._critic_stage, static_argnames="utd_ratio")
        vla_stage = jax.jit(type(agent)._vla_stage)
        edit_stage = jax.jit(type(agent)._edit_stage)
        combine_rng = jax.random.PRNGKey(FLAGS.seed + 100)
        logging.info("Learner profile: actor_step=%d replay=%d", int(agent.actor_train_state.step), len(replay_buffer))
        for mode in ("baseline", "split"):
            # First iteration per mode warms up the compiled path.
            for iteration in range(profile_steps + 1):
                t0 = time.perf_counter()
                fetched = batch_processor.next_batch(combine_rng)
                if len(fetched) == 3:
                    fetched = (*fetched, None)
                batch, actor_batch, combine_rng, edit_batch = fetched
                jax.block_until_ready((batch, actor_batch))
                t1 = time.perf_counter()
                get_batch_info(batch)
                t2 = time.perf_counter()
                learner = agent.replace(_infer_cache=None, rng=jax.device_put(agent.rng, replicated_sharding))
                if mode == "baseline":
                    agent, info = jax.block_until_ready(
                        learner.update(learner, batch, FLAGS.utd_ratio, actor_batch, edit_batch)
                    )
                    logging.info("PROFILE %s iteration=%d fetch=%.3fs stats=%.3fs learner=%.3fs",
                                 mode, iteration, t1-t0, t2-t1, time.perf_counter()-t2)
                else:
                    critic_result = jax.block_until_ready(critic_stage(learner, learner, batch, FLAGS.utd_ratio))
                    t3 = time.perf_counter()
                    critic_agent, last_batch, critic_info = critic_result
                    vla_agent, actor_info = jax.block_until_ready(vla_stage(learner, critic_agent, last_batch, actor_batch))
                    t4 = time.perf_counter()
                    agent, info = jax.block_until_ready(
                        edit_stage(learner, vla_agent, last_batch, actor_info, critic_info, edit_batch)
                    )
                    t5 = time.perf_counter()
                    agent = jax.block_until_ready(agent.cache_infer_params())
                    logging.info(
                        "PROFILE %s iteration=%d fetch=%.3fs stats=%.3fs critic=%.3fs vla=%.3fs edit_temp=%.3fs cache=%.3fs",
                        mode, iteration, t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, time.perf_counter()-t5,
                    )
                    del critic_result, critic_agent, last_batch, critic_info, vla_agent, actor_info
                del batch, actor_batch, edit_batch
        checkpoint_manager.close()
        return

    # The env is created only now: EnvClientWrapper blocks until the rollout client
    # dials in, and the agent build above is the slow part.
    train_env_creation_request = {
        "example_action": example_action,
        "env_usage": "train",
        "video_dir": train_video_dir,
    }
    logging.info("Creating environment...")
    env_cls = InsertEnvironment if is_insert else EnvClientWrapper
    env = env_cls(
        env_creation_request=train_env_creation_request,
        host=FLAGS.client_host,
        port=FLAGS.client_port
    )
    if is_insert:
        env.client.observation_log = os.path.join(log_dir, "observation_issues.jsonl")
        env.client.pipeline = FLAGS.delay == 0 and os.environ.get("INSERT_PIPELINE", "1") == "1"
    if resume_live_sim:
        if not resuming or not is_libero90 or env.get_info_for_step()[0]:
            raise RuntimeError("Expected a resumed Task 1 run with the simulator already reset")
        logging.info("Reusing the simulator reset at the saved episode boundary")
    else:
        initial_obs = env.reset()
    if is_insert:
        if not resume_live_sim and initial_obs is not None:
            warm_insert_inference(agent, initial_obs)
        # The first planning observation is captured separately after release.
        env.client.release_policy(env.env_id)
    logging.info(f"Created training environment {env.env_id}")

    episode_log = EpisodeState()
    if is_insert:
        episode_log.reset()
    training_log = TrainingStats(
        ep_count=(replay_buffer.count_episodes_chronological()
                  - sum(bool(row["dones"]) for row in dataset)
                  if resuming else len(warmup_outcomes)),
    )
    training_log.ep_successes.extend(warmup_outcomes)
    if resuming:
        logging.info("Resuming: ep_count set to %d (episodes in replay buffer).", training_log.ep_count)

    # Guards the replay buffer: the prefetch thread samples while the loop inserts.
    buffer_lock = threading.Lock()

    batch_processor.on_episode_start()
    timer = Timer()
    # Runs main-actor inference in the background while the robot executes the last `delay` actions.
    sampler = AsyncChunkSampler(
        agent, delay=FLAGS.delay, replan_steps=FLAGS.replan_steps,
        sim_latency_ms=FLAGS.sim_latency, timer=timer,
    )
    # Buffer inserts, NFS buffer saves, wandb logs and checkpoints queue here and flush at episode end.
    sink = EpisodeSink(
        batch_processor, buffer_lock, checkpoint_manager, checkpoint_dir_path, save_checkpoint,
        save_buffer=FLAGS.checkpoint_buffer, checkpoint_model=FLAGS.checkpoint_model,
        checkpoint_interval=FLAGS.checkpoint_interval, start_step=start_step,
    )
    # env.reset() runs in the background so the episode-end updates overlap the robot homing.
    reset_executor = ThreadPoolExecutor(max_workers=1)
    # One-ahead batch prefetch: the CPU-bound replay image gather overlaps the GPU update.
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    pending_batch = None
    updates_completed = 0

    def _fetch(rng):
        with buffer_lock:
            result = batch_processor.next_batch(rng)
        if len(result) == 3:
            result = (*result, None)
        return result

    def _drop_prefetched_batch():
        nonlocal pending_batch
        if pending_batch is None:
            return
        pending_batch.result()
        pending_batch = None

    def run_agent_updates(num_updates: int, metrics: dict):
        nonlocal agent, combine_rng, pending_batch, updates_completed
        # A batch prefetched after the previous update was sampled before this
        # episode was inserted. Drop it and draw again.
        _drop_prefetched_batch()
        if not is_insert:
            sink.flush_transitions()
        if FLAGS.stop_after_one_update:
            num_updates = min(num_updates, 1)
            logging.info("Starting single learner update with replay_queue_size=%d", FLAGS.replay_queue_size)
        for _ in tqdm.tqdm(range(num_updates), disable=not FLAGS.tqdm):
            update_start = time.time()
            if FLAGS.prefetch_update_batches:
                if pending_batch is None:
                    pending_batch = prefetch_pool.submit(_fetch, combine_rng)
                batch, actor_batch, combine_rng, edit_batch = pending_batch.result()
                pending_batch = prefetch_pool.submit(_fetch, combine_rng)
            else:
                batch, actor_batch, combine_rng, edit_batch = _fetch(combine_rng)
            metrics["batch_info"] = get_batch_info(batch)
            agent = agent.replace(rng=jax.device_put(agent.rng, replicated_sharding))
            agent, update_info = agent.update(
                agent, batch, FLAGS.utd_ratio, actor_batch, edit_batch,
            )
            updates_completed += 1
            if is_libero90:
                logging.info("EXPO update actor_step=%d %s", int(agent.actor_train_state.step),
                             {k: float(v) for k, v in update_info.items() if k in
                              ("actor_loss", "critic_loss", "temperature", "entropy", "actor_grad_norm")})
            training_log.record_update_time(time.time() - update_start, metrics)
            del batch, actor_batch, edit_batch
            for k, v in update_info.items():
                metrics[f"training/{k}"] = v

    def updates_due():
        """Upstream --num_updates: a fixed count per trigger; else one per step_interval transitions."""
        nonlocal transitions_since_update
        if FLAGS.num_updates > 0:
            return FLAGS.num_updates
        n_updates, transitions_since_update = divmod(transitions_since_update, FLAGS.step_interval)
        return n_updates

    dt = 1.0 / FLAGS.config_task.control_hz
    done = False
    last_control_start = time.time()
    # example_action is six zeros plus an open gripper. On RM65 those zeros are
    # absolute joint targets, so the old LIBERO warmup step is not sent.
    action_plan = deque()
    action_type = "policy"
    segment_id = 0
    hold_baseline = None
    episodes_since_update = 0
    transitions_since_update = 0
    transitions_at_episode_start = 0
    combine_rng = jax.random.PRNGKey(FLAGS.seed + 100)
    first_step_of_episode = True
    previous_epoch = None
    previous_state = None
    timing_rows = []

    for i in tqdm.tqdm(
        range(start_step + int(resume_live_sim), FLAGS.max_steps + 1), smoothing=0.1, disable=not FLAGS.tqdm
    ):
        step_metrics = {}
        timer.reset()
        timer.tick("loop_time")
        timer.tick("total")

        with timer.context("obs"):
            if is_insert and env.client.pipeline and action_plan and action_type == "policy":
                env.client.continue_epoch = previous_epoch
            observation = env.get_observation()
            if is_insert:
                while env.client.paused:
                    # Preserve the current episode without spending training
                    # steps, writing duplicate frames or running the learner.
                    observation = env.get_observation()
                if previous_epoch is not None and previous_epoch != env.client.motion_epoch:
                    action_plan.clear()
                    sampler.on_human_takeover()
                    if env.client.motion_enabled and action_type == "human":
                        action_type = "hold"  # Plan now using this new, complete pair.
                    if hold_baseline is None:
                        hold_baseline = previous_state
                previous_epoch = env.client.motion_epoch
                previous_state = np.array(observation["state"], copy=True) if observation is not None else None
            
        # Observation history for the replan_steps < delay fallback (no-op otherwise).
        with timer.context("info"):
            done, success, reward, mask = env.get_info_for_step()
        if not (is_insert and done):
            sampler.observe(observation)
        sink.label_last(reward, mask, done)  # outcome of the previous action

        # Start the next chunk's inference once exactly `delay` actions remain in the plan.
        if not (is_insert and done):
            sampler.launch(agent, observation, len(action_plan), action_type)

        device_fault = is_insert and bool(env.client.device_fault)
        motion_enabled = bool(getattr(env.client, "motion_enabled", True)) if is_insert else True

        with timer.context("plan"):
            # Hold, pause and drag-teach do not request a new chunk.
            # Insert can resume immediately with a fresh pair after a confirmed
            # handover. Legacy clients keep the explicit hold step.
            need_plan = (
                not action_plan
                and action_type != "human"
                and not (done and is_libero90)
                and motion_enabled
            )
            if need_plan:
                if is_insert and env.client.pending_observation is not None:
                    raise RuntimeError("planning requires a complete camera pair")
                sample_start = time.time()
                action_chunk, agent, sample_info = sampler.sample(agent, observation, step_metrics)
                episode_log.sample_info_history.append(sample_info)
                action_chunk = np.asarray(jax.device_get(action_chunk[:FLAGS.replan_steps]))
                if is_libero90 and "candidate_q_values" in sample_info:
                    q_values, selected = jax.device_get(
                        (sample_info["candidate_q_values"], sample_info["selected_candidate"])
                    )
                    q_values = [float(q) if np.isfinite(q) else None for q in np.asarray(q_values).reshape(-1)]
                    selected = int(np.asarray(selected))
                    record = {
                        "env_step": int(i),
                        "episode": int(training_log.ep_count + 1),
                        "learner_updates": int(agent.actor_train_state.step),
                        "candidate_q_values": q_values,
                        "selected_candidate": selected,
                        "selected_type": "vla" if selected < agent.N else "edit",
                        "selected_q": q_values[selected],
                    }
                    if is_insert and model_cls == "EXPOLearner":
                        record["edit_scale"] = float(agent.edit_scale)
                    try:
                        with open(os.path.join(log_dir, "action_selection.jsonl"), "a") as stream:
                            stream.write(json.dumps(record, allow_nan=False) + "\n")
                    except OSError:
                        logging.exception("Could not write action selection to disk")
                training_log.record_sample_time(time.time() - sample_start, step_metrics)
                action_plan.extend(action_chunk)
                # Re-check with the refilled plan (covers delay == replan_steps).
                sampler.launch(agent, observation, len(action_plan), action_type)
            else:
                episode_log.sample_info_history.append(
                    episode_log.sample_info_history[-1] if episode_log.sample_info_history else None
                )

        # Pacing is anchored to the previous step's dispatch time, not its return, so latency does not accumulate.
        # AGX enforces the minimum interval using its own monotonic clock, even
        # when two requests arrive close together after network jitter.
        paced_at_arm = is_insert and (env.client.pending_observation is not None or done or not motion_enabled)
        sleep_left = 0.0 if last_control_start is None or paced_at_arm else dt - (time.time() - last_control_start)
        step_metrics["timing/sleep_left_ms"] = sleep_left * 1000.0
        with timer.context("wait"):
            if sleep_left > 0:
                time.sleep(sleep_left)

        send_policy = bool(action_plan) and action_type != "human" and motion_enabled and not (done and is_libero90)

        with timer.context("act"):
            if done and is_libero90:
                real_action = None if is_insert else np.asarray(
                    action_plan[0] if action_plan else observation["state"], dtype=np.float64)
            elif send_policy:
                action = action_plan.popleft()
                last_control_start = time.time()
                try:
                    if is_insert:
                        real_action, action_type = env.step(np.asarray(action).tolist(), mode="policy")
                    else:
                        real_action, action_type = env.step(np.asarray(action).tolist())
                except RuntimeError:
                    logging.exception("step failed; the command is not sent again")
                    raise
            elif is_insert:
                action_plan.clear()
                sampler.on_human_takeover()
                last_control_start = time.time()
                try:
                    real_action, action_type = env.step([], mode="hold")
                except RuntimeError:
                    logging.exception("hold failed; not retrying a motion")
                    raise
            else:
                action = np.zeros_like(example_action.squeeze())
                last_control_start = time.time()
                real_action, action_type = env.step(action.tolist())

        # Wire time of this step's env RPCs, as measured by the client wrapper.
        step_metrics["timing/network_ms"] = env.pop_network_ms()
        timer.tock("total")
        timer.tick("post_step")
        if is_insert and (done or action_type == "hold"):
            # No action to count. A terminal reward labels the last executed action.
            episode_log.ep_return += reward
        else:
            episode_log.record_step(observation, len(action_plan), action_type, real_action, reward)

        # A human override or a hold discards the plan and any in-flight inference.
        if action_type in {"human", "hold"}:
            action_plan.clear()
            sampler.on_human_takeover()
        if is_insert and not done and action_type == "hold" and hold_baseline is None:
            # The observation at the start of the hold, after the previous action.
            hold_baseline = np.asarray(observation["state"], dtype=np.float64).reshape(-1).copy()

        if action_type in {"policy", "human"} and not done and (is_insert or send_policy or action_type == "human"):
            state_now = np.asarray(observation["state"], dtype=np.float64).reshape(-1)
            scene_adjusted = bool(getattr(env.client, "scene_adjusted", False)) if is_insert else False
            if is_insert and hold_splits_segment(state_now, hold_baseline, scene_adjusted):
                # Split the segment. Do not mark the task as done.
                segment_id += 1
            hold_baseline = None
            transition = dict(
                observations=observation,
                actions=real_action,
                is_hil=(action_type == "human"),
                is_expert=False,
                segment_id=int(segment_id),
                control_time=time.time(),
            )
            # Queued only; the buffer insert happens before the next update or at episode end.
            if is_insert:
                transition["step_receipt"] = env.client.step_receipt
                if "image" not in observation or "wrist_image" not in observation:
                    raise RuntimeError("incomplete observation cannot enter replay")
                timing_rows.append((action_type, env.client.step_receipt))
            sink.record_transition(i, transition)
            transitions_since_update += 1

        can_update = not device_fault and training_log.ep_count >= FLAGS.warmup_episodes and i >= FLAGS.batch_size
        if done:
            if is_insert:
                report_insert_timing(timing_rows)
                timing_rows.clear()
            if is_insert and not device_fault and not (episode_log.policy_steps or episode_log.human_steps):
                can_update = False
                logging.warning("Empty Insert label. No replay episode or learner update.")
            else:
                commit_episode(sink, batch_processor, buffer_lock, training_log, episode_log, step_metrics,
                               success=success, device_fault=device_fault)
                if is_insert and FLAGS.checkpoint_buffer and not device_fault:
                    save_labeled_replay(sink, training_log.ep_count, episode_log, success)
            if not is_insert:
                pending_reset = reset_executor.submit(env.reset)

        if FLAGS.update_type == "step" and can_update:
            if FLAGS.num_updates > 0:
                run_agent_updates(FLAGS.num_updates, step_metrics)
            elif i % FLAGS.step_interval == 0:
                run_agent_updates(1, step_metrics)

        log_timing = not done and not first_step_of_episode
        first_step_of_episode = done  # next iteration starts a new episode if this one ended
        if done:
            if device_fault:
                transitions_since_update = transitions_at_episode_start
                logging.warning("Hardware abort at env step %d; discarded episode", i)
            last_control_start = None
            sampler.on_episode_end()

            if not can_update and not device_fault:
                transitions_since_update = 0  # no catch-up burst when updates first unlock
            if FLAGS.update_type == "episode" and can_update:
                run_agent_updates(updates_due(), step_metrics)
            elif FLAGS.update_type == "batch" and can_update:
                episodes_since_update += 1
                if episodes_since_update >= FLAGS.num_batch:
                    run_agent_updates(updates_due(), step_metrics)
                    episodes_since_update = 0

            transitions_at_episode_start = transitions_since_update
            if is_libero90 and not device_fault:
                logging.info("%s episode=%d env_step=%d success=%s replay=%d", FLAGS.config_task.env_type, training_log.ep_count,
                             i, success, len(replay_buffer))
            if is_insert:
                # One physical episode per launch. No next-scene RPC, no wait
                # for another operator key, no policy release after a label.
                training_log.maybe_add_success_rate(i, step_metrics)
                sink.record_log(i, step_metrics)
                finish_insert_episode(
                    sink=sink, client=env.client, manager=checkpoint_manager, save_checkpoint=save_checkpoint,
                    agent=agent, step=i, success=success, device_fault=device_fault,
                    updates_completed=updates_completed, checkpoint_model=FLAGS.checkpoint_model)
                sampler.close()
                prefetch_pool.shutdown(wait=True)
                reset_executor.shutdown(wait=True)
                env.client.close()
                return
            episode_log.reset()
            with buffer_lock:
                batch_processor.on_episode_start()

            # Drain queued inserts, NFS saves and logs; interval checkpoint if due.
            sink.flush_episode(i, agent)

            pending_reset.result()  # re-raises reset failures on the main thread
            if FLAGS.stop_after_one_update and updates_completed == 1:
                if checkpoint_manager.latest_step() != i:
                    save_checkpoint(checkpoint_manager, agent, i)
                    checkpoint_manager.wait_until_finished()
                logging.info("Single learner update complete; saved checkpoint %d", i)
                sampler.close()
                prefetch_pool.shutdown(wait=True)
                reset_executor.shutdown(wait=True)
                env.client.close()
                return

            env.pop_network_ms()  # discard the reset round-trip so it doesn't inflate the next step
            done = False
            action_type = "policy"
            action_plan.clear()
            segment_id = 0
            previous_epoch = None
            hold_baseline = None

        timer.tock("post_step")
        timer.tock("loop_time")
        step_metrics.update({f"timing/{k}_ms": v for k, v in timer.get_times_ms().items()})

        if not log_timing:
            step_metrics = {k: v for k, v in step_metrics.items()
                            if not k.startswith("timing/")}
        training_log.maybe_add_success_rate(i, step_metrics)
        sink.record_log(i, step_metrics)

    if is_insert:
        sink._transitions.clear()  # max_steps can fall in the middle of an unlabeled episode
    sink.flush_all()

    if FLAGS.checkpoint_model:
        try:
            save_checkpoint(checkpoint_manager, agent, FLAGS.max_steps)
            logging.info(f"Saved final agent checkpoint at step {FLAGS.max_steps}")
        except Exception as e:
            logging.error(f"Could not save final checkpoint: {e}")
        logging.info("Waiting for checkpoint manager to finish")
        checkpoint_manager.wait_until_finished()

    sampler.close()
    prefetch_pool.shutdown(wait=False)
    reset_executor.shutdown(wait=True)


if __name__ == "__main__":
    app.run(main)
