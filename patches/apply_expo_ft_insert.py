"""Add the Insert hooks to the server EXPO-FT checkout.

The official critic loss, VLA success sampler and edit temperature stay in place.
This only adds an expert label, explicit replay indices, a HOLD-aware env step,
and an optional uniform batch for the edit policy.

The script is idempotent. Point EXPO_FT_ROOT at the expo-ft checkout.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get(
    "EXPO_FT_ROOT",
    "/root/disk/Residual-RL/EXPO-FT-libero90-task1/expo-ft",
))
MARKER = "insert-real-hook"


def _replace(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"[patch] {label} already applied")
        return
    if old not in text:
        raise SystemExit(f"[patch] {label} anchor missing in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[patch] {label} applied")


def patch_replay(path: Path) -> None:
    _replace(
        path,
        "            is_success=np.zeros((capacity,), dtype=bool),\n",
        "            is_success=np.zeros((capacity,), dtype=bool),\n"
        "            is_expert=np.zeros((capacity,), dtype=bool),  # insert-real-hook\n",
        "replay is_expert storage",
    )
    _replace(
        path,
        '        result["is_success"] = np.asarray(data_dict.get("is_success", False), dtype=bool)\n',
        '        result["is_success"] = np.asarray(data_dict.get("is_success", False), dtype=bool)\n'
        '        result["is_expert"] = np.asarray(data_dict.get("is_expert", False), dtype=bool)\n',
        "replay is_expert preprocess",
    )
    _replace(
        path,
        '        obs_data_dict["is_success"] = np.asarray(data_dict.get("is_success", False), dtype=bool)\n',
        '        obs_data_dict["is_success"] = np.asarray(data_dict.get("is_success", False), dtype=bool)\n'
        '        obs_data_dict["is_expert"] = np.asarray(data_dict.get("is_expert", False), dtype=bool)  # insert-real-hook\n',
        "replay is_expert insert",
    )
    _replace(
        path,
        '            transition_dict.setdefault("is_success", True)\n',
        '            transition_dict.setdefault("is_success", True)\n'
        '            transition_dict.setdefault("is_expert", True)  # insert-real-hook\n',
        "replay is_expert demos",
    )
    _replace(
        path,
        "                       hil_only: bool = False, success_only: bool = False):\n",
        "                       hil_only: bool = False, success_only: bool = False,\n"
        "                       indices=None):  # insert-real-hook\n",
        "replay sample_jax signature",
    )
    if 'skipped.add("is_expert")' in path.read_text(encoding="utf-8"):
        print("[patch] replay hide is_expert from the model batch already applied")
    else:
        _replace(
            path,
            '            skipped |= {k + "_mask" for k in skipped}\n'
            '            keys = [k for k in self.dataset_dict.keys() if k not in skipped]\n',
            '            skipped |= {k + "_mask" for k in skipped}\n'
            '            skipped.add("is_expert")  # insert-real-hook: label, not a model input\n'
            '            keys = [k for k in self.dataset_dict.keys() if k not in skipped]\n',
            "replay hide is_expert from the model batch",
        )
    text = path.read_text(encoding="utf-8")
    if "if indices is None:  # insert-real-hook" in text:
        print("[patch] replay sample_jax indices branch already applied")
    else:
        start = text.find("        key, rng = jax.random.split(self.rng)\n")
        gather = text.find("        jax_dataset_dict = {k: self._gather", start)
        if start < 0 or gather < 0:
            raise SystemExit("[patch] replay sample_jax random block anchor missing")
        end = text.rfind("        self.rng = rng\n", start, gather)
        if end < 0:
            raise SystemExit("[patch] replay sample_jax rng update anchor missing")
        end += len("        self.rng = rng\n")
        block = text[start:end]
        indented = "".join(
            ("    " + line if line.strip() else line) for line in block.splitlines(keepends=True)
        )
        wrapped = (
            "        if indices is None:  # insert-real-hook\n"
            + indented
            + "        else:\n"
            + "            indices = np.asarray(indices, dtype=np.int64).reshape(-1)\n"
            + "            if indices.shape != (batch_size,):\n"
            + "                raise ValueError(\"sample_jax indices must have length batch_size\")\n"
            + "            if np.any((indices < 0) | (indices >= self._capacity)):\n"
            + "                raise ValueError(\"sample_jax indices are outside the buffer\")\n"
        )
        path.write_text(text[:start] + wrapped + text[end:], encoding="utf-8")
        print("[patch] replay sample_jax indices branch applied")


def patch_learner(path: Path) -> None:
    _replace(
        path,
        "    def update(self, agent, batch: DatasetDict, utd_ratio: int, actor_batch: DatasetDict = None):\n"
        "        # Drop stale inference copies before JIT; rebuild after so rollouts use new weights.\n"
        "        new_agent, info = self.replace(_infer_cache=None)._update_jit(\n"
        "            agent.replace(_infer_cache=None), batch, utd_ratio, actor_batch\n"
        "        )\n",
        "    def update(self, agent, batch: DatasetDict, utd_ratio: int, actor_batch: DatasetDict = None, edit_batch: DatasetDict = None):\n"
        "        # insert-real-hook: edit_batch is an optional uniform sample for the edit policy.\n"
        "        new_agent, info = self.replace(_infer_cache=None)._update_jit(\n"
        "            agent.replace(_infer_cache=None), batch, utd_ratio, actor_batch, edit_batch\n"
        "        )\n",
        "learner update edit_batch",
    )
    _replace(
        path,
        "    def _update_jit(self, agent, batch: DatasetDict, utd_ratio: int, actor_batch: DatasetDict = None):\n"
        "        agent, last_minibatch, critic_info = self._critic_stage(agent, batch, utd_ratio)\n"
        "        agent, actor_info = self._vla_stage(agent, last_minibatch, actor_batch)\n"
        "        return self._edit_stage(agent, last_minibatch, actor_info, critic_info)\n",
        "    def _update_jit(self, agent, batch: DatasetDict, utd_ratio: int, actor_batch: DatasetDict = None, edit_batch: DatasetDict = None):\n"
        "        agent, last_minibatch, critic_info = self._critic_stage(agent, batch, utd_ratio)\n"
        "        agent, actor_info = self._vla_stage(agent, last_minibatch, actor_batch)\n"
        "        return self._edit_stage(agent, last_minibatch, actor_info, critic_info, edit_batch)\n",
        "learner jit edit_batch",
    )
    _replace(
        path,
        "    def _edit_stage(self, new_agent, last_minibatch, actor_info, critic_info):\n"
        "        actor_info = dict(actor_info)\n"
        "\n"
        "        if self.n_edit_samples > 0:\n"
        "            new_agent, r_actor_info = new_agent.update_edit_actor(last_minibatch)\n",
        "    def _edit_stage(self, new_agent, last_minibatch, actor_info, critic_info, edit_batch=None):\n"
        "        # insert-real-hook: uniform edit batch, otherwise the last critic minibatch.\n"
        "        actor_info = dict(actor_info)\n"
        "        source = last_minibatch\n"
        "        if edit_batch is not None:\n"
        "            edit_batch = edit_batch.copy()\n"
        "            rng, key = jax.random.split(new_agent.rng)\n"
        "            edit_batch[\"image\"] = self.data_augmentation_fn(key, edit_batch[\"image\"])\n"
        "            new_agent = new_agent.replace(rng=rng)\n"
        "            source = prepare_critic_batch(edit_batch, self.actor.model_config.action_dim, self.action_dim, self.state_dim, self.action_horizon, self.replan_steps, self.critic_camera_keys)\n"
        "\n"
        "        if self.n_edit_samples > 0:\n"
        "            new_agent, r_actor_info = new_agent.update_edit_actor(source)\n",
        "learner edit stage",
    )


def patch_env(path: Path) -> None:
    _replace(
        path,
        "        self._last_info = None\n",
        "        self._last_info = None\n"
        "        self.motion_enabled = True  # insert-real-hook\n",
        "env motion_enabled",
    )
    _replace(
        path,
        "    def _call_operation(self, operation: str, request: dict) -> dict:\n",
        "    def _call_operation(self, operation: str, request: dict, *, retry: bool = True) -> dict:\n",
        "env retry flag",
    )
    _replace(
        path,
        "        last_exc = None\n        for attempt in range(3):\n",
        "        last_exc = None\n        attempts = 3 if retry else 1  # insert-real-hook\n        for attempt in range(attempts):\n",
        "env retry attempts",
    )
    _replace(
        path,
        "                if attempt < 2:\n",
        "                if attempt < attempts - 1:\n",
        "env retry bound",
    )
    _replace(
        path,
        "    def step(self, env_id: str, action: np.ndarray) -> Tuple[np.ndarray, str]:\n"
        "        \"\"\"Step the environment. Returns (real_executed_action, action_type).\"\"\"\n"
        "        response = self._call_operation(\"step\", {\"env_id\": env_id, \"action\": action})\n",
        "    def step(self, env_id: str, action: np.ndarray, mode: str = \"policy\", *, retry: bool = True) -> Tuple[np.ndarray, str]:\n"
        "        \"\"\"Step the environment. Returns (real_executed_action, action_type).\"\"\"\n"
        "        response = self._call_operation(\n"
        "            \"step\", {\"env_id\": env_id, \"action\": action, \"mode\": mode}, retry=retry,\n"
        "        )  # insert-real-hook\n",
        "env step mode",
    )
    text = path.read_text(encoding="utf-8")
    if 'self.motion_enabled = bool(response["motion_enabled"])' in text:
        print("[patch] env cache motion_enabled already applied")
    else:
        _replace(
            path,
            "        if \"done\" in response:\n",
            "        if \"motion_enabled\" in response:  # insert-real-hook\n"
            "            self.motion_enabled = bool(response[\"motion_enabled\"])\n"
            "        if \"done\" in response:\n",
            "env cache motion_enabled",
        )
    _replace(
        path,
        "        self.env_creation_request = env_creation_request\n",
        "        self.env_creation_request = env_creation_request\n"
        "        self.retry_motion = True  # insert-real-hook\n",
        "env wrapper retry_motion",
    )
    _replace(
        path,
        "    def step(self, action):\n"
        "        \"\"\"Step the environment. Returns (real_executed_action, action_type).\"\"\"\n"
        "        return self._call(\"step\", lambda: self.client.step(self.env_id, action))\n",
        "    def step(self, action, mode=\"policy\"):\n"
        "        \"\"\"Step the environment. Returns (real_executed_action, action_type).\"\"\"\n"
        "        thunk = lambda: self.client.step(self.env_id, action, mode=mode, retry=self.retry_motion)\n"
        "        if not self.retry_motion:  # insert-real-hook: do not resend a real-robot command\n"
        "            return thunk()\n"
        "        return self._call(\"step\", thunk)\n",
        "env wrapper step",
    )


def patch_segment_and_terminal(path: Path) -> None:
    _replace(
        path,
        "            is_expert=np.zeros((capacity,), dtype=bool),  # insert-real-hook\n",
        "            is_expert=np.zeros((capacity,), dtype=bool),  # insert-real-hook\n"
        "            segment_id=np.zeros((capacity,), dtype=np.int32),  # insert-real-hook\n"
        "            control_time=np.zeros((capacity,), dtype=np.float64),  # insert-real-hook\n",
        "replay segment storage",
    )
    _replace(
        path,
        '        result["is_expert"] = np.asarray(data_dict.get("is_expert", False), dtype=bool)\n',
        '        result["is_expert"] = np.asarray(data_dict.get("is_expert", False), dtype=bool)\n'
        '        result["segment_id"] = np.asarray(data_dict.get("segment_id", 0), dtype=np.int32)\n'
        '        result["control_time"] = np.asarray(data_dict.get("control_time", 0.0), dtype=np.float64)\n',
        "replay segment preprocess",
    )
    _replace(
        path,
        '        obs_data_dict["is_expert"] = np.asarray(data_dict.get("is_expert", False), dtype=bool)  # insert-real-hook\n',
        '        obs_data_dict["is_expert"] = np.asarray(data_dict.get("is_expert", False), dtype=bool)  # insert-real-hook\n'
        '        obs_data_dict["segment_id"] = np.asarray(data_dict.get("segment_id", 0), dtype=np.int32)\n'
        '        obs_data_dict["control_time"] = np.asarray(data_dict.get("control_time", 0.0), dtype=np.float64)\n',
        "replay segment insert",
    )
    _replace(
        path,
        "            if self.dataset_dict[\"dones\"][prev_idx]:\n"
        "                break\n",
        "            if self.dataset_dict[\"dones\"][prev_idx]:\n"
        "                break\n"
        "            if int(self.dataset_dict[\"segment_id\"][prev_idx]) != int(obs_data_dict[\"segment_id\"]):  # insert-real-hook\n"
        "                break\n",
        "replay segment backfill",
    )
    _replace(
        path,
        '            skipped.add("is_expert")  # insert-real-hook: label, not a model input\n',
        '            skipped.add("is_expert")  # insert-real-hook: label, not a model input\n'
        '            skipped.add("segment_id")\n'
        '            skipped.add("control_time")\n',
        "replay hide segment from the model batch",
    )
    _replace(
        path,
        "        if indices is None:  # insert-real-hook\n",
        "        explicit_indices = indices is not None  # insert-real-hook\n"
        "        if indices is None:  # insert-real-hook\n",
        "replay explicit index flag",
    )
    _replace(
        path,
        '        next_st = _dd["state"][next_indices]\n',
        '        next_st = _dd["state"][next_indices]\n'
        '        _next_prompt = _dd["tokenized_prompt"][next_indices]\n'
        '        _next_prompt_mask = _dd["tokenized_prompt_mask"][next_indices]\n'
        '        if explicit_indices:  # insert-real-hook: terminal windows keep a real observation\n'
        '            _term = np.asarray(_dd["dones"][(indices + (n_step - 1)) % self._capacity])\n'
        '            if np.any(_term):\n'
        '                _last = (indices + (n_step - 1)) % self._capacity\n'
        '                _last_img = {k: self._gather("term_" + k, _dd[k], _last) for k in img_keys}\n'
        '                for k in img_keys:\n'
        '                    nxt[k] = np.array(nxt[k], copy=True)\n'
        '                    nxt[k][_term] = _last_img[k][_term]\n'
        '                next_st = np.array(next_st, copy=True)\n'
        '                next_st[_term] = _dd["state"][_last][_term]\n'
        '                _next_prompt = np.array(_next_prompt, copy=True)\n'
        '                _next_prompt_mask = np.array(_next_prompt_mask, copy=True)\n'
        '                _next_prompt[_term] = _dd["tokenized_prompt"][_last][_term]\n'
        '                _next_prompt_mask[_term] = _dd["tokenized_prompt_mask"][_last][_term]\n',
        "replay terminal next observation",
    )
    _replace(
        path,
        '                "next_tokenized_prompt": _dd["tokenized_prompt"][next_indices],\n'
        '                "next_tokenized_prompt_mask": _dd["tokenized_prompt_mask"][next_indices],\n',
        '                "next_tokenized_prompt": _next_prompt,\n'
        '                "next_tokenized_prompt_mask": _next_prompt_mask,\n',
        "replay terminal next prompt",
    )


def patch_sampling_continuity(path: Path) -> None:
    _replace(
        path,
        "            max_start = len(self) - n_step\n"
        "            if hil_only:\n",
        "            max_start = len(self) - n_step\n"
        "            _continuous = None\n"
        "            if getattr(self, \"enforce_segment_continuity\", False):  # insert-real-hook\n"
        "                from experience_classes import continuous_starts\n"
        "                _continuous = continuous_starts(\n"
        "                    self.dataset_dict[\"dones\"],\n"
        "                    self.dataset_dict[\"segment_id\"],\n"
        "                    self.dataset_dict[\"actions\"],\n"
        "                    len(self),\n"
        "                    self._capacity,\n"
        "                    self._insert_index,\n"
        "                    int(self._action_horizon) if success_only else int(n_step),\n"
        "                    need_next=not success_only,\n"
        "                )\n"
        "                _continuous = _continuous[_continuous < max_start]\n"
        "            if hil_only:\n",
        "replay continuity candidate set",
    )
    _replace(
        path,
        "                if len(eligible_indices) == 0:\n"
        "                    raise ValueError(\n"
        "                        \"No HIL-annotated action chunks available for hil_only sampling.\"\n"
        "                    )\n",
        "                if _continuous is not None:  # insert-real-hook\n"
        "                    eligible_indices = np.intersect1d(eligible_indices, _continuous)\n"
        "                if len(eligible_indices) == 0:\n"
        "                    raise ValueError(\n"
        "                        \"No HIL-annotated action chunks available for hil_only sampling.\"\n"
        "                    )\n",
        "replay continuity hil filter",
    )
    _replace(
        path,
        "                eligible_indices = np.flatnonzero(self.dataset_dict[\"is_success\"][:max_start])\n"
        "                if len(eligible_indices) == 0:\n",
        "                eligible_indices = np.flatnonzero(self.dataset_dict[\"is_success\"][:max_start])\n"
        "                if _continuous is not None:  # insert-real-hook\n"
        "                    eligible_indices = np.intersect1d(eligible_indices, _continuous)\n"
        "                if len(eligible_indices) == 0:\n",
        "replay continuity success filter",
    )
    _replace(
        path,
        "            else:\n"
        "                indices = jax.random.randint(\n"
        "                    key, (batch_size,), minval=0, maxval=max_start\n"
        "                )\n",
        "            else:\n"
        "                if _continuous is not None:  # insert-real-hook\n"
        "                    if len(_continuous) == 0:\n"
        "                        raise ValueError(\"No continuous critic windows are available.\")\n"
        "                    sampled_positions = jax.random.randint(\n"
        "                        key, (batch_size,), minval=0, maxval=len(_continuous)\n"
        "                    )\n"
        "                    indices = _continuous[np.asarray(sampled_positions)]\n"
        "                else:\n"
        "                    indices = jax.random.randint(\n"
        "                        key, (batch_size,), minval=0, maxval=max_start\n"
        "                    )\n",
        "replay continuity uniform filter",
    )
    _replace(
        path,
        "        jax_dataset_dict = {k: self._gather(k, self.dataset_dict[k], indices) for k in keys}\n",
        "        if explicit_indices and getattr(self, \"enforce_segment_continuity\", False):  # insert-real-hook\n"
        "            from experience_classes import continuous_starts\n"
        "            _ok = continuous_starts(\n"
        "                self.dataset_dict[\"dones\"],\n"
        "                self.dataset_dict[\"segment_id\"],\n"
        "                self.dataset_dict[\"actions\"],\n"
        "                len(self),\n"
        "                self._capacity,\n"
        "                self._insert_index,\n"
        "                int(n_step),\n"
        "                need_next=True,\n"
        "            )\n"
        "            if np.any(~np.isin(indices, _ok)):\n"
        "                raise ValueError(\"sample_jax indices leave the continuous critic windows\")\n"
        "        jax_dataset_dict = {k: self._gather(k, self.dataset_dict[k], indices) for k in keys}\n",
        "replay continuity explicit indices",
    )


def patch_release_and_scene(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    duplicate = (
        "        if \"motion_enabled\" in response:  # insert-real-hook\n"
        "            self.motion_enabled = bool(response[\"motion_enabled\"])\n"
        "        if \"scene_adjusted\" in response:  # insert-real-hook\n"
        "            self.scene_adjusted = bool(response[\"scene_adjusted\"])\n"
        "        if \"motion_enabled\" in response:  # insert-real-hook\n"
        "            self.motion_enabled = bool(response[\"motion_enabled\"])\n"
    )
    single = (
        "        if \"motion_enabled\" in response:  # insert-real-hook\n"
        "            self.motion_enabled = bool(response[\"motion_enabled\"])\n"
        "        if \"scene_adjusted\" in response:  # insert-real-hook\n"
        "            self.scene_adjusted = bool(response[\"scene_adjusted\"])\n"
    )
    if duplicate in text:
        path.write_text(text.replace(duplicate, single, 1), encoding="utf-8")
        print("[patch] env cache motion_enabled deduped")
    text = path.read_text(encoding="utf-8")
    scene_init = "        self.scene_adjusted = False  # insert-real-hook\n"
    fault_init = "        self.device_fault = False  # insert-real-hook\n"
    if fault_init in text:
        print("[patch] env device fault flag already applied")
    elif scene_init not in text:
        raise SystemExit("[patch] env device fault flag anchor missing")
    else:
        path.write_text(text.replace(scene_init, scene_init + fault_init, 1), encoding="utf-8")
        print("[patch] env device fault flag applied")
    text = path.read_text(encoding="utf-8")
    scene_cache = (
        "        if \"scene_adjusted\" in response:  # insert-real-hook\n"
        "            self.scene_adjusted = bool(response[\"scene_adjusted\"])\n"
    )
    fault_cache = (
        "        if \"device_fault\" in response:  # insert-real-hook\n"
        "            self.device_fault = bool(response[\"device_fault\"])\n"
    )
    if fault_cache in text:
        print("[patch] env cache device fault already applied")
    elif scene_cache not in text:
        raise SystemExit("[patch] env cache device fault anchor missing")
    else:
        path.write_text(text.replace(scene_cache, scene_cache + fault_cache, 1), encoding="utf-8")
        print("[patch] env cache device fault applied")
    _replace(
        path,
        "        return np.asarray(response[\"frame\"])\n\n\nclass EnvClientWrapper:\n",
        "        return np.asarray(response[\"frame\"])\n\n"
        "    def release_policy(self, env_id: str) -> dict:\n"
        "        \"\"\"Insert: arm policy motion only after the learner update has finished.\"\"\"\n"
        "        response = self._call_operation(\"release_policy\", {\"env_id\": env_id}, retry=False)  # insert-real-hook\n"
        "        if \"motion_enabled\" in response:\n"
        "            self.motion_enabled = bool(response[\"motion_enabled\"])\n"
        "        if \"scene_adjusted\" in response:\n"
        "            self.scene_adjusted = bool(response[\"scene_adjusted\"])\n"
        "        return response\n\n\nclass EnvClientWrapper:\n",
        "env release policy",
    )


def main() -> None:
    replay = ROOT / "expo_ft" / "data" / "replay_buffer.py"
    learner = ROOT / "expo_ft" / "agents" / "alg" / "expo_ft.py"
    env = ROOT / "expo_ft" / "env" / "env_client.py"
    for path in (replay, learner, env):
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        backup = path.with_suffix(path.suffix + ".pre_insert")
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
            print(f"[patch] backed up {backup.name}")
    patch_replay(replay)
    patch_segment_and_terminal(replay)
    patch_sampling_continuity(replay)
    patch_learner(learner)
    patch_env(env)
    patch_release_and_scene(env)
    print("[patch] insert hooks ready")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[patch] {exc}", file=sys.stderr)
        raise
