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
    patch_learner(learner)
    patch_env(env)
    print("[patch] insert hooks ready")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[patch] {exc}", file=sys.stderr)
        raise
