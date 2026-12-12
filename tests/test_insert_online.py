"""Checks that do not connect a robot or start the learner."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import threading
from collections import deque
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from load_insert_demos import load_insert_demos
from experience_classes import (
    CLASS_ORDER,
    commit_episode,
    continuous_starts,
    draw_stratified,
    hold_splits_segment,
    valid_window_starts,
)
from protocol import clip_joint_command, pack_images, pad_square, recv_frame, send_frame, unpack_images


def send_observed_step(sock, request):
    send_frame(sock, {"op": "observe", "for_step": True})
    obs, _ = recv_frame(sock)
    send_frame(sock, dict(request, frame_pair=obs.get("frame_pair"), motion_epoch=obs["motion_epoch"]))

DATASET = Path("/root/disk/Residual-RL/EXPO-FT-libero90-task1/data/hf_lerobot/local/insert_gripper_direction")
SESSION = Path("/root/disk/Residual-RL/Insert/20261206_143548_157161/transport.jsonl")
PYTHON = Path("/root/disk/Residual-RL/EXPO-FT-libero90-task1/.venv/bin/python")


def test_joint_frame_matches_dataset():
    command = None
    with SESSION.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("type") != "tx_complete":
                continue
            payload = event.get("payload") or {}
            if payload.get("command") in {"movej", "movej_canfd"} and "joint" in payload:
                command = np.asarray(payload["joint"], dtype=np.float64) / 1000.0
                break
    if command is None:
        raise AssertionError("no joint command in the sample session")
    current = command.copy()
    target = np.deg2rad(command + np.array([3, -3, 1, 0, 2, -1]))
    commanded = clip_joint_command(current, target, max_step_deg=8)
    assert np.all(np.abs(commanded - current) <= 8 + 1e-9)
    # A target inside the step limit is sent unchanged, in the dataset degree frame.
    near = clip_joint_command(current, np.deg2rad(current + 1.0), max_step_deg=8)
    assert np.allclose(near, current + 1.0)
    try:
        clip_joint_command(np.zeros(6), np.zeros(6), max_step_deg=8)
    except ValueError:
        pass
    else:
        raise AssertionError("an all-zero joint target must be refused")
    near_limit = np.array([0.0, 129.0, 0.0, 0.0, 0.0, 0.0])
    try:
        clip_joint_command(near_limit, np.deg2rad(near_limit + np.array([0.0, 20.0, 0.0, 0.0, 0.0, 0.0])))
    except ValueError:
        pass
    else:
        raise AssertionError("a command past the RM65 joint range must be refused")


def test_pad_and_images():
    raw = np.zeros((480, 640, 3), dtype=np.uint8)
    raw[:, :, 1] = 200
    padded = pad_square(raw)
    image, wrist = unpack_images(pack_images(padded, padded))
    assert image.shape == (224, 224, 3)
    assert int(image[:, :, 1].max()) > 1


def test_one_episode():
    data = load_insert_demos(DATASET, num_data=1)
    assert len(data) > 2
    assert data[0]["rewards"] == 0.0 and data[0]["dones"] is False
    assert data[-1]["rewards"] == 1.0 and data[-1]["dones"] is True and data[-1]["masks"] == 0.0
    assert data[0]["actions"].shape == (7,)
    assert data[0]["observations"]["state"].shape == (7,)
    assert data[0]["observations"]["prompt"] == "insert the part"
    assert data[0]["observations"]["image"].shape == (224, 224, 3)
    assert data[0]["is_expert"] is True and data[0]["is_hil"] is False
    assert all(row["is_expert"] is True for row in data)


def test_dry_robot_roundtrip():
    port = 18199
    process = subprocess.Popen(
        [str(PYTHON), str(ROOT / "agx_robot.py"), "--dry-robot", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
    )
    try:
        sock = _connect(port)
        send_frame(sock, {"op": "reset"})
        header, payload = recv_frame(sock)
        assert header["done"] is False and len(payload) == 224 * 224 * 3 * 2
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [0.1, -0.2, 0.3, 0.0, -0.4, 0.2, 1.0]})
        stepped, _ = recv_frame(sock)
        assert stepped["action_type"] == "policy"
        assert abs(stepped["action"][6] - 1.0) < 1e-6
        send_frame(sock, {"op": "operator", "key": "t"})
        recv_frame(sock)
        send_observed_step(sock, {"op": "step", "mode": "hold"})
        human, _ = recv_frame(sock)
        assert human["action_type"] == "human"
        send_frame(sock, {"op": "operator", "key": "s"})
        recv_frame(sock)
        send_frame(sock, {"op": "observe"})
        done, _ = recv_frame(sock)
        assert done["done"] is True and done["success"] is True and done["reward"] == 1.0
        send_frame(sock, {"op": "close"})
        recv_frame(sock)
        sock.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_no_startup_zero_command():
    text = (ROOT / "train_insert_real.py").read_text(encoding="utf-8")
    assert "example_action.squeeze().tolist()" not in text
    assert 'mode="hold"' in text
    assert 'mode="policy"' in text


def test_hold_pause_teach_and_label():
    port = 18197
    process = subprocess.Popen(
        [str(PYTHON), str(ROOT / "agx_robot.py"), "--dry-robot", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
    )
    try:
        sock = _connect(port)
        send_frame(sock, {"op": "reset"})
        recv_frame(sock)
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [0.2, -0.4, 0.1, 0.2, -1.5, 0.3, 1.0]})
        moved, _ = recv_frame(sock)
        assert moved["action_type"] == "policy"
        held_at = moved["action"][:6]
        started = time.perf_counter()
        send_observed_step(sock, {"op": "step", "mode": "hold", "action": [0, 0, 0, 0, 0, 0, 0]})
        held, _ = recv_frame(sock)
        assert held["action_type"] == "hold"
        assert np.allclose(held["action"][:6], held_at)
        send_frame(sock, {"op": "operator", "key": "g"})
        recv_frame(sock)
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [0.2, -0.4, 0.1, 0.2, -1.5, 0.3, 1.0]})
        paused, _ = recv_frame(sock)
        assert time.perf_counter() - started < 1.0
        assert paused["action_type"] == "hold"
        assert np.allclose(paused["action"][:6], held_at)
        send_frame(sock, {"op": "operator", "key": "g"})
        recv_frame(sock)
        send_frame(sock, {"op": "operator", "key": "t"})
        recv_frame(sock)
        send_frame(sock, {"op": "observe"})
        before, _ = recv_frame(sock)
        send_observed_step(sock, {"op": "step", "mode": "hold"})
        human, _ = recv_frame(sock)
        assert human["action_type"] == "human"
        assert human["action"][0] > before["state"][0] + np.deg2rad(0.2)
        send_frame(sock, {"op": "operator", "key": "t"})
        recv_frame(sock)
        send_frame(sock, {"op": "observe"})
        still_teaching, _ = recv_frame(sock)
        assert not still_teaching["motion_enabled"] and still_teaching["motion_epoch"] == before["motion_epoch"]
        send_frame(sock, {"op": "operator", "key": "g"})
        recv_frame(sock)
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [0.2, -0.4, 0.1, 0.2, -1.5, 0.3, 1.0]})
        blocked, _ = recv_frame(sock)
        assert blocked["action_type"] == "hold"
        assert np.allclose(blocked["action"][:6], human["action"][:6])
        send_observed_step(sock, {"op": "step", "mode": "hold"})
        recv_frame(sock)
        send_frame(sock, {"op": "observe"})
        armed, _ = recv_frame(sock)
        assert armed["motion_enabled"] is True and armed["done"] is False
        send_frame(sock, {"op": "operator", "key": "s"})
        recv_frame(sock)
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [1.0, -0.4, 0.1, 0.2, -1.5, 0.3, 1.0]})
        ended, _ = recv_frame(sock)
        assert ended["action_type"] == "hold"
        assert np.allclose(ended["action"][:6], human["action"][:6])
        send_frame(sock, {"op": "observe"})
        done, _ = recv_frame(sock)
        assert done["done"] is True and done["success"] is True
        send_frame(sock, {"op": "operator", "key": "f"})
        recv_frame(sock)
        send_frame(sock, {"op": "observe"})
        repeated, _ = recv_frame(sock)
        assert repeated["done"] and repeated["success"] and repeated["reward"] == 1
        send_frame(sock, {"op": "reset"})
        reset, _ = recv_frame(sock)
        assert not reset["done"] and not reset["success"] and reset["reward"] == 0
        send_frame(sock, {"op": "close"})
        recv_frame(sock)
        sock.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_zero_target_does_not_move():
    port = 18196
    process = subprocess.Popen(
        [str(PYTHON), str(ROOT / "agx_robot.py"), "--dry-robot", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
    )
    try:
        sock = _connect(port)
        send_frame(sock, {"op": "reset"})
        first, _ = recv_frame(sock)
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [0, 0, 0, 0, 0, 0, -1]})
        refused, _ = recv_frame(sock)
        assert refused["action_type"] == "hold"
        assert np.allclose(refused["action"][:6], first["state"][:6])
        send_frame(sock, {"op": "observe"})
        failed, _ = recv_frame(sock)
        assert failed["done"] is True and failed["success"] is False and failed["device_fault"] is True
        send_frame(sock, {"op": "close"})
        recv_frame(sock)
        sock.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_four_class_windows_and_wrap():
    capacity = 20
    n_step = 4
    dones = np.zeros(capacity, dtype=bool)
    is_expert = np.zeros(capacity, dtype=bool)
    is_hil = np.zeros(capacity, dtype=bool)
    is_success = np.zeros(capacity, dtype=bool)
    # Chronological order with insert_index 5: 5..19, 0..4.
    # Five expert steps, five failed, five successful, five human. Each can hold a 4-step window.
    is_expert[5:10] = True
    dones[9] = True
    dones[14] = True
    is_success[15:20] = True
    dones[19] = True
    is_hil[0:5] = True
    dones[4] = True
    pools = valid_window_starts(dones, is_expert, is_hil, is_success, capacity, capacity, 5, n_step)
    assert CLASS_ORDER == ("expert", "failure", "success", "human")
    assert pools["expert"] and pools["failure"] and pools["success"] and pools["human"]
    assert set(pools["expert"]).isdisjoint(pools["failure"])
    assert set(pools["failure"]).isdisjoint(pools["success"])
    assert set(pools["success"]).isdisjoint(pools["human"])
    assert 3 not in [start for starts in pools.values() for start in starts]
    drawn, stats = draw_stratified(pools, per_class=2, repeats=3, rng=np.random.default_rng(0))
    assert drawn.shape == (3 * 8,)
    for block, stat in zip(np.split(drawn, 3), stats):
        assert block.shape == (8,)
        for name, ratio in zip(CLASS_ORDER, (block[:2], block[2:4], block[4:6], block[6:8])):
            assert set(ratio.tolist()).issubset(set(pools[name]))
            assert stat[name]["resample_ratio"] == 2 / len(pools[name])
    # After the ring wraps, overwritten expert rows leave that class.
    is_expert[:8] = False
    wrapped = valid_window_starts(dones, is_expert, is_hil, is_success, capacity, capacity, 8, n_step)
    assert wrapped["expert"] == [] or all(start >= 8 for start in wrapped["expert"])


def test_next_state_and_segment_boundary():
    dones = np.zeros(6, dtype=bool)
    expert = np.ones(6, dtype=bool)
    hil = np.zeros(6, dtype=bool)
    success = np.ones(6, dtype=bool)
    empty = valid_window_starts(dones, expert, hil, success, 4, 8, 0, 4)
    assert all(len(empty[name]) == 0 for name in CLASS_ORDER)
    dones[4] = True
    segment = np.zeros(6, dtype=np.int32)
    one = valid_window_starts(dones, expert, hil, success, 5, 8, 0, 4, segment)
    assert one["expert"] == [0]
    segment[3] = 1
    split = valid_window_starts(dones, expert, hil, success, 5, 8, 0, 4, segment)
    assert split["expert"] == []
    segment[:] = 0
    segment[4] = 1
    dones[:] = False
    crossed = valid_window_starts(dones, expert, hil, success, 6, 8, 0, 4, segment)
    assert crossed["expert"] == []
    dones[3] = True
    terminal = valid_window_starts(dones, expert, hil, success, 6, 8, 0, 4, segment)
    assert terminal["expert"] == [0]


def test_continuity_reaches_every_sampler_rule():
    dones = np.zeros(8, dtype=bool)
    segments = np.zeros(8, dtype=np.int32)
    segments[4:] = 1
    actions = np.zeros((8, 4, 2), dtype=np.float32)
    for row in range(8):
        actions[row, :, 0] = row
    # Prefix 0..3 is one segment. The stored tail repeats the last in-segment action.
    actions[0, 3, 0] = 3
    actions[0, :3, 0] = [0, 1, 2]
    critic = continuous_starts(dones, segments, actions, 8, 8, 0, 4, need_next=True)
    assert 0 not in critic.tolist()
    segments[:] = 0
    dones[3] = True
    critic = continuous_starts(dones, segments, actions, 8, 8, 0, 4, need_next=True)
    assert critic.tolist() == [0]
    segments[:] = 0
    segments[3:] = 1
    dones[:] = False
    actions[0, :] = 0
    actions[0, 0, 0] = 0
    actions[0, 1, 0] = 1
    actions[0, 2, 0] = 2
    actions[0, 3, 0] = 2
    assert 0 in continuous_starts(dones, segments, actions, 8, 8, 0, 4, need_next=False).tolist()
    actions[0, 3, 0] = 9
    assert 0 not in continuous_starts(dones, segments, actions, 8, 8, 0, 4, need_next=False).tolist()
    baseline = np.zeros(7)
    assert hold_splits_segment(baseline, baseline, False) is False
    moved = baseline.copy()
    moved[0] = np.deg2rad(2.0)
    assert hold_splits_segment(moved, baseline, False) is True
    assert hold_splits_segment(baseline, baseline, True) is True
    assert hold_splits_segment(moved, None, False) is False


def test_stop_and_gripper_must_be_accepted():
    from agx_robot import RobotCore

    class Link:
        def __init__(self, stop_reply, gripper_reply):
            self.stop_reply = stop_reply
            self.gripper_reply = gripper_reply
            self.sent = []
            self.gripper_payloads = []

        def rpc(self, payload, timeout_s=1.0):
            if payload["command"] == "set_arm_slow_stop":
                if isinstance(self.stop_reply, Exception):
                    raise self.stop_reply
                return self.stop_reply
            raise AssertionError("gripper commands are send-only")

        def send_only(self, payload):
            if self.gripper_reply == "fail":
                raise TimeoutError("not sent")
            self.gripper_payloads.append(dict(payload))

        def send_stream(self, payload, timeout_s=0.05):
            self.sent.append(payload)

    refused = RobotCore(dry=False)
    refused.link = Link({"command": "set_arm_slow_stop", "arm_slow_stop": False}, {})
    refused.learner_released = False
    with np.testing.assert_raises_regex(RuntimeError, "controller stop unconfirmed"):
        refused._prepare_controller_unlocked()
    assert refused.stop_confirmed is False and refused.learner_released is False
    try:
        refused.release_learner()
        raise AssertionError("release enabled motion without a confirmed stop")
    except RuntimeError:
        pass

    gripper = RobotCore(dry=False)
    gripper.link = Link(None, None)
    gripper._measured_deg_unlocked = lambda: gripper._q_deg.copy()
    gripper._send_joints_unlocked = Mock()
    policy_action = [0.2, -0.2, 0.1, 0.0, -1.0, 0.2, 1.0]
    assert gripper._execute_policy_unlocked(policy_action)[6] == 1.0
    assert gripper.gripper == 1.0 and gripper.gripper_confirmed is False
    assert gripper.link.gripper_payloads[-1] == {
        "command": "set_gripper_pick_on", "speed": 500, "force": 500, "block": False,
    }
    assert gripper._set_gripper_unlocked(1.0) is True
    assert len(gripper.link.gripper_payloads) == 1
    policy_action[6] = -1.0
    gripper.grip.last_send_at -= .2  # Next PICO slot.
    assert gripper._execute_policy_unlocked(policy_action)[6] == -1.0
    assert gripper.gripper == -1.0
    assert gripper.link.gripper_payloads[-1] == {
        "command": "set_gripper_position", "position": 1000, "block": False,
    }
    gripper.grip.last_send_at -= .2
    gripper.link.gripper_reply = "fail"
    gripper._send_joints_unlocked.reset_mock()
    policy_action[6] = 1.0
    assert gripper._execute_policy_unlocked(policy_action) is None
    gripper._send_joints_unlocked.assert_not_called()


def test_faults_are_not_task_failures_and_keys_survive():
    from agx_robot import RobotCore, _handle_operator_key
    sink, processor, stats = Mock(), Mock(), Mock()
    sink._transitions = [object()]
    metrics = {}
    commit_episode(sink, processor, threading.Lock(), stats, object(), metrics, success=False, device_fault=True)
    assert metrics == {"hardware/aborted_episode": 1} and sink._transitions == []
    stats.on_episode_done.assert_not_called()
    processor.on_episode_done.assert_not_called()
    sink.flush_transitions.assert_not_called()
    commit_episode(sink, processor, threading.Lock(), stats, Mock(ep_len=0), metrics, success=True, device_fault=False)
    processor.on_episode_done.assert_not_called()
    stats.on_episode_done.assert_called_once()

    robot = RobotCore(dry=True)
    with robot.command_lock:
        robot._fault_unlocked("link lost")
    assert robot.latch is None
    header, _ = robot.observe()
    assert header["device_fault"] is True and header["done"] is True and header["success"] is False

    class Boom(RobotCore):
        def _enter_drag(self):
            raise RuntimeError("drag teach failed")

    boom = Boom(dry=True)
    _handle_operator_key(boom, "t")
    _handle_operator_key(boom, "g")
    assert boom.fault and boom.latch is None and boom.episode_closed

    class Link:
        def __init__(self):
            self.stops = 0

        def rpc(self, payload, timeout_s=1.0):
            if payload["command"] == "set_arm_slow_stop":
                self.stops += 1
                return {"command": "set_arm_slow_stop", "arm_slow_stop": True}
            return {"command": payload["command"]}

    arm = RobotCore(dry=False)
    arm.link = Link()
    arm._measured_deg_unlocked = lambda: arm._q_deg.copy()
    arm.episode_closed = True
    arm.stop_requested = True
    arm.stop_confirmed = False
    arm.revoke("again")
    assert arm.stop_confirmed is True and arm.link.stops == 1


def test_learner_wait_is_not_a_disconnect():
    port = 18193
    env = os.environ.copy()
    env["INSERT_LINK_TIMEOUT_S"] = "1"
    env["INSERT_HOLD_FOR_LEARNER"] = "1"
    process = subprocess.Popen(
        [str(PYTHON), str(ROOT / "agx_robot.py"), "--dry-robot", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
    )
    try:
        sock = _connect(port)
        send_frame(sock, {"op": "reset"})
        waiting, _ = recv_frame(sock)
        assert waiting["motion_enabled"] is False and waiting["learner_released"] is False
        time.sleep(2.5)
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [0.2, -0.2, 0.1, 0.0, -1.0, 0.2, 1.0]})
        held, _ = recv_frame(sock)
        assert held["action_type"] == "hold"
        send_frame(sock, {"op": "status"})
        status, _ = recv_frame(sock)
        assert status["episode_closed"] is False and status["learner_released"] is False and status["stop_confirmed"] is True
        send_frame(sock, {"op": "release"})
        released, _ = recv_frame(sock)
        assert released["motion_enabled"] is True and released["learner_released"] is True
        sock.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_idle_link_revokes_motion():
    port = 18194
    env = os.environ.copy()
    env["INSERT_LINK_TIMEOUT_S"] = "1"
    process = subprocess.Popen(
        [str(PYTHON), str(ROOT / "agx_robot.py"), "--dry-robot", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
    )
    try:
        sock = _connect(port)
        send_frame(sock, {"op": "reset"})
        recv_frame(sock)
        send_frame(sock, {"op": "operator", "key": "t"})
        recv_frame(sock)
        time.sleep(2.5)
        sock.close()
        sock = _connect(port)
        send_frame(sock, {"op": "status"})
        status, _ = recv_frame(sock)
        assert status["drag"] is False and status["episode_closed"] is True and status["stop_requested"] is True
        sock.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_gripper_timeout_does_not_change_state():
    from agx_robot import RobotCore

    class Link:
        def __init__(self):
            self.calls = 0

        def send_only(self, payload):
            self.calls += 1
            raise TimeoutError("not sent")

    robot = RobotCore(dry=False)
    robot.link = Link()
    assert robot._set_gripper_unlocked(1.0) is False
    assert robot.gripper == -1.0 and robot.gripper_confirmed is False
    assert robot._set_gripper_unlocked(1.0) is False
    assert robot.link.calls == 2


def test_label_exits_drag_and_disconnect_revokes():
    port = 18195
    env = os.environ.copy()
    process = subprocess.Popen(
        [str(PYTHON), str(ROOT / "agx_robot.py"), "--dry-robot", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
    )
    try:
        sock = _connect(port)
        send_frame(sock, {"op": "reset"})
        recv_frame(sock)
        send_frame(sock, {"op": "operator", "key": "t"})
        recv_frame(sock)
        send_frame(sock, {"op": "operator", "key": "s"})
        recv_frame(sock)
        send_frame(sock, {"op": "status"})
        status, _ = recv_frame(sock)
        assert status["drag"] is False and status["stop_requested"] is True and status["episode_closed"] is True
        send_observed_step(sock, {"op": "step", "mode": "policy", "action": [0.2, -0.2, 0.1, 0.0, -1.0, 0.2, 1.0]})
        stepped, _ = recv_frame(sock)
        assert stepped["action_type"] == "hold"
        sock.close()
        sock = _connect(port)
        send_frame(sock, {"op": "reset"})
        recv_frame(sock)
        send_frame(sock, {"op": "operator", "key": "t"})
        recv_frame(sock)
        sock.close()
        time.sleep(0.3)
        sock = _connect(port)
        send_frame(sock, {"op": "status"})
        revoked, _ = recv_frame(sock)
        assert revoked["drag"] is False and revoked["episode_closed"] is True
        sock.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


def _connect(port):
    deadline = time.time() + 10
    last = None
    while time.time() < deadline:
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=1)
            sock.settimeout(10)
            return sock
        except OSError as exc:
            last = exc
            time.sleep(0.1)
    raise RuntimeError(f"dry robot did not listen: {last}")


def test_d435i_anchor_pairs_only_preceding_samples():
    from agx_robot import RobotCore, _Camera

    now = time.time_ns()
    ms = 1_000_000
    def camera(samples):
        cam = _Camera.__new__(_Camera)
        cam.pipe = Mock()
        cam.pipe.wait_for_frames.side_effect = RuntimeError("simulated camera timeout")
        cam.frames = deque((now + offset * ms, np.full((480, 640, 3), pixel, dtype=np.uint8))
                           for offset, pixel in samples)
        return cam

    robot = RobotCore(dry=False)
    robot.cameras = {"image": camera([(-75, 1), (-50, 2)]), "wrist": camera([(-55, 3), (-40, 4)])}
    robot.joint_history.append((now - 60 * ms, np.full(6, -30.0)))
    robot.gripper_history.extend([(now - 70 * ms, -1.0), (now - 40 * ms, 1.0)])
    with patch.object(robot, "_measured_deg_unlocked"), patch("agx_robot.time.time_ns", return_value=now):
        header, payload = robot.observe()
        image, wrist = unpack_images(payload)
        assert (image[112,112,0], wrist[112,112,0]) == (2, 3)
        assert header["wrist_ns"] <= header["image_ns"] and header["feedback_ns"] <= header["image_ns"]
        np.testing.assert_allclose(header["state"], [*np.deg2rad([-30.0]*6), -1])
        robot.cameras["wrist"] = camera([])
        held, _ = robot.observe()
        assert held["paused"] and not held["device_fault"] and not held["done"] and not held["motion_enabled"]
        assert "D405" in held["observation_issue"]["detail"]


if __name__ == "__main__":
    test_d435i_anchor_pairs_only_preceding_samples()
    test_joint_frame_matches_dataset()
    test_pad_and_images()
    test_one_episode()
    test_dry_robot_roundtrip()
    test_no_startup_zero_command()
    test_hold_pause_teach_and_label()
    test_zero_target_does_not_move()
    test_four_class_windows_and_wrap()
    test_next_state_and_segment_boundary()
    test_gripper_timeout_does_not_change_state()
    test_label_exits_drag_and_disconnect_revokes()
    test_continuity_reaches_every_sampler_rule()
    test_stop_and_gripper_must_be_accepted()
    test_faults_are_not_task_failures_and_keys_survive()
    test_learner_wait_is_not_a_disconnect()
    test_idle_link_revokes_motion()
    print("insert online checks passed")
