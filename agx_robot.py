"""AGX side of Insert online interaction.

Captures D435i + D405, reads RM65 joints, and streams a clipped joint target.
Drag-teach, pause and episode labels never send a joint-zero target.
The one-click session keeps its pending outcome in AGX shared memory.
"""
from __future__ import annotations

import argparse
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pico_gripper import PicoGripper
from scripts.insert_control_log import note, start_log
from scripts.insert_startup_home import HOME_TOLERANCE_DEG, TARGET_CONTROLLER_DEG

from protocol import (
    AGX_PORT,
    CONTROL_HZ,
    CONTROL_HOLD,
    CONTROL_HUMAN,
    CONTROL_POLICY,
    IMAGE_SIZE,
    MAX_JOINT_STEP_DEG,
    PROMPT,
    clip_joint_command,
    gripper_intent,
    joints_inside_limits,
    pack_images,
    pad_square,
    radians_from_degrees,
    recv_frame,
    send_frame,
    tcp_nodelay,
)

VDO_ROOT = Path("/home/agx/SDG-VLA-RM65/vdo-rm65b")
DEPS_ROOT = Path("/home/agx/SDG-VLA-RM65/deps")
DEFAULT_ADDR = "192.168.1.18:8080"
LOOPBACK = {"127.0.0.1", "::1"}
LINK_TIMEOUT_S = float(os.environ.get("INSERT_LINK_TIMEOUT_S", "30"))
MAX_SENSOR_AGE_NS = 300_000_000
HOLD_POSITION_TOLERANCE_DEG = 0.05
HOLD_WINDOW_SPAN_DEG = 0.01


class RolloutDisconnected(ConnectionError):
    pass


class ObservationUnavailable(RuntimeError):
    """A camera or time-alignment problem, separate from controller errors."""


def _at_or_before(history, anchor_ns, source):
    for timestamp, value in reversed(history):
        if timestamp <= anchor_ns:
            return timestamp, value
    raise ObservationUnavailable(f"{source}: no sample at or before D435i image_ns={anchor_ns}")


def _controller_reply(link, payload, *, timeout_s):
    """Send once, then read through interleaved controller notifications."""
    command = payload["command"]
    key, value = (("state", "arm_current_trajectory") if command == "get_arm_current_trajectory"
                  else ("command", command))
    deadline = time.monotonic() + timeout_s
    reply = link.rpc(payload, timeout_s=timeout_s)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"missing {command} reply")
        if (not isinstance(reply, dict) or reply.get("arm_err") or reply.get("sys_err")
                or reply.get("status") in (False, "false", "error")):
            raise RuntimeError(f"controller error while waiting for {command}: {reply}")
        if reply.get(key) == value:
            return reply
        # Never resend motion commands on timeout or accept an idle report
        # as an acknowledgement of entering/leaving drag mode.
        reply = link.recv_json(timeout_s=remaining)


def _hold_acknowledged(link, reply, deadline):
    # The controller may interleave CANFD feedback or an untagged receive
    # indication before the identifiable movej / trajectory reply.
    while isinstance(reply, dict) and time.monotonic() <= deadline:
        if (reply.get("status") in (False, "false", "error")
                or reply.get("arm_err") or reply.get("sys_err")
                or any(reply.get(k) is False for k in ("receive_state", "movej", "state", "trajectory_state"))):
            return False
        if reply.get("command") == "movej" or ("command" not in reply and "movej" in reply):
            return any(reply.get(k) is True for k in ("receive_state", "movej", "state"))
        if reply.get("state") == "current_trajectory_state" and reply.get("device", 0) == 0:
            return reply.get("trajectory_state") is True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        reply = link.recv_json(timeout_s=remaining)
    return False


def _send_gripper_command(link, payload):
    """Send a gripper command. Socket success does not verify the grasp."""
    if payload.get("command") not in {"set_gripper_pick_on", "set_gripper_position"}:
        raise ValueError("expected an Insert gripper command")
    link.send_only(payload)


class RobotCore:
    def __init__(self, dry):
        self.dry = dry
        # One owner for controller RPCs and for the decision to send a motion.
        self.command_lock = threading.Lock()
        self.mode_changed = threading.Condition(self.command_lock)
        self.clutch = bool(dry)
        self.paused = False
        self.motion_epoch = 0
        self.recorded_steps = 0
        self.controller_addr = None
        self.next_probe = 0.0
        self.drag = False
        self._teach_ended = threading.Event()
        self.grip = PicoGripper()
        self.replan_hold = False
        self.waiting_reset = False
        # A launch gets one initial scene confirmation. Controller recovery,
        # episode resets and SSH reattachment must never re-arm that key.
        self.initial_scene_pending = True
        self.ready = False
        self.latch = None
        self.labeled_episode_reset = threading.Event()
        self.quitting_after_label = False
        self.closing = False
        self.episode_closed = False
        self.fault = None
        self.gripper = -1.0
        self.stop_requested = False
        self.stop_confirmed = True
        self.held_degrees = None
        self._pause_window = None  # (link, motion epoch, verified feedback samples)
        self.home_hold_pending = False
        # None: no outstanding command; False: sent without a matching ACK;
        # True: ACK received, still waiting for fresh, settled joint feedback.
        self.slow_stop_acknowledged = None
        self.scene_ready = False
        self.scene_adjusted = False
        # Real episodes stay disabled until the learner finishes its update.
        self.learner_released = True
        self.require_learner_release = (not dry) or os.environ.get("INSERT_HOLD_FOR_LEARNER") == "1"
        self.last_rx = time.monotonic()
        self.link = None
        self.cameras = None
        self.joint_history = deque(maxlen=64)
        self.gripper_history = deque(maxlen=64)
        self.last_observation = None
        self.observation_issue = None
        self.outcome_marker = None
        self._q_deg = np.array([-6.41, -29.90, -31.74, 0.83, -96.71, -4.74], dtype=np.float64)

    def start(self, addr, *, reattach=False):
        self.episode_closed = True
        self.stop_confirmed = self.dry
        if reattach:
            self.initial_scene_pending = False
        session_id = os.environ.get("INSERT_SESSION_ID")
        if session_id:
            self.restore_outcome(Path("/dev/shm") / ("insert-outcome-" + uuid.UUID(session_id).hex))
        if self.dry:
            print("[agx] dry robot: no controller and no cameras", flush=True)
            return
        if str(VDO_ROOT) not in sys.path:
            sys.path.insert(0, str(VDO_ROOT))
        if DEPS_ROOT.is_dir() and str(DEPS_ROOT) not in sys.path:
            sys.path.insert(0, str(DEPS_ROOT))
        from real.json_link import parse_real_addr
        self.controller_addr = parse_real_addr(addr)
        self.cameras = {"image": _Camera("D435I"), "wrist": _Camera("D405")}
        if reattach:
            print("[agx] reconnected | 保持停机，仅处理未完成的记录。", flush=True)
            return
        # Isolate the PICO SDK, signal handlers and independent guard from
        # the rollout process. Its listening banner comes after confirmed hold.
        worker = Path(__file__).resolve().parent / "scripts/insert_startup_home.py"
        child = subprocess.Popen([sys.executable, "-u", str(worker), addr])
        try:
            status = child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
                child.wait()
            raise
        if status:
            raise RuntimeError(f"Insert startup return failed (exit {status}); rollout disabled")
        self.home_hold_pending = True

    def restore_outcome(self, marker):
        self.outcome_marker = marker
        for key in ("f", "s"):
            if marker.with_suffix("." + key).is_file():
                self.initial_scene_pending = False
                self.latch = key
                self.episode_closed = True
                self.clutch = self.stop_confirmed = self.learner_released = False
                break

    def _connect_controller(self):
        from insert_controller_link import InsertControllerLink
        link = InsertControllerLink.connect(*self.controller_addr, timeout_s=1.0)
        link.gripper_listener = self._receive_gripper
        return link

    def _receive_gripper(self, message):
        self.grip.receive(message)
        if self.drag and not self.paused and self.grip.opening() is not None:
            self.grip.entry_basis = self.grip.toggle_basis(self.gripper)[0]

    def _advance_epoch_unlocked(self):
        self.motion_epoch += 1
        self.mode_changed.notify_all()

    def wait_for_mode_change(self, epoch):
        # Return immediately on an operator event. The timeout only keeps
        # stationary feedback and reconnect checks running during a long pause.
        with self.mode_changed:
            self.mode_changed.wait_for(
                lambda: not self.paused or self.motion_epoch != epoch or self.closing
                        or self.episode_closed or self.fault is not None, timeout=0.25)

    def _disconnect_unlocked(self):
        # Retain a verified hold only as a readback reference. Every policy
        # send and drag start invalidates it before the controller can move.
        self.clutch = False
        self.ready = False
        self.stop_confirmed = False
        self.grip = PicoGripper()
        if self.link is not None:
            self.link.close()
            self.link = None

    def _prepare_controller_unlocked(self):
        if self.closing:
            raise RolloutDisconnected("robot endpoint is closing")
        if not self.dry and self.link is None:
            self.link = self._connect_controller()
        if self.home_hold_pending:
            self.stop_confirmed = False
            self.held_degrees = self._verify_hold_unlocked(TARGET_CONTROLLER_DEG, tolerance=HOME_TOLERANCE_DEG)
            self.home_hold_pending = False
            self.stop_confirmed = True
            return
        if self.held_degrees is not None and not self.drag:
            self.stop_confirmed = False
            self.held_degrees = self._verify_operator_hold_unlocked(self.held_degrees)
            self.stop_confirmed = True
            return
        if self.slow_stop_acknowledged is False:
            # The stop may have executed before the reply was lost. Query
            # the planner on the recovered link instead of repeating it.
            target = self._idle_joints_unlocked()
            self._stop_drag_unlocked(required=True)
            measured = self._verify_operator_hold_unlocked(target)
            self.drag = False
            self.held_degrees = measured
            self.slow_stop_acknowledged = None
            self.stop_confirmed = True
            return
        if not self._confirm_slow_stop_unlocked():
            raise RuntimeError("controller stop unconfirmed")
        self._stop_drag_unlocked(required=self.drag)
        self.drag = False
        self._measured_deg_unlocked()

    def close(self):
        with self.command_lock:
            if self.closing:
                return
            self.closing = True
            self.mode_changed.notify_all()
            self.grip.cancel()
            self.waiting_reset = False
            if not (self.episode_closed and self.stop_confirmed and not self.drag):
                self._fault_unlocked("robot closed", hold_position=self.fault is None and self.slow_stop_acknowledged is None)
        if self.cameras:
            for camera in self.cameras.values():
                camera.close()
        with self.command_lock:
            if self.link is not None:
                self.link.close()
                self.link = None

    def on_key(self, key):
        if key in ("o", "O"):
            with self.command_lock:
                if self.episode_closed or self.closing or self.waiting_reset:
                    note("[agx] O 未执行，当前没有进行中的回合。")
                    return
                if not self.drag or self.paused or not self.stop_confirmed or self.fault:
                    note(f"[agx] O 未执行，示教未就绪。drag={self.drag} paused={self.paused} "
                         f"stop_confirmed={self.stop_confirmed} fault={self.fault}")
                    return
                current, source = self.grip.toggle_basis(self.gripper)
                intent = -current
                pending = self.grip.target is not None
                sequence = self.grip.sequence
                note(f"[agx] O: {source}={current:+.0f} requested={intent:+.0f}")
                if not self._set_manual_gripper_unlocked(intent, force_send=not pending):
                    self._fault_unlocked("teach gripper command was not sent")
                elif self.grip.target is not None:
                    note(f"[agx] O: queued={self.grip.target:+.0f}, waiting for gripper slot")
                elif pending and self.grip.sequence == sequence:
                    note(f"[agx] O: previous queued change canceled, keeping {intent:+.0f}")
            return
        key = key.strip().lower()[:1]
        # A key received while the paused heartbeat is still verifying the
        # stop must not wait on command_lock and then authorize motion.
        if key in {"g", "t"} and self.paused and not self.stop_confirmed:
            print("[agx] 本回合仍暂停，停稳确认前的操作不排队。", flush=True)
            return
        if key == "t":
            self._enter_drag()
            return
        if key == "a":
            with self.command_lock:
                self.scene_adjusted = True
            print("[agx] scene marked adjusted", flush=True)
            return
        if key == "c":
            with self.command_lock:
                if not self.drag:
                    self._set_manual_gripper_unlocked(1.0)
            return
        with self.command_lock:
            if key == "r" and self.initial_scene_pending and self.waiting_reset and not self.ready:
                self.initial_scene_pending = False
                self.mode_changed.notify_all()
                if not self.stop_confirmed:
                    print("[agx] reset refused; stop was not confirmed", flush=True)
                    return
                try:
                    self._accept_scene_unlocked()
                except (OSError, ValueError, RuntimeError) as exc:
                    self._disconnect_unlocked()
                    self.fault = f"initial scene rejected: {exc}"
                    print(f"[agx] {self.fault}", flush=True)
                    return
                print("[agx] scene accepted; policy stays disabled until the learner finishes", flush=True)
            elif key == "g" and not self.episode_closed and (self.learner_released or self.scene_ready):
                if self.drag and not self.paused and self.stop_confirmed and self.fault is None:
                    self._finish_drag_unlocked()
                elif not self.paused:
                    self._pause_unlocked()
                elif self.paused and self.stop_confirmed and self.fault is None:
                    try:
                        self._measured_deg_unlocked()
                    except (OSError, ValueError, RuntimeError) as exc:
                        self._disconnect_unlocked()
                        print(f"[agx] still paused; feedback unavailable: {exc}", flush=True)
                        return
                    self.paused = False
                    self._advance_epoch_unlocked()
                    self.clutch = True
                    note("[agx] clutch ON")
                else:
                    print("[agx] pause stays on; stop was not confirmed", flush=True)
            elif key in {"s", "f"} and not self.episode_closed and (self.learner_released or self.scene_ready):
                self._end_episode_unlocked(key)

    def _pause_unlocked(self):
        self._teach_ended.set()
        note(f"[agx] pause drag={self.drag} epoch={self.motion_epoch}", echo=False)
        self.grip.cancel()
        self.paused = True
        self.clutch = self.replan_hold = False
        self._advance_epoch_unlocked()
        if self.drag:
            try:
                self._stop_drag_unlocked(required=True)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"[agx] paused; drag exit needs controller confirmation: {exc}", flush=True)
                self._confirm_slow_stop_unlocked()
                self._disconnect_unlocked()
                return
            self.drag = False
        if not self._hold_current_pose_unlocked():
            self._disconnect_unlocked()
            print("[agx] paused; controller stop unconfirmed, waiting for reconnect", flush=True)
        else:
            note("[agx] clutch OFF")

    def _accept_scene_unlocked(self):
        self._measured_deg_unlocked()
        if not self._set_gripper_unlocked(-1.0, force_send=True):
            raise RuntimeError("gripper open command was not sent")
        self.initial_scene_pending = False
        self.scene_ready = self.ready = True
        self.episode_closed = False
        self.fault = None
        self.learner_released = self.dry and not self.require_learner_release
        self.clutch = self.learner_released

    def reset(self, check_peer=lambda: None):
        with self.command_lock:
            self.grip.cancel()
            if self.closing:
                raise RolloutDisconnected("robot endpoint is closing")
            if not self.dry and not self.initial_scene_pending:
                self.clutch = self.learner_released = False
                self.waiting_reset = False
                print("[agx] 本次启动已使用，保持停机。", flush=True)
                return dict(status="no_observation", device_fault=True, done=True,
                            motion_enabled=False, message="physical session already used"), b""
            self.recorded_steps = 0
            self._advance_epoch_unlocked()
            self.paused = False
            self.replan_hold = False
            if self.outcome_marker is not None and self.latch in {"f", "s"}:
                self.outcome_marker.with_suffix("." + self.latch).unlink(missing_ok=True)
            self.latch = None
            self.labeled_episode_reset.set()
            if self.quitting_after_label:
                raise RolloutDisconnected("labeled episode saved; operator requested exit")
            self.observation_issue = None
            self.last_observation = None
            self.fault = None
            self.episode_closed = True
            self.ready = False
            self.scene_ready = False
            self.scene_adjusted = False
            self.learner_released = False
            self.waiting_reset = False
            self.clutch = False
        last_error = None
        while True:
            check_peer()
            try:
                with self.command_lock:
                    self._prepare_controller_unlocked()
                    self.waiting_reset = True
                    if self.dry:
                        self._accept_scene_unlocked()
                    else:
                        print("[agx] waiting for r | 控制器已确认停止。摆好后按 r，夹爪将张开，策略等学习者放行。", flush=True)
                while not self.ready:
                    check_peer()
                    if self.closing:
                        raise RolloutDisconnected("robot endpoint is closing")
                    if not self.stop_confirmed:
                        raise RuntimeError("controller stop must be confirmed again")
                    with self.mode_changed:
                        self.mode_changed.wait_for(
                            lambda: self.ready or self.closing or not self.stop_confirmed, timeout=0.05)
                check_peer()
                with self.command_lock:
                    self.waiting_reset = False
                header, payload = self._initial_observation(check_peer)
                if header["device_fault"]:
                    raise RuntimeError(self.fault or "reset observation unavailable")
                return header, payload
            except RolloutDisconnected:
                raise
            except (OSError, RuntimeError, ValueError) as exc:
                with self.command_lock:
                    self.ready = False
                    self.waiting_reset = self.scene_ready = self.learner_released = False
                    self.episode_closed = True
                    if not self.dry and not self.initial_scene_pending:
                        self.clutch = False
                        self.fault = self.fault or str(exc)
                        print(f"[agx] 启动中止，未放行模型。{self.fault}", flush=True)
                        return dict(status="no_observation", device_fault=True, done=True,
                                    motion_enabled=False, message=self.fault), b""
                    if self.controller_addr is None:
                        raise
                    self._disconnect_unlocked()
                if str(exc) != last_error:
                    print(f"[agx] reset held; waiting for controller: {exc}", flush=True)
                    last_error = str(exc)
                time.sleep(1)

    def _initial_observation(self, check_peer):
        # A camera may produce a stale/future frame just after startup.
        # Only repeat acquisition, never replay the accepted scene or open.
        deadline = time.monotonic() + 1.0
        while True:
            check_peer()
            if self.closing:
                raise RolloutDisconnected("robot endpoint is closing")
            try:
                return self.observe()
            except ObservationUnavailable:
                if (self.episode_closed or self.paused or self.learner_released
                        or not self.scene_ready or time.monotonic() >= deadline):
                    raise

    def _terminal_without_observation_unlocked(self):
        return dict(status="no_observation", device_fault=self.latch is None, done=True,
                    success=self.latch == "s", mask=0.0, reward=float(self.latch == "s"),
                    motion_enabled=False, scene_adjusted=False, paused=False,
                    observation_issue=self.observation_issue, motion_epoch=self.motion_epoch), b""

    def observe(self):
        with self.command_lock:
            epoch = self.motion_epoch
            if self.episode_closed and self.last_observation is None and (self.fault or self.latch):
                return self._terminal_without_observation_unlocked()
            # Terminal metadata and paused heartbeats never become transitions.
            cached = self.last_observation if self.episode_closed or self.paused else None
            if self.paused and not self.dry:
                if self.link is not None:
                    try:
                        if self.stop_confirmed:
                            self._measured_deg_unlocked()
                        elif self.slow_stop_acknowledged is True and self._confirm_slow_stop_unlocked():
                            print("[agx] 已重新确认停稳，仍在本回合暂停。按 t 示教或按 g 恢复模型。", flush=True)
                        else:
                            self._disconnect_unlocked()
                            self.next_probe = time.monotonic() + 1
                    except (OSError, ValueError, RuntimeError) as exc:
                        print(f"[agx] paused; controller feedback unavailable: {exc}", flush=True)
                        self._disconnect_unlocked()
                elif time.monotonic() >= self.next_probe:
                    try:
                        self._prepare_controller_unlocked()
                        print("[agx] 已重新确认停稳，仍在本回合暂停。按 t 示教或按 g 恢复模型。", flush=True)
                    except (OSError, ValueError, RuntimeError):
                        self._disconnect_unlocked()
                        self.next_probe = time.monotonic() + 1
        try:
            if cached is not None:
                state, timestamps, payload = cached
            else:
                if self.dry:
                    image, wrist = self._images()
                    state = self._state()
                    stamp = time.time_ns()
                    timestamps = dict(image_ns=stamp, wrist_ns=stamp, feedback_ns=stamp)
                else:
                    image, wrist, state, timestamps = self._aligned_observation()
                payload = pack_images(image, wrist)
                with self.command_lock:
                    if epoch == self.motion_epoch:
                        self.last_observation = state, timestamps, payload
        except (RuntimeError, ValueError, OSError) as exc:
            with self.command_lock:
                if isinstance(exc, ObservationUnavailable):
                    self.observation_issue = dict(time_ns=time.time_ns(), detail=str(exc),
                                                  observation_epoch=epoch, control_epoch=self.motion_epoch)
                    note(f"[agx] observation unavailable: {self.observation_issue}")
                if self.paused or self.episode_closed or epoch != self.motion_epoch:
                    pass  # An in-flight read cannot close or re-arm a later control mode.
                elif (isinstance(exc, ObservationUnavailable) and self.scene_ready
                      and not self.learner_released and self.last_observation is None):
                    raise
                elif isinstance(exc, ObservationUnavailable) and self.learner_released and self.last_observation is not None:
                    self._pause_unlocked()
                else:
                    self._fault_unlocked(f"observation unavailable: {exc}")
                cached = self.last_observation
                if cached is None:
                    if self.episode_closed and (self.fault or self.latch):
                        return self._terminal_without_observation_unlocked()
                    raise
                state, timestamps, payload = cached
        with self.command_lock:
            labeled = self.latch in {"s", "f"}
            device_fault = self.fault is not None and not labeled
            success = self.latch == "s"
            done = labeled or device_fault
            obsolete = epoch != self.motion_epoch or cached is not None
            motion_enabled = not obsolete and self._motion_enabled_unlocked()
            paused = not done and (self.paused or obsolete)
            observation_issue = self.observation_issue
            scene_adjusted = self.scene_adjusted
            stop_confirmed = self.stop_confirmed
            learner_released = self.learner_released
        reward = 1.0 if success else 0.0
        mask = 0.0 if done else 1.0
        header = dict(
            status="success",
            prompt=PROMPT,
            state=state.tolist(),
            done=done,
            success=success,
            reward=reward,
            mask=mask,
            motion_enabled=motion_enabled,
            scene_adjusted=scene_adjusted,
            stop_confirmed=stop_confirmed,
            learner_released=learner_released,
            device_fault=device_fault,
            paused=paused,
            motion_epoch=epoch,
            observation_cached=cached is not None,
            observation_issue=observation_issue,
            **timestamps,
        )
        return header, payload

    def release_learner(self):
        """Enable policy motion after the scene is ready and the learner has finished."""
        with self.command_lock:
            if self.episode_closed and (self.last_observation is not None or self.latch):
                pass  # Return the latched status; an old release cannot arm a new scene.
            elif self.paused and self.scene_ready:
                self.learner_released = True  # The operator's pause still owns the arm.
            elif (
                self.fault is not None
                or self.drag
                or self.episode_closed
                or not self.stop_confirmed
                or not self.scene_ready
            ):
                raise RuntimeError("policy motion stays disabled")
            else:
                self.learner_released = True
                self.clutch = True
                print("[agx] learner finished; policy motion enabled", flush=True)
        return self.observe()

    def step(self, action, mode, motion_epoch=None):
        """POLICY moves. HOLD and a closed episode never send a joint target."""
        mode = CONTROL_POLICY if mode == CONTROL_POLICY else CONTROL_HOLD
        with self.command_lock:
            dragging = self.drag and not self.episode_closed and self.latch not in {"s", "f"}
            closed = self.episode_closed or self.latch in {"s", "f"} or self.fault is not None
            if closed or self.paused or (motion_epoch is not None and motion_epoch != self.motion_epoch):
                return self._cached_pose_unlocked(), CONTROL_HOLD
            epoch = self.motion_epoch
            teach_ended = self._teach_ended
        if dragging:
            return self._human_action(epoch, teach_ended)
        if mode != CONTROL_POLICY:
            self._consume_replan_hold(epoch)
            with self.command_lock:
                return self._cached_pose_unlocked(), CONTROL_HOLD
        with self.command_lock:
            if self._policy_blocked_unlocked() or (motion_epoch is not None and motion_epoch != self.motion_epoch):
                return self._cached_pose_unlocked(), CONTROL_HOLD
            try:
                executed = self._execute_policy_unlocked(action)
            except Exception as exc:
                self._fault_unlocked(f"policy command refused: {exc}")
                print(f"[agx] {self.fault}", flush=True)
                return self._cached_pose_unlocked(), CONTROL_HOLD
            if executed is None:
                self._fault_unlocked("gripper command failed")
                return self._cached_pose_unlocked(), CONTROL_HOLD
            self.scene_adjusted = False
            return executed, CONTROL_POLICY

    def revoke(self, reason):
        with self.command_lock:
            if self.closing or (self.episode_closed and self.stop_confirmed and not self.drag):
                return
            print(f"[agx] motion revoked: {reason}", flush=True)
            self._fault_unlocked(reason)

    def _human_action(self, epoch, teach_ended):
        # One control period of hand motion, then the pose actually reached.
        # That pose is a_t for the observation taken before this step.
        teach_ended.wait(1.0 / CONTROL_HZ)
        with self.command_lock:
            if epoch != self.motion_epoch or self.paused or self.episode_closed or self.fault is not None:
                return self._cached_pose_unlocked(), CONTROL_HOLD
            if self.dry and self.drag:
                self._q_deg = self._q_deg + np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
            if not self.drag:
                return self._cached_pose_unlocked(), CONTROL_HOLD
            self.scene_adjusted = False
            try:
                return self._pose_unlocked(), CONTROL_HUMAN
            except (OSError, ValueError, RuntimeError) as exc:
                self._fault_unlocked(f"drag feedback unavailable: {exc}")
                return self._cached_pose_unlocked(), CONTROL_HOLD

    def _consume_replan_hold(self, epoch):
        with self.command_lock:
            if (
                self.replan_hold
                and epoch == self.motion_epoch
                and not self.paused
                and not self.episode_closed
                and self.fault is None
                and self.latch not in {"s", "f"}
                and self.stop_confirmed
                and self.learner_released
            ):
                self.replan_hold = False
                self.clutch = True
                print("[agx] hold confirmed, policy may replan", flush=True)
                return True
            return False

    def _policy_blocked_unlocked(self):
        return bool(
            self.episode_closed
            or self.latch in {"s", "f"}
            or self.fault is not None
            or self.drag
            or self.replan_hold
            or not self.clutch
            or not self.learner_released
            or not self.stop_confirmed
            or self.waiting_reset
        )

    def _execute_policy_unlocked(self, action):
        command = np.asarray(action, dtype=np.float64).reshape(-1)
        if command.shape != (7,) or not np.isfinite(command).all():
            raise ValueError("policy action must be 7 finite numbers")
        intent = self.gripper if abs(float(command[6])) < 1e-3 else gripper_intent(command[6])
        current = self._measured_deg_unlocked()
        commanded = clip_joint_command(current, command[:6], MAX_JOINT_STEP_DEG)
        if not self._set_gripper_unlocked(intent):
            return None
        self.held_degrees = None
        self._send_joints_unlocked(commanded)
        return np.concatenate((np.deg2rad(commanded), [self.gripper])).astype(np.float64)

    def _end_episode_unlocked(self, key):
        self._teach_ended.set()
        self.grip.cancel()
        self._advance_epoch_unlocked()
        self.labeled_episode_reset.clear()
        self.paused = False
        self.latch = key
        self.episode_closed = True
        self.learner_released = False
        self.clutch = False
        self.replan_hold = False
        if self.outcome_marker is not None:
            # Atomic creation preserves the key across an SSH-owned AGX process
            # restart, including a hangup while the stop RPC waits for its ACK.
            try:
                self.outcome_marker.with_suffix("." + key).touch(mode=0o600)
            except OSError as exc:
                print(f"[agx] outcome held in process memory only: {exc}", flush=True)
        if self.drag:
            self._leave_drag_unlocked()
        # Preserve an outstanding slow stop across a label and reset. Do
        # not send a new target while its result remains unconfirmed.
        if self.slow_stop_acknowledged is not None or not self._hold_current_pose_unlocked():
            self.fault = self.fault or "episode hold was not confirmed"
        note("[agx] episode label " + ("SUCCESS" if key == "s" else "FAILURE") + "; policy motion revoked")

    def acknowledge_saved_episode(self, success, reply=lambda: None):
        """The learner finished saving. Never reset or re-arm a physical session."""
        with self.command_lock:
            if (not self.episode_closed or type(success) is not bool
                    or self.latch != ("s" if success else "f")):
                raise RuntimeError("save acknowledgement does not match the closed episode")
            if self.outcome_marker is not None:
                self.outcome_marker.with_suffix("." + self.latch).unlink(missing_ok=True)
            reply()  # Send before a pending q can close the socket.
            self.labeled_episode_reset.set()

    def _fault_unlocked(self, reason, *, hold_position=False):
        self.grip.cancel()
        note(f"[agx] motion disabled: {reason}")
        self._advance_epoch_unlocked()
        self.paused = False
        self.fault = str(reason)
        self.episode_closed = True
        self.clutch = False
        self.replan_hold = False
        # A device or link fault is not a task failure. Leave latch unset.
        if self.home_hold_pending:
            return  # No episode or motion since the successful guarded home.
        if self.drag:
            self._leave_drag_unlocked()
        if hold_position and self._hold_current_pose_unlocked():
            return
        self._confirm_slow_stop_unlocked()

    def _leave_drag_unlocked(self):
        self._teach_ended.set()
        if not self.drag and (self.dry or self.link is None):
            self.drag = False
            return
        try:
            self._stop_drag_unlocked(required=bool(self.drag) and not self.dry)
            self.drag = False
        except Exception as exc:
            self.fault = f"drag teach did not exit: {exc}"
            print(f"[agx] {self.fault}", flush=True)

    def _fresh_hold_feedback_unlocked(self):
        started = time.monotonic_ns()
        degrees = self._measured_deg_unlocked()
        if time.monotonic_ns() - started > MAX_SENSOR_AGE_NS:
            raise RuntimeError("hold feedback was stale")
        if not joints_inside_limits(np.deg2rad(degrees)):
            raise ValueError("hold feedback exceeds joint limits")
        return degrees

    def _idle_joints_unlocked(self):
        reply = _controller_reply(self.link, {"command": "get_arm_current_trajectory"}, timeout_s=1.0)
        if reply.get("type") != "none":
            raise RuntimeError(f"idle trajectory unconfirmed: {reply}")
        raw = reply.get("data")
        if not isinstance(raw, list) or len(raw) != 6 or not all(type(v) is int and abs(v) <= 360000 for v in raw):
            raise RuntimeError("idle trajectory reply missing valid controller joints")
        degrees = np.asarray(raw, dtype=np.float64) / 1000.0
        if not joints_inside_limits(np.deg2rad(degrees)):
            raise RuntimeError("idle trajectory joints exceed controller limits")
        return degrees

    def _verify_operator_hold_unlocked(self, reference, *, window=None):
        # The pose sampled before braking can differ from the final pose.
        # Measure stillness independently. On a discrepancy cross-check the
        # planner and live feedback, without moving back to the old pose.
        settled = self._verify_hold_unlocked(window=window)
        offset = np.max(np.abs(settled - reference))
        if offset <= HOLD_POSITION_TOLERANCE_DEG:
            return settled
        if offset > MAX_JOINT_STEP_DEG:
            raise RuntimeError(f"unexpected displacement during hold: {offset:.4f} deg")
        idle = self._idle_joints_unlocked()
        current = self._fresh_hold_feedback_unlocked()
        if (np.max(np.abs(current - settled)) > HOLD_WINDOW_SPAN_DEG
                or np.max(np.abs(current - idle)) > HOLD_POSITION_TOLERANCE_DEG):
            raise RuntimeError("idle trajectory and settled joint feedback disagree")
        if window is not None:
            window.append((time.monotonic(), current.copy()))
        print(f"[agx] hold verified at measured pose, planner idle, offset_deg={offset:.4f}", flush=True)
        return current

    def _verify_hold_unlocked(self, target=None, *, tolerance=HOLD_POSITION_TOLERANCE_DEG, window=None):
        # Same settling window as RM65_PICO_Linux/scripts/latest_bridge.py.
        samples = deque(maxlen=4)
        last_error = None
        last_span = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            requested_at = time.monotonic()
            measured = self._fresh_hold_feedback_unlocked()
            now = time.monotonic()
            if now >= deadline:
                break
            # A direct pause -> teach transition can extend the exact window
            # verified by g. Always read again, and discard the entire old
            # window on drift or expiry before testing the new samples.
            if window:
                age = now - window[0][0]
                if (target is None and len(window) >= 3 and 0.09 <= age <= MAX_SENSOR_AGE_NS / 1e9
                        and np.max(np.ptp([q for _, q in window] + [measured], axis=0)) <= HOLD_WINDOW_SPAN_DEG):
                    return measured.copy()
                window.clear()
            last_error = None if target is None else np.max(np.abs(measured - target))
            if last_error is None or last_error <= tolerance:
                samples.append((now, measured.copy()))
                if len(samples) >= 3 and now - samples[0][0] >= 0.09:
                    last_span = np.max(np.ptp([q for _, q in samples], axis=0))
                    if last_span <= HOLD_WINDOW_SPAN_DEG:
                        if window is not None:
                            window.extend(samples)
                        return measured.copy()
            else:
                samples.clear()
                last_span = None
            # Account for RPC latency only on the operator path. Startup
            # and fault recovery keep their original sampling interval.
            remaining = 0.05 if window is None else min(requested_at + 0.05, deadline) - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
        error = "n/a" if last_error is None else f"{last_error:.4f}"
        span = "n/a" if last_span is None else f"{last_span:.4f}"
        raise TimeoutError(f"joint feedback did not settle (last_error_deg={error}, "
                           f"window_span_deg={span}, in_range_samples={len(samples)})")

    def _hold_current_pose_unlocked(self, *, teach_from_epoch=None):
        """Normal operator hold. Never resend an ambiguous movej."""
        prior, self._pause_window = self._pause_window, None
        window = [] if self.paused or teach_from_epoch is not None else None
        if (prior is not None and self.paused and self.stop_confirmed and not self.clutch
                and self.fault is None and self.slow_stop_acknowledged is None and self.held_degrees is not None
                and prior[0] is self.link and prior[1] == teach_from_epoch):
            window = prior[2]
        self.stop_requested = True
        self.stop_confirmed = False
        if self.dry:
            self.stop_confirmed = True
            return True
        if self.link is None or self.drag:
            return False
        try:
            target = self.held_degrees
            if target is None:
                from real.json_codec import encode_joint_deg
                target = self._fresh_hold_feedback_unlocked()
                # Feedback is already in the controller joint frame.
                payload = dict(command="movej", joint=encode_joint_deg(target), v=10, r=0, trajectory_connect=0)
                deadline = time.monotonic() + 3.0
                reply = self.link.rpc(payload, timeout_s=3.0)
                if not _hold_acknowledged(self.link, reply, deadline):
                    raise RuntimeError("controller did not accept measured-pose hold")
            measured = self._verify_operator_hold_unlocked(target, window=window)
        except Exception as exc:
            self.held_degrees = None
            print(f"[agx] measured-pose hold unconfirmed: {exc}", flush=True)
            return False
        self.held_degrees = measured.copy()
        self.slow_stop_acknowledged = None
        self.stop_confirmed = True
        if self.paused and teach_from_epoch is None and not self.episode_closed and self.fault is None:
            self._pause_window = (self.link, self.motion_epoch, window)
        print("[agx] measured-pose hold confirmed by joint feedback", flush=True)
        return True

    def _request_slow_stop_unlocked(self):
        """Cancel a trajectory once. An ACK alone never permits motion."""
        self.stop_requested = True
        self.stop_confirmed = False
        self.held_degrees = None
        if self.dry:
            return True
        if self.link is None or self.slow_stop_acknowledged is False:
            return False
        if self.slow_stop_acknowledged is None:
            self.slow_stop_acknowledged = False
            try:
                self._send_slow_stop_unlocked()
            except Exception as exc:
                print(f"[agx] slow-stop ACK unconfirmed; no resend; policy disabled: {exc}", flush=True)
                return False
            self.slow_stop_acknowledged = True
        return True

    def _confirm_slow_stop_unlocked(self):
        if not self._request_slow_stop_unlocked():
            return False
        if self.dry:
            self.stop_confirmed = True
            return True
        try:
            measured = self._verify_hold_unlocked()
        except Exception as exc:
            print(f"[agx] slow-stop ACK received; joint feedback unconfirmed: {exc}", flush=True)
            return False
        self.slow_stop_acknowledged = None
        if not self.drag:
            self.held_degrees = measured
        self.stop_confirmed = True
        return True

    def _send_slow_stop_unlocked(self):
        reply = _controller_reply(self.link, {"command": "set_arm_slow_stop"}, timeout_s=1.0)
        if reply.get("arm_slow_stop") is not True:
            raise RuntimeError(f"controller rejected slow stop: {reply}")

    def _motion_enabled_unlocked(self):
        return bool(
            self.clutch
            and self.learner_released
            and self.stop_confirmed
            and not self.drag
            and not self.replan_hold
            and not self.episode_closed
            and self.fault is None
            and not self.waiting_reset
            and self.latch not in {"s", "f"}
        )

    def _images(self):
        base = np.zeros((480, 640, 3), dtype=np.uint8)
        base[:, :, 1] = 180
        wrist = np.zeros((480, 640, 3), dtype=np.uint8)
        wrist[:, :, 0] = 180
        return pad_square(base), pad_square(wrist)

    def _aligned_observation(self):
        with self.command_lock:
            self._measured_deg_unlocked()
            feedback_ns = self.joint_history[-1][0]
        # Camera waits never hold the operator's controller lock.
        # Arm both views for this observation. A preceding wrist image must
        # itself be newer than the step's feedback read, not from the last step.
        wrist_ready = self.cameras["wrist"].cover(feedback_ns, "D405")
        anchor_ns, image = self.cameras["image"].frame_at(wrist_ready, anchor=True)
        wrist_ns, wrist = self.cameras["wrist"].frame_at(anchor_ns, anchor=False)
        lock_start = time.monotonic_ns()
        with self.command_lock:
            lock_ms = (time.monotonic_ns() - lock_start) / 1e6
            joint_ns, degrees = _at_or_before(self.joint_history, anchor_ns, "joint_feedback")
            gripper_ns, intent = _at_or_before(self.gripper_history, anchor_ns, "gripper_command")
        now = time.time_ns()
        stamps = {"D435i": anchor_ns, "D405": wrist_ns, "joint_feedback": joint_ns}
        stale = [name for name, stamp in stamps.items() if not 0 <= now - stamp <= MAX_SENSOR_AGE_NS]
        if stale:
            ages = ", ".join(f"{name}={(now-stamp)/1e6:.1f}" for name, stamp in stamps.items())
            raise ObservationUnavailable(f"invalid age: {','.join(stale)}; age_ms[{ages}]; "
                                         f"limit_ms={MAX_SENSOR_AGE_NS/1e6:g}; control_lock_wait_ms={lock_ms:.1f}")
        state = np.r_[np.deg2rad(degrees), intent].astype(np.float32)
        times = dict(image_ns=anchor_ns, wrist_ns=wrist_ns, feedback_ns=joint_ns, gripper_ns=gripper_ns)
        return pad_square(image), pad_square(wrist), state, times

    def _state(self):
        with self.command_lock:
            return self._pose_unlocked().astype(np.float32)

    def _pose_action(self):
        with self.command_lock:
            return self._pose_unlocked()

    def _pose_unlocked(self):
        joints = radians_from_degrees(self._measured_deg_unlocked())
        return np.concatenate((joints, [self.gripper])).astype(np.float64)

    def _cached_pose_unlocked(self):
        joints = radians_from_degrees(self._q_deg)
        return np.concatenate((joints, [self.gripper])).astype(np.float64)

    def _measured_deg_unlocked(self):
        if self.dry:
            return self._q_deg.copy()
        if self.link is None:
            raise ConnectionError("controller disconnected")
        raw = self.link.rpc({"command": "get_current_arm_state"}, timeout_s=1.0)
        from real.json_codec import decode_arm_state
        state = decode_arm_state(raw)
        if int(getattr(state, "arm_err", 0) or 0) or int(getattr(state, "sys_err", 0) or 0):
            raise RuntimeError(f"controller error arm={state.arm_err} sys={state.sys_err}")
        # Insert 50k uses controller degrees in robot.csv and in the outgoing
        # transport payload. The MDH sign conversion belongs to the simulator.
        degrees = np.asarray(state.joint, dtype=np.float64).reshape(6)
        if not np.isfinite(degrees).all():
            raise RuntimeError("non-finite joint feedback")
        # A paused heartbeat can see a transient displacement even if the
        # arm returns to its old pose before the next operator key.
        if self._pause_window is not None:
            link, epoch, samples = self._pause_window
            if (not self.paused or not self.stop_confirmed or self.link is not link or epoch != self.motion_epoch
                    or any(np.max(np.abs(degrees - q)) > HOLD_WINDOW_SPAN_DEG for _, q in samples)):
                self._pause_window = None
        self._q_deg = degrees
        self.joint_history.append((time.time_ns(), degrees.copy()))
        return degrees.copy()

    def _send_joints_unlocked(self, degrees):
        if self.dry:
            self._q_deg = np.asarray(degrees, dtype=np.float64).reshape(6)
            return
        from real.json_codec import encode_joint_deg

        payload = {
            "command": "movej_canfd",
            "joint": encode_joint_deg(degrees),
            "follow": False,
        }
        self.link.send_stream(payload, timeout_s=0.05)

    def _set_gripper(self, intent):
        with self.command_lock:
            return self._set_manual_gripper_unlocked(intent)

    def _set_manual_gripper_unlocked(self, intent, *, force_send=False):
        if self.closing or self.episode_closed or self.waiting_reset or self.paused or self.fault or not self.stop_confirmed:
            return False
        return self._set_gripper_unlocked(intent, force_send=force_send)

    @property
    def gripper_confirmed(self):
        opening = self.grip.opening()
        if opening is None:
            return False
        return opening <= 1 if self.gripper > 0 else opening == 1000

    def _set_gripper_unlocked(self, intent, *, force_send=False):
        intent = gripper_intent(intent)
        if self.dry:
            self.gripper = intent
            return True
        if self.link is None:
            return False
        self.grip.submit(intent, force=force_send)
        return self._dispatch_gripper_unlocked()

    def _dispatch_gripper_unlocked(self):
        try:
            sent = self.grip.service(lambda payload: _send_gripper_command(self.link, payload))
        except Exception as exc:
            self.grip.cancel()
            note(f"[agx] gripper command was not sent: {exc}")
            return False
        if sent is not None:
            # Only wire commands belong in the time-aligned replay, never an
            # unsent target, an ACK, or an inferred jaw position.
            self.gripper = sent
            self.gripper_history.append((time.time_ns(), sent))
        return True

    def _gripper_tick_unlocked(self):
        if (self.closing or self.episode_closed or self.paused or self.fault
                or not self.stop_confirmed or self.link is None or self.replan_hold):
            self.grip.cancel()
            return
        if not self._dispatch_gripper_unlocked():
            self._fault_unlocked("scheduled gripper write failed")

    def run_gripper(self):
        # Serve delayed targets even when the network or learner is idle.
        # The same lock serializes arm reads, control changes and writes.
        while not self.closing:
            time.sleep(.02)
            with self.command_lock:
                self._gripper_tick_unlocked()

    def _enter_drag(self):
        with self.command_lock:
            if self.drag:
                return  # Only g returns control to the policy. Repeated t is inert.
            if self.waiting_reset or self.episode_closed:
                print("[agx] t 未生效，当前没有进行中的回合。", flush=True)
                return
            if not self.learner_released:
                print("[agx] t 未生效：场景已确认，正在等 Learner 放行。", flush=True)
                return
            if not self.stop_confirmed:
                print("[agx] t 未生效：控制器尚未确认保持。", flush=True)
                return
            self.grip.cancel()
            prior_epoch = self.motion_epoch
            self._advance_epoch_unlocked()
            self.clutch = False
            if not self._hold_current_pose_unlocked(teach_from_epoch=prior_epoch):
                # No drag command has been sent. Preserve the episode and
                # revoke the old plan. Never queue a teach or resume key.
                self.paused = True
                self.replan_hold = False
                # Verify the stop on a paused heartbeat, not inside the
                # key handler. A missing ACK requires an idle query.
                if not self._request_slow_stop_unlocked():
                    self._disconnect_unlocked()
                self.next_probe = time.monotonic() + 1
                print("[agx] 未进入示教，本回合保留并暂停。等待控制器确认停稳。", flush=True)
                return
            # The operator can now move the joints. A lost start ACK must
            # also take the drag-exit path before any later policy motion.
            self.held_degrees = None
            self.drag = True
            self._teach_ended = threading.Event()
            self._start_drag_unlocked()
            if not self.dry and self.grip.opening() is None:
                self.link.request_gripper_read()
            self.paused = False  # Policy stays off; the learner records hand-guided actions.
            self.replan_hold = False
            current, source = self.grip.toggle_basis(self.gripper)
            if self.grip.opening() is not None:
                # Retain the entry observation for the first tap even if the
                # operator spends some time positioning the arm first.
                self.grip.entry_basis = current
            note(f"[agx] drag teach ON: move the arm by hand | {source}={current:+.0f}, "
                 f"next O={-current:+.0f} jaw={self.grip.opening()}")

    def _finish_drag_unlocked(self):
        self._teach_ended.set()
        self.grip.handover()
        self._advance_epoch_unlocked()
        self._stop_drag_unlocked(required=True)
        self.drag = self.paused = self.clutch = False
        self.replan_hold = True
        note("[agx] drag teach OFF, holding until a new policy chunk")

    def _start_drag_unlocked(self):
        if self.dry:
            self._q_deg = self._q_deg + np.array([2.0, 0, 0, 0, 0, 0])
            return
        reply = _controller_reply(self.link, {"command": "start_drag_teach", "trajectory_record": 0}, timeout_s=3.0)
        if reply.get("drag_teach") is not True:
            raise RuntimeError(f"start_drag_teach was not confirmed: {reply}")

    def _stop_drag_unlocked(self, required):
        if self.dry:
            return
        if self.link is None:
            if required:
                raise RuntimeError("cannot confirm drag exit without a controller connection")
            return
        try:
            reply = _controller_reply(self.link, {"command": "stop_drag_teach"}, timeout_s=3.0)
        except Exception:
            if required:
                raise
            return
        if required and reply.get("drag_teach") is not True:
            raise RuntimeError(f"stop_drag_teach was not confirmed: {reply}")


class _Camera:
    def __init__(self, model):
        import pyrealsense2 as rs

        found = [
            device for device in rs.context().query_devices()
            if model.upper() == device.get_info(rs.camera_info.name).upper().replace("REALSENSE ", "")
        ]
        if len(found) != 1:
            raise RuntimeError(f"expected one {model}, found {len(found)}")
        self.pipe = rs.pipeline()
        config = rs.config()
        config.enable_device(found[0].get_info(rs.camera_info.serial_number))
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        for sensor in found[0].query_sensors():
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)
        self.pipe.start(config)
        self.global_time = rs.timestamp_domain.global_time
        self.frames = deque(maxlen=16)

    def cover(self, timestamp, source):
        deadline = time.monotonic() + MAX_SENSOR_AGE_NS / 1e9
        while not self.frames or self.frames[-1][0] < timestamp:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms < 1:
                raise ObservationUnavailable(f"{source}: no fresh global-time frame covering {timestamp}")
            try:
                frame = self.pipe.wait_for_frames(remaining_ms).get_color_frame()
            except RuntimeError as exc:
                raise ObservationUnavailable(f"{source}: frame wait failed for {timestamp}: {exc}") from exc
            if not frame or frame.get_frame_timestamp_domain() != self.global_time:
                continue
            stamp = round(frame.get_timestamp() * 1_000_000)
            if not self.frames or stamp > self.frames[-1][0]:
                rgb = np.asanyarray(frame.get_data())[:, :, ::-1].copy()
                self.frames.append((stamp, rgb))
        return next(stamp for stamp, _ in self.frames if stamp >= timestamp)

    def frame_at(self, timestamp, *, anchor):
        # Wait until this stream covers the requested instant. Only the base
        # camera advances the anchor; the wrist always looks backwards.
        source = "D435i" if anchor else "D405"
        self.cover(timestamp, source)
        sample = self.frames[-1] if anchor else _at_or_before(self.frames, timestamp, source)
        stamp, image = sample
        age_ns = time.time_ns() - stamp
        if not 0 <= age_ns <= MAX_SENSOR_AGE_NS:
            # Do not wait for a future-dated frame to age into validity.
            self.frames.clear()
            raise ObservationUnavailable(f"{source}: frame age_ms={age_ns/1e6:.1f} outside valid range")
        if image.shape != (480, 640, 3):
            raise ObservationUnavailable(f"{source}: unexpected camera shape {image.shape}")
        return sample

    def close(self):
        try:
            self.pipe.stop()
        except Exception:
            pass


def _handle_operator_key(robot, key):
    """Keep the keyboard thread alive if drag-teach or a stop RPC raises."""
    if key in ("o", "O", "g", "t", "s", "f", "r"):
        note(f"[agx] received key={key} epoch={robot.motion_epoch} drag={robot.drag} "
             f"paused={robot.paused} steps={robot.recorded_steps}", echo=False)
    try:
        robot.on_key(key)
    except Exception as exc:
        note(f"[agx] operator key failed: {exc}")
        try:
            robot.revoke(f"operator key failed: {exc}")
        except Exception as revoke_exc:
            print(f"[agx] revoke after operator key failed: {revoke_exc}", flush=True)


def _keyboard(robot):
    if not sys.stdin.isatty():
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            data = os.read(fd, 64)
            if not data:
                return
            for key in data.decode("ascii", errors="ignore"):
                if key in {"q", "!", "\x03"}:
                    note(f"[agx] exit key={key!r} label={robot.latch} steps={robot.recorded_steps}", echo=False)
                    if key == "q":
                        # The learner acknowledges the label only after all writes finish.
                        with robot.command_lock:
                            pending = robot.latch is not None
                            unlabeled = not robot.episode_closed and not pending
                            robot.quitting_after_label = pending
                        if pending:
                            print("[agx] episode labeled; waiting for replay and any model updates before exit", flush=True)
                            robot.labeled_episode_reset.wait()
                        elif unlabeled:
                            print("[agx] q: exiting an unlabeled episode; it will not enter replay", flush=True)
                    print("[agx] quit", flush=True)
                    robot.close()
                    os._exit(0)
                _handle_operator_key(robot, key)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


def _allowed(header, peer):
    token = os.environ.get("INSERT_ARM_TOKEN", "")
    if token:
        return header.get("token") == token
    return peer[0] in LOOPBACK


def serve(robot, server):
    host, port = server.getsockname()
    print(f"[agx] listening on {host}:{port}", flush=True)
    while not robot.closing:
        conn, addr = server.accept()
        tcp_nodelay(conn)
        print(f"[agx] rollout connected from {addr}", flush=True)
        accepted = {"ok": False}
        conn.settimeout(LINK_TIMEOUT_S)
        watchdog = threading.Thread(
            target=_watch_link, args=(robot, conn, accepted), daemon=True,
        )
        watchdog.start()
        try:
            _serve_connection(robot, conn, addr, accepted)
        except (ConnectionError, TimeoutError, OSError) as exc:
            print(f"[agx] rollout connection closed: {exc}", flush=True)
        finally:
            accepted["done"] = True
            try:
                conn.close()
            finally:
                if accepted["ok"]:
                    robot.revoke("rollout connection closed")


def _watch_link(robot, conn, accepted):
    while not accepted.get("done"):
        time.sleep(min(1.0, LINK_TIMEOUT_S))
        if accepted.get("done") or not accepted["ok"]:
            continue
        with robot.command_lock:
            quiet = robot.waiting_reset or not robot.learner_released
            idle = time.monotonic() - robot.last_rx
        if quiet or idle <= LINK_TIMEOUT_S:
            continue
        print("[agx] rollout link idle; revoking motion", flush=True)
        robot.revoke("rollout link idle")
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        return


class _IssuedFrame(NamedTuple):
    pair: tuple
    epoch: int
    pixels: bytes
    header: dict
    capture_ms: float
    prefetched: bool


def _fresh_pair(header):
    now = time.time_ns()
    stamps = (header.get("image_ns", 0), header.get("wrist_ns", 0))
    if "feedback_ns" in header:
        stamps += (header["feedback_ns"],)
    return all(0 <= now - stamp <= MAX_SENSOR_AGE_NS for stamp in stamps)


def _serve_connection(robot, conn, peer, accepted):
    pending_pair = None
    last_pair = (0, 0)
    prefetched = None
    last_completed = None
    period = 1.0 / CONTROL_HZ

    def capture():
        start = time.monotonic()
        obs, pixels = robot.observe()
        return obs, pixels, round(1000 * (time.monotonic() - start), 2)

    def check_peer():
        # reset can wait indefinitely for the operator. Release this connection
        # if the rollout disappears while it is waiting to send the reset reply.
        if select.select([conn], [], [], 0)[0]:
            raise RolloutDisconnected("rollout disconnected or pipelined during reset")

    while True:
        try:
            header, _payload = recv_frame(conn)
        except TimeoutError:
            with robot.command_lock:
                quiet = robot.waiting_reset or not robot.learner_released
            if quiet:
                continue
            print("[agx] rollout recv timed out", flush=True)
            return
        robot.last_rx = time.monotonic()
        if not _allowed(header, peer):
            send_frame(conn, {"status": "error", "message": "unauthorized"})
            return
        accepted["ok"] = True
        op = header["op"]
        if op != "observe":
            prefetched = None
        if op == "ping":
            send_frame(conn, {"status": "success", "prompt": PROMPT, "image_size": IMAGE_SIZE})
        elif op == "operator":
            _handle_operator_key(robot, str(header["key"]))
            send_frame(conn, {"status": "success"})
        elif op == "finish_episode":
            try:
                robot.acknowledge_saved_episode(header.get("success"),
                                                lambda: send_frame(conn, {"status": "success"}))
            except (RuntimeError, OSError) as exc:
                send_frame(conn, {"status": "error", "message": str(exc)})
        elif op == "reset":
            pending_pair = None
            last_completed = None
            obs_header, images = robot.reset(check_peer)
            send_frame(conn, obs_header, images)
        elif op == "release":
            try:
                obs_header, images = robot.release_learner()
            except RuntimeError as exc:
                send_frame(conn, {"status": "error", "message": str(exc)})
                continue
            send_frame(conn, obs_header, images)
        elif op == "observe":
            if header.get("wait_epoch") is not None:
                robot.wait_for_mode_change(header["wait_epoch"])
            # A single post-action capture can overlap transport of the previous
            # receipt. Never speculate a command or reuse a pre-pause frame.
            cached, prefetched = prefetched, None
            if cached is not None:
                with robot.command_lock:
                    usable = (header.get("for_step") and cached[0]["motion_epoch"] == robot.motion_epoch
                              and robot._motion_enabled_unlocked() and _fresh_pair(cached[0]))
                if not usable:
                    cached = None
            obs_header, images, capture_ms = cached if cached is not None else capture()
            if header.get("for_step"):
                pending_pair = None
                if not (obs_header["done"] or obs_header["paused"] or obs_header.get("observation_cached")):
                    pair = (obs_header["image_ns"], obs_header["wrist_ns"])
                    if all(now > old for now, old in zip(pair, last_pair)):
                        # A new learner can discard the old plan on an epoch
                        # change. Its first fresh pair replaces an empty HOLD.
                        previous = header.get("resume_from_epoch")
                        if (previous is not None and previous != obs_header["motion_epoch"]
                                and images and _fresh_pair(obs_header)
                                and robot._consume_replan_hold(obs_header["motion_epoch"])):
                            obs_header["motion_enabled"] = True
                        # Only a continuation of an already planned block can
                        # postpone transport. Planning always gets both images.
                        defer = (obs_header["motion_enabled"] and previous == obs_header["motion_epoch"]
                                 and header.get("continue_epoch")
                                 == obs_header["motion_epoch"])
                        pending_pair = _IssuedFrame(pair, obs_header["motion_epoch"], images if defer else b"",
                                                    obs_header, capture_ms, cached is not None)
                        obs_header["frame_pair"] = pair
                        if defer:
                            obs_header["images_follow_step"] = True
                            images = b""
            send_frame(conn, obs_header, images)
        elif op == "step":
            epoch = header.get("motion_epoch", None if robot.dry else -1)
            issued, pending_pair = pending_pair, None
            receipt = None
            step_images = b""
            pipeline = header.get("pipeline") is True
            if issued is not None and list(issued.pair) == header.get("frame_pair") and epoch == issued.epoch:
                mode = header.get("mode", CONTROL_HOLD)
                if pipeline and mode == CONTROL_POLICY and last_completed is not None:
                    wait = last_completed + period - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)  # No control lock. robot.step checks the epoch again.
                if issued.pixels and (not pipeline or not _fresh_pair(issued.header) or mode != CONTROL_POLICY):
                    with robot.command_lock:
                        action, action_type = robot._cached_pose_unlocked(), CONTROL_HOLD
                else:
                    if pipeline and select.select([conn], [], [], 0)[0]:
                        raise RolloutDisconnected("peer disappeared or pipelined before step")
                    action, action_type = robot.step(header.get("action"), mode, epoch)
                if action_type in {CONTROL_POLICY, CONTROL_HUMAN}:
                    completed = time.monotonic()
                    last_pair = issued.pair
                    robot.recorded_steps += 1
                    receipt = dict(step_number=robot.recorded_steps, image_ns=last_pair[0], wrist_ns=last_pair[1],
                                   action_completed_ns=time.time_ns())
                    if pipeline:
                        receipt.update(capture_ms=issued.capture_ms, prefetched=issued.prefetched,
                                       images_follow_step=bool(issued.pixels), motion_epoch=epoch,
                                       interval_ms=None if last_completed is None else
                                       round(1000 * (completed - last_completed), 2))
                    last_completed = completed
                    step_images = issued.pixels
            else:
                with robot.command_lock:
                    action, action_type = robot._cached_pose_unlocked(), CONTROL_HOLD
            send_frame(conn, {
                "status": "success",
                "action": action.tolist(),
                "action_type": action_type,
                "step_receipt": receipt,
            }, step_images)
            if pipeline and action_type == CONTROL_POLICY:
                with robot.command_lock:
                    can_capture = epoch == robot.motion_epoch and robot._motion_enabled_unlocked()
                if can_capture:
                    prefetched = capture()
        elif op == "fault":
            robot.revoke(str(header.get("reason", "rollout fault")))
            send_frame(conn, {"status": "success"})
        elif op == "status":
            with robot.command_lock:
                body = {
                    "status": "success",
                    "drag": robot.drag,
                    "episode_closed": robot.episode_closed,
                    "stop_requested": robot.stop_requested,
                    "stop_confirmed": robot.stop_confirmed,
                    "learner_released": robot.learner_released,
                    "gripper": robot.gripper,
                    "gripper_confirmed": robot.gripper_confirmed,
                    "gripper_ack": robot.grip.ack,
                    "gripper_opening": robot.grip.opening(),
                    "gripper_pending": robot.grip.target,
                }
            send_frame(conn, body)
        elif op == "close":
            send_frame(conn, {"status": "success"})
            return
        else:
            send_frame(conn, {"status": "error", "message": f"unknown op {op}"})


def main():
    parser = argparse.ArgumentParser(description="Insert AGX robot endpoint")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=AGX_PORT)
    parser.add_argument("--addr", default=DEFAULT_ADDR)
    parser.add_argument("--dry-robot", action="store_true")
    parser.add_argument("--reattach", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    start_log(Path(__file__).resolve().parent, args.dry_robot)
    def hangup(signum, frame):
        note(f"[agx] hangup signal={signum}", echo=False)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGHUP, hangup)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Claim the endpoint before connecting to hardware on a repeated launch.
        server.bind((args.host, args.port))
        server.listen(1)
        robot = RobotCore(dry=args.dry_robot)
        try:
            robot.start(args.addr, reattach=args.reattach)
            if not args.dry_robot:
                threading.Thread(target=robot.run_gripper, daemon=True).start()
            threading.Thread(target=_keyboard, args=(robot,), daemon=True).start()
            serve(robot, server)
        finally:
            robot.close()


if __name__ == "__main__":
    main()
