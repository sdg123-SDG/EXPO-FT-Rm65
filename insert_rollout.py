"""Server-side rollout client.

Dials the EXPO learner, then forwards each environment RPC to AGX.
Run this on the server. The PC only provides the SSH tunnel to AGX.
"""
from __future__ import annotations

import argparse
import os
import socket
import time

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed

from protocol import (
    AGX_PORT,
    CONTROL_HOLD,
    CONTROL_HUMAN,
    CONTROL_POLICY,
    LEARNER_HOST,
    LEARNER_PORT,
    PROMPT,
    ROBOT_HOST,
    STEP_TIMEOUT_S,
    recv_frame,
    send_frame,
    tcp_nodelay,
    unpack_images,
)


class ArmClient:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.sock = None
        self.last_observation = None
        self.pending_observation = None

    def connect(self):
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=10)
        tcp_nodelay(sock)
        self.sock = sock

    def close(self):
        self.pending_observation = None
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _exchange(self, op, timeout, fields):
        if self.sock is None:
            self.connect()
        token = os.environ.get("INSERT_ARM_TOKEN", "")
        if token:
            fields["token"] = token
        self.sock.settimeout(None if timeout is None else float(timeout))
        send_frame(self.sock, {"op": op, **fields})
        header, payload = recv_frame(self.sock)
        if header.get("status") == "error":
            raise RuntimeError(header.get("message", op))
        previous_pending, self.pending_observation = self.pending_observation, None
        if op == "observe" and header.get("images_follow_step"):
            self.pending_observation = header
        elif op == "step" and previous_pending is not None and header.get("action_type") == CONTROL_POLICY:
            receipt = header.get("step_receipt")
            if not receipt or previous_pending["frame_pair"] != [receipt["image_ns"], receipt["wrist_ns"]]:
                raise RuntimeError("deferred camera pair does not match the executed step")
            if not payload:
                raise RuntimeError("missing deferred camera pixels")
            self.last_observation = (previous_pending, payload)
        if header.get("status") == "no_observation" and self.last_observation is not None:
            previous, payload = self.last_observation
            header = {**previous, **header}
        elif payload and "state" in header:
            self.last_observation = (header, payload)
        return header, payload

    def call(self, op, timeout=STEP_TIMEOUT_S, **fields):
        try:
            return self._exchange(op, timeout, fields)
        except OSError as exc:
            print(f"[rollout] AGX connection lost during {op}: {exc}; holding", flush=True)
        while True:
            self.close()
            time.sleep(1)
            try:
                self._exchange("fault", 8, {"reason": "rollout transport reconnected"})
                # A lost reply leaves execution ambiguous. Never reissue motion
                # or a release. reset itself requires a new operator confirmation.
                if op == "step":
                    return self._exchange("step", STEP_TIMEOUT_S, {"mode": CONTROL_HOLD})
                if op == "release":
                    return self._exchange("observe", STEP_TIMEOUT_S, {})
                return self._exchange(op, timeout, fields)
            except OSError:
                continue


def _observation(header, payload):
    if not payload and header.get("status") == "no_observation" and header.get("done"):
        return None  # An immediate label before the first frame has no training sample.
    image, wrist = unpack_images(payload)
    state = np.asarray(header["state"], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("AGX returned an invalid state")
    if header.get("prompt") != PROMPT:
        raise ValueError("AGX prompt does not match Insert")
    return dict(image=image, wrist_image=wrist, state=state, prompt=PROMPT)


def handle(request, arm):
    op = request["operation"]
    if op == "hold_session":
        arm.call("fault", reason="learner transport reconnected")
        return dict(status="success")
    if op == "create_env":
        arm.call("ping")
        return dict(env_id="insert-real", task_description=PROMPT)
    if op == "finish_episode":
        header, _ = arm.call("finish_episode", success=request["success"])
        return header
    if op == "reset":
        header, payload = arm.call("reset", timeout=None)
        if header.get("device_fault"):
            raise RuntimeError(header.get("message") or "AGX reported a device fault during reset")
        return dict(observation=_observation(header, payload), done=bool(header["done"]))
    if op == "release_policy":
        header, payload = arm.call("release")
        return dict(
            observation=_observation(header, payload),
            done=bool(header.get("done", False)),
            motion_enabled=bool(header.get("motion_enabled", False)),
            scene_adjusted=bool(header.get("scene_adjusted", False)),
        )
    if op == "step":
        mode = request.get("mode", CONTROL_HOLD)
        if mode == CONTROL_POLICY:
            action = np.asarray(request["action"], dtype=np.float64).reshape(-1)
            if action.shape != (7,) or not np.isfinite(action).all():
                raise ValueError("policy action must be 7 finite numbers")
            if np.max(np.abs(action[:6])) < 1e-8:
                raise ValueError("refusing an all-zero joint target")
            header, _payload = arm.call("step", mode=CONTROL_POLICY, action=action.tolist(),
                                        motion_epoch=request["motion_epoch"], frame_pair=request.get("frame_pair"),
                                        pipeline=request.get("pipeline", False))
        elif mode == CONTROL_HOLD:
            header, _payload = arm.call("step", mode=CONTROL_HOLD, motion_epoch=request.get("motion_epoch", -1),
                                        frame_pair=request.get("frame_pair"))
        else:
            raise ValueError(f"unsupported control mode {mode}")
        executed = np.asarray(header["action"], dtype=np.float64).reshape(-1)
        if executed.shape != (7,) or not np.isfinite(executed).all():
            raise ValueError("AGX returned an invalid executed action")
        if header["action_type"] not in {CONTROL_POLICY, CONTROL_HUMAN, CONTROL_HOLD}:
            raise ValueError(f"unexpected action_type {header['action_type']}")
        reply = dict(action=executed, action_type=header["action_type"], step_receipt=header.get("step_receipt"))
        if _payload:
            reply["step_images"] = unpack_images(_payload)
        return reply
    if op in {"get_observation", "get_info_for_step"}:
        header, payload = arm.call("observe", for_step=(op == "get_observation"),
                                   wait_epoch=request.get("wait_epoch"),
                                   resume_from_epoch=request.get("resume_from_epoch"),
                                   continue_epoch=request.get("continue_epoch"))
        body = dict(
            done=bool(header["done"]),
            success=bool(header["success"]),
            reward=float(header["reward"]),
            mask=float(header["mask"]),
            motion_enabled=bool(header.get("motion_enabled", False)),
            scene_adjusted=bool(header.get("scene_adjusted", False)),
            device_fault=bool(header.get("device_fault", False)),
            paused=header["paused"],
            motion_epoch=header["motion_epoch"],
            frame_pair=header.get("frame_pair"),
            observation_issue=header.get("observation_issue"),
        )
        if op == "get_observation":
            if header.get("images_follow_step") and not payload:
                if (header["motion_epoch"] != request.get("continue_epoch") or not header["motion_enabled"]
                        or header["paused"] or header["done"] or header.get("prompt") != PROMPT):
                    raise RuntimeError("invalid deferred observation")
                state = np.asarray(header["state"], dtype=np.float32)
                if state.shape != (7,) or not np.isfinite(state).all():
                    raise ValueError("invalid state in deferred observation")
                body["images_follow_step"] = True
                body["observation"] = dict(state=state, prompt=PROMPT)
            else:
                body["observation"] = _observation(header, payload)
        return body
    if op == "render":
        header, payload = arm.call("observe")
        image, _wrist = unpack_images(payload)
        return dict(frame=image)
    raise ValueError(f"unsupported operation {op}")


def serve(arm, learner_host, learner_port, *, stop=None):
    """Reconnect the local learner WebSocket with motion revoked on AGX."""
    packer = msgpack_numpy.Packer()
    while stop is None or not stop.is_set():
        try:
            with connect(f"ws://{learner_host}:{learner_port}", compression=None, max_size=None) as conn:
                print(f"[rollout] connected to learner {learner_host}:{learner_port}", flush=True)
                for message in conn:
                    request = msgpack_numpy.unpackb(message)
                    try:
                        reply = handle(request, arm)
                    except (ValueError, RuntimeError, KeyError) as exc:
                        reply = dict(status="error", message=str(exc))
                    conn.send(packer.pack(reply))
        except (OSError, ConnectionClosed) as exc:
            print(f"[rollout] learner transport unavailable: {exc}", flush=True)
        finally:
            arm.close()  # AGX revokes motion on peer EOF.
        if stop is None:
            time.sleep(1)
        elif stop.wait(1):
            break


def main():
    parser = argparse.ArgumentParser(description="Insert rollout client")
    parser.add_argument("--learner-host", default=LEARNER_HOST)
    parser.add_argument("--learner-port", type=int, default=LEARNER_PORT)
    parser.add_argument("--robot-host", default=ROBOT_HOST)
    parser.add_argument("--robot-port", type=int, default=AGX_PORT)
    args = parser.parse_args()
    serve(ArmClient(args.robot_host, args.robot_port), args.learner_host, args.learner_port)


if __name__ == "__main__":
    main()
