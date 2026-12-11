"""Server-side rollout client.

Dials the EXPO learner, then forwards each environment RPC to AGX.
Run this on the server. The PC only provides the SSH tunnel to AGX.
"""
from __future__ import annotations

import argparse
import os
import socket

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

    def connect(self):
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=10)
        tcp_nodelay(sock)
        self.sock = sock

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def call(self, op, timeout=STEP_TIMEOUT_S, **fields):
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
        return header, payload

    def fault_and_stop(self):
        """Ask AGX to hold, then drop the socket. Do not send the command again."""
        try:
            if self.sock is not None:
                self.call("fault", timeout=2, reason="rollout stopped")
        except Exception:
            pass
        self.close()


def _observation(header, payload):
    image, wrist = unpack_images(payload)
    state = np.asarray(header["state"], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("AGX returned an invalid state")
    if header.get("prompt") != PROMPT:
        raise ValueError("AGX prompt does not match Insert")
    return dict(image=image, wrist_image=wrist, state=state, prompt=PROMPT)


def handle(request, arm):
    op = request["operation"]
    if op == "create_env":
        arm.call("ping")
        return dict(env_id="insert-real", task_description=PROMPT)
    if op == "reset":
        header, payload = arm.call("reset", timeout=None)
        if header.get("device_fault"):
            raise RuntimeError("AGX reported a device fault during reset")
        return dict(observation=_observation(header, payload), done=bool(header["done"]))
    if op == "release_policy":
        header, payload = arm.call("release", timeout=5)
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
            header, _payload = arm.call("step", mode=CONTROL_POLICY, action=action.tolist())
        elif mode == CONTROL_HOLD:
            header, _payload = arm.call("step", mode=CONTROL_HOLD)
        else:
            raise ValueError(f"unsupported control mode {mode}")
        executed = np.asarray(header["action"], dtype=np.float64).reshape(-1)
        if executed.shape != (7,) or not np.isfinite(executed).all():
            raise ValueError("AGX returned an invalid executed action")
        if header["action_type"] not in {CONTROL_POLICY, CONTROL_HUMAN, CONTROL_HOLD}:
            raise ValueError(f"unexpected action_type {header['action_type']}")
        return dict(action=executed, action_type=header["action_type"])
    if op in {"get_observation", "get_info_for_step"}:
        header, payload = arm.call("observe")
        body = dict(
            done=bool(header["done"]),
            success=bool(header["success"]),
            reward=float(header["reward"]),
            mask=float(header["mask"]),
            motion_enabled=bool(header.get("motion_enabled", False)),
            scene_adjusted=bool(header.get("scene_adjusted", False)),
            device_fault=bool(header.get("device_fault", False)),
        )
        if op == "get_observation":
            body["observation"] = _observation(header, payload)
        return body
    if op == "render":
        header, payload = arm.call("observe")
        image, _wrist = unpack_images(payload)
        return dict(frame=image)
    raise ValueError(f"unsupported operation {op}")


def serve(arm, learner_host, learner_port):
    """One learner session. A broken step is not sent again."""
    packer = msgpack_numpy.Packer()
    arm.connect()
    try:
        with connect(f"ws://{learner_host}:{learner_port}", compression=None, max_size=None) as conn:
            print(f"[rollout] connected to learner {learner_host}:{learner_port}", flush=True)
            for message in conn:
                request = msgpack_numpy.unpackb(message)
                try:
                    reply = handle(request, arm)
                except Exception as exc:
                    print(f"[rollout] {exc!r}", flush=True)
                    reply = dict(status="error", message=str(exc))
                    try:
                        conn.send(packer.pack(reply))
                    except Exception:
                        pass
                    if request.get("operation") == "step":
                        arm.fault_and_stop()
                        raise SystemExit(1)
                    continue
                conn.send(packer.pack(reply))
    except (OSError, ConnectionClosed) as exc:
        print(f"[rollout] link closed ({exc}); holding and not replaying the last command", flush=True)
        arm.fault_and_stop()
        raise SystemExit(1)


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
