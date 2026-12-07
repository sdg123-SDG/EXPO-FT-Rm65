"""Server-side rollout client.

Dials the EXPO learner, then forwards each environment RPC to AGX.
Run this on the server. The PC only provides the SSH tunnel to AGX.
"""
from __future__ import annotations

import argparse
import socket
import time

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect
from websockets.exceptions import ConnectionClosed

from protocol import (
    AGX_PORT,
    LEARNER_HOST,
    LEARNER_PORT,
    PROMPT,
    ROBOT_HOST,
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
        sock.settimeout(None)
        tcp_nodelay(sock)
        self.sock = sock

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def call(self, op, **fields):
        if self.sock is None:
            self.connect()
        send_frame(self.sock, {"op": op, **fields})
        header, payload = recv_frame(self.sock)
        if header.get("status") == "error":
            raise RuntimeError(header.get("message", op))
        return header, payload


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
        header, payload = arm.call("reset")
        return dict(observation=_observation(header, payload), done=False)
    if op == "step":
        action = np.asarray(request["action"], dtype=np.float64).reshape(-1)
        header, _payload = arm.call("step", action=action.tolist())
        executed = np.asarray(header["action"], dtype=np.float64).reshape(-1)
        if executed.shape != (7,) or not np.isfinite(executed).all():
            raise ValueError("AGX returned an invalid executed action")
        if header["action_type"] not in {"policy", "human"}:
            raise ValueError(f"unexpected action_type {header['action_type']}")
        return dict(action=executed, action_type=header["action_type"])
    if op in {"get_observation", "get_info_for_step"}:
        header, payload = arm.call("observe")
        body = dict(
            done=bool(header["done"]),
            success=bool(header["success"]),
            reward=float(header["reward"]),
            mask=float(header["mask"]),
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
    packer = msgpack_numpy.Packer()
    arm.connect()
    while True:
        try:
            with connect(f"ws://{learner_host}:{learner_port}", compression=None, max_size=None) as conn:
                print(f"[rollout] connected to learner {learner_host}:{learner_port}", flush=True)
                for message in conn:
                    try:
                        reply = handle(msgpack_numpy.unpackb(message), arm)
                    except Exception as exc:
                        print(f"[rollout] {exc!r}", flush=True)
                        reply = dict(status="error", message=str(exc))
                    conn.send(packer.pack(reply))
        except (OSError, ConnectionClosed):
            time.sleep(2)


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
