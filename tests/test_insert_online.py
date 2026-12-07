"""Checks that do not connect a robot or start the learner."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from load_insert_demos import load_insert_demos
from protocol import clip_joint_command, pack_images, pad_square, recv_frame, send_frame, unpack_images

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
        send_frame(sock, {"op": "step", "action": [0.1, -0.2, 0.3, 0.0, -0.4, 0.2, 1.0]})
        stepped, _ = recv_frame(sock)
        assert stepped["action_type"] == "policy"
        assert abs(stepped["action"][6] - 1.0) < 1e-6
        send_frame(sock, {"op": "operator", "key": "t"})
        recv_frame(sock)
        send_frame(sock, {"op": "step", "action": [0, 0, 0, 0, 0, 0, -1]})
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


if __name__ == "__main__":
    test_joint_frame_matches_dataset()
    test_pad_and_images()
    test_one_episode()
    test_dry_robot_roundtrip()
    print("insert online checks passed")
