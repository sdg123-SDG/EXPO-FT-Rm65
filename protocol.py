"""Insert real-robot constants and the AGX TCP frame codec.

The PC only forwards a socket. Transitions are stored by the learner on the server.
"""
from __future__ import annotations

import json
import socket
import struct

import numpy as np

PROMPT = "insert the part"
CONTROL_HZ = 10
IMAGE_SIZE = 224
MAX_JOINT_STEP_DEG = 8.0
AGX_PORT = 18112
LEARNER_PORT = 18120
LEARNER_HOST = "127.0.0.1"
ROBOT_HOST = "127.0.0.1"

# Dataset check: movej payload/1000 matches robot.csv joint_*_deg.
# Both are stored as radians. Do not apply a second axis-sign flip.


def radians_from_degrees(degrees):
    values = np.asarray(degrees, dtype=np.float64).reshape(6)
    if not np.isfinite(values).all():
        raise ValueError("joint degrees must be finite")
    return np.deg2rad(values)


def degrees_from_radians(radians):
    values = np.asarray(radians, dtype=np.float64).reshape(6)
    if not np.isfinite(values).all():
        raise ValueError("joint radians must be finite")
    return np.rad2deg(values)


def clip_joint_command(current_deg, target_rad, max_step_deg=MAX_JOINT_STEP_DEG):
    """Step at most max_step_deg from the measured joints toward the policy target."""
    current = np.asarray(current_deg, dtype=np.float64).reshape(6)
    target = degrees_from_radians(target_rad)
    delta = np.clip(target - current, -float(max_step_deg), float(max_step_deg))
    return current + delta


def gripper_intent(value):
    number = float(value)
    if not np.isfinite(number) or number == 0.0:
        raise ValueError("gripper intent must be finite and non-zero")
    return 1.0 if number > 0.0 else -1.0


def pad_square(rgb, size=IMAGE_SIZE):
    """Same square pad as prepare_insert_gripper_direction.py."""
    from PIL import Image, ImageOps

    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected uint8 HWC RGB")
    padded = ImageOps.pad(
        Image.fromarray(image, "RGB"),
        (size, size),
        method=Image.Resampling.BILINEAR,
    )
    out = np.ascontiguousarray(padded)
    if out.shape != (size, size, 3) or out.dtype != np.uint8:
        raise ValueError("image pad failed")
    return out


def _recv_exact(sock, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise ConnectionError("socket closed")
        buf += chunk
    return bytes(buf)


def send_frame(sock, header, payload=b""):
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError("payload must be bytes")
    body = json.dumps(header, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(">II", len(body), len(payload)) + body + bytes(payload))


def recv_frame(sock):
    header_n, payload_n = struct.unpack(">II", _recv_exact(sock, 8))
    if header_n > 8_000_000 or payload_n > 32_000_000:
        raise ValueError("frame exceeds size limit")
    header = json.loads(_recv_exact(sock, header_n).decode("utf-8"))
    payload = _recv_exact(sock, payload_n) if payload_n else b""
    return header, payload


def pack_images(image, wrist):
    image = np.ascontiguousarray(image, dtype=np.uint8)
    wrist = np.ascontiguousarray(wrist, dtype=np.uint8)
    expected = (IMAGE_SIZE, IMAGE_SIZE, 3)
    if image.shape != expected or wrist.shape != expected:
        raise ValueError("both images must be 224x224 RGB")
    return image.tobytes() + wrist.tobytes()


def unpack_images(payload):
    plane = IMAGE_SIZE * IMAGE_SIZE * 3
    if len(payload) != plane * 2:
        raise ValueError("image payload size mismatch")
    image = np.frombuffer(payload[:plane], dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3).copy()
    wrist = np.frombuffer(payload[plane:], dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 3).copy()
    return image, wrist


def tcp_nodelay(sock):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
