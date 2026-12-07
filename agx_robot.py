"""AGX side of Insert online interaction.

Captures D435i + D405, reads RM65 joints, and either streams a clipped joint target
or enters controller drag-teach. Nothing is written to disk.
"""
from __future__ import annotations

import argparse
import os
import select
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

from protocol import (
    AGX_PORT,
    IMAGE_SIZE,
    MAX_JOINT_STEP_DEG,
    PROMPT,
    clip_joint_command,
    gripper_intent,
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
OPEN_POSITION = 1000
PICK_SPEED = 500
PICK_FORCE = 200


class RobotCore:
    def __init__(self, dry):
        self.dry = dry
        self.lock = threading.Lock()
        self.clutch = bool(dry)
        self.drag = False
        self.waiting_reset = False
        self.ready = False
        self.latch = None
        self.gripper = -1.0
        self.link = None
        self.cameras = None
        self._q_deg = np.array([-6.41, -29.90, -31.74, 0.83, -96.71, -4.74], dtype=np.float64)

    def start(self, addr):
        if self.dry:
            print("[agx] dry robot: no controller and no cameras", flush=True)
            return
        if str(VDO_ROOT) not in sys.path:
            sys.path.insert(0, str(VDO_ROOT))
        if DEPS_ROOT.is_dir() and str(DEPS_ROOT) not in sys.path:
            sys.path.insert(0, str(DEPS_ROOT))
        from real.json_codec import apply_joint_axis_sign, decode_arm_state
        from real.json_link import JsonArmLink, parse_real_addr

        self._decode = decode_arm_state
        self._axis = apply_joint_axis_sign
        host, port = parse_real_addr(addr)
        self.link = JsonArmLink.connect(host, port, timeout_s=8.0)
        self._stop_drag(required=False)
        self._q_deg = self._measured_deg()
        self.cameras = {"image": _Camera("D435I"), "wrist": _Camera("D405")}
        print(f"[agx] controller {host}:{port} joints_deg {np.round(self._q_deg, 2).tolist()}", flush=True)

    def close(self):
        self._stop_drag(required=False)
        if self.cameras:
            for camera in self.cameras.values():
                camera.close()
        if self.link is not None:
            self.link.close()

    def on_key(self, key):
        key = key.strip().lower()[:1]
        with self.lock:
            if key == "r" and self.waiting_reset:
                self.clutch = True
                self.ready = True
                print("[agx] reset accepted, policy motion armed", flush=True)
            elif key == "g" and not self.waiting_reset:
                self.clutch = not self.clutch
                print(f"[agx] clutch {'ON' if self.clutch else 'OFF'}", flush=True)
            elif key == "t" and not self.waiting_reset:
                self._toggle_drag()
            elif key == "o":
                self._set_gripper(-1.0)
            elif key == "c":
                self._set_gripper(1.0)
            elif key in {"s", "f"} and not self.waiting_reset:
                self.latch = key
                print("[agx] episode label " + ("SUCCESS" if key == "s" else "FAILURE"), flush=True)

    def reset(self):
        with self.lock:
            self._stop_drag(required=False)
            self.latch = None
            self.ready = False
            self.waiting_reset = True
            self.clutch = self.dry
        self._set_gripper(-1.0)
        if self.dry:
            with self.lock:
                self.ready = True
                self.clutch = True
                self.waiting_reset = False
            return self.observe()
        print("[agx] 摆好零件后按 r 开始。回合中 g 暂停，t 拖动示教，s 成功，f 失败，o 张开，c 闭合。", flush=True)
        while True:
            with self.lock:
                if self.ready:
                    self.waiting_reset = False
                    break
            time.sleep(0.05)
        return self.observe()

    def observe(self):
        image, wrist = self._images()
        state = self._state()
        with self.lock:
            done = self.latch in {"s", "f"}
            success = self.latch == "s"
            if done:
                self.latch = None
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
        )
        return header, pack_images(image, wrist)

    def step(self, action):
        command = np.asarray(action, dtype=np.float64).reshape(-1)
        if command.shape != (7,) or not np.isfinite(command).all():
            raise ValueError("policy action must be 7 finite numbers")
        intent = self.gripper if abs(float(command[6])) < 1e-3 else gripper_intent(command[6])
        with self.lock:
            dragging = self.drag
            clutch = self.clutch
        if dragging:
            self._set_gripper(self.gripper)
            measured = radians_from_degrees(self._measured_deg())
            executed = np.concatenate((measured, [self.gripper])).astype(np.float64)
            return executed, "human"
        while not clutch and not self.dry:
            time.sleep(0.05)
            with self.lock:
                if self.drag:
                    return self.step(action)
                clutch = self.clutch
                if self.latch in {"s", "f"}:
                    break
        current = self._measured_deg()
        commanded = clip_joint_command(current, command[:6], MAX_JOINT_STEP_DEG)
        self._send_joints(commanded)
        self._set_gripper(intent)
        executed = np.concatenate((np.deg2rad(commanded), [self.gripper])).astype(np.float64)
        return executed, "policy"

    def _images(self):
        if self.dry:
            base = np.zeros((480, 640, 3), dtype=np.uint8)
            base[:, :, 1] = 180
            wrist = np.zeros((480, 640, 3), dtype=np.uint8)
            wrist[:, :, 0] = 180
            return pad_square(base), pad_square(wrist)
        return pad_square(self.cameras["image"].latest()), pad_square(self.cameras["wrist"].latest())

    def _state(self):
        joints = radians_from_degrees(self._measured_deg())
        return np.concatenate((joints, [self.gripper])).astype(np.float32)

    def _measured_deg(self):
        if self.dry or self.link is None:
            return self._q_deg.copy()
        raw = self.link.rpc({"command": "get_current_arm_state"}, timeout_s=1.0)
        state = self._decode(raw)
        if int(getattr(state, "arm_err", 0) or 0) or int(getattr(state, "sys_err", 0) or 0):
            raise RuntimeError(f"controller error arm={state.arm_err} sys={state.sys_err}")
        degrees = np.asarray(self._axis(state.joint), dtype=np.float64).reshape(6)
        if not np.isfinite(degrees).all():
            raise RuntimeError("non-finite joint feedback")
        self._q_deg = degrees
        return degrees.copy()

    def _send_joints(self, degrees):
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
        intent = gripper_intent(intent)
        if intent == self.gripper and not self.dry:
            return
        self.gripper = intent
        if self.dry or self.link is None:
            return
        if intent > 0:
            payload = {"command": "set_gripper_pick_on", "speed": PICK_SPEED, "force": PICK_FORCE, "block": False}
        else:
            payload = {"command": "set_gripper_position", "position": OPEN_POSITION, "block": False}
        try:
            self.link.rpc(payload, timeout_s=0.2)
        except TimeoutError:
            print("[agx] gripper command timed out; continuing", flush=True)

    def _toggle_drag(self):
        if self.drag:
            self._stop_drag(required=True)
            self.drag = False
            self.clutch = True
            print("[agx] drag teach OFF, policy resumes on the next step", flush=True)
            return
        self._start_drag()
        self.drag = True
        self.clutch = False
        print("[agx] drag teach ON: move the arm by hand", flush=True)

    def _start_drag(self):
        if self.dry:
            self._q_deg = self._q_deg + np.array([2.0, 0, 0, 0, 0, 0])
            return
        reply = self.link.rpc({"command": "start_drag_teach", "trajectory_record": 0}, timeout_s=3.0)
        if reply.get("command") != "start_drag_teach" or reply.get("drag_teach") is not True:
            raise RuntimeError(f"start_drag_teach was not confirmed: {reply}")

    def _stop_drag(self, required):
        if self.dry or self.link is None:
            return
        try:
            reply = self.link.rpc({"command": "stop_drag_teach"}, timeout_s=3.0)
        except Exception:
            if required:
                raise
            return
        if required and (reply.get("command") != "stop_drag_teach" or reply.get("drag_teach") is not True):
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
        self.pipe.start(config)
        self.frame = None
        self.stamp = 0.0
        self.lock = threading.Lock()
        self.alive = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.alive:
            try:
                frame = self.pipe.wait_for_frames(1000).get_color_frame()
            except RuntimeError:
                continue
            if not frame:
                continue
            rgb = np.asanyarray(frame.get_data())[:, :, ::-1].copy()
            with self.lock:
                self.frame = rgb
                self.stamp = time.monotonic()

    def latest(self, max_age=0.3):
        with self.lock:
            frame, stamp = self.frame, self.stamp
        if frame is None or time.monotonic() - stamp > max_age:
            raise RuntimeError("camera frame is stale")
        if frame.shape != (480, 640, 3):
            raise RuntimeError(f"unexpected camera shape {frame.shape}")
        return frame

    def close(self):
        self.alive = False
        try:
            self.pipe.stop()
        except Exception:
            pass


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
            key = sys.stdin.read(1)
            if key in {"q", "\x03"}:
                print("[agx] quit", flush=True)
                robot.close()
                os._exit(0)
            robot.on_key(key)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


def serve(robot, host, port):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    print(f"[agx] listening on {host}:{port}", flush=True)
    while True:
        conn, addr = server.accept()
        tcp_nodelay(conn)
        print(f"[agx] rollout connected from {addr}", flush=True)
        try:
            _serve_connection(robot, conn)
        except ConnectionError as exc:
            print(f"[agx] rollout connection closed: {exc}", flush=True)
        finally:
            conn.close()
            robot._stop_drag(required=False)


def _serve_connection(robot, conn):
    while True:
        header, _payload = recv_frame(conn)
        op = header["op"]
        if op == "ping":
            send_frame(conn, {"status": "success", "prompt": PROMPT, "image_size": IMAGE_SIZE})
        elif op == "operator":
            robot.on_key(str(header["key"]))
            send_frame(conn, {"status": "success"})
        elif op == "reset":
            obs_header, images = robot.reset()
            send_frame(conn, obs_header, images)
        elif op == "observe":
            obs_header, images = robot.observe()
            send_frame(conn, obs_header, images)
        elif op == "step":
            action, action_type = robot.step(header["action"])
            send_frame(conn, {
                "status": "success",
                "action": action.tolist(),
                "action_type": action_type,
            })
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
    args = parser.parse_args()
    robot = RobotCore(dry=args.dry_robot)
    robot.start(args.addr)
    threading.Thread(target=_keyboard, args=(robot,), daemon=True).start()
    try:
        serve(robot, args.host, args.port)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
