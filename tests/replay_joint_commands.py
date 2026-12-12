"""Offline 50k regression. Export scalar records on the dataset host, verify on AGX.

Only joints, gripper intent and reference vectors go over stdin/stdout.
The verification uses the deployed JSON codec and transport with an in-memory socket.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def export(project):
    import pyarrow.parquet as pq

    audit = project / "data/insert_gripper_direction_audit"
    manifest = json.loads((audit / "manifest.json").read_text())
    source = Path(manifest["source"])
    dataset = project / "data/hf_lerobot" / manifest["repo"]
    files = sorted((dataset / "data").glob("chunk-*/episode_*.parquet"))
    sessions = [s for s in manifest["sessions"] if s["train_frames"]]
    assert len(sessions) == len(files) == manifest["episodes"]
    count = 0
    for ep, (entry, parquet) in enumerate(zip(sessions, files)):
        session = source / entry["session"]
        command = {}
        with (session / "transport.jsonl").open() as f:
            for line in f:
                event = json.loads(line)
                if event["type"] == "tx_complete" and event["payload"]["command"] in ("movej", "movej_canfd"):
                    command[event["wall_time_ns"]] = event["payload"]["joint"]
        with (session / "robot.csv").open() as f:
            measured = {
                int(row["timestamp_unix_ns"]): [round(float(row[f"joint_{i}_deg"]) * 1000) for i in range(1, 7)]
                for row in csv.DictReader(f) if row["event"] in ("feedback", "joint_feedback") and row["joint_1_deg"]
            }
        with (audit / (session.name + ".csv")).open() as f:
            aligned = [row for row in csv.DictReader(f) if row["used_for_sft"] == "1"]
        samples = pq.read_table(parquet, columns=["state", "actions"]).to_pydict()
        assert len(aligned) == len(samples["actions"]) == entry["train_frames"]
        for row, state, action in zip(aligned, samples["state"], samples["actions"]):
            assert int(row["feedback_ns"]) <= int(row["image_ns"]) and int(row["arm_ns"]) <= int(row["image_ns"])
            record = [ep, measured[int(row["feedback_ns"])], command[int(row["arm_ns"])],
                      float(row["gripper_label"]), state, action]
            print(json.dumps(record, separators=(",", ":")))
            count += 1
    assert count == manifest["frames"]
    print(json.dumps({"frames": count, "episodes": len(sessions)}))


class MemorySocket:
    """Only the request types used by the offline path are accepted."""
    def __init__(self):
        self.timeout = None
        self.feedback = None
        self.reply = b""
        self.sent = []

    def settimeout(self, timeout):
        self.timeout = timeout

    def gettimeout(self):
        return self.timeout

    def sendall(self, wire):
        assert wire.endswith(b"\r\n")
        payload = json.loads(wire)
        if payload["command"] == "get_current_arm_state":
            reply = {"state": "current_arm_state", "arm_state": {"joint": self.feedback, "pose": [0] * 6}}
            self.reply += json.dumps(reply).encode() + b"\r\n"
        elif payload["command"] in ("movej_canfd", "set_gripper_position", "set_gripper_pick_on"):
            self.sent.append(payload)
            if payload["command"] != "movej_canfd":
                # As on the shared controller socket, a generic ACK may precede
                # the next joint reply. The transport must separate them.
                self.reply += b'{"command":"set_gripper","state":true}\r\n'
        else:
            raise AssertionError(payload)

    def recv(self, size):
        data, self.reply = self.reply[:size], self.reply[size:]
        return data


class ReplayClock:
    """Advance controller send slots without waiting for wall-clock time."""
    def __init__(self):
        self.now = time.monotonic()

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert seconds >= 0
        self.now += seconds


class RecordedCamera:
    """Supply a fresh pair at the feedback time without opening a camera."""
    def cover(self, timestamp, source):
        assert source == "D405"
        self.wrist_ns = time.time_ns()
        assert self.wrist_ns >= timestamp
        return self.wrist_ns

    def frame_at(self, timestamp, *, anchor):
        stamp = time.time_ns() if anchor else self.wrist_ns
        if anchor:
            assert stamp >= timestamp
        else:
            assert stamp <= timestamp
        return stamp, np.zeros((8, 8, 3), dtype=np.uint8)


def verify():
    from agx_robot import DEPS_ROOT, VDO_ROOT, RobotCore
    sys.path[:0] = [str(DEPS_ROOT), str(VDO_ROOT)]
    from insert_controller_link import InsertControllerLink

    sock = MemorySocket()
    robot = RobotCore(dry=False)
    robot.link = InsertControllerLink(sock)
    robot.link.gripper_listener = robot.grip.receive
    robot.clutch = True
    robot.cameras = {"image": RecordedCamera(), "wrist": RecordedCamera()}
    clock = ReplayClock()
    last_pair = (0, 0)
    previous_grip = None
    episodes = set()
    frames = clipped = max_delta = grip_packets = 0
    footer = None
    with patch("socket.socket", side_effect=AssertionError("offline test opened a socket")), \
         patch("socket.create_connection", side_effect=AssertionError("offline test dialed a host")), \
         patch("time.monotonic", clock.monotonic), patch("time.sleep", clock.sleep):
        for line in sys.stdin:
            record = json.loads(line)
            if isinstance(record, dict):
                assert footer is None
                footer = record
                continue
            assert footer is None
            ep, measured, target, grip, state, action = record
            sock.feedback = measured
            # This regression checks individual conversions. Give each sample
            # its own gripper slot, independent of CPU speed while replaying.
            clock.sleep(0.2)
            sock.sent.clear()
            accepted = robot._set_gripper(grip)
            assert accepted
            header, _ = robot.observe()
            assert not header["device_fault"] and header["motion_enabled"] and not header["observation_cached"]
            assert robot.grip.ack is True and not robot.grip.inflight, "missing simulated gripper ACK"
            if grip != previous_grip:
                expected_grip = ({"command": "set_gripper_pick_on", "speed": 500, "force": 500, "block": False}
                                 if grip > 0 else {"command": "set_gripper_position", "position": 1000, "block": False})
                assert sock.sent == [expected_grip]
                previous_grip = grip
                grip_packets += 1
            else:
                assert not sock.sent, "unexpected duplicate gripper packet after ACK"
            pair = header["image_ns"], header["wrist_ns"]
            assert all(stamp > previous for stamp, previous in zip(pair, last_pair))
            assert header["feedback_ns"] <= header["wrist_ns"] <= header["image_ns"]
            assert header["gripper_ns"] <= header["image_ns"]
            last_pair = pair
            np.testing.assert_allclose(header["state"], state, rtol=0, atol=3e-7)
            np.testing.assert_allclose(np.rad2deg(action[:6]) * 1000, target, rtol=0, atol=0.02)
            assert action[6] == state[6] == grip
            if ep not in episodes:
                robot.drag = True
                human, mode = robot.step([], "hold")
                assert mode == "human"
                np.testing.assert_allclose(human, state, rtol=0, atol=3e-7)
                robot.drag = False
            sock.sent.clear()
            executed, mode = robot.step(action, "policy")
            assert mode == "policy" and len(sock.sent) == 1
            current = np.asarray(measured)
            delta = np.asarray(target) - current
            expected = current + np.clip(delta, -8000, 8000)
            assert sock.sent[0] == {"command": "movej_canfd", "joint": expected.tolist(), "follow": False}
            np.testing.assert_allclose(np.rad2deg(executed[:6]) * 1000, expected, rtol=0, atol=0.02)
            assert executed[6] == grip
            if frames == 0:
                print(f"first feedback={measured} target={target} packet={sock.sent[0]['joint']} (millidegrees)")
            clipped += int(np.any(abs(delta) > 8000))
            max_delta = max(max_delta, int(np.max(abs(expected - current))))
            episodes.add(ep)
            frames += 1
    assert frames and footer == {"frames": frames, "episodes": len(episodes)}, "incomplete record stream"
    print(f"PASS episodes={len(episodes)} frames={frames} clipped_frames={clipped} "
          f"max_step_deg={max_delta/1000} gripper_packets={grip_packets}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "verify"])
    parser.add_argument("--project", type=Path, default=Path("/root/disk/Residual-RL/EXPO-FT-libero90-task1"))
    args = parser.parse_args()
    if args.mode == "export":
        export(args.project)
    else:
        verify()
