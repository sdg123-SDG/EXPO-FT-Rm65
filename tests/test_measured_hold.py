"""Offline tests for the operator's measured-pose hold. No controller connection."""
import json
import socket
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agx_robot import RobotCore


class MeasuredHold(unittest.TestCase):
    def setUp(self):
        # Use the installed encoder unchanged on AGX.
        try:
            from real.json_codec import encode_joint_deg
        except ModuleNotFoundError:
            codec = Mock(encode_joint_deg=lambda q: [round(float(v) * 1000) for v in q])
            substitute = patch.dict(sys.modules, {"real.json_codec": codec})
            substitute.start()
            self.addCleanup(substitute.stop)
        guard = patch.object(socket, "socket", side_effect=AssertionError("hardware access in offline test"))
        guard.start()
        self.addCleanup(guard.stop)
        self.arm = RobotCore(dry=False)
        self.arm.link = Mock()
        self.arm.link.rpc.return_value = {"command": "movej", "receive_state": True}
        self.arm.clutch = True
        self.joints = np.array([13.0, -32.123, 43.456, 0.5, -70.25, 12.0])
        self.arm._measured_deg_unlocked = Mock(side_effect=lambda: self.joints.copy())

    def commands(self):
        return [call.args[0] for call in self.arm.link.rpc.call_args_list]

    def test_failure_followed_by_reset(self):
        self.arm.on_key("f")
        self.assertEqual(self.arm.latch, "f")
        self.assertFalse(self.arm.clutch)
        self.assertTrue(self.arm.stop_confirmed)
        self.assertGreaterEqual(self.arm._measured_deg_unlocked.call_count, 4)
        self.arm._prepare_controller_unlocked()
        self.assertEqual(self.commands(), [dict(command="movej",
            joint=[13000, -32123, 43456, 500, -70250, 12000], v=10, r=0, trajectory_connect=0)])

    def test_pause_then_label_sends_one_hold(self):
        self.arm.link.rpc.return_value = {"receive_state": True}
        self.arm.link.recv_json.return_value = {"state": "current_trajectory_state", "trajectory_state": True}
        self.arm.on_key("g")
        self.assertTrue(self.arm.paused and self.arm.stop_confirmed)
        self.assertEqual(self.arm.step(None, "policy")[1], "hold")
        self.arm.on_key("s")
        self.assertEqual(self.arm.latch, "s")
        self.assertEqual(len(self.commands()), 1)

    def test_unconfirmed_ack_preserves_failure_and_blocks_motion(self):
        for reply in ({"command": "movej"}, {"command": "movej", "receive_state": False},
                      {"command": "movej", "movej": True, "arm_err": 3}):
            with self.subTest(reply=reply):
                self.arm.link.rpc.return_value = reply
                self.arm._end_episode_unlocked("f")
                self.assertFalse(self.arm.stop_confirmed)
                self.assertEqual(self.arm.latch, "f")
                self.assertEqual(self.arm.step(None, "policy")[1], "hold")
        self.assertEqual([p["command"] for p in self.commands()], ["movej"] * 3)

    def test_feedback_that_never_settles_stays_blocked(self):
        positions = iter([self.joints] + [self.joints + (0.02 if i % 2 else 0) for i in range(500)])
        self.arm._measured_deg_unlocked.side_effect = lambda: next(positions)
        self.arm.on_key("f")
        self.assertFalse(self.arm.stop_confirmed)
        self.assertIsNotNone(self.arm.fault)
        self.assertEqual([p["command"] for p in self.commands()], ["movej"])

    def test_lost_feedback_sends_no_joint_target(self):
        link = self.arm.link
        self.arm._measured_deg_unlocked.side_effect = ConnectionResetError("feedback lost")
        self.arm.on_key("g")
        self.assertTrue(self.arm.paused)
        self.assertFalse(self.arm.clutch or self.arm.stop_confirmed)
        self.assertIsNone(self.arm.link)
        link.rpc.assert_not_called()

    def test_agx_sdk_wire_roundtrip(self):
        try:
            from real.json_link import JsonArmLink
        except ModuleNotFoundError:
            self.skipTest("AGX controller SDK is not installed")
        from replay_joint_commands import MemorySocket

        class HoldSocket(MemorySocket):
            def sendall(self, wire):
                payload = json.loads(wire)
                if payload["command"] != "movej":
                    return super().sendall(wire)
                self.sent.append(payload)
                self.reply = (b'{"state":"joint_state","joint":[0,0,0,0,0,0]}\r\n'
                              b'{"receive_state":true}\r\n'
                              b'{"state":"current_trajectory_state","trajectory_state":true}\r\n')

        wire = HoldSocket()
        wire.feedback = [13000, -32123, 43456, 500, -70250, 12000]
        arm = RobotCore(dry=False)
        arm.link = JsonArmLink(wire)
        arm.clutch = True
        arm.on_key("g")
        arm.on_key("f")
        arm._prepare_controller_unlocked()
        self.assertTrue(arm.stop_confirmed)
        self.assertEqual(arm.latch, "f")
        self.assertEqual(wire.sent, [dict(command="movej", joint=wire.feedback, v=10, r=0, trajectory_connect=0)])


if __name__ == "__main__":
    unittest.main()
