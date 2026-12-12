"""Offline tests for the operator's measured-pose hold. No controller connection."""
import json
import socket
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agx_robot import RobotCore, RolloutDisconnected, _send_gripper_command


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

    def idle(self, joints):
        return {"state": "arm_current_trajectory", "type": "none",
                "data": np.rint(joints * 1000).astype(int).tolist()}

    def pause_for_handoff(self, latency=0.):
        self.now = 10.

        def advance(seconds):
            self.now += seconds

        def feedback():
            advance(latency)
            return self.joints.copy()

        for clock in (patch("agx_robot.time.monotonic", lambda: self.now),
                      patch("agx_robot.time.monotonic_ns", lambda: round(self.now * 1e9)),
                      patch("agx_robot.time.sleep", advance)):
            clock.start()
            self.addCleanup(clock.stop)
        self.arm._measured_deg_unlocked.side_effect = feedback
        self.arm.on_key("g")
        self.assertTrue(self.arm.paused and self.arm.stop_confirmed)
        self.assertGreaterEqual(self.arm._measured_deg_unlocked.call_count, 4)
        self.arm._measured_deg_unlocked.reset_mock()
        self.arm.link.rpc.return_value = {"command": "start_drag_teach", "drag_teach": True}

    def test_quick_teach_extends_verified_pause_with_one_new_sample(self):
        self.pause_for_handoff(latency=.03)
        # 30 ms pre-hold read, then three replies spanning 100 ms. The two
        # intervals already include the time spent in each controller call.
        self.assertAlmostEqual(self.now, 10.16)
        self.arm.on_key("t")
        self.assertTrue(self.arm.drag)
        self.arm._measured_deg_unlocked.assert_called_once()
        self.assertAlmostEqual(self.now, 10.19)
        self.assertEqual([p["command"] for p in self.commands()], ["movej", "start_drag_teach"])

    def test_teach_after_pause_window_expires_rechecks_stillness(self):
        self.pause_for_handoff()
        self.now += .301
        self.arm.on_key("t")
        self.assertTrue(self.arm.drag)
        self.assertGreaterEqual(self.arm._measured_deg_unlocked.call_count, 3)

    def test_new_connection_cannot_reuse_old_pause_window(self):
        self.pause_for_handoff()
        self.arm.link = Mock()
        self.arm.link.rpc.return_value = {"command": "start_drag_teach", "drag_teach": True}
        self.arm.on_key("t")
        self.assertTrue(self.arm.drag)
        self.assertGreaterEqual(self.arm._measured_deg_unlocked.call_count, 3)

    def test_new_epoch_cannot_reuse_old_pause_window(self):
        self.pause_for_handoff()
        self.arm.motion_epoch += 1
        self.arm.on_key("t")
        self.assertTrue(self.arm.drag)
        self.assertGreaterEqual(self.arm._measured_deg_unlocked.call_count, 3)

    def test_drift_seen_by_paused_heartbeat_invalidates_old_window(self):
        self.pause_for_handoff()
        shifted = self.joints.copy()
        shifted[0] += .02
        codec = Mock()
        codec.decode_arm_state.return_value = Mock(joint=shifted, arm_err=0, sys_err=0)
        with patch.dict(sys.modules, {"real.json_codec": codec}):
            RobotCore._measured_deg_unlocked(self.arm)
        self.arm.on_key("t")
        self.assertTrue(self.arm.drag)
        self.assertGreaterEqual(self.arm._measured_deg_unlocked.call_count, 3)

    def test_quick_teach_never_accepts_stale_new_feedback(self):
        self.pause_for_handoff()
        def stale():
            self.now += .301
            return self.joints.copy()
        self.arm._measured_deg_unlocked.side_effect = stale
        self.arm.link.rpc.return_value = {"command": "set_arm_slow_stop", "arm_slow_stop": True}
        self.arm.on_key("t")
        self.assertTrue(self.arm.paused)
        self.assertFalse(self.arm.drag or self.arm.stop_confirmed or self.arm.clutch)
        self.assertEqual([p["command"] for p in self.commands()], ["movej", "set_arm_slow_stop"])

    def test_pause_then_teach_uses_settled_pose_not_pre_braking_pose(self):
        for delta in (0.054, 0.062, 0.101):
            with self.subTest(delta=delta):
                arm = self.arm
                arm.link.reset_mock()
                arm.held_degrees = None
                arm.clutch = True
                arm.replan_hold = False
                stopped = self.joints.copy()
                stopped[1] += delta
                arm._measured_deg_unlocked.side_effect = [self.joints] + [stopped] * 20
                arm.link.rpc.side_effect = [
                    {"command": "movej", "receive_state": True}, self.idle(stopped),
                    {"command": "start_drag_teach", "drag_teach": True},
                    self.idle(stopped),
                ]
                arm.link.recv_json.return_value = {"command": "stop_drag_teach", "drag_teach": True}
                arm.on_key("g")
                self.assertTrue(arm.paused and arm.stop_confirmed)
                np.testing.assert_allclose(arm.held_degrees, stopped)
                for _ in range(20):
                    arm.on_key("t")
                self.assertTrue(arm.drag and not arm.clutch)
                arm.on_key("g")
                self.assertTrue(arm.replan_hold and not arm.drag and not arm.clutch)
                self.assertEqual([p["command"] for p in self.commands()],
                                 ["movej", "get_arm_current_trajectory", "start_drag_teach", "stop_drag_teach"])
                arm.link.recv_json.assert_called_once()

    def test_drift_between_pause_and_teach_requires_current_idle_feedback(self):
        arm = self.arm
        arm.on_key("g")
        arm._measured_deg_unlocked.reset_mock()
        self.joints[2] += 0.101
        arm.link.rpc.side_effect = [self.idle(self.joints), {"command": "start_drag_teach", "drag_teach": True}]
        arm.on_key("t")
        self.assertTrue(arm.drag and not arm.clutch)
        self.assertGreaterEqual(arm._measured_deg_unlocked.call_count, 4)
        self.assertEqual([p["command"] for p in self.commands()],
                         ["movej", "get_arm_current_trajectory", "start_drag_teach"])

    def test_lost_stop_reply_with_interleaved_feedback_and_settling(self):
        arm = self.arm
        arm.slow_stop_acknowledged = False
        arm.clutch = arm.stop_confirmed = False
        arm.paused = True
        old = self.joints.copy()
        old[3] -= 0.153
        arm.link.rpc.side_effect = [
            {"command": "set_gripper", "state": True}, self.idle(old), self.idle(self.joints)]
        arm.link.recv_json.side_effect = [self.idle(old), {"command": "stop_drag_teach", "drag_teach": True}]
        arm._prepare_controller_unlocked()
        self.assertTrue(arm.paused and arm.stop_confirmed)
        self.assertFalse(arm.drag or arm.clutch or arm._motion_enabled_unlocked())
        np.testing.assert_allclose(arm.held_degrees, self.joints)
        self.assertEqual([p["command"] for p in self.commands()],
                         ["get_arm_current_trajectory", "stop_drag_teach", "get_arm_current_trajectory"])

    def test_hold_discrepancy_cannot_hide_busy_inconsistent_or_invalid_planner(self):
        reference = self.joints.copy()
        reference[1] += 0.062
        for reply in (dict(self.idle(self.joints), type="movej"), self.idle(reference),
                      self.idle([200.0] * 6), self.idle([0.0]), dict(self.idle(self.joints), arm_err=1)):
            with self.subTest(reply=reply):
                self.arm.held_degrees = reference
                self.arm.link.rpc.return_value = reply
                self.assertFalse(self.arm._hold_current_pose_unlocked())
                self.assertFalse(self.arm.stop_confirmed or self.arm._motion_enabled_unlocked())
        self.assertTrue(all(p["command"] == "get_arm_current_trajectory" for p in self.commands()))

    def test_stale_or_out_of_range_feedback_cannot_confirm_hold(self):
        with patch("agx_robot.time.monotonic_ns", side_effect=[0, 301_000_000]):
            self.assertFalse(self.arm._hold_current_pose_unlocked())
        self.joints[0] = 200
        self.assertFalse(self.arm._hold_current_pose_unlocked())
        self.assertFalse(self.arm.stop_confirmed)
        self.arm.link.rpc.assert_not_called()

    def test_large_uncommanded_jump_cannot_be_accepted_as_a_settling_offset(self):
        self.arm.held_degrees = self.joints.copy()
        self.joints[0] += 10
        self.arm.link.rpc.return_value = self.idle(self.joints)
        self.assertFalse(self.arm._hold_current_pose_unlocked())
        self.assertFalse(self.arm.stop_confirmed)
        self.arm.link.rpc.assert_not_called()

    def test_gripper_completion_is_not_a_joint_hold_ack(self):
        self.arm.link.rpc.return_value = {"state": "current_trajectory_state", "device": 1, "trajectory_state": True}
        self.arm.link.recv_json.side_effect = TimeoutError("no joint response")
        self.assertFalse(self.arm._hold_current_pose_unlocked())
        self.arm.link.recv_json.assert_called_once()
        self.assertFalse(self.arm.stop_confirmed)

    def test_drag_ack_must_match_and_cannot_override_explicit_rejection(self):
        arm = self.arm
        arm.link.rpc.return_value = self.idle(self.joints)
        arm.link.recv_json.side_effect = [
            {"command": "stop_drag_teach", "drag_teach": True},
            {"command": "start_drag_teach", "drag_teach": True},
            {"command": "stop_drag_teach", "drag_teach": False},
            {"command": "stop_drag_teach", "drag_teach": True},
        ]
        arm._start_drag_unlocked()
        with self.assertRaisesRegex(RuntimeError, "stop_drag_teach was not confirmed"):
            arm._stop_drag_unlocked(required=True)
        self.assertEqual(arm.link.recv_json.call_count, 3)
        arm.link.recv_json.side_effect = TimeoutError("no reply")
        with self.assertRaises(TimeoutError):
            arm._stop_drag_unlocked(required=True)
        self.assertEqual([p["command"] for p in self.commands()],
                         ["start_drag_teach", "stop_drag_teach", "stop_drag_teach"])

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
                with self.arm.command_lock:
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

    def test_teach_precheck_timeout_waits_for_stop_then_fresh_operator_key(self):
        arm = self.arm
        arm.recorded_steps = 50
        arm.last_observation = (np.zeros(7), {}, b"cached")
        arm.on_key("g")
        epoch = arm.motion_epoch
        arm.link.rpc.side_effect = [
            {"command": "set_arm_slow_stop", "arm_slow_stop": True},
            {"command": "start_drag_teach", "drag_teach": True},
            {"command": "stop_drag_teach", "drag_teach": True},
        ]
        with patch.object(arm, "_verify_hold_unlocked", side_effect=TimeoutError("joint feedback did not settle")):
            arm.on_key("t")
        self.assertTrue(arm.paused)
        self.assertFalse(arm.stop_confirmed or arm.drag or arm.clutch or arm.episode_closed)
        self.assertTrue(arm.slow_stop_acknowledged)
        for key in "rtg":
            arm.on_key(key)
        self.assertEqual(arm.step(None, "policy", epoch)[1], "hold")
        for _ in range(2):
            header, _ = arm.observe()
            self.assertTrue(header["paused"] and header["stop_confirmed"])
            self.assertFalse(header["done"] or header["device_fault"] or header["motion_enabled"])
        self.assertEqual(arm.recorded_steps, 50)
        self.assertEqual([p["command"] for p in self.commands()], ["movej", "set_arm_slow_stop"])
        arm.on_key("t")
        self.assertTrue(arm.drag)
        arm.on_key("g")
        self.assertTrue(arm.replan_hold)
        self.assertFalse(arm.clutch or arm.drag or arm.episode_closed)
        self.assertEqual(arm.step(None, "hold", arm.motion_epoch)[1], "hold")
        self.assertTrue(arm._motion_enabled_unlocked())

    def test_missing_teach_stop_ack_requires_idle_and_fresh_feedback(self):
        arm = self.arm
        arm.last_observation = (np.zeros(7), {}, b"cached")
        arm.on_key("g")
        old = arm.link
        old.rpc.side_effect = TimeoutError("timed out")
        with patch.object(arm, "_verify_hold_unlocked", side_effect=TimeoutError("joint feedback did not settle")):
            arm.on_key("t")
        self.assertFalse(arm.slow_stop_acknowledged)
        self.assertIsNone(arm.link)
        busy = Mock()
        busy.rpc.return_value = {"state": "arm_current_trajectory", "type": "movej"}
        idle = Mock()
        idle.rpc.side_effect = [
            {"state": "arm_current_trajectory", "type": "none",
             "data": np.rint(self.joints * 1000).astype(int).tolist()},
            {"command": "stop_drag_teach", "drag_teach": True},
            {"command": "start_drag_teach", "drag_teach": True},
        ]
        with patch.object(arm, "_connect_controller", side_effect=[busy, idle]):
            for confirmed in (False, True):
                arm.next_probe = 0
                header, _ = arm.observe()
                self.assertTrue(header["paused"] and header["observation_cached"])
                self.assertEqual(header["stop_confirmed"], confirmed)
                self.assertFalse(header["done"] or header["device_fault"] or header["motion_enabled"])
                if not confirmed:
                    for key in "gtr":
                        arm.on_key(key)
                    self.assertFalse(arm.drag or arm.clutch)
        self.assertEqual([c.args[0]["command"] for c in old.rpc.call_args_list], ["movej", "set_arm_slow_stop"])
        busy.rpc.assert_called_once_with({"command": "get_arm_current_trajectory"}, timeout_s=1.0)
        self.assertFalse(arm.drag or arm.clutch)
        arm.on_key("t")
        self.assertTrue(arm.drag and not arm.episode_closed)
        self.assertEqual([p["command"] for p in self.commands()],
                         ["get_arm_current_trajectory", "stop_drag_teach", "start_drag_teach"])

    def test_label_during_teach_stop_wait_never_sends_another_target(self):
        arm = self.arm
        arm.on_key("g")
        arm.link.rpc.return_value = {"command": "set_arm_slow_stop", "arm_slow_stop": True}
        with patch.object(arm, "_verify_hold_unlocked", side_effect=TimeoutError("joint feedback did not settle")):
            arm.on_key("t")
        arm.on_key("f")
        header, _ = arm.observe()
        self.assertTrue(header["done"])
        self.assertFalse(header["device_fault"] or header["success"] or header["motion_enabled"])
        self.assertEqual([p["command"] for p in self.commands()], ["movej", "set_arm_slow_stop"])

    def test_quit_after_teaching_holds_the_new_pose(self):
        def reply(payload, **kwargs):
            command = payload["command"]
            if command in ("start_drag_teach", "stop_drag_teach"):
                return {"command": command, "drag_teach": True}
            self.assertEqual(command, "movej")
            return {"command": command, "movej": True}

        link = self.arm.link
        link.rpc.side_effect = reply
        self.arm.on_key("g")
        self.arm.on_key("t")
        self.joints[0] += 7.
        self.arm.close()
        with self.assertRaises(RolloutDisconnected):
            self.arm.reset()
        self.arm.revoke("late socket close")
        self.arm.close()
        packets = [call.args[0] for call in link.rpc.call_args_list]
        self.assertEqual([p["command"] for p in packets],
                         ["movej", "start_drag_teach", "stop_drag_teach", "movej"])
        self.assertEqual(packets[-1]["joint"][0], 20000)
        self.assertFalse(self.arm.clutch or self.arm.drag)
        self.assertTrue(self.arm.stop_confirmed)

    def test_fault_slow_stop_requires_matching_ack_and_settled_feedback(self):
        ack = {"command": "set_arm_slow_stop", "arm_slow_stop": True}
        self.arm.link.rpc.return_value = {"command": "set_gripper", "state": True}
        self.arm.link.recv_json.return_value = ack
        self.arm.revoke("rollout disconnected")
        self.assertTrue(self.arm.stop_confirmed)
        self.assertFalse(self.arm.clutch)
        self.assertEqual(self.commands(), [{"command": "set_arm_slow_stop"}])
        self.assertGreaterEqual(self.arm._measured_deg_unlocked.call_count, 3)
        for reply in (dict(ack, arm_slow_stop=False), dict(ack, arm_err=1),
                      {"command": "set_arm_slow_stop"}, {"arm_stop": True}):
            with self.subTest(reply=reply):
                self.arm.slow_stop_acknowledged = None  # independent fault
                self.arm.link.rpc.return_value = reply
                self.arm.link.recv_json.side_effect = TimeoutError("no matching ACK")
                self.assertFalse(self.arm._confirm_slow_stop_unlocked())
                self.assertFalse(self.arm.stop_confirmed)
        self.arm.slow_stop_acknowledged = None
        self.arm.link.rpc.return_value = ack
        self.arm._measured_deg_unlocked.side_effect = ConnectionError("no joint feedback")
        self.assertFalse(self.arm._confirm_slow_stop_unlocked())
        self.assertFalse(self.arm.stop_confirmed)
        self.assertFalse(self.arm._motion_enabled_unlocked())
        count = len(self.commands())
        self.arm._measured_deg_unlocked.side_effect = lambda: self.joints.copy()
        self.assertTrue(self.arm._confirm_slow_stop_unlocked())
        self.assertEqual(len(self.commands()), count)

    def test_no_repeated_slow_stop_on_ambiguous_timeout(self):
        link = self.arm.link
        link.rpc.side_effect = TimeoutError("no reply")
        self.arm.revoke("lost rollout in motion")
        self.arm._disconnect_unlocked()
        restored = Mock()
        restored.rpc.return_value = {"state": "arm_current_trajectory", "type": "movej"}
        with patch.object(self.arm, "_connect_controller", return_value=restored):
            for _ in range(3):
                with self.assertRaisesRegex(RuntimeError, "idle trajectory unconfirmed"):
                    self.arm._prepare_controller_unlocked()
            self.arm.close()
        self.assertEqual([c.args[0] for c in restored.rpc.call_args_list],
                         [{"command": "get_arm_current_trajectory"}] * 3)
        self.assertEqual([c.args[0] for c in link.rpc.call_args_list], [{"command": "set_arm_slow_stop"}])
        self.assertFalse(self.arm.stop_confirmed or self.arm.clutch)

    def test_fast_stop_cannot_reach_the_sdk_socket(self):
        try:
            from insert_controller_link import InsertControllerLink
        except ModuleNotFoundError as exc:
            if exc.name not in {"real", "real.json_link"}:
                raise
            self.skipTest("AGX controller SDK is not installed")
        wire = Mock()
        link = InsertControllerLink(wire)
        for send in (link.rpc, link.send_stream, lambda p: _send_gripper_command(link, p)):
            with self.assertRaises(ValueError):
                send({"command": "set_arm_stop"})
        wire.sendall.assert_not_called()

    def test_malformed_controller_replies_only_retry_joint_reads(self):
        try:
            from insert_controller_link import InsertControllerLink
        except ModuleNotFoundError as exc:
            if exc.name not in {"real", "real.json_link"}:
                raise
            self.skipTest("AGX controller SDK is not installed")
        from replay_joint_commands import MemorySocket

        class NoisyWire(MemorySocket):
            def __init__(self, replies):
                super().__init__()
                self.replies = iter(replies)

            def sendall(self, wire):
                payload = json.loads(wire)
                self.sent.append(payload)
                if payload["command"] in {"get_current_arm_state", "stop_drag_teach"}:
                    self.reply = next(self.replies)

            def recv(self, size):
                if not self.reply:
                    raise TimeoutError("no further reply")
                return super().recv(size)

        malformed = b'{"state":"current_arm_state",\r\n'
        feedback = {"state": "current_arm_state", "arm_state": {
            "joint": [13000, -32123, 43456, 500, -70250, 12000], "pose": [0] * 6,
        }}
        state_reply = json.dumps(feedback).encode() + b"\r\n"
        stop_reply = b'{"command":"stop_drag_teach","drag_teach":true}\r\n'
        trajectory = json.dumps(self.idle(self.joints)).encode() + b"\r\n"
        wire = NoisyWire([malformed, state_reply, malformed + trajectory + stop_reply, malformed])
        self.arm.link = InsertControllerLink(wire)
        self.arm._measured_deg_unlocked = RobotCore._measured_deg_unlocked.__get__(self.arm)
        action = np.r_[np.deg2rad(self.joints), 1.0]
        executed, mode = self.arm.step(action, "policy")
        self.assertEqual(mode, "policy")
        self.assertEqual(executed[6], 1.0)
        self.assertIsNone(self.arm.fault)
        self.arm._stop_drag_unlocked(required=True)
        with self.assertRaises(TimeoutError):
            self.arm._stop_drag_unlocked(required=True)
        self.assertEqual([p["command"] for p in wire.sent], [
            "get_current_arm_state", "get_current_arm_state", "set_gripper_pick_on", "movej_canfd",
            "stop_drag_teach", "stop_drag_teach",
        ])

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
