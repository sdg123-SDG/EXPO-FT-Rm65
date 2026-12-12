"""Offline startup and reconnect regression, including the AGX field bridge."""
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agx_robot import ObservationUnavailable, RobotCore, RolloutDisconnected
from scripts import insert_startup_home as home
from scripts import start_insert as launcher


class StartupRouting(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows operator console")
    def test_ssh_cannot_attach_to_operator_keyboard(self):
        with patch.object(launcher.subprocess, "Popen") as popen:
            popen.return_value.stdout = ()
            launcher.ssh_session("agx", [], "unused", "unused", queue.Queue())
        self.assertEqual(popen.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)

    def start(self, dry=False, reattach=False, exit_code=0):
        with patch("agx_robot._Camera"), patch.dict(sys.modules, {"real.json_link": Mock()}), \
                patch("agx_robot.subprocess.Popen") as popen:
            popen.return_value.wait.return_value = exit_code
            robot = RobotCore(dry=dry)
            robot.start("192.0.2.1:8080", reattach=reattach)
            return robot, popen

    def test_new_launch_waits_for_home_before_operator(self):
        robot, popen = self.start()
        popen.assert_called_once()
        popen.return_value.wait.assert_called_once()
        self.assertFalse(robot.clutch or robot.ready)
        self.assertTrue(robot.home_hold_pending)

    def test_home_timeout_retries_only_joint_readback(self):
        robot, _ = self.start()
        joints = np.array(home.TARGET_CONTROLLER_DEG)
        link = Mock()
        attempts = []
        def peer():
            attempts.append(robot.waiting_reset)
            if robot.waiting_reset:
                self.assertTrue(robot.stop_confirmed)
                self.assertFalse(robot.clutch or robot.ready or robot.learner_released)
                raise RolloutDisconnected("reached waiting for r")
            if len(attempts) > 3:
                self.fail("reset did not reach operator confirmation")
        with patch.object(robot, "_connect_controller", return_value=link), \
                patch.object(robot, "_measured_deg_unlocked", side_effect=[TimeoutError("no feedback")] + [joints]*4):
            with self.assertRaisesRegex(RolloutDisconnected, "reached waiting for r"):
                robot.reset(peer)
        self.assertFalse(robot.home_hold_pending)
        link.rpc.assert_not_called()

    def test_stable_pose_outside_home_tolerance_does_not_release_policy(self):
        robot, _ = self.start()
        link = robot.link = Mock()
        with patch.object(robot, "_measured_deg_unlocked", return_value=np.array(home.TARGET_CONTROLLER_DEG) + 1):
            with self.assertRaises(TimeoutError):
                robot._prepare_controller_unlocked()
        self.assertTrue(robot.home_hold_pending)
        self.assertFalse(robot.stop_confirmed or robot.waiting_reset or robot.clutch)
        robot.close()
        link.rpc.assert_not_called()

    def test_sdk_reset_with_silent_slow_stop(self):
        robot, _ = self.start()
        try:
            from insert_controller_link import InsertControllerLink
        except ModuleNotFoundError as exc:
            if exc.name not in {"real", "real.json_link"}:
                raise
            self.skipTest("AGX controller SDK is not installed")
        from replay_joint_commands import MemorySocket

        wire = MemorySocket()
        # Raw millidegrees from the 21:40 successful startup inventory.
        wire.feedback = [-6425, -29910, -31695, 828, -96675, -4902]
        commands = []
        def send(packet):
            command = json.loads(packet)["command"]
            commands.append(command)
            if command == "set_arm_slow_stop":
                raise TimeoutError("no slow-stop reply")
            MemorySocket.sendall(wire, packet)
        wire.sendall = send
        def operator():
            self.assertNotIn("set_arm_slow_stop", commands)
            if robot.waiting_reset and not robot.ready:
                self.assertGreaterEqual(len(commands), 3)
                self.assertEqual(set(commands), {"get_current_arm_state"})
                self.assertFalse(robot.clutch or robot.learner_released)
                robot.on_key("r")
        with patch.object(robot, "_connect_controller", return_value=InsertControllerLink(wire)), \
                patch.object(robot, "observe", return_value=({"device_fault": False}, b"")):
            robot.reset(operator)
        self.assertTrue(robot.ready)
        self.assertFalse(robot.clutch or robot.learner_released)
        self.assertEqual([c for c in commands if c != "get_current_arm_state"], ["set_gripper_position"])

    def test_reconnect_and_simulated_launch_skip_home(self):
        for dry, reattach in [(False, True), (True, False), (True, True)]:
            with self.subTest(dry=dry, reattach=reattach):
                robot, popen = self.start(dry=dry, reattach=reattach)
                popen.assert_not_called()
                self.assertFalse(robot.home_hold_pending)
                if reattach:
                    self.assertFalse(robot.initial_scene_pending)

    def test_first_invalid_frame_reacquires_without_another_key_or_open(self):
        robot = RobotCore(dry=False)
        robot._prepare_controller_unlocked = Mock()
        robot._measured_deg_unlocked = Mock(return_value=robot._q_deg)
        robot._set_gripper_unlocked = Mock(return_value=True)
        image = np.zeros((224, 224, 3), np.uint8)
        stamps = dict(image_ns=1, wrist_ns=2, feedback_ns=3)
        robot._aligned_observation = Mock(side_effect=[
            ObservationUnavailable("D435i: frame age_ms=-118.5 outside valid range"),
            (image, image, np.zeros(7), stamps)])
        def confirm():
            if robot.waiting_reset and not robot.ready:
                robot.on_key("r")
        header, _ = robot.reset(confirm)
        self.assertEqual(robot._aligned_observation.call_count, 2)
        self.assertEqual(header["image_ns"], 1)
        self.assertFalse(header["motion_enabled"] or header["device_fault"] or header["observation_cached"])
        robot._set_gripper_unlocked.assert_called_once()
        self.assertFalse(robot.initial_scene_pending)

    def test_r_is_disarmed_even_after_label_or_fault_reset(self):
        for end in ("s", "f", "fault"):
            with self.subTest(end=end):
                robot = RobotCore(dry=False)
                robot.link = Mock()
                robot.link.rpc.return_value = {"command": "set_arm_slow_stop", "arm_slow_stop": True}
                robot._prepare_controller_unlocked = Mock()
                robot._measured_deg_unlocked = Mock(return_value=robot._q_deg)
                robot._set_gripper_unlocked = Mock(return_value=True)
                robot._hold_current_pose_unlocked = Mock(return_value=True)
                robot.observe = Mock(return_value=({"device_fault": False}, b""))
                def first():
                    if robot.waiting_reset and not robot.ready:
                        robot.on_key("n")
                        self.assertFalse(robot.ready)
                        robot.on_key("r")
                robot.reset(first)
                robot.release_learner()
                if end == "fault":
                    robot.revoke("lost reply")
                else:
                    robot.on_key(end)
                with patch("builtins.print") as output:
                    header, _ = robot.reset()
                    self.assertTrue(header["done"] and header["device_fault"])
                    for key in "rrngt":
                        robot.on_key(key)
                    self.assertFalse(robot.clutch or robot.drag or robot.waiting_reset)
                transcript = str(output.call_args_list)
                self.assertNotIn("waiting for r", transcript)
                self.assertNotIn("按 r", transcript)
                self.assertNotIn("waiting for n", transcript)
                self.assertIn("保持停机", transcript)
                self.assertFalse(robot.clutch or robot.learner_released)
                robot._set_gripper_unlocked.assert_called_once()

    def test_failed_start_does_not_retry_or_wait_for_another_key(self):
        robot = RobotCore(dry=False)
        robot._prepare_controller_unlocked = Mock()
        robot._measured_deg_unlocked = Mock(side_effect=TimeoutError("lost feedback"))
        robot._set_gripper_unlocked = Mock()
        def first():
            if robot.waiting_reset and robot.initial_scene_pending:
                robot.on_key("r")
        header, _ = robot.reset(first)
        self.assertTrue(header["device_fault"])
        self.assertIn("lost feedback", header["message"])
        self.assertFalse(robot.initial_scene_pending or robot.clutch or robot.waiting_reset)
        robot._prepare_controller_unlocked.assert_called_once()
        robot._set_gripper_unlocked.assert_not_called()

    def test_windows_forwards_only_one_prompted_start_per_launch(self):
        events = [
            (None, "learner", "EnvClient listening for rollout client on 127.0.0.1:18120"),
            ("r", "agx", "[agx] listening on 127.0.0.1:18112"),
            ("n", "agx", "[agx] waiting for r | ready"),
            ("r", "agx", "scene accepted"),
            ("r", "agx", "clutch OFF"),
            ("g", "agx", "pause"),
            ("t", "agx", "teach"),
            ("O", "agx", "gripper"),
            ("r", "agx", "teach"),
            ("g", "agx", "replan"),
            ("f", "agx", "finished"),
            ("n", "agx", "[agx] waiting for r | duplicate"),
            ("r", "agx", "finished"),
            ("n", "learner", None),
        ]
        sessions = {role: Mock() for role in ("agx", "learner", "rollout")}
        sessions["agx"].stdin.write.return_value = 1
        sessions["learner"].wait.return_value = 0
        with patch.object(launcher.os, "name", "nt"), patch.object(launcher.sys.stdin, "isatty", return_value=True), \
                patch.object(launcher, "read_key", side_effect=[k for k, _, _ in events]), \
                patch.object(launcher.queue, "Queue") as q, patch("builtins.print") as output, \
                patch.object(launcher, "ssh_session", side_effect=lambda role, *args: sessions[role]):
            q.return_value.get.side_effect = [(role, line) for _, role, line in events]
            launcher.launch(False, "saved_run")
        writes = [call.args[0] for call in sessions["agx"].stdin.write.call_args_list]
        self.assertEqual(writes, [b"r", b"g", b"t", b"O", b"g", b"f"])
        self.assertTrue(all(call.kwargs["timeout"] == 0 for call in q.return_value.get.call_args_list[1:]))
        self.assertEqual(sum("'r'" in str(call.args[0]) for call in output.call_args_list), 1)
        self.assertTrue(any("'O' sent to AGX SSH" in str(call.args[0]) for call in output.call_args_list))

    def test_failed_worker_blocks_rollout(self):
        with self.assertRaisesRegex(RuntimeError, "rollout disabled"):
            self.start(exit_code=1)

    def test_launcher_only_marks_automatic_reconnect(self):
        for resume in (None, "saved_run"):
            with self.subTest(resume=resume), patch.object(launcher.os, "name", "nt"), \
                    patch.object(launcher.sys.stdin, "isatty", return_value=True), \
                    patch.object(launcher, "read_key", side_effect=[None] * 5 + ["r"]), \
                    patch.object(launcher.queue, "Queue") as queue, \
                    patch.object(launcher.time, "monotonic", side_effect=range(0, 100, 10)), \
                    patch.object(launcher, "ssh_session") as ssh:
                queue.return_value.get.side_effect = [
                    ("learner", "EnvClient listening for rollout client on 127.0.0.1:18120"),
                    ("agx", "[agx] listening on 127.0.0.1:18112"), ("agx", None),
                    ("agx", "[agx] listening on 127.0.0.1:18112"),
                    ("agx", "[agx] waiting for r | stale"), ("learner", None),
                ]
                ssh.return_value.wait.return_value = 0
                launcher.launch(False, resume)
                commands = [call.args[3] for call in ssh.call_args_list if call.args[0] == "agx"]
                self.assertEqual(len(commands), 2)
                self.assertNotIn("--reattach", commands[0])
                self.assertEqual(commands[1], commands[0] + " --reattach")
                ssh.return_value.stdin.write.assert_not_called()


@unittest.skipUnless(home.TRIAL.is_dir(), "requires installed AGX bridge and simulation model")
class InsertBridgeTest(unittest.TestCase):
    def setUp(self):
        self.bridge_class, self.model = home.load_bridge()

    def test_already_home_skips_move(self):
        bridge = self.bridge_class.__new__(self.bridge_class)
        bridge.link = Mock()
        target = np.array(home.TARGET_CONTROLLER_DEG)
        profile = dict(joint_min_deg=[-180] * 6, joint_max_deg=[180] * 6)
        actual = bridge._move_to_taught_pose(target.copy(), self.model, profile)
        np.testing.assert_array_equal(actual, target)
        bridge.link.rpc.assert_not_called()

    def test_guarded_return_on_loopback(self):
        from insert_controller_link import InsertControllerLink
        from test_real_bridge import FakeGuard, LocalController
        import real_bridge

        controller = LocalController()
        self.addCleanup(controller.close)
        port = int(controller.address.split(":")[1])
        connect = InsertControllerLink.connect
        real_connect = socket.socket.connect

        def loopback_only(sock, dest):
            self.assertEqual(dest, ("127.0.0.1", port))
            return real_connect(sock, dest)

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(home, "PICO", Path(tmp)), patch.object(home, "check_controller_available"), \
                patch.object(socket.socket, "connect", loopback_only), \
                patch.object(InsertControllerLink, "connect", lambda host, p: connect("127.0.0.1", port)), \
                patch.object(real_bridge, "_default_guard_factory", FakeGuard), \
                patch("subprocess.Popen", side_effect=AssertionError("unexpected process")):
            home.return_to_insert("192.0.2.1:8080")
            trace, = Path(tmp).rglob("bridge.jsonl")
            events = [json.loads(line) for line in trace.read_text().splitlines()]
        motion = [c for c in controller.calls if c["command"].startswith(("move", "set_gripper"))]
        self.assertEqual(motion, [dict(command="movej", joint=[-6424, -29915, -31696, 828, -96681, -4909],
                                       v=10, r=0, trajectory_connect=0)])
        self.assertTrue(any(e["event"] == "startup_pose_reached" and e["max_error_deg"] <= .3 for e in events))
        self.assertTrue(events[-1]["hold_confirmed"])
        self.assertNotIn("set_arm_stop", [c["command"] for c in controller.calls])


if __name__ == "__main__":
    unittest.main()
