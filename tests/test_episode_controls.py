"""Offline operator controls, including a sensor read interrupted by a pause."""
from pathlib import Path
from collections import deque
import ctypes
from ctypes import wintypes
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agx_robot import ObservationUnavailable, RobotCore
from scripts import start_insert as launcher
from scripts.insert_keyboard import ConsoleKeys, _InputRecord


class EpisodeControls(unittest.TestCase):
    def test_tap_gripper_latches_action_until_the_next_tap(self):
        arm = RobotCore(dry=False)
        arm.link = Mock()
        arm.link.rpc.side_effect = [
            {"command": "start_drag_teach", "drag_teach": True},
            {"command": "stop_drag_teach", "drag_teach": True},
        ]
        arm.gripper = 1.0  # The preceding policy already sent close.
        arm.on_key("O")
        arm.link.send_only.assert_not_called()
        with patch.object(arm, "_hold_current_pose_unlocked", return_value=True):
            arm.on_key("t")
        self.assertTrue(arm.drag)
        arm.link.send_only.assert_not_called()
        with patch.object(arm, "_measured_deg_unlocked", return_value=arm._q_deg):
            for expected in (-1., 1., -1.):
                arm.on_key("O")
                for _ in range(3):
                    action, kind = arm.step(None, "hold", arm.motion_epoch)
                    self.assertEqual((action[6], kind), (expected, "human"))
        arm.on_key("g")
        arm.on_key("O")
        pick = {"command": "set_gripper_pick_on", "speed": 500, "force": 500, "block": False}
        release = {"command": "set_gripper_position", "position": 1000, "block": False}
        self.assertEqual([c.args[0] for c in arm.link.send_only.call_args_list], [release, pick, release])
        self.assertEqual([intent for _, intent in arm.gripper_history], [-1.0, 1.0, -1.0])
        self.assertFalse(arm.gripper_confirmed)

    @staticmethod
    def _console_queue():
        keys = ConsoleKeys.__new__(ConsoleKeys)
        keys.pressed = set()
        keys.toggle_keys_down = {}
        keys.handle = None
        held = set()
        keys.key_state = lambda vk: 0x8000 if vk in held else 0
        pending = deque()
        def count(_, out):
            ctypes.cast(out, ctypes.POINTER(wintypes.DWORD))[0] = len(pending)
            return True
        def read(_, out, n, count_out):
            ctypes.memmove(out, ctypes.byref(pending.popleft()), ctypes.sizeof(_InputRecord))
            ctypes.cast(count_out, ctypes.POINTER(wintypes.DWORD))[0] = 1
            return True
        keys.count, keys.read = count, read
        def pair(ch, *, vk=None, modifiers=0, scan=0, repeat=1):
            for down in (True, False):
                record = _InputRecord()
                record.type = 1
                record.event.key.virtual_key = ord(ch.upper()) if vk is None else vk
                record.event.key.character = ch
                record.event.key.down = down
                record.event.key.modifiers = modifiers
                record.event.key.scan_code = scan
                record.event.key.repeat = repeat
                pending.append(record)
        return keys, held, pair

    def test_windows_synthetic_key_repeats_do_not_toggle_or_delay_g(self):
        keys, held, pair = self._console_queue()

        held.add(ord("O"))
        pair("o")
        self.assertEqual(keys.next_key(), "O")
        self.assertIsNone(keys.next_key())
        for _ in range(160):
            pair("o")
        pair("g")
        self.assertEqual(keys.next_key(), "g")
        self.assertIsNone(keys.next_key())
        held.clear()
        self.assertIsNone(keys.next_key())  # releasing O sends nothing
        pair("o")
        self.assertEqual(keys.next_key(), "O")
        self.assertIsNone(keys.next_key())
        held.add(ord("T"))
        for _ in range(24):
            pair("t")
        pair("g")
        self.assertEqual(keys.next_key(), "t")
        self.assertEqual(keys.next_key(), "g")
        self.assertIsNone(keys.next_key())
        held.clear()
        self.assertIsNone(keys.next_key())
        pair("T")
        self.assertEqual(keys.next_key(), "t")

    def test_windows_gripper_ime_and_shortcut_handling(self):
        keys, _, pair = self._console_queue()
        for ch, vk in (("o", 79), ("O", 79), ("ｏ", 0), ("Ｏ", 79), ("\x00", 79)):
            with self.subTest(ch=ch, vk=vk):
                pair(ch, vk=vk)
                self.assertEqual(keys.next_key(), "O")
                self.assertIsNone(keys.next_key())
        for modifier in (1, 2, 4, 8, 6):
            for ch in ("o", "Ｏ", "\x00"):
                pair(ch, vk=79, modifiers=modifier)
                self.assertIsNone(keys.next_key())
        for ch, vk in (("\x00", 80), ("0", 48), ("p", 80)):
            pair(ch, vk=vk)
            self.assertIsNone(keys.next_key())

    def test_windows_two_native_taps_in_backlog_survive_release(self):
        keys, _, pair = self._console_queue()
        pair("o", scan=0x18)
        pair("\x00", vk=79, scan=0x18)
        pair("g")
        self.assertEqual([keys.next_key() for _ in range(4)], ["O", "O", "g", None])

    def test_windows_native_handoffs_do_not_wait_for_queue_to_drain(self):
        keys, _, pair = self._console_queue()
        for key in "nGtgNGTg":
            pair(key, scan={"g": 0x22, "t": 0x14, "n": 0x31}[key.lower()])
        self.assertEqual([keys.next_key() for _ in range(7)], ["g", "t", "g", "g", "t", "g", None])

    def test_windows_holding_pause_or_teach_does_not_rearm_on_synthetic_release(self):
        for ch, scan in (("g", 0x22), ("t", 0x14)):
            with self.subTest(key=ch):
                keys, held, pair = self._console_queue()
                held.add(ord(ch.upper()))
                pair(ch, scan=scan)
                self.assertEqual(keys.next_key(), ch)
                self.assertIsNone(keys.next_key())
                for _ in range(40):
                    pair(ch, scan=scan)
                held.clear()
                pair("f")
                self.assertEqual(keys.next_key(), "f")
                self.assertIsNone(keys.next_key())
                pair(ch, scan=scan)
                self.assertEqual(keys.next_key(), ch)

    def test_windows_held_gripper_stays_latched_through_release_and_repeat_backlog(self):
        keys, held, pair = self._console_queue()
        held.add(79)
        pair("o", scan=0x18)
        self.assertEqual(keys.next_key(), "O")
        self.assertIsNone(keys.next_key())  # synthetic key-up while physically held
        for _ in range(40):
            pair("o", scan=0x18)
        held.clear()  # already released by the time the backlog is read
        pair("g")
        self.assertEqual(keys.next_key(), "g")
        self.assertIsNone(keys.next_key())
        for first in (dict(scan=0), dict(scan=0x18, repeat=3)):
            pair("o", **first)
            pair("o", scan=0x18)
            self.assertEqual(keys.next_key(), "O")
            self.assertIsNone(keys.next_key())

    def test_raw_ctrl_c_never_becomes_a_gripper_command(self):
        keys = ConsoleKeys.__new__(ConsoleKeys)
        keys.pressed = set()
        record = _InputRecord()
        record.type = 1
        record.event.key.down = True
        record.event.key.virtual_key = ord("C")
        for character, modifiers in [("\x03", 0), ("c", 4), ("C", 8)]:
            with self.subTest(character=character, modifiers=modifiers):
                record.event.key.character = character
                record.event.key.modifiers = modifiers
                self.assertEqual(keys._edge(record), "\x03")
                self.assertFalse(keys.pressed)

    def test_second_pause_during_sensor_read_then_label(self):
        for key in ("f", "s"):
            with self.subTest(key=key):
                arm = RobotCore(dry=True)
                arm.reset()
                arm.on_key("g")
                arm.on_key("g")
                entered, finish = threading.Event(), threading.Event()
                def stale():
                    entered.set()
                    if not finish.wait(3):
                        raise AssertionError("pause never arrived")
                    raise ObservationUnavailable("D405: stale frame")

                arm.dry = False
                arm.link = Mock()
                result = []
                with patch.object(arm, "_aligned_observation", side_effect=stale) as read, \
                        patch.object(arm, "_hold_current_pose_unlocked", return_value=True), \
                        patch.object(arm, "_measured_deg_unlocked", return_value=arm._q_deg):
                    worker = threading.Thread(target=lambda: result.append(arm.observe()[0]))
                    worker.start()
                    try:
                        self.assertTrue(entered.wait(2))
                        arm.on_key("g")
                    finally:
                        finish.set()
                        worker.join(3)
                    header, = result
                    self.assertTrue(header["paused"] and header["observation_cached"])
                    self.assertFalse(header["done"] or header["device_fault"] or header["motion_enabled"])
                    self.assertIn("D405", header["observation_issue"]["detail"])
                    self.assertGreater(header["observation_issue"]["control_epoch"], header["observation_issue"]["observation_epoch"])
                    arm.on_key("r")
                    for _ in range(3):
                        self.assertTrue(arm.observe()[0]["paused"])
                    read.assert_called_once()
                    arm.on_key(key)
                    arm.on_key("s" if key == "f" else "f")
                    terminal = arm.observe()[0]
                    self.assertTrue(terminal["done"])
                    self.assertEqual(terminal["success"], key == "s")
                    self.assertFalse(terminal["device_fault"])

    def test_r_is_one_shot_and_label_survives_learner_release(self):
        arm = RobotCore(dry=True)
        arm.start("unused")
        arm.on_key("s")
        self.assertIsNone(arm.latch)
        arm.require_learner_release = True
        arm.waiting_reset = True
        with patch.object(arm, "_set_gripper_unlocked", return_value=True) as open_gripper:
            arm.on_key("r")
            arm.on_key("r")
            open_gripper.assert_called_once()
        arm.on_key("f")
        arm.waiting_reset = False
        terminal = arm.release_learner()[0]
        self.assertTrue(terminal["done"])
        self.assertFalse(terminal["success"] or terminal["motion_enabled"])

    def test_two_corrections_then_fresh_policy_in_the_same_episode(self):
        arm = RobotCore(dry=True)
        arm.reset()
        target = [0.2, -0.4, 0.1, 0.2, -1.5, 0.3, -1.0]
        for _ in range(2):
            arm.on_key("g")
            paused = arm.observe()[0]
            self.assertTrue(paused["paused"])
            self.assertEqual(arm.step(target, "policy", paused["motion_epoch"])[1], "hold")
            arm.on_key("t")
            teach = arm.observe()[0]
            for _ in range(20):
                arm.on_key("t")
            self.assertTrue(arm.drag and not arm.clutch)
            self.assertEqual(arm.motion_epoch, teach["motion_epoch"])
            self.assertEqual(arm.step(None, "hold", paused["motion_epoch"])[1], "hold")
            self.assertEqual(arm.step(None, "hold", teach["motion_epoch"])[1], "human")
            arm.on_key("g")
            returned = arm.observe()[0]
            self.assertFalse(returned["paused"] or returned["motion_enabled"] or returned["done"] or arm.drag)
            self.assertEqual(arm.step(target, "policy", teach["motion_epoch"])[1], "hold")
            self.assertEqual(arm.step(None, "hold", returned["motion_epoch"])[1], "hold")
            self.assertTrue(arm.observe()[0]["motion_enabled"])
            self.assertEqual(arm.step(target, "policy", arm.motion_epoch)[1], "policy")
        arm.on_key("s")
        self.assertTrue(arm.observe()[0]["success"])

    def test_expiry_identifies_every_stream(self):
        now = 1_000_000_000
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        for stamps, expected in [
            ((990, 980, 675), "joint_feedback"), ((990, 670, 980), "D405"),
            ((670, 665, 660), "D435i,D405,joint_feedback"),
        ]:
            arm = RobotCore(dry=False)
            base, wrist, joint = [v * 1_000_000 for v in stamps]
            arm.cameras = dict(image=Mock(), wrist=Mock())
            arm.cameras["image"].frame_at.return_value = base, image
            arm.cameras["wrist"].frame_at.return_value = wrist, image
            arm.joint_history.append((joint, arm._q_deg))
            arm.gripper_history.append((1, -1.0))
            with patch.object(arm, "_measured_deg_unlocked"), patch("agx_robot.time.time_ns", return_value=now):
                with self.assertRaisesRegex(ObservationUnavailable, f"invalid age: {expected};") as error:
                    arm._aligned_observation()
            for name in ("D435i=", "D405=", "joint_feedback=", "control_lock_wait_ms="):
                self.assertIn(name, str(error.exception))


class WindowsOperatorLoop(unittest.TestCase):
    def run_events(self, tail):
        events = [
            (None, "learner", "EnvClient listening for rollout client on 127.0.0.1:18120"),
            (None, "agx", "[agx] listening on 127.0.0.1:18112"),
            (None, "agx", "[agx] waiting for r | ready"),
            ("r", "agx", "scene accepted"),
            *tail,
        ]
        console = ConsoleKeys.__new__(ConsoleKeys)
        console.handle = 123
        console.wait = Mock(return_value=0)
        console.close = Mock()
        sessions = {role: Mock() for role in ("agx", "learner", "rollout")}
        for child in sessions.values():
            child.wait.return_value = 0
            child.poll.side_effect = lambda proc=child: 0 if proc.wait.called else None
            child.stdin.write.return_value = 1
        with patch.object(launcher.os, "name", "nt"), patch.object(sys.stdin, "isatty", return_value=True), \
                patch.object(launcher, "console_keys", console), patch("builtins.print"), \
                patch.object(launcher, "read_key", side_effect=[k for k, _, _ in events]), \
                patch.object(launcher.queue, "Queue") as queue, \
                patch.object(launcher, "ssh_session", side_effect=lambda role, *args: sessions[role]):
            queue.return_value.get.side_effect = [
                (role, line) if role else launcher.queue.Empty() for _, role, line in events
            ]
            launcher.launch(False, None)
        self.assertTrue(all(c.kwargs["timeout"] == 0 for c in queue.return_value.get.call_args_list))
        console.close.assert_called_once()
        return sessions, console

    def test_windows_console_wakes_for_pause_without_waiting_on_ssh(self):
        sessions, console = self.run_events([
            (None, None, None),  # no SSH output or key
            ("g", None, None), ("t", None, None), ("g", None, None),
            (None, "learner", None),
        ])
        console.wait.assert_called_once_with(console.handle, 10)
        sent = [c.args[0] for c in sessions["agx"].stdin.write.call_args_list]
        self.assertEqual(sent[:4], [b"r", b"g", b"t", b"g"])

    def test_windows_exit_after_label_waits_for_learner_even_if_agx_exits_first(self):
        for key, confirmation in (("s", "[agx] episode label SUCCESS; policy motion revoked"),
                                  ("f", "[agx] episode labeled; waiting for replay save before exit")):
            with self.subTest(label=key):
                sessions, _ = self.run_events([
                    (key, None, None), ("q", "agx", confirmation),
                    (None, "agx", None), ("q", "learner", "cleanup"), (None, "learner", None),
                ])
                sessions["learner"].terminate.assert_not_called()
                sent = [c.args[0] for c in sessions["agx"].stdin.write.call_args_list]
                self.assertEqual(sent, [b"r", key.encode(), b"q"])

    def test_windows_unaccepted_label_does_not_stall_quit(self):
        sessions, _ = self.run_events([
            ("f", None, None), ("q", "agx", "[agx] q: exiting an unlabeled episode"),
            (None, "agx", None),
        ])
        sessions["learner"].terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
