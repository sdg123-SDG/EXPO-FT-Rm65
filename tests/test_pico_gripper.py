"""Offline RM65_PICO gripper scheduling, intent capture and ownership changes."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agx_robot import RobotCore
from pico_gripper import PICK, POSITION


class PicoGripperTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        for guard in (patch("socket.socket", side_effect=AssertionError("offline test")),
                      patch("time.monotonic", side_effect=lambda: self.now)):
            guard.start()
            self.addCleanup(guard.stop)
        arm = self.arm = RobotCore(dry=False)
        arm.link = Mock()
        self.sent = []
        arm.link.send_only.side_effect = lambda msg: self.sent.append((self.now, msg["command"]))
        arm._measured_deg_unlocked = lambda: arm._q_deg.copy()
        arm._send_joints_unlocked = Mock()
        arm._hold_current_pose_unlocked = Mock(return_value=True)
        arm._start_drag_unlocked = Mock()
        arm._stop_drag_unlocked = Mock()
        arm.clutch = True

    def tick(self, after):
        self.now += after
        self.arm._gripper_tick_unlocked()

    def policy(self, grip):
        action, kind = self.arm.step([.2, -.4, .1, .2, -1.5, .3, grip], "policy")
        self.assertEqual(kind, "policy")
        return action[6]

    def feedback(self, pos):
        self.arm.grip.receive(dict(state="gripper_state", enable=1, status=1, error=0, actpos=pos))

    def test_two_handovers_first_tap_inverts_last_sent(self):
        arm = self.arm
        self.policy(1.)
        for expected in (-1., 1.):
            self.tick(.2)
            arm.on_key("g")
            arm.on_key("t")
            arm.on_key("t")
            self.assertTrue(arm.drag)
            self.assertEqual(arm.gripper, -expected)
            arm.on_key("O")
            self.assertEqual(arm.gripper, expected)
            arm.on_key("g")
            arm.on_key("O")
            arm.step([], "hold")
            self.assertEqual(self.policy(expected), expected)
        self.assertEqual([c for _, c in self.sent], [PICK, POSITION, PICK])
        self.assertEqual(arm.link.request_gripper_read.call_count, 2)

    def test_direct_lowercase_and_uppercase_share_teach_only_toggle(self):
        self.arm.on_key("g")
        with patch("builtins.print") as messages:
            self.arm.on_key("O")
            self.arm.on_key("o")
            self.assertIn("O 未执行", str(messages.call_args_list))
        self.assertFalse(self.sent)
        self.arm.on_key("t")
        self.arm.on_key("o")
        self.tick(.2)
        self.arm.on_key("O")
        self.assertEqual([k for _, k in self.sent], [PICK, POSITION])

    def test_log_preserves_received_command_and_expiry_without_label(self):
        import os
        import tempfile
        from scripts import insert_control_log
        from agx_robot import _handle_operator_key
        with tempfile.TemporaryDirectory() as root, patch.object(insert_control_log, "_fd", None):
            insert_control_log.start_log(root, dry=False)
            try:
                _handle_operator_key(self.arm, "t")
                _handle_operator_key(self.arm, "O")
                self.tick(.2)
                self.arm.close()
            finally:
                os.close(insert_control_log._fd)
            log, = Path(root).rglob("real-*.log")
            text = log.read_text(encoding="utf-8")
            for line in ("received key=O", "requested=+1", "sent=+1", "no matched ACK", "robot closed"):
                self.assertIn(line, text)

    def test_aperture_at_entry_overrules_command_even_if_first_tap_later(self):
        arm = self.arm
        self.policy(-1.)
        arm.on_key("t")
        arm._receive_gripper(dict(state="gripper_state", enable=1, status=1, error=0, actpos=1))
        self.tick(3.)
        arm.on_key("O")
        self.assertEqual(self.sent[-1][1], POSITION)
        self.assertEqual(len(self.sent), 2)
        self.tick(.2)
        arm.on_key("O")
        self.assertEqual(self.sent[-1][1], PICK)

    def test_full_open_overrides_close_and_partial_does_not_guess(self):
        self.policy(1.)
        self.tick(.2)
        self.feedback(1000)
        self.arm.on_key("t")
        self.arm.link.request_gripper_read.assert_not_called()
        self.arm.on_key("O")
        self.assertEqual([c for _, c in self.sent], [PICK, PICK])
        self.feedback(477)
        self.assertFalse(self.arm.gripper_confirmed)
        self.tick(.2)
        self.arm.on_key("O")
        self.assertEqual(self.sent[-1][1], POSITION)

    def test_no_replies_for_15_taps_never_confirms(self):
        self.arm.on_key("t")
        for _ in range(15):
            self.arm.on_key("O")
            self.assertFalse(self.arm.gripper_confirmed)
            self.tick(.2)
        self.assertEqual([c for _, c in self.sent], [PICK, POSITION] * 7 + [PICK])
        self.assertEqual(len(self.arm.gripper_history), 15)
        self.tick(5.)
        self.assertEqual(len(self.sent), 15)

    def test_no_force_repeats_and_only_one_open_retry(self):
        for _ in range(4):
            self.policy(1.)
            self.tick(.6)
        self.policy(-1.)
        self.tick(.499)
        self.assertEqual(len(self.sent), 2)
        self.tick(.002)
        for _ in range(4):
            self.policy(-1.)
            self.tick(1.)
        self.assertEqual([c for _, c in self.sent], [PICK, POSITION, POSITION])

    def test_operator_targets_coalesce_and_history_changes_only_on_send(self):
        arm = self.arm
        arm.on_key("t")
        arm.on_key("O")
        arm.on_key("O")
        arm.on_key("O")
        self.tick(.16)
        self.assertEqual(len(self.sent), 1)
        arm.on_key("O")
        arm.on_key("O")
        self.tick(.149)
        self.assertEqual(arm.gripper, -1.)
        self.assertEqual(len(arm.gripper_history), 2)
        self.tick(.002)
        self.assertEqual([v for _, v in arm.gripper_history], [1., -1., 1.])
        self.assertTrue(all(b[0] - a[0] >= .15 for a, b in zip(self.sent, self.sent[1:])))

    def test_queued_policy_target_superseded_at_pause(self):
        self.assertEqual(self.policy(-1.), -1.)
        self.assertEqual(self.policy(1.), -1.)
        self.assertEqual(self.arm.grip.target, 1.)
        self.arm.on_key("g")
        self.tick(.8)
        self.arm.on_key("t")
        self.tick(.8)
        self.assertEqual(len(self.sent), 1)
        self.arm.on_key("O")
        self.assertEqual(self.sent[-1][1], PICK)

    def test_late_pick_reply_cannot_cancel_new_open_retry(self):
        self.policy(1.)
        self.tick(.31)
        self.policy(-1.)
        self.arm.grip.receive(dict(command="set_gripper", state=True))
        self.assertTrue(self.arm.grip.inflight)
        self.assertIsNone(self.arm.grip.ack)
        self.tick(.51)
        self.assertEqual([c for _, c in self.sent], [PICK, POSITION, POSITION])

    def test_rejection_no_force_retry_until_operator_or_new_owner_requests_it(self):
        self.policy(1.)
        self.arm.grip.receive(dict(command=PICK, state=False))
        self.tick(1.)
        self.assertEqual(len(self.sent), 1)
        self.arm.on_key("t")
        self.arm.on_key("O")
        self.assertEqual(self.sent[-1][1], PICK)
        self.arm.grip.receive(dict(command=PICK, state=False))
        self.arm.on_key("g")
        self.arm.step([], "hold")
        self.tick(.2)
        self.policy(1.)
        self.assertEqual([c for _, c in self.sent], [PICK, PICK, PICK])

    def test_acceptance_does_not_prove_jaw_position(self):
        self.policy(-1.)
        self.arm.grip.receive(dict(command="set_gripper", state=True))
        self.assertTrue(self.arm.grip.ack)
        self.assertFalse(self.arm.gripper_confirmed)
        self.tick(.6)
        self.assertEqual(len(self.sent), 1)
        self.feedback(1000)
        self.assertTrue(self.arm.gripper_confirmed)
        self.tick(.31)
        self.assertFalse(self.arm.gripper_confirmed)

    def test_no_delayed_grip_after_label_exit_or_disconnect(self):
        for end in ("s", "f", "g", "disconnect", "close"):
            with self.subTest(end=end):
                arm = RobotCore(dry=False)
                arm.link = Mock()
                arm._hold_current_pose_unlocked = Mock(return_value=True)
                arm._stop_drag_unlocked = Mock()
                arm.drag = True
                wire = arm.link.send_only
                arm._set_gripper_unlocked(-1.)
                if end == "disconnect":
                    arm._disconnect_unlocked()
                elif end == "close":
                    arm.close()
                else:
                    arm.on_key(end)
                self.now += 1.
                arm._gripper_tick_unlocked()
                wire.assert_called_once()
                self.assertFalse(arm.grip.resend)


if __name__ == "__main__":
    unittest.main()
