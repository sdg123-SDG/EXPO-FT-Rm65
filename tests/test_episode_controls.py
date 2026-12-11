"""Offline operator controls, including a sensor read interrupted by a pause."""
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agx_robot import ObservationUnavailable, RobotCore


class EpisodeControls(unittest.TestCase):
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

    def test_teach_from_pause_and_pause_from_teach(self):
        arm = RobotCore(dry=True)
        arm.reset()
        arm.on_key("g")
        stale_epoch = arm.motion_epoch
        arm.on_key("t")
        header = arm.observe()[0]
        self.assertFalse(header["paused"] or header["motion_enabled"] or header["done"])
        self.assertEqual(arm.step(None, "hold", stale_epoch)[1], "hold")
        self.assertEqual(arm.step(None, "hold", header["motion_epoch"])[1], "human")
        arm.on_key("g")
        self.assertTrue(arm.paused and not arm.drag)
        self.assertEqual(arm.step(None, "hold", header["motion_epoch"])[1], "hold")
        arm.on_key("t")
        arm.on_key("s")
        self.assertFalse(arm.drag)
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


if __name__ == "__main__":
    unittest.main()
