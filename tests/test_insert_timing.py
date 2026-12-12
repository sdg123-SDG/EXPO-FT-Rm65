"""CPU loopback tests. No robot SDK, hardware, learner, or model weights."""
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agx_robot
from insert_rollout import ArmClient, serve
from train_insert_real import InsertClient, report_insert_timing, warm_insert_inference


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = agx_robot.RobotCore(dry=True)
        cls.frames = {}
        robot = cls.robot
        def capture():
            # Encode the capture number in both views to detect silent shifts.
            n = (len(cls.frames) + 1) % 256
            base = np.full((224, 224, 3), n, dtype=np.uint8)
            return base, 255 - base
        robot._images = capture
        observe = robot.observe
        def observed():
            header, payload = observe()
            if payload:
                cls.frames[header["image_ns"]] = payload[0]
            return header, payload
        robot.observe = observed
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        cls.listener = listener
        cls.endpoint = threading.Thread(target=agx_robot.serve, args=(robot, listener), daemon=True)
        cls.endpoint.start()
        client = cls.client = InsertClient("127.0.0.1", 0)
        client.pipeline = True
        client._ensure_server()
        cls.arm = ArmClient("127.0.0.1", listener.getsockname()[1])
        cls.stop = threading.Event()
        cls.rollout = threading.Thread(target=serve, args=(cls.arm, "127.0.0.1", client._server.socket.getsockname()[1]),
                                       kwargs={"stop": cls.stop}, daemon=True)
        cls.rollout.start()
        cls.env, _ = client.create_env({})

    @classmethod
    def tearDownClass(cls):
        cls.stop.set()
        cls.robot.close()
        cls.client.close()
        cls.rollout.join(3)
        cls.endpoint.join(3)
        cls.listener.close()
        if cls.rollout.is_alive() or cls.endpoint.is_alive():
            raise RuntimeError("loopback threads did not stop")

    def setUp(self):
        self.client.reset(self.env)
        self.client.release_policy(self.env)
        self.client.continue_epoch = None
        self.start_count = self.robot.recorded_steps

    def obs(self, follow=False):
        if follow:
            self.client.continue_epoch = self.client.motion_epoch
        observation = self.client.get_observation(self.env)
        self.client.get_info_for_step(self.env)
        return observation

    def execute(self, obs, expected="policy"):
        _, kind = self.client.step(self.env, obs["state"].tolist())
        self.assertEqual(kind, expected)
        return self.client.step_receipt

    def test_blocks(self):
        receipts = []
        for k in range(16):
            obs = self.obs(k % 8 != 0)
            self.assertEqual("image" in obs, k % 8 == 0)
            receipt = self.execute(obs)
            self.assertEqual(receipt["images_follow_step"], k % 8 != 0)
            self.assertEqual(receipt["prefetched"], k > 0)
            n = self.frames[receipt["image_ns"]]
            self.assertTrue((obs["image"] == n).all())
            self.assertTrue((obs["wrist_image"] == 255 - n).all())
            if receipts:
                self.assertGreaterEqual(receipt["interval_ms"], 99.9)
                self.assertGreater(receipt["image_ns"], receipts[-1]["action_completed_ns"])
            receipts.append(receipt)
        self.assertEqual(self.robot.recorded_steps - self.start_count, 16)
        with self.assertLogs(level="INFO") as lines:
            report_insert_timing([("policy", receipt) for receipt in receipts])
        self.assertIn("(n=14)", lines.output[0])
        self.assertIn("(n=1)", lines.output[0])
        for key in ("image_ns", "wrist_ns"):
            self.assertEqual(len({r[key] for r in receipts}), 16)
        self.execute(obs, "hold")  # No repeat with a consumed frame token.

    def test_pause_drag_release_and_label(self):
        self.execute(self.obs())
        for _ in range(2):
            partial = self.obs(True)
            self.assertNotIn("image", partial)
            self.robot.on_key("g")
            self.assertIsNone(self.execute(partial, "hold"))
            self.obs()
            self.assertTrue(self.client.paused)
            self.robot.on_key("t")
            human = self.obs(True)
            self.assertIn("image", human)
            self.assertEqual(self.client.step(self.env, [], mode="hold")[1], "human")
            self.robot.on_key("g")
            resumed = self.obs(True)
            self.assertIn("image", resumed)
            self.assertIn("wrist_image", resumed)
            self.assertTrue(self.client.motion_enabled)
            self.execute(resumed)
        partial = self.obs(True)
        self.robot.on_key("f")
        self.assertIsNone(self.execute(partial, "hold"))
        self.client.get_observation(self.env)
        self.assertEqual(self.client.get_info_for_step(self.env), (True, False, 0., 0.))
        self.assertEqual(self.robot.recorded_steps - self.start_count, 5)

    def test_new_epoch_cancels_deferral(self):
        self.execute(self.obs())
        self.robot.on_key("g")
        self.robot.on_key("g")
        obs = self.obs(True)
        self.assertIn("image", obs)
        self.assertFalse(self.execute(obs)["prefetched"])

    def test_paused_observation_wakes_on_operator_change(self):
        self.execute(self.obs())
        self.robot.on_key("g")
        self.obs()
        self.assertTrue(self.client.paused)
        count = self.robot.recorded_steps
        entered = threading.Event()
        waits = []
        wait = self.robot.mode_changed.wait
        def waiting(timeout):
            entered.set()
            notified = wait(timeout)
            waits.append(notified)
            return notified
        with patch.object(self.robot.mode_changed, "wait", side_effect=waiting):
            worker = threading.Thread(target=lambda: (entered.wait(1), self.robot.on_key("t")))
            worker.start()
            obs = self.obs()
            worker.join(1)
        self.assertEqual(waits, [True])
        self.assertFalse(self.client.paused or self.client.motion_enabled)
        self.assertIn("image", obs)
        self.assertEqual(self.robot.recorded_steps, count)
        self.robot.on_key("g")
        self.execute(self.obs())

    def test_pause_while_waiting_for_clock(self):
        self.execute(self.obs())
        obs = self.obs(True)
        self.assertNotIn("image", obs)
        # Inject the pause from inside the real scheduling wait.
        sleep = time.sleep
        def paused(seconds):
            if 0 < seconds < 0.1 and not self.robot.paused:
                self.robot.on_key("g")
            sleep(seconds)
        with patch.object(agx_robot.time, "sleep", side_effect=paused):
            self.execute(obs, "hold")
        self.assertEqual(self.robot.recorded_steps - self.start_count, 1)
        self.assertTrue(self.robot.paused)

    def test_old_pair_cannot_execute(self):
        self.execute(self.obs())
        pending = self.obs(True)
        self.assertNotIn("image", pending)
        time.sleep(0.32)
        self.assertIsNone(self.execute(pending, "hold"))
        self.assertEqual(self.robot.recorded_steps - self.start_count, 1)
        self.assertIn("image", self.obs())

    def test_lost_follow_reply_never_resends(self):
        self.execute(self.obs())
        obs = self.obs(True)
        exchange = self.arm._exchange
        def lost_reply(op, timeout, fields):
            result = exchange(op, timeout, fields)
            if op == "step" and fields.get("mode") == "policy":
                raise ConnectionResetError("lost reply including deferred image")
            return result
        with patch.object(self.arm, "_exchange", side_effect=lost_reply):
            self.assertIsNone(self.execute(obs, "hold"))
        self.assertIsNone(self.client.pending_observation)
        self.assertEqual(self.robot.recorded_steps - self.start_count, 2)
        self.obs()
        self.assertTrue(self.client.device_fault)

    def test_warmup_never_steps(self):
        agent = Mock()
        agent.sample_actions.return_value = (np.zeros((16, 7)), Mock(), {"candidate_q_values": np.zeros(16)})
        obs = self.obs()
        warm_insert_inference(agent, obs)
        agent.sample_actions.assert_called_once_with(obs)
        self.assertEqual(self.robot.recorded_steps, self.start_count)


if __name__ == "__main__":
    unittest.main()
