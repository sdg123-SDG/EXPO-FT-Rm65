"""CPU-only fault injection. Every network socket points to loopback."""
import json
import pickle
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agx_robot
from agx_robot import RobotCore
from experience_classes import commit_episode, save_labeled_replay
from insert_rollout import ArmClient, serve
from train_insert_real import InsertClient
from expo_ft.utils.log_utils import EpisodeState, TrainingStats
from expo_ft.utils.loop_utils import EpisodeSink


TARGET = [0.2, -0.4, 0.1, 0.2, -1.5, 0.3, -1.0]


class MemoryArm(RobotCore):
    """Use the real control gates with an in-memory controller and two images."""
    def __init__(self):
        super().__init__(dry=False)
        self.controller_addr = ("memory", 0)
        self.online = True
        self.writes = []

    def _connect_controller(self):
        if not self.online:
            raise ConnectionRefusedError("offline")
        link = Mock()
        def rpc(msg, **kwargs):
            if not self.online:
                raise ConnectionResetError("unplugged")
            if msg["command"] == "movej":
                self.writes.append("movej")
                return {"command": "movej", "receive_state": True}
            if msg["command"] == "set_arm_slow_stop":
                return {"arm_slow_stop": True, "command": msg["command"]}
            if msg["command"] == "get_arm_current_trajectory":
                return {"state": "arm_current_trajectory", "type": "none",
                        "data": np.rint(self._q_deg * 1000).astype(int).tolist()}
            if msg["command"] in {"start_drag_teach", "stop_drag_teach"}:
                return {"drag_teach": True, "command": msg["command"]}
            raise AssertionError(f"unexpected controller command {msg!r}")
        link.rpc = rpc
        link.send_only.side_effect = lambda msg: self.writes.append(msg["command"])
        return link

    def _measured_deg_unlocked(self):
        if not self.online or self.link is None:
            raise ConnectionResetError("feedback unplugged")
        return self._q_deg.copy()

    def _aligned_observation(self):
        state = self._state()
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        stamp = time.time_ns()
        return image, image, state, dict(image_ns=stamp, wrist_ns=stamp-1)

    def _send_joints_unlocked(self, degrees):
        self.writes.append("movej_canfd")
        self._q_deg = degrees.copy()


class Recovery(unittest.TestCase):
    def test_graceful_quit_after_two_corrections_waits_for_persisted_label(self):
        import os
        import tty
        robot = RobotCore(dry=True)
        robot.reset()
        stats, episode, processor = TrainingStats(ep_count=10), EpisodeState(ep_len=0), Mock()
        lock = threading.Lock()
        with tempfile.TemporaryDirectory() as directory:
            sink = EpisodeSink(processor, lock, None, directory, None, save_buffer=True,
                               checkpoint_model=False, checkpoint_interval=0, start_step=0)
            def step(mode):
                header, _ = robot.observe()
                action, kind = robot.step(TARGET, mode, header["motion_epoch"])
                if kind != "hold":
                    sink.label_last(0., 1., False)
                    sink.record_transition(episode.ep_len, dict(actions=action, is_hil=kind == "human"))
                    episode.record_step({}, 0, kind, action, 0)
                return kind

            self.assertEqual(step("policy"), "policy")
            for _ in range(2):
                robot.on_key("g")
                self.assertEqual(step("policy"), "hold")
                robot.on_key("t")
                self.assertEqual(step("hold"), "human")
                robot.on_key("g")
                self.assertEqual(step("hold"), "hold")
                self.assertEqual(step("policy"), "policy")

            master, slave = os.openpty()
            with os.fdopen(master, "wb", buffering=0) as keys, os.fdopen(slave, "r") as keyboard, \
                    patch.object(agx_robot.sys, "stdin", keyboard), \
                    patch.object(agx_robot.os, "_exit", side_effect=SystemExit):
                listening, quitting = threading.Event(), threading.Event()
                set_mode = tty.setcbreak
                def ready(fd):
                    set_mode(fd)
                    listening.set()
                wait_for_reset = robot.labeled_episode_reset.wait
                def wait():
                    quitting.set()
                    return wait_for_reset(5)
                with patch.object(tty, "setcbreak", side_effect=ready), \
                        patch.object(robot.labeled_episode_reset, "wait", side_effect=wait):
                    reader = threading.Thread(target=agx_robot._keyboard, args=(robot,), daemon=True)
                    reader.start()
                    self.assertTrue(listening.wait(2))
                    keys.write(b"sq")
                    self.assertTrue(quitting.wait(2))
                    self.assertEqual(robot.latch, "s")
                    sink.label_last(1., 0., True)
                    commit_episode(sink, processor, lock, stats, episode, {}, success=True, device_fault=False)
                    save_labeled_replay(sink, stats.ep_count, episode, True)
                    files = sorted(Path(directory, "buffers").glob("*.pkl"))
                    rows = [pickle.loads(path.read_bytes()) for path in files]
                    self.assertEqual([row["is_hil"] for row in rows], [False, True, False, True, False])
                    self.assertEqual([row["dones"] for row in rows], [False]*4 + [True])
                    self.assertEqual(rows[-1]["rewards"], 1.)
                    self.assertTrue(reader.is_alive())
                    with self.assertRaisesRegex(RuntimeError, "does not match"):
                        robot.acknowledge_saved_episode(False)
                    self.assertTrue(reader.is_alive())
                    robot.acknowledge_saved_episode(True)
                    reader.join(2)
                    self.assertFalse(reader.is_alive())
                    self.assertTrue(robot.episode_closed)
                    self.assertFalse(robot.clutch or robot.learner_released)

    def test_failure_pause_and_transport(self):
        # The server CPU test has no AGX hardware SDK.
        codec = Mock(encode_joint_deg=lambda q: [round(float(v) * 1000) for v in q])
        codec_patch = patch.dict(sys.modules, {"real.json_codec": codec})
        codec_patch.start()
        self.addCleanup(codec_patch.stop)
        robot = MemoryArm()
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        endpoint = threading.Thread(target=agx_robot.serve, args=(robot, listener), daemon=True)
        endpoint.start()
        client = InsertClient("127.0.0.1", 0)
        client._ensure_server()
        arm = ArmClient("127.0.0.1", listener.getsockname()[1])
        stop_rollout = threading.Event()
        rollout = threading.Thread(target=serve, args=(arm, "127.0.0.1", client._server.socket.getsockname()[1]),
                                   kwargs={"stop": stop_rollout}, daemon=True)
        rollout.start()
        env, _ = client.create_env({})
        try:
            def reset_with_confirmation(*, initial=False, disconnected=False):
                # Model a separate manual launch for each fault scenario.
                # A live endpoint cannot rearm the one-shot confirmation.
                if not initial:
                    self.assertFalse(robot.initial_scene_pending)
                    robot.initial_scene_pending = True
                writes = list(robot.writes)
                result = []
                worker = threading.Thread(target=lambda: result.append(client.reset(env)), daemon=True)
                worker.start()
                if disconnected:
                    time.sleep(0.25)
                    robot.on_key("r")
                    self.assertFalse(robot.ready)
                    self.assertEqual(writes, robot.writes)
                    robot.online = True
                deadline = time.monotonic() + 8
                while not robot.waiting_reset and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(robot.waiting_reset)
                self.assertEqual(writes, robot.writes)
                self.assertFalse(robot.clutch)
                robot.on_key("n")
                self.assertFalse(robot.ready or robot.clutch)
                self.assertEqual(writes, robot.writes)
                robot.on_key("r")
                worker.join(5)
                self.assertEqual(len(result), 1)
                self.assertFalse(robot.clutch)
                self.assertTrue(client.release_policy(env)["motion_enabled"])
                client.get_observation(env)

            reset_with_confirmation(initial=True)
            receipts = []
            with tempfile.TemporaryDirectory() as directory:
                writer = EpisodeSink(Mock(), threading.Lock(), None, directory, None, save_buffer=True,
                                     checkpoint_model=False, checkpoint_interval=0, start_step=0)
                for i in range(8):
                    observation = client.get_observation(env)
                    action, kind = client.step(env, TARGET)
                    self.assertEqual(kind, "policy")
                    receipts.append(client.step_receipt)
                    writer.record_transition(i, dict(observations=observation, actions=action,
                                                     step_receipt=client.step_receipt))
                    self.assertEqual(client.step(env, TARGET)[1], "hold")  # consumed pair
                writer.label_last(0., 0., True)
                writer.flush_all()
                records = [pickle.loads(p.read_bytes()) for p in sorted(Path(directory, "buffers").glob("*.pkl"))]
                self.assertEqual([r["step_receipt"] for r in records], receipts)
                for record in records:
                    for view in ("image", "wrist_image"):
                        self.assertEqual(record["observations"][view].shape, (224, 224, 3))
            self.assertEqual([r["step_number"] for r in receipts], list(range(1, 9)))
            for key in ("image_ns", "wrist_ns"):
                stamps = [r[key] for r in receipts]
                self.assertEqual(stamps, sorted(set(stamps)))
            self.assertEqual(robot.writes.count("movej_canfd"), len(receipts))
            writes = list(robot.writes)
            old_epoch = client.motion_epoch
            robot.on_key("g")
            robot.online = False
            self.assertEqual(client.step(env, TARGET)[1], "hold")
            client.get_observation(env)
            self.assertTrue(client.paused)
            self.assertFalse(client.get_info_for_step(env)[0])
            robot.on_key("g")  # no confirmation can be queued while disconnected
            robot.online = True
            client.get_observation(env)
            self.assertTrue(client.paused)
            self.assertTrue(robot.stop_confirmed)
            self.assertFalse(client.motion_enabled)
            robot.on_key("g")
            self.assertEqual(client.step(env, TARGET)[1], "hold")
            self.assertEqual(writes + ["movej"], robot.writes)
            client.get_observation(env)
            self.assertNotEqual(client.motion_epoch, old_epoch)
            self.assertEqual(client.step(env, TARGET)[1], "policy")

            robot.on_key("g")
            client.get_observation(env)
            # Reproduce the field failure before teach starts, including
            # the lost slow-stop ACK. The same episode must stay open.
            before = list(robot.writes)
            step_number = robot.recorded_steps
            with patch.object(robot, "_verify_hold_unlocked", side_effect=TimeoutError("joint feedback did not settle")), \
                    patch.object(robot, "_send_slow_stop_unlocked", side_effect=TimeoutError("timed out")) as stop:
                robot.on_key("t")
                stop.assert_called_once()
            for key in "rgt":
                robot.on_key(key)
            robot.next_probe = 0
            client.get_observation(env)
            self.assertTrue(client.paused and robot.stop_confirmed)
            self.assertFalse(client.device_fault or client.motion_enabled or client.get_info_for_step(env)[0])
            self.assertFalse(robot.drag or robot.waiting_reset or robot.episode_closed)
            self.assertEqual(robot.writes, before)
            self.assertEqual(robot.recorded_steps, step_number)
            robot.on_key("t")
            self.assertEqual(client.step(env, [], mode="hold")[1], "hold")  # previous pause epoch
            client.get_observation(env)
            self.assertFalse(client.paused or client.motion_enabled or client.get_info_for_step(env)[0])
            correction, kind = client.step(env, [], mode="hold")
            self.assertEqual(kind, "human")
            robot.on_key("g")
            client.get_observation(env)
            self.assertFalse(client.paused)
            self.assertTrue(client.motion_enabled)
            self.assertEqual(client.step(env, TARGET)[1], "policy")
            robot.on_key("g")
            client.get_observation(env)
            self.assertTrue(client.paused)
            robot.online = False  # even the stop ACK is lost
            robot.on_key("f")
            robot.on_key("s")
            self.assertEqual(client.step(env, TARGET)[1], "hold")
            client.get_observation(env)
            done, success, reward, mask = client.get_info_for_step(env)
            self.assertEqual((done, success, reward, mask), (True, False, 0, 0))
            self.assertFalse(client.device_fault)
            stats, processor, lock = TrainingStats(), Mock(), threading.Lock()
            sink = EpisodeSink(processor, lock, None, None, None, save_buffer=False,
                               checkpoint_model=False, checkpoint_interval=0, start_step=0)
            sink.record_transition(1, {"actions": TARGET, "is_hil": False})
            sink.label_last(0.0, 1.0, False)
            sink.record_transition(2, {"actions": correction.tolist(), "is_hil": kind == "human"})
            sink.label_last(reward, mask, done)
            episode = EpisodeState()
            episode.record_step({}, 0, "policy", TARGET, 0)
            episode.record_step({}, 0, kind, correction, reward)
            commit_episode(sink, processor, lock, stats, episode, {},
                           success=success, device_fault=client.device_fault)
            processor.on_episode_done.assert_called_once_with(False)
            rows = [call.args[0] for call in processor.insert_transition.call_args_list]
            self.assertEqual(rows, [
                dict(actions=TARGET, is_hil=False, rewards=0.0, masks=1.0, dones=False),
                dict(actions=correction.tolist(), is_hil=True, rewards=0.0, masks=0.0, dones=True)])
            self.assertEqual((stats.ep_count, list(stats.ep_successes)), (1, [0.0]))
            robot.online = True
            reset_with_confirmation()

            with tempfile.TemporaryDirectory() as tmp:
                client.observation_log = Path(tmp) / "issues.jsonl"
                with patch.object(robot, "_aligned_observation",
                                  side_effect=agx_robot.ObservationUnavailable("D405: stale frame")):
                    client.get_observation(env)
                    self.assertTrue(client.paused)
                    self.assertFalse(client.device_fault or client.get_info_for_step(env)[0])
                    client.get_observation(env)
                record, = client.observation_log.read_text().splitlines()
                self.assertIn("D405", json.loads(record)["detail"])
                client.observation_log = None
            robot.on_key("g")
            client.get_observation(env)
            self.assertTrue(client.motion_enabled)

            # Drop the TCP reply after a policy action reached the controller.
            original_exchange = arm._exchange
            def lose_policy_reply(op, timeout, fields):
                response = original_exchange(op, timeout, fields)
                if op == "step" and fields.get("mode") == "policy":
                    raise ConnectionResetError("lost policy reply")
                return response
            before = robot.writes.count("movej_canfd")
            with patch.object(arm, "_exchange", side_effect=lose_policy_reply):
                self.assertEqual(client.step(env, TARGET)[1], "hold")
            client.get_observation(env)
            self.assertTrue(client.device_fault)
            self.assertFalse(client.motion_enabled)
            self.assertEqual(robot.writes.count("movej_canfd"), before + 1)
            reset_with_confirmation()

            # Drop the learner-side WebSocket while a step is in flight.
            def break_websocket(op, timeout, fields):
                response = original_exchange(op, timeout, fields)
                if op == "step" and fields.get("mode") == "policy":
                    client._conn.socket.shutdown(socket.SHUT_RDWR)
                return response
            before = robot.writes.count("movej_canfd")
            with patch.object(arm, "_exchange", side_effect=break_websocket):
                self.assertEqual(client.step(env, TARGET)[1], "hold")
            client.get_observation(env)
            self.assertTrue(client.device_fault)
            self.assertFalse(client.motion_enabled)
            self.assertEqual(robot.writes.count("movej_canfd"), before + 1)
            reset_with_confirmation()
            robot.online = False
            self.assertEqual(client.step(env, TARGET)[1], "hold")
            client.get_observation(env)
            self.assertTrue(client.device_fault)
            reset_with_confirmation(disconnected=True)
        finally:
            stop_rollout.set()
            robot.close()
            client.close()
            rollout.join(3)
            endpoint.join(3)
            listener.close()
            self.assertFalse(rollout.is_alive() or endpoint.is_alive())

    def test_pending_failure_survives_agx_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "session"
            arm = MemoryArm()
            arm.restore_outcome(marker)
            arm.on_key("f")
            restarted = RobotCore(dry=True)
            restarted.restore_outcome(marker)
            restarted.revoke("new rollout connection")
            header, _ = restarted.observe()
            self.assertTrue(header["done"])
            self.assertFalse(header["success"] or header["device_fault"] or header["motion_enabled"])
            self.assertEqual(header["status"], "no_observation")
            restarted.on_key("g")
            self.assertEqual(restarted.step(TARGET, "policy")[1], "hold")
            restarted.reset()
            self.assertFalse(marker.with_suffix(".f").exists())


if __name__ == "__main__":
    unittest.main()
