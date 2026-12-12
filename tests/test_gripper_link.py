"""Exercise the AGX SDK parser with a memory-only wire and no controller."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from insert_controller_link import InsertControllerLink
except ModuleNotFoundError as exc:
    if exc.name not in {"real", "real.json_link"}:
        raise
    InsertControllerLink = None


ACK = {"command": "set_gripper", "state": True}
STATUS = {"state": "gripper_state", "actpos": 750, "enable": 1, "status": 1, "error": 0}
OPEN = {"command": "set_gripper_position", "position": 1000, "block": False}
CLOSE = {"command": "set_gripper_pick_on", "speed": 500, "force": 500, "block": False}
ARM = {"state": "current_arm_state", "arm_state": {"joint": [0] * 6}}
READ = {"command": "get_current_arm_state"}
STREAM = {"command": "movej_canfd", "joint": [0] * 6, "follow": False}


def line(message):
    return json.dumps(message, separators=(",", ":")).encode() + b"\r\n"


class MemoryWire:
    def __init__(self):
        self.timeout = None
        self.sent = []
        self.incoming = []
        self.now = 10.

    def gettimeout(self):
        return self.timeout

    def settimeout(self, timeout):
        self.timeout = timeout

    def sendall(self, packet):
        assert packet.endswith(b"\r\n")
        self.sent.append((self.now, json.loads(packet)))

    def recv(self, size):
        if not self.incoming:
            raise TimeoutError("no reply")
        return self.incoming.pop(0)

    def sleep(self, delay):
        self.now += delay


@unittest.skipIf(InsertControllerLink is None, "AGX controller SDK is not installed")
class GripperLinkTest(unittest.TestCase):
    def setUp(self):
        self.wire = MemoryWire()
        for guard in (
            patch("socket.socket", side_effect=AssertionError("hardware access in offline test")),
            patch("time.monotonic", side_effect=lambda: self.wire.now),
            patch("time.sleep", side_effect=self.wire.sleep),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.link = InsertControllerLink(self.wire)
        self.events = []
        self.link.gripper_listener = self.events.append

    def test_interleaved_force_ack_reassembles_arm_state_even_inside_key(self):
        packet = line(ARM)
        cut = packet.index(b"joint") + 2
        mixed = packet[:cut] + line(ACK) + packet[cut:]
        self.wire.incoming = [mixed[:cut + 8], mixed[cut + 8:-4], mixed[-4:]]
        self.assertEqual(self.link.rpc(READ, timeout_s=1), ARM)
        self.assertEqual(self.events, [ACK])
        self.assertEqual(self.link._malformed_replies, 0)
        self.assertEqual(len(self.wire.sent), 1)

    def test_gripper_messages_do_not_complete_or_reject_teach_rpc(self):
        reject = {"command": "set_gripper_position", "state": False}
        pick = {"command": "set_gripper_pick_on", "state": True}
        teach = {"command": "start_drag_teach", "drag_teach": True}
        self.wire.incoming = [b"".join(map(line, (reject, pick, STATUS, ACK, teach)))]
        self.assertEqual(self.link.rpc({"command": "start_drag_teach"}, timeout_s=.5), teach)
        self.assertEqual(self.events, [reject, pick, ACK])
        self.assertEqual(self.wire.timeout, 8.)

    def test_teach_query_filters_other_messages_and_checks_live_status(self):
        self.wire.incoming = [line(ARM) + line(ACK) + line(STATUS)]
        self.assertEqual(self.link.read_gripper_once(), STATUS)
        self.assertEqual(self.events, [ACK, STATUS])
        for key, value in (("status", 0), ("enable", 0), ("error", 3),
                           ("actpos", -1), ("actpos", 1100), ("actpos", True)):
            self.wire.incoming = [line(dict(STATUS, **{key: value}))]
            self.assertIsNone(self.link.read_gripper_once())
        self.assertEqual(self.events, [ACK, STATUS])

    def test_teach_probe_never_waits_or_reads_and_next_rpc_delivers_feedback(self):
        with patch.object(self.wire, "recv", side_effect=AssertionError("probe waited for a reply")):
            self.assertTrue(self.link.request_gripper_read())
            self.assertFalse(self.link.request_gripper_read())
            self.assertIsNone(self.link.read_gripper_once())
        self.assertEqual(self.wire.sent, [(10., {"command": "get_gripper_state"})])
        self.assertEqual(self.wire.timeout, 8.)
        self.assertEqual(self.wire.now, 10.)
        self.assertEqual(self.events, [])
        self.wire.sleep(.099)
        self.wire.incoming = [line(ACK) + line(STATUS) + line(ARM)]
        self.assertEqual(self.link.rpc(READ, timeout_s=.5), ARM)
        self.assertEqual(self.events, [ACK, STATUS])
        self.assertTrue(self.link.request_gripper_read())

    def test_silent_teach_probe_does_not_delay_arm_or_overlap_after_expiry(self):
        self.assertTrue(self.link.request_gripper_read())
        self.wire.incoming = [line(ARM)]
        self.assertEqual(self.link.rpc(READ), ARM)
        self.assertEqual(self.wire.now, 10.)
        self.wire.sleep(.101)
        self.assertFalse(self.link.request_gripper_read())
        self.assertIsNone(self.link.read_gripper_once())
        self.assertEqual(len(self.wire.sent), 2)
        self.wire.incoming = [line(STATUS), line(ARM)]
        self.assertEqual(self.link.rpc(READ), ARM)
        self.assertEqual(self.events, [])
        self.assertTrue(self.link.request_gripper_read())

    def test_new_gripper_target_invalidates_outstanding_probe_even_inside_100ms(self):
        for target in (CLOSE, OPEN):
            self.assertTrue(self.link.request_gripper_read())
            self.link.send_only(target)
            self.wire.incoming = [line(STATUS) + line(ARM)]
            self.assertEqual(self.link.rpc(READ), ARM)
            self.assertLess(self.wire.now - self.wire.sent[-3][0], .1)
            self.assertEqual(self.events, [])
            self.wire.sleep(.2)

    def test_teach_probe_skips_busy_send_slot_and_propagates_disconnection(self):
        self.link.send_only(CLOSE)
        self.assertFalse(self.link.request_gripper_read())
        self.assertEqual(self.wire.now, 10.)
        self.wire.sleep(.021)
        with patch.object(self.wire, "sendall", side_effect=ConnectionError):
            with self.assertRaises(ConnectionError):
                self.link.request_gripper_read()
        self.assertEqual(self.wire.timeout, 8.)

    def test_teach_query_timeout_no_retry_late_grip_ack_before_arm_feedback(self):
        self.assertIsNone(self.link.read_gripper_once())
        self.assertIsNone(self.link.read_gripper_once())
        self.assertEqual(self.wire.sent, [(10., {"command": "get_gripper_state"})])
        self.wire.incoming = [line(ACK), line(STATUS), line(ARM)]
        self.assertEqual(self.link.rpc(READ, timeout_s=.5), ARM)
        self.assertEqual(self.events, [ACK])
        self.assertEqual(self.wire.timeout, 8.)
        self.wire.incoming = [b""]
        with self.assertRaises(ConnectionError):
            self.link.read_gripper_once()

    def test_late_opening_after_close_cannot_invert_next_tap(self):
        from pico_gripper import PicoGripper
        grip = PicoGripper()
        self.link.gripper_listener = grip.receive
        self.assertIsNone(self.link.read_gripper_once())
        grip.submit(1.)
        grip.service(self.link.send_only)
        self.wire.incoming = [line(dict(STATUS, actpos=1000)) + line(ARM)]
        self.assertEqual(self.link.rpc(READ), ARM)
        self.assertIsNone(grip.opening())
        self.assertEqual(grip.toggle_basis(1.)[0], 1.)
        self.wire.incoming = [line(dict(STATUS, actpos=1))]
        self.assertEqual(self.link.read_gripper_once()["actpos"], 1)
        self.assertEqual(grip.opening(), 1)

    def test_incoming_acks_do_not_extend_measurement_deadline(self):
        def noise(_):
            if self.wire.timeout < .03:
                raise TimeoutError
            self.wire.sleep(.03)
            return line(ACK)
        self.wire.recv = noise
        self.assertIsNone(self.link.read_gripper_once())
        self.assertEqual(len(self.wire.sent), 1)
        self.assertEqual(len(self.events), 3)
        self.assertEqual(self.wire.timeout, 8.)

    def test_fragmented_status_does_not_restart_timeout_for_every_read(self):
        timeouts = []
        def trickle(_):
            timeouts.append(self.wire.timeout)
            if self.wire.timeout < .04 or len(timeouts) > 4:
                raise TimeoutError
            self.wire.sleep(.04)
            return b'{"state' if len(timeouts) == 1 else b'":"grip'
        self.wire.recv = trickle
        self.assertIsNone(self.link.read_gripper_once())
        self.assertEqual([round(value, 3) for value in timeouts], [.1, .06, .02])
        self.assertEqual(self.events, [])
        self.assertEqual(self.wire.timeout, 8.)

    def test_mixed_writes_spaced_without_pacing_unrelated_arm_reads_or_stop(self):
        self.wire.incoming = [line(ARM), line(ARM), line(ARM)]
        self.link.rpc(READ)
        self.link.rpc(READ)
        self.link.send_only(OPEN)
        self.link.send_stream(STREAM)
        self.link.send_only(CLOSE)
        self.link.rpc(READ)
        self.link.send_only(OPEN)
        stop = {"command": "set_arm_slow_stop", "arm_slow_stop": True}
        self.wire.incoming = [line(ACK) + line(stop)]
        self.assertEqual(self.link.rpc({"command": "set_arm_slow_stop"}, timeout_s=.01), stop)
        self.assertEqual([round((stamp-10.) * 1000) for stamp, _ in self.wire.sent],
                         [0, 0, 20, 40, 60, 80, 100, 100])
        self.assertEqual(self.events, [ACK])
        self.assertEqual(self.wire.timeout, 8.)

    def test_send_only_never_reads_rejects_arm_commands_and_respects_time_budget(self):
        self.link.send_only(CLOSE)
        self.assertEqual(self.wire.sent, [(10., CLOSE)])
        self.assertEqual(self.events, [])
        with self.assertRaises(TimeoutError):
            self.link.send_stream(STREAM, timeout_s=.005)
        with self.assertRaises(ValueError):
            self.link.send_only(READ)
        self.assertEqual(self.wire.sent, [(10., CLOSE)])
        self.assertEqual(self.wire.timeout, 8.)


if __name__ == "__main__":
    unittest.main()
