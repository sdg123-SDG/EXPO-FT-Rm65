"""Insert-specific controller commands and reply handling."""
from contextlib import contextmanager
import json
import threading
import time

from real.json_link import JsonArmLink


_GRIPPER_WRITES = ("set_gripper_position", "set_gripper_pick_on")
_GRIPPER_REPLIES = ("set_gripper", *_GRIPPER_WRITES)
_GRIPPER_STATE = ("gripper_state", "get_gripper_state")
_OPENING_MAX_AGE_S = .100
_MIXED_GAP_S = 0.020  # RM65_PICO scripts/latest_bridge.py uses one outbound packet per 20 ms slot.


def _valid_opening(message):
    # Same validity checks as RM65_PICO scripts/real_pico.py.
    opening = message.get("actpos")
    return (message.get("enable") == 1 and message.get("status") == 1 and message.get("error") == 0
            and type(opening) in (int, float) and 0 <= opening <= 1000)


class InsertControllerLink(JsonArmLink):
    def __init__(self, sock, *, timeout_s=8.0):
        super().__init__(sock, timeout_s=timeout_s)
        # Reserve a send slot and call the SDK atomically. SDK operations also
        # take this lock, including the receive parser on the shared socket.
        self._lock = threading.RLock()
        self._last_packet = self._last_grip = float("-inf")
        self._request = None
        self._malformed_replies = 0
        self.gripper_listener = None
        # No request ID in the firmware. None means no read outstanding.
        # Keep expired reads outstanding until their late reply is drained.
        self._opening_deadline = None

    @contextmanager
    def _send_slot(self, command, timeout_s):
        """Space mixed writes without sleeping under the controller lock."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        grip = command in _GRIPPER_WRITES
        while True:
            budget = -1 if deadline is None else max(0., deadline - time.monotonic())
            if not self._lock.acquire(timeout=budget):
                raise TimeoutError("controller send lock deadline exceeded")
            now = time.monotonic()
            delay = (self._last_packet if grip else self._last_grip) + _MIXED_GAP_S - now
            if command == "set_arm_slow_stop" or delay <= 0:
                break
            self._lock.release()
            if deadline is not None and now + delay >= deadline:
                raise TimeoutError("no mixed controller send slot before deadline")
            time.sleep(delay)
        try:
            if deadline is not None and now >= deadline:
                raise TimeoutError("controller send deadline exceeded")
            if command == "get_gripper_state":
                if self._opening_deadline is not None:
                    raise TimeoutError("gripper query already outstanding")
                self._opening_deadline = now + _OPENING_MAX_AGE_S
            elif grip and self._opening_deadline is not None:
                # A measurement taken before this write cannot drive the
                # next toggle, even if its reply is less than 100 ms old.
                self._opening_deadline = float("-inf")
            self._request = command
            yield None if deadline is None else deadline - now
        finally:
            if self._request == "get_gripper_state" and self._opening_deadline is not None:
                self._opening_deadline = float("-inf")  # synchronous read failed
            self._request = None
            self._last_packet = time.monotonic()
            if grip:
                self._last_grip = self._last_packet
            self._lock.release()

    def send_only(self, payload, *, timeout_s=0.2):
        """Write a gripper target without consuming the next arm reply."""
        command = payload.get("command")
        if command not in _GRIPPER_WRITES:
            raise ValueError("send_only only accepts gripper targets")
        line = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode() + b"\r\n"
        with self._send_slot(command, timeout_s) as remaining:
            previous = self._sock.gettimeout()
            try:
                self._sock.settimeout(remaining)
                self._sock.sendall(line)
            finally:
                self._sock.settimeout(previous)

    def send_stream(self, payload, *, timeout_s=0.1):
        with self._send_slot(payload.get("command"), timeout_s) as remaining:
            return super().send_stream(payload, timeout_s=remaining)

    def request_gripper_read(self):
        """Send a single optional probe. Regular controller reads drain the reply."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if (self._request is not None or self._opening_deadline is not None
                    or time.monotonic() - self._last_grip < _MIXED_GAP_S):
                return False
            previous = self._sock.gettimeout()
            try:
                self._sock.settimeout(0.0)
                self._sock.sendall(b'{"command":"get_gripper_state"}\r\n')
            finally:
                self._sock.settimeout(previous)
            self._last_packet = time.monotonic()
            self._opening_deadline = self._last_packet + _OPENING_MAX_AGE_S
            return True
        finally:
            self._lock.release()

    def read_gripper_once(self):
        """Synchronous diagnostic only. The teach path uses request_gripper_read."""
        if self._opening_deadline is not None:
            return None
        try:
            reply = self.rpc({"command": "get_gripper_state"}, timeout_s=_OPENING_MAX_AGE_S)
        except TimeoutError:
            return None  # Some RM65 firmware does not support this query.
        return reply if _valid_opening(reply) else None

    def rpc(self, payload, *, timeout_s=None):
        command = payload.get("command")
        if command == "set_arm_stop":
            raise ValueError("set_arm_stop is disabled for Insert")
        prior_errors = self._malformed_replies
        start = time.monotonic()
        try:
            with self._send_slot(command, timeout_s) as remaining:
                return super().rpc(payload, timeout_s=remaining)
        except TimeoutError:
            # Only repeat a read, and only when we lost a malformed reply.
            if command != "get_current_arm_state" or timeout_s is None or self._malformed_replies == prior_errors:
                raise
            retry = min(0.25, start + timeout_s - time.monotonic())
            if retry <= 0:
                raise
            print("[agx] retrying joint feedback after a malformed controller reply", flush=True)
            with self._send_slot(command, retry) as remaining:
                return super().rpc(payload, timeout_s=remaining)

    def _notify_gripper(self, message):
        # The listener runs under the SDK lock and must not call the controller.
        if self.gripper_listener is not None:
            self.gripper_listener(message)
        else:
            print(f"[agx] gripper controller reply: {message!r}", flush=True)

    def _skip_reply(self, message):
        command = message.get("command")
        if command in _GRIPPER_REPLIES:
            self._notify_gripper(message)
            return self._request not in _GRIPPER_WRITES or command not in ("set_gripper", self._request)
        if command in _GRIPPER_STATE or message.get("state") in _GRIPPER_STATE:
            expiry, self._opening_deadline = self._opening_deadline, None
            if expiry is not None and time.monotonic() <= expiry and _valid_opening(message):
                self._notify_gripper(message)
            return self._request != "get_gripper_state"
        return self._request == "get_gripper_state"

    def _recover_interleaved_ack(self, raw):
        # RM65_PICO latest_bridge._read: the firmware sometimes inserts an
        # entire ACK plus CRLF in a joint feedback line, even inside a key.
        # The SDK has already removed this line. Put the preceding bytes back
        # ahead of the suffix and let the SDK validate the reassembled JSON.
        if not raw.startswith('{"state"'):
            return False
        for index in range(1, len(raw)):
            if raw[index] != "{":
                continue
            try:
                ack, end = json.JSONDecoder().raw_decode(raw, index)
            except json.JSONDecodeError:
                continue
            if (isinstance(ack, dict) and ack.get("command") == "set_gripper"
                    and isinstance(ack.get("state"), bool) and not raw[end:].strip()):
                self._buf[:0] = raw[:index].encode()
                self._notify_gripper(ack)
                return True
        return False

    def _recv_json_locked(self):
        timeout = self._sock.gettimeout()
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while True:
                # The SDK normally applies the socket timeout to each recv().
                # Bound a fragmented line by the same deadline as the entire
                # query, then use the SDK decoder on its buffered bytes.
                while deadline is not None and b"\n" not in self._buf:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("controller line not completed before deadline")
                    self._sock.settimeout(remaining)
                    part = self._sock.recv(4096)
                    if not part:
                        raise ConnectionError("controller disconnected")
                    self._buf.extend(part)
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("no matching controller reply before deadline")
                try:
                    message = super()._recv_json_locked()
                except json.JSONDecodeError as exc:
                    if not self._recover_interleaved_ack(exc.doc):
                        self._malformed_replies += 1
                        excerpt = exc.doc[max(0, exc.pos - 60):exc.pos + 60]
                        print(f"[agx] malformed controller reply discarded at {exc.pos}: {excerpt!r}", flush=True)
                else:
                    if not self._skip_reply(message):
                        return message
        finally:
            if deadline is not None:
                self._sock.settimeout(timeout)
