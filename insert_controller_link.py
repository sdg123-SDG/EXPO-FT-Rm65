"""Insert-specific controller commands and reply handling."""
import json
import time

from real.json_link import JsonArmLink


class InsertControllerLink(JsonArmLink):
    _malformed_replies = 0

    def rpc(self, payload, *, timeout_s=None):
        command = payload.get("command")
        if command == "set_arm_stop":
            raise ValueError("set_arm_stop is disabled for Insert")
        prior_errors = self._malformed_replies
        try:
            return super().rpc(payload, timeout_s=timeout_s)
        except TimeoutError:
            # Only repeat a read, and only when we lost a malformed reply.
            if command != "get_current_arm_state" or timeout_s is None or self._malformed_replies == prior_errors:
                raise
            print("[agx] retrying joint feedback after a malformed controller reply", flush=True)
            return super().rpc(payload, timeout_s=min(timeout_s, 0.25))

    def _recv_json_locked(self):
        timeout = self._sock.gettimeout()
        deadline = None if timeout is None else time.monotonic() + timeout
        shortened = False
        try:
            while True:
                try:
                    message = super()._recv_json_locked()
                    break
                except json.JSONDecodeError as exc:
                    # The SDK already consumed the broken line. Keep the next
                    # line and preserve the receive deadline.
                    self._malformed_replies += 1
                    excerpt = exc.doc[max(0, exc.pos - 60):exc.pos + 60]
                    print(f"[agx] malformed controller reply discarded at {exc.pos}: {excerpt!r}", flush=True)
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("no valid controller reply after malformed JSON") from exc
                        self._sock.settimeout(remaining)
                        shortened = True
        finally:
            if shortened:
                self._sock.settimeout(timeout)
        if message.get("command") in {"set_gripper", "set_gripper_position", "set_gripper_pick_on"}:
            # The firmware's generic reply has no request ID or measured opening.
            print(f"[agx] gripper controller reply: {message!r}", flush=True)
        return message
