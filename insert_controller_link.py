"""Observe gripper replies on the RM65 connection's existing reader."""
from real.json_link import JsonArmLink


class InsertControllerLink(JsonArmLink):
    def _recv_json_locked(self):
        message = super()._recv_json_locked()
        if message.get("command") in {"set_gripper", "set_gripper_position"}:
            # The firmware's generic reply has no request ID or measured opening.
            print(f"[agx] gripper controller reply: {message!r}", flush=True)
        return message
