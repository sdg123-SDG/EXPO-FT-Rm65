"""Insert-specific command restrictions and gripper reply logging."""
from real.json_link import JsonArmLink


class InsertControllerLink(JsonArmLink):
    def rpc(self, payload, *, timeout_s=None):
        if payload.get("command") == "set_arm_stop":
            raise ValueError("set_arm_stop is disabled for Insert")
        return super().rpc(payload, timeout_s=timeout_s)

    def _recv_json_locked(self):
        message = super()._recv_json_locked()
        if message.get("command") in {"set_gripper", "set_gripper_position"}:
            # The firmware's generic reply has no request ID or measured opening.
            print(f"[agx] gripper controller reply: {message!r}", flush=True)
        return message
