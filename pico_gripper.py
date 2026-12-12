"""Gripper part of RM65_PICO_Linux/scripts/latest_bridge.py (840a837).

The two Insert targets use LatestTransport's latest-only queue, short ACK
window and single position retry. RobotCore owns the shared JSON connection
and serializes these methods with command_lock. No second socket or reader.
"""
import math
import time

from scripts.insert_control_log import note


GRIPPER_ACK_WAIT_S = .15
GRIPPER_MIN_GAP_S = .15
GRIPPER_RESEND_AFTER_S = .5
FEEDBACK_MAX_AGE_S = .3
PICK = "set_gripper_pick_on"
POSITION = "set_gripper_position"


def packet(intent):
    if intent == 1:
        return dict(command=PICK, speed=500, force=500, block=False)
    if intent == -1:
        return dict(command=POSITION, position=1000, block=False)
    raise ValueError("Expected binary gripper intent")


class PicoGripper:
    def __init__(self):
        self.target = None                   # unsent, latest wins
        self.last_sent = None                # local write, used for deduplication
        self.last_send_at = -math.inf
        self.inflight = False
        self.resend = False
        self.ack = None                      # command acceptance only
        self.unresolved = {}                 # possible late replies by direction
        self.feedback = None
        self.entry_basis = None
        self.sequence = 0

    def cancel(self):
        """Discard unsent work when ownership changes. Keep the last wire state."""
        self.target = None
        self.resend = False
        self.entry_basis = None

    def handover(self):
        self.cancel()
        if self.ack is False:
            # A rejected target must not suppress the new owner's first
            # request. Never retry a force command on a timer.
            self.last_sent = None

    def submit(self, intent, *, force=False):
        if not force and intent == self.last_sent:
            self.target = None
            return
        self.target = intent
        self.resend = False

    def expire(self, now):
        if self.inflight and now - self.last_send_at >= GRIPPER_ACK_WAIT_S:
            self.inflight = False
            note(f"[gripper #{self.sequence}] no matched ACK within 150 ms", echo=False)
            # PICO observed generic ACKs 0.3-0.9 s after a force command.
            # Keep these out of the next command's short ACK window.
            self.unresolved[packet(self.last_sent)["command"]] = self.last_send_at

    def service(self, send):
        """Run one PICO dispatch slot. Never wait for a reply or replay a FIFO."""
        now = time.monotonic()
        self.expire(now)
        if self.inflight or now - self.last_send_at < GRIPPER_MIN_GAP_S:
            return None
        retry = self.target is None
        if retry and (not self.resend or now - self.last_send_at < GRIPPER_RESEND_AFTER_S):
            return None
        intent = self.last_sent if retry else self.target
        self.cancel()
        send(packet(intent))
        self.sequence += 1
        self.last_send_at = time.monotonic()
        self.last_sent = intent
        self.inflight = True
        self.resend = not retry and intent == -1
        self.ack = self.feedback = None
        note(f"[gripper #{self.sequence}] sent={intent:+.0f} retry={retry} "
             f"mono={self.last_send_at:.3f} jaw=unknown")
        return intent

    def receive(self, msg):
        """Called inside the SDK receive lock. No I/O back to the controller."""
        now = time.monotonic()
        name = msg.get("command")
        if name not in ("set_gripper", POSITION, PICK):
            opening = msg.get("actpos")
            if (msg.get("enable") == 1 and msg.get("status") == 1 and msg.get("error") == 0
                    and type(opening) in (float, int) and 0 <= opening <= 1000):
                self.feedback = (now, opening)
                if opening == 1000 and self.last_sent == -1:
                    self.resend = False
            return
        self.expire(now)
        # Old pick_on ACKs can arrive inside a later open's ACK window.
        # A generic ACK cannot identify the request after a missed response.
        generic = name == "set_gripper"
        ambiguous = any(now - stamp <= 1.0 and (generic or name == old)
                        for old, stamp in self.unresolved.items())
        if (not self.inflight or ambiguous or type(msg.get("state")) is not bool
                or (not generic and name != packet(self.last_sent)["command"])):
            note(f"[gripper] unmatched reply {msg!r}")
            return
        self.inflight = False
        self.ack = msg["state"]
        if self.ack:
            self.resend = False
        else:
            print(f"[gripper #{self.sequence}] rejected; check the jaw before continuing", flush=True)
        note(f"[gripper #{self.sequence}] controller accepted={self.ack}")

    def opening(self):
        if self.feedback is not None and time.monotonic() - self.feedback[0] <= FEEDBACK_MAX_AGE_S:
            return self.feedback[1]
        return None

    def toggle_basis(self, fallback):
        if self.target is not None:
            return self.target, "queued"
        opening = self.opening()
        if opening is not None:
            # An intermediate position can be a moving jaw or a held part.
            if opening == 1000:
                return -1., "measured open"
            if opening <= 1:
                return 1., "measured closed"
        if self.entry_basis is not None:
            return self.entry_basis, "teach entry"
        if self.ack is False:
            return -fallback, "last target rejected"
        return fallback, "last command"
