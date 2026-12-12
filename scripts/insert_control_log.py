"""Small AGX-side event log. Only explicit operator/controller events go here."""
from datetime import datetime
import os
from pathlib import Path
import time


_fd = None


def start_log(root, dry):
    global _fd
    directory = Path(root) / "logs" / "operator-events"
    name = ("dry" if dry else "real") + f"-{time.time_ns()}-{os.getpid()}.log"
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        _fd = os.open(directory / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as exc:
        print(f"[agx] control log unavailable: {exc}", flush=True)
        return
    note(f"[agx] control log {directory / name}")


def note(message, *, echo=True):
    global _fd
    if _fd is not None:
        stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        try:
            # Write through even if the keyboard thread exits via os._exit.
            os.write(_fd, f"{stamp} {message}\n".encode("utf-8", "replace"))
        except OSError as exc:
            _fd = None
            print(f"[agx] control log write failed: {exc}", flush=True)
    if echo:
        print(message, flush=True)
