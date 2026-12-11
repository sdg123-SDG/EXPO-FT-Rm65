"""One guarded return to the recorded Insert pose in an isolated AGX process."""
import argparse
from datetime import datetime
import ipaddress
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


REPO = Path(__file__).resolve().parents[1]
PICO = Path("/home/agx/RM65_PICO_Linux")
TRIAL = PICO / "experiments/vr_teleop_rm65_pico_sim"
TARGET_CONTROLLER_DEG = [-6.424, -29.915, -31.696, 0.828, -96.681, -4.909]
HOME_TOLERANCE_DEG = 0.3


def load_bridge():
    import mujoco

    sys.path.insert(0, str(TRIAL))
    import real_bridge

    # The installed bridge resolves its SDK at import time, and subsequently
    # reads its taught pose from PROJECT/logs/real/taught_pose.json. Select the
    # versioned Insert pose in this worker only, leaving the field file intact.
    real_bridge.PROJECT = REPO / "config/rm65_pico"
    saved = json.loads((real_bridge.PROJECT / "logs/real/taught_pose.json").read_text(encoding="utf-8"))
    if not np.array_equal(real_bridge.apply_joint_axis_sign(saved["joint_mdh_deg"]), TARGET_CONTROLLER_DEG):
        raise ValueError("Insert pose does not match the recorded controller coordinates")
    model = mujoco.MjModel.from_xml_path(str(TRIAL / "vr_teleop/example/scene/scene_rm65.xml"))
    return real_bridge.RealBridge, model


def check_controller_available(address):
    host, port = address.rsplit(":", 1)
    ip = ipaddress.IPv4Address(host)
    if ip.is_loopback or not 1 <= int(port) <= 65535:
        raise ValueError("startup return requires the physical controller address")
    connections = subprocess.check_output(
        ["ss", "-Htn", "state", "established", "dst", str(ip), "dport", "=", port], text=True)
    if connections.strip():
        raise RuntimeError("controller already has an established connection on AGX")
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = entry.read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(arg.rsplit(b"/", 1)[-1] in (b"real_pico_guard.py", b"real_arm_guard.py") for arg in args):
            raise RuntimeError(f"an existing RM65 guard is active (pid {entry.parent.name})")


def return_to_insert(address):
    bridge_class, model = load_bridge()
    # load_bridge resolves the installed controller SDK in this worker.
    sys.path.insert(0, str(REPO))
    from insert_controller_link import InsertControllerLink
    log_root = PICO / "logs/real"
    log_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("insert_start_%Y%m%d_%H%M%S_"),
                                   dir=log_root)) / "bridge.jsonl"
    check_controller_available(address)
    print(f"[agx] startup home | Insert, v=10%, trace {output}", flush=True)
    bridge = bridge_class(model, address, output, "grip", link_factory=InsertControllerLink.connect)
    try:
        # Independent cross-check in the controller frame from the verified
        # Insert return trace, including the three sign-flipped joints.
        actual = np.rad2deg(bridge.initial_sim_q_rad)
        if actual.shape != (6,) or not np.allclose(actual, TARGET_CONTROLLER_DEG, rtol=0, atol=HOME_TOLERANCE_DEG):
            raise RuntimeError(f"Insert startup joint feedback outside tolerance: {actual}")
    finally:
        bridge.close()
    if not bridge.transport.exit_confirmed:
        raise RuntimeError("startup return ended without confirmed hold")
    print(f"[agx] startup home verified | controller degrees {actual.round(3).tolist()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    return_to_insert(parser.parse_args().address)
