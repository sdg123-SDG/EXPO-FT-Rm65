"""Launch Insert from the Windows operator console. Requires Python and OpenSSH."""
import argparse
import os
import queue
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time


SERVER = "sdg"
AGX = "agx@192.168.1.240"
AGX_ROOT = "/home/agx/insert-real-online"
ROOT = "/root/disk/Residual-RL/Insert/real-online"
EXPO = "/root/disk/Residual-RL/EXPO-FT-libero90-task1"
PYTHON = EXPO + "/.venv/bin/python"
AGX_PYTHON = "/home/agx/RM65_PICO_Linux/.venv/bin/python"
TOKEN_REQUEST = "INSERT_SESSION_READ_TOKEN"
console_keys = None


def with_token(command):
    # The remote terminal has disabled echo before we write the secret over SSH.
    return (f"stty -echo && echo {TOKEN_REQUEST} && IFS= read -r INSERT_ARM_TOKEN"
            f" && export INSERT_ARM_TOKEN && {command}")


def ssh_session(role, options, destination, command, events):
    args = ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3", "-o", "EscapeChar=none",
            *options, destination, command]
    # Windows OpenSSH with -tt changes the mode of an attached local console,
    # even with stdin/stdout pipes. Only the operator process may own its console.
    process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=0,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def read_output():
        try:
            for line in process.stdout:
                events.put((role, line.decode("utf-8", errors="replace").rstrip("\r\n")))
        finally:
            events.put((role, None))

    threading.Thread(target=read_output, daemon=True).start()
    return process


def read_key():
    from insert_keyboard import ConsoleKeys

    global console_keys
    if console_keys is None:
        console_keys = ConsoleKeys(sys.stdin)
    return console_keys.next_key()


def send_operator_key(agx, key):
    if agx.stdin.write(key.encode("ascii")) != 1:
        raise OSError("incomplete AGX key write")
    print(f"[pc] {key!r} sent to AGX SSH; awaiting AGX output.", flush=True)


def launch(check, resume, warmup_from=()):
    global console_keys
    if not check and (os.name != "nt" or not sys.stdin.isatty()):
        raise RuntimeError("Open start-insert.cmd in an interactive Windows console.")
    arm_port, pc_port, learner_port = (19112, 19113, 19120) if check else (18112, 18113, 18120)
    learner_cmd = ("exec " + PYTHON + f" -u tests/launcher_probe.py {learner_port}" if check
                   else "exec bash scripts/train_online_insert.sh")
    if resume:
        learner_cmd += " --resume --run_name=" + shlex.quote(resume)
    elif not check and warmup_from:
        learner_cmd += " --warmup_from=" + shlex.quote(",".join(warmup_from))
    agx_cmd = (f"cd {AGX_ROOT} && export INSERT_SESSION_ID={secrets.token_hex(16)} PYTHONPATH=/usr/lib/python3/dist-packages"
               f'${{PYTHONPATH:+:$PYTHONPATH}} && exec {AGX_PYTHON} -u agx_robot.py'
               f" --host 127.0.0.1 --port {arm_port}")
    if check:
        agx_cmd += " --dry-robot"
    rollout_cmd = (f'cd {ROOT} && export PYTHONPATH="$PWD:{EXPO}/expo-ft${{PYTHONPATH:+:$PYTHONPATH}}"'
                   f" && exec {PYTHON} -u insert_rollout.py --robot-port {arm_port} --learner-port {learner_port}")
    token = secrets.token_hex(32).encode("ascii") + b"\n"
    events = queue.Queue()
    sessions = {}
    prompted = set()
    arm_ready = False
    operator_ready = False
    initial_start_available = True
    quitting = False
    label_confirmed = False
    dry_ready = False
    reconnect_at = None

    def start_agx(*, reattach=False):
        command = agx_cmd + (" --reattach" if reattach else "")
        return ssh_session("agx", ["-o", "HostKeyAlias=192.168.123.171",
                                   "-L", f"127.0.0.1:{pc_port}:127.0.0.1:{arm_port}"],
                           AGX, with_token(command), events)

    try:
        print("Starting learner on sdg..." if not check else "Checking SSH and rollout with a simulated arm and learner...")
        if not check:
            print("Learner 就绪后机械臂会自动低速回到 Insert 示教初始姿态。请保持回位路径清空。", flush=True)
        preflight = (f"if [ -n \"$(ss -Hltn 'sport = :{learner_port}')\" ]; then "
                     f"echo 'Learner port {learner_port} already in use'; exit 1; fi")
        sessions["learner"] = ssh_session("learner", ["-R", f"127.0.0.1:{arm_port}:127.0.0.1:{pc_port}"],
                                          SERVER, f"{preflight}; cd {ROOT} && {learner_cmd}", events)
        while True:
            if reconnect_at is not None and time.monotonic() >= reconnect_at:
                sessions["agx"] = start_agx(reattach=True)
                reconnect_at = None
            key = None if check else read_key()
            had_key = key is not None
            if key == "q" and arm_ready and not quitting:
                sessions["agx"].stdin.write(b"q")
                quitting = True
                print("[pc] 已请求退出。已标记的回合会等服务器保存和更新完成。", flush=True)
            elif key == "\x03" or (key == "q" and not arm_ready and not quitting):
                print("[pc] Stopping the Insert session.", flush=True)
                return
            # Only one scene per manual launch. A repeated prompt or an SSH
            # reattachment must never rearm the initial confirmation.
            if key == "r":
                if not operator_ready or not initial_start_available:
                    key = None
                else:
                    initial_start_available = False
            if not quitting and key and key in "rgtacsfO":
                if operator_ready:
                    try:
                        send_operator_key(sessions["agx"], key)
                    except OSError as exc:
                        operator_ready = False  # EOF below handles the lost SSH session.
                        print(f"[pc] {key!r} could not be sent: {exc}", flush=True)
                else:
                    print(f"[pc] {key!r} ignored: AGX operator input is not ready.", flush=True)
            try:
                # With a live console, never sleep on the SSH queue while an
                # operator may be trying to pause or end the episode.
                role, line = events.get(timeout=0 if had_key or console_keys is not None else 0.01)
            except queue.Empty:
                if not had_key and console_keys is not None:
                    console_keys.wait_for_input()
                continue
            if line is None:
                status = sessions[role].wait(timeout=5)
                if quitting and role == "agx" and status == 0:
                    if label_confirmed:
                        # The AGX can exit immediately after acknowledging
                        # finish_episode. Keep the learner's SSH session alive
                        # until its own shutdown, even if q is pressed again.
                        operator_ready = arm_ready = False
                        print("[pc] AGX 已退出，等待 Learner 完成并退出。", flush=True)
                        continue
                    return
                if role == "learner" and not check and status == 0:
                    return
                if role == "agx" and not quitting and not check and "rollout" in sessions:
                    sessions.pop("agx").stdin.close()
                    prompted.discard("agx")
                    operator_ready = arm_ready = False
                    initial_start_available = False
                    reconnect_at = time.monotonic() + 3
                    print(f"AGX session lost (exit {status}); learner stays up. Reconnecting...", flush=True)
                    continue
                raise RuntimeError(f"{role} SSH session ended (exit {status}).")
            if role in {"agx", "rollout"} and line == TOKEN_REQUEST and role not in prompted:
                try:
                    sessions[role].stdin.write(token)
                except OSError:
                    if role == "agx":
                        continue  # The reader reports EOF and drives reconnection.
                    raise
                prompted.add(role)
                continue
            if ((role == "agx" and line.startswith(("[agx] episode label ", "[agx] episode labeled;")))
                    or (role == "learner" and line.startswith("[replay] episode="))):
                # A key write alone cannot tell us whether AGX accepted s/f.
                label_confirmed = True
            print(f"[{role}] {line}", flush=True)
            if check and role == "agx" and line == "[agx] dry robot: no controller and no cameras":
                dry_ready = True
            if role == "learner" and "agx" not in sessions and "rollout" not in sessions and (
                f"EnvClient listening for rollout client on 127.0.0.1:{learner_port}" in line
            ):
                sessions["agx"] = start_agx()
            elif role == "agx" and not arm_ready and line == f"[agx] listening on 127.0.0.1:{arm_port}":
                arm_ready = True
                if "rollout" not in sessions:
                    sessions["rollout"] = ssh_session("rollout", [], SERVER, with_token(rollout_cmd), events)
            elif role == "agx" and initial_start_available and line.startswith("[agx] waiting for r |"):
                operator_ready = True
            elif check and role == "learner" and line == "INSERT_LAUNCH_CHECK_OK":
                print("PASS: simulated AGX, cameras, HOLD, teach O +1/-1, resume and label.")
                return
            elif check and role == "learner" and line.startswith("INSERT_CHECK_"):
                keys = {"INSERT_CHECK_GRASP": "gtO", "INSERT_CHECK_OPEN": "O",
                        "INSERT_CHECK_RESUME": "g", "INSERT_CHECK_LABEL": "s"}.get(line)
                if not dry_ready or not keys:
                    raise RuntimeError("Unverified simulated keyboard test")
                for simulated in keys:
                    send_operator_key(sessions["agx"], simulated)
    except KeyboardInterrupt:
        print("[pc] Ctrl+C received; stopping the Insert session.", flush=True)
        raise
    finally:
        if console_keys is not None:
            console_keys.close()
            console_keys = None
        arm = sessions.get("agx")
        if arm_ready and arm.poll() is None:
            try:
                arm.stdin.write(b"!")  # forced cleanup after an interrupt or a failed session
                arm.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        # Each remote command owns its SSH PTY; hangup closes its foreground job.
        for child in reversed(list(sessions.values())):
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)
            child.stdin.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exercise the chain with a simulated arm and learner")
    mode.add_argument("--resume", metavar="RUN", help="resume a saved server run")
    mode.add_argument("--warmup-from", metavar="RUN", nargs="+",
                      help="seed a new run with completed online replay from these server runs")
    args = parser.parse_args()
    run_names = [args.resume] if args.resume else args.warmup_from or []
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in run_names):
        parser.error("expected a run directory name")
    try:
        launch(args.check, args.resume, args.warmup_from)
    except KeyboardInterrupt:
        print("Session stopped.")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
