"""One CPU-only learner session for start-insert --check."""
import sys
import threading
import time

from openpi_client import msgpack_numpy
from websockets.sync.server import serve


def main(port):
    finished = threading.Event()
    errors = []

    def handle(conn):
        def call(operation, **kwargs):
            conn.send(msgpack_numpy.Packer().pack(dict(operation=operation, **kwargs)))
            reply = msgpack_numpy.unpackb(conn.recv(timeout=10))
            if reply.get("status") == "error":
                raise RuntimeError(reply["message"])
            return reply

        try:
            assert call("create_env")["env_id"] == "insert-real"
            reset = call("reset")
            obs = reset["observation"]
            assert not reset["done"] and obs["state"].shape == (7,)
            assert obs["image"].shape == obs["wrist_image"].shape == (224, 224, 3)
            assert call("release_policy")["motion_enabled"]
            assert call("step", mode="hold")["action_type"] == "hold"
            for event, target in (("GRASP", 1), ("OPEN", -1)):
                print("INSERT_CHECK_" + event, flush=True)
                for _ in range(40):
                    obs = call("get_observation")
                    if not obs["paused"] and not obs["motion_enabled"] and obs["frame_pair"]:
                        step = call("step", mode="hold", motion_epoch=obs["motion_epoch"],
                                    frame_pair=obs["frame_pair"])
                        if step["action_type"] == "human" and step["action"][6] == target:
                            print(f"Verified simulated human step gripper={target:+d}", flush=True)
                            break
                    time.sleep(.05)
                else:
                    raise RuntimeError(f"missing teach toggle {target:+d}")
            print("INSERT_CHECK_RESUME", flush=True)
            for _ in range(40):
                obs = call("get_observation")
                if obs["motion_enabled"]:
                    break
                call("step", mode="hold", motion_epoch=obs["motion_epoch"], frame_pair=obs["frame_pair"])
                time.sleep(.05)
            else:
                raise RuntimeError("no return to policy after teaching")
            print("INSERT_CHECK_LABEL", flush=True)
            for _ in range(80):
                result = call("get_observation")
                if result["done"]:
                    assert result["success"] and not result["device_fault"]
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("operator key did not reach the simulated arm")
            assert call("finish_episode", success=True)["status"] == "success"
            print("INSERT_LAUNCH_CHECK_OK", flush=True)
        except Exception as exc:
            errors.append(exc)
        finally:
            finished.set()

    with serve(handle, "127.0.0.1", port, compression=None, max_size=None) as listener:
        threading.Thread(target=listener.serve_forever, daemon=True).start()
        print(f"EnvClient listening for rollout client on 127.0.0.1:{port}", flush=True)
        if not finished.wait(90):
            raise TimeoutError("rollout did not finish the startup check")
    if errors:
        raise errors[0]


if __name__ == "__main__":
    main(int(sys.argv[1]))
