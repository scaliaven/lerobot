"""Hardware-free tests: real loopback HTTP through remote-policy-bridge, with a fake arm."""

import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest
from client import JOINTS, RemoteAgent, RemotePolicy, SO101Arm, main, run_episode
from remote_policy_bridge.transport import make_server, serve_in_background

CONTRACT = "test/so101/v1"
LIMITS = dict.fromkeys(JOINTS, (-90.0, 90.0)) | {"gripper": (0.0, 100.0)}


def test_close_after_partial_camera_startup_releases_open_components():
    opened, failed = Mock(is_connected=True), Mock(is_connected=False)
    arm = SO101Arm.__new__(SO101Arm)
    arm.lock = threading.Lock()
    arm.robot = Mock(is_connected=False, cameras={"opened": opened, "failed": failed})
    arm.robot.config.disable_torque_on_disconnect = False
    arm.robot.bus.is_connected = True

    arm.close()

    arm.robot.bus.disconnect.assert_called_once_with(False)
    opened.disconnect.assert_called_once()
    failed.disconnect.assert_not_called()


class FakeArm:
    limits = LIMITS

    def __init__(self):
        self.state = np.full(6, 10.0, dtype=np.float32)
        self.executed, self.holds = [], 0

    def observe(self):
        return {"state": self.state.copy(), "images": {"front": np.zeros((4, 4, 3), np.uint8)}}

    def execute(self, target):
        self.executed.append(np.array(target))
        self.state = np.array(target, dtype=np.float32)

    def hold(self):
        self.holds += 1


def episode(predict, arm, **overrides):
    server = make_server(predict, contract=CONTRACT, host="127.0.0.1", port=0)
    with serve_in_background(server) as url:
        agent = RemoteAgent(RemotePolicy(url, CONTRACT, timeout=5))
        kwargs = {
            "context": {"task": "t"},
            "fps": 200,
            "max_steps": 4,
            "actions_per_chunk": 1,
            "max_action_age": 2,
            "first_action_age": 2,
            "max_step": 15,
        }
        return run_episode(agent, arm, **(kwargs | overrides))


def test_single_actions_reach_the_arm():
    seen = []

    def predict(obs, ctx):
        seen.append((obs["state"].shape, obs["images"]["front"].dtype, ctx["task"], ctx["step"]))
        return obs["state"] + 1

    arm = FakeArm()
    assert episode(predict, arm)
    assert len(arm.executed) == 4 and np.allclose(arm.state, 14)
    assert seen[0] == ((6,), np.uint8, "t", 0) and seen[-1][3] == 3
    assert arm.holds == 1  # Holds at the end of the episode.


def test_chunk_is_consumed_before_requerying():
    calls = []

    def predict(obs, ctx):
        calls.append(ctx["step"])
        return obs["state"] + np.arange(1, 4)[:, None]  # (3, 6) chunk

    arm = FakeArm()
    assert episode(predict, arm, actions_per_chunk=2)
    assert calls == [0, 1]
    # Chunk targets are absolute, relative to the state each query observed: 11, 12, then 13, 14.
    assert [float(t[0]) for t in arm.executed] == [11, 12, 13, 14]


@pytest.mark.parametrize(
    "bad",
    [np.zeros(5), np.full(6, np.nan), np.full(6, 500.0), np.full(6, 40.0), "not an array"],
)
def test_bad_actions_hold_and_never_execute(bad):
    arm = FakeArm()
    assert not episode(lambda obs, ctx: bad, arm)
    assert arm.executed == [] and arm.holds == 1


def test_late_reply_triggers_watchdog_and_is_not_executed():
    def predict(obs, ctx):
        time.sleep(0.5)
        return obs["state"]

    arm = FakeArm()
    assert not episode(predict, arm, first_action_age=0.2)
    assert arm.executed == [] and arm.holds >= 1


def test_check_only_never_connects_and_rejects_contract_mismatch():
    server = make_server(lambda obs, ctx: obs, contract=CONTRACT, host="127.0.0.1", port=0)
    with serve_in_background(server) as url:
        assert main(["--endpoint", url, "--contract", CONTRACT, "--check-only"]) == 0
        with pytest.raises(SystemExit) as exit_info:
            main(["--endpoint", url, "--contract", "other/v1", "--check-only"])
    assert exit_info.value.code == 2
