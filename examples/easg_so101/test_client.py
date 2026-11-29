"""Hardware-free tests: real FK/IK on the SO-101 URDF, real loopback HTTP, a fake arm and fake EASG server.

Needs placo and the URDF in SO101/ (see README). No motors, cameras or Claude calls.
"""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from client import CONTRACT, Config, EasgSO101, RemotePolicy, SO101Hardware, run_episode
from remote_policy_bridge.transport import make_server, serve_in_background

HERE = Path(__file__).resolve().parent
pytest.importorskip("placo")
if not (HERE / "SO101" / "so101_new_calib.urdf").exists():
    pytest.skip("SO-101 URDF not downloaded", allow_module_level=True)


class FakeHardware:
    limits = dict.fromkeys(
        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"), (-110.0, 110.0)
    )
    limits["gripper"] = (0.0, 100.0)

    def __init__(self):
        self.joints = np.array([0, -30, 30, 60, 0, 50], dtype=float)
        self.sent, self.holds = 0, 0

    def read_joints(self):
        return self.joints.copy()

    def read_images(self):
        return np.full((48, 64, 3), 120, np.uint8), np.full((30, 40, 3), 120, np.uint8)

    def send_joints(self, targets):
        self.sent += 1
        self.joints = np.asarray(targets, dtype=float).copy()

    def hold(self):
        self.holds += 1


def check_like_easg(obs):
    """The checks in EASG's bridge_server.check_observation."""
    rgb = obs["wrist_rgb"]
    assert rgb.dtype == np.uint8 and rgb.ndim == 3
    if "wrist_depth" in obs:
        assert obs["wrist_depth"].shape == rgb.shape[:2]
    assert obs["external_rgb"].dtype == np.uint8 and obs["wrist_K"].shape == (3, 3)
    assert float(obs["gripper_width_m"]) >= 0
    for key in ("T_world_wrist", "tcp_pose"):
        rot = obs[key][:3, :3]
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) and np.linalg.det(rot) > 0.99


@pytest.fixture
def robot():
    config = Config.load(HERE / "config.example.json")
    return EasgSO101(FakeHardware(), config)


def fake_easg(offsets, no_depth=False):
    """Replies 'move' to tcp + each offset (metres, world frame), then 'done', then 'end'.

    no_depth mimics bridge_server --no-wrist-depth, which refuses observations carrying wrist_depth.
    """
    state = {"i": 0, "seen": [], "end": None}

    def predict(obs, ctx):
        if "end" in obs:
            state["end"] = obs["end"]
            return {"kind": "end", "success": obs["end"]["success"]}
        if no_depth and "wrist_depth" in obs:
            return {"kind": "none", "error": "observation rejected: do not send wrist_depth", "step": None}
        check_like_easg(obs)
        state["seen"].append(obs)
        i = state["i"]
        state["i"] += 1
        if i < len(offsets):
            target = obs["tcp_pose"].copy()
            target[:3, 3] += offsets[i]
            return {
                "kind": "move",
                "step": f"step_{i}",
                "motion": {},
                "target_tcp_world": target,
                "gripper_state": 0.0,
            }
        if i == len(offsets):
            return {"kind": "done", "step": f"step_{i}"}
        return {"kind": "end", "stop_reason": "done_streak"}

    return predict, state


def run(robot, offsets, armed, monkeypatch, no_depth=False):
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    predict, state = fake_easg(offsets, no_depth)
    with serve_in_background(make_server(predict, contract=CONTRACT, host="127.0.0.1", port=0)) as url:
        result = run_episode(
            RemotePolicy(url, CONTRACT, timeout=10), robot, task="t", label="test", armed=armed
        )
    return result, state


def test_small_move_is_executed_and_large_move_refused(robot, monkeypatch):
    robot.cfg.joint_speed_deg_s = 1000  # fast playback for the test
    start = robot.tcp_pose(robot.hw.joints)
    result, state = run(robot, [np.array([0.02, 0, 0]), np.array([0.05, 0, 0])], True, monkeypatch)
    assert result == {"kind": "end", "success": False}
    moved = robot.tcp_pose(robot.hw.joints)[:3, 3] - start[:3, 3]
    assert abs(moved[0] - 0.02) < 0.005 and np.linalg.norm(moved[1:]) < 0.005
    assert robot.hw.joints[5] == pytest.approx(0.0)  # gripper_state 0 -> closed
    lasts = [o.get("last_execution") for o in state["seen"]]
    assert lasts[1] == {"kind": "move", "executed": True}
    assert lasts[2]["executed"] is False and "3.0 cm limit" in lasts[2]["error"]


def test_disarmed_never_sends_joints(robot, monkeypatch):
    run(robot, [np.array([0.02, 0, 0])], False, monkeypatch)
    assert robot.hw.sent == 0
    assert robot.hw.holds >= 1


def test_observation_has_no_depth_and_consistent_poses(robot):
    obs = robot.observe()
    check_like_easg(obs)
    assert not obs["wrist_depth"].any()  # all invalid: the server needs its no-depth mode
    assert obs["gripper_width_m"] == pytest.approx(0.035)  # 50 % of 0.07 m
    tcp_to_cam = np.linalg.inv(robot.cfg.T_frame_tcp) @ robot.cfg.T_frame_wrist_cam
    assert np.allclose(obs["T_world_wrist"], obs["tcp_pose"] @ tcp_to_cam)


def test_no_depth_server_gets_no_wrist_depth(robot, monkeypatch):
    robot.send_depth = False
    robot.cfg.joint_speed_deg_s = 1000
    result, state = run(robot, [np.array([0.02, 0, 0])], True, monkeypatch, no_depth=True)
    assert all("wrist_depth" not in o for o in state["seen"]) and len(state["seen"]) == 3
    assert state["seen"][1]["last_execution"] == {"kind": "move", "executed": True}


def test_repeated_observation_rejections_end_the_episode(robot, monkeypatch):
    # send_depth=True against a no-depth server: every observation is refused, so the client gives up.
    result, state = run(robot, [np.array([0.02, 0, 0])], True, monkeypatch, no_depth=True)
    assert state["seen"] == [] and robot.hw.sent == 0 and robot.hw.holds >= 1
    assert state["end"]["success"] is False and "wrist_depth" in state["end"]["reason"]
    assert "wrist_depth" in result["error"]


def test_limit_is_checked_against_the_observed_pose_with_noise_tolerance(robot):
    # The server builds a 3.0 cm move from the tcp_pose it was sent; the encoders have drifted since.
    sent = robot.tcp_pose(robot.hw.joints)
    target = sent.copy()
    target[:3, 3] += [0.03, 0, 0]
    robot.hw.joints[:5] += 0.2  # encoder noise after the observation
    robot.plan(target, robot.hw.read_joints(), sent)  # accepted
    target[0, 3] += 0.005
    with pytest.raises(Exception, match="exceeds the 3.0 cm limit"):
        robot.plan(target, robot.hw.read_joints(), sent)


def test_go_to_moves_every_arm_joint_and_keeps_the_gripper(robot):
    robot.cfg.joint_speed_deg_s = 1000
    robot.go_to(np.array([0, 0, -10, 80, 0]))
    assert np.allclose(robot.hw.joints, [0, 0, -10, 80, 0, 50])


class SaggingHardware(FakeHardware):
    """Settles `sag` degrees short of each command on shoulder_lift and elbow_flex (gravity)."""

    def __init__(self, sag):
        super().__init__()
        self.sag = np.array([0, sag, -sag, 0, 0, 0], dtype=float)
        self.commands = []

    def send_joints(self, targets):
        self.sent += 1
        self.commands.append(np.asarray(targets, dtype=float).copy())
        self.joints = self.commands[-1] - self.sag


def test_sag_is_compensated_so_moves_do_not_accumulate(robot):
    robot.hw = SaggingHardware(sag=2.0)
    robot.cfg.joint_speed_deg_s = 1000
    goal = np.array([0, -10, 10, 80, 0, 50.0])
    for _ in range(3):  # three moves to the same goal: the arm must not drift lower each time
        robot._play(robot.hw.read_joints(), goal)
        assert np.max(np.abs(robot.hw.joints[:5] - goal[:5])) <= robot.cfg.settle_tol_deg
    assert robot.hw.joints[5] == goal[5]  # gripper is never nudged


def test_sag_correction_is_capped_when_the_arm_is_blocked(robot):
    robot.hw = SaggingHardware(sag=10.0)  # e.g. pressing on the table
    robot.cfg.joint_speed_deg_s = 1000
    robot.cfg.settle_timeout_s = 1.0
    goal = np.array([0, -10, 10, 80, 0, 50.0])
    robot._play(robot.hw.read_joints(), goal)
    offsets = np.abs(np.array(robot.hw.commands)[:, :5] - goal[:5])
    assert offsets.max() <= robot.cfg.max_sag_correction_deg + 1e-9


@pytest.mark.parametrize("direction", [-1, 1])
def test_sag_correction_never_crosses_calibrated_endpoints(robot, monkeypatch, direction):
    robot.hw = SaggingHardware(sag=2.0 * direction)
    robot.cfg.joint_speed_deg_s = 1000
    robot.cfg.settle_timeout_s = 1.0
    clock = {"now": 0.0}
    monkeypatch.setattr("client.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr("client.time.sleep", lambda seconds: clock.update(now=clock["now"] + seconds))
    goal = np.array([0, 110 * direction, -110 * direction, 80, 0, 50.0])

    robot._play(robot.hw.read_joints(), goal)

    commands = np.array(robot.hw.commands)
    assert len(commands) > 1  # Exercises settling correction, not only interpolation.
    low, high = np.array(list(robot.hw.limits.values())).T
    assert np.all(commands >= low) and np.all(commands <= high)
    assert np.all(commands[:, 5] == goal[5])  # No extra gripper squeeze during correction.


def test_playback_clips_the_planners_encoder_noise_margin(robot, monkeypatch):
    robot.hw = SaggingHardware(sag=0.0)
    monkeypatch.setattr("client.time.sleep", lambda seconds: None)
    goal = np.array([0, 111.5, -111.5, 80, 0, 50.0])
    robot.hw.joints = goal.copy()

    robot._play(robot.hw.read_joints(), goal)

    np.testing.assert_allclose(robot.hw.commands[-1], [0, 110, -110, 80, 0, 50])


def test_close_after_partial_camera_startup_releases_open_components():
    opened, failed = Mock(is_connected=True), Mock(is_connected=False)
    hardware = SO101Hardware.__new__(SO101Hardware)
    hardware.robot = Mock(is_connected=False, cameras={"opened": opened, "failed": failed})
    hardware.robot.config.disable_torque_on_disconnect = True
    hardware.robot.bus.is_connected = True

    hardware.close()

    hardware.robot.bus.disconnect.assert_called_once_with(True)
    opened.disconnect.assert_called_once()
    failed.disconnect.assert_not_called()


def test_black_camera_ends_the_episode_with_an_end_message(robot, monkeypatch):
    robot.hw.read_images = lambda: (np.zeros((48, 64, 3), np.uint8), np.zeros((30, 40, 3), np.uint8))
    result, state = run(robot, [np.array([0.02, 0, 0])], True, monkeypatch)
    assert state["seen"] == [] and robot.hw.sent == 0
    assert state["end"]["success"] is False and "black" in state["end"]["reason"]
    assert "black" in result["error"]


def test_ctrl_c_during_a_step_still_sends_end(robot, monkeypatch):
    calls = {"n": 0}
    real_observe = robot.observe

    def observe():
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # operator stops the run during the second step
        return real_observe()

    robot.observe = observe
    robot.cfg.joint_speed_deg_s = 1000
    result, state = run(robot, [np.array([0.02, 0, 0])] * 3, True, monkeypatch)
    assert state["end"] == {"success": False, "reason": "operator Ctrl-C"}
    assert result["kind"] == "end"


def test_ctrl_c_while_waiting_for_the_server_reuses_the_session_to_send_end(robot, monkeypatch):
    real_predict = RemotePolicy.predict
    calls = {"n": 0}

    def predict(self, observation, context=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            self.invalidate()  # what RemotePolicy does when a request is interrupted
            raise KeyboardInterrupt
        return real_predict(self, observation, context, **kwargs)

    monkeypatch.setattr(RemotePolicy, "predict", predict)
    robot.cfg.joint_speed_deg_s = 1000
    result, state = run(robot, [np.array([0.02, 0, 0])] * 3, True, monkeypatch)
    assert state["end"] == {"success": False, "reason": "operator Ctrl-C"}
