# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical checks with the same SO-101 model used by the manual gamepad example."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from lerobot.model import RobotKinematics
from lerobot.processor import TransitionKey, create_transition
from lerobot.robots.so_follower.gamepad_kinematic_processor import SO101GamepadPoseIK
from lerobot.utils.rotation import Rotation

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
URDF = Path(__file__).resolve().parents[2] / "outputs/gamepad/SO101/so101_new_calib.urdf"
Q_START = np.array([0.0, -40.0, 40.0, 0.0, 0.0, 25.0])


@pytest.fixture
def control(monkeypatch):
    pytest.importorskip("placo")
    if not URDF.exists():
        pytest.skip("Run examples/gamepad_to_so101/setup.sh to provision the SO-101 URDF")
    clock = iter(np.arange(1000) / 15.0)
    monkeypatch.setattr(
        "lerobot.robots.so_follower.gamepad_kinematic_processor.time.perf_counter", lambda: next(clock)
    )
    kinematics = RobotKinematics(str(URDF), joint_names=NAMES)
    step = SO101GamepadPoseIK(
        kinematics=kinematics,
        motor_names=NAMES,
        end_effector_step_sizes=dict.fromkeys("xyz", 0.002),
        end_effector_bounds={"min": [-0.4, -0.4, -0.1], "max": [0.4, 0.4, 0.5]},
        get_orientation_deltas=Mock(return_value=(0.0, 0.0)),
        is_enabled=Mock(return_value=True),
        max_relative_target=6.0,
    )
    return step


def run_step(step, measured, delta=(0.0, 0.0, 0.0), gripper_command=1.0):
    transition = create_transition(
        observation={f"{name}.pos": float(value) for name, value in zip(NAMES, measured, strict=True)},
        action={
            **{f"target_{axis}": value for axis, value in zip("xyz", delta, strict=True)},
            "gripper_vel": gripper_command,
        },
    )
    out = step(transition)
    assert transition[TransitionKey.COMPLEMENTARY_DATA] == {}
    return np.array([out[TransitionKey.ACTION][f"{name}.pos"] for name in NAMES])


@pytest.mark.parametrize("orientation", [(-1.0, 0.0), (0.0, 1.0), (-0.5, 0.5)])
def test_orientation_compensates_tip_position(control, orientation):
    start = control.kinematics.forward_kinematics(Q_START).copy()
    control.get_orientation_deltas.return_value = orientation
    q = run_step(control, Q_START)
    pose = control.kinematics.forward_kinematics(q).copy()
    assert np.linalg.norm(pose[:3, 3] - start[:3, 3]) < 1e-4
    assert np.linalg.norm(Rotation.from_matrix(start[:3, :3].T @ pose[:3, :3]).as_rotvec()) > 0.01
    if orientation[0]:
        assert abs(q[2] - Q_START[2]) > 0.5  # Elbow participates in tilt compensation.


def test_translation_preserves_tilt_and_roll_while_heading_follows_pan(control):
    control.get_orientation_deltas.return_value = (-0.5, 0.5)
    q = run_step(control, Q_START)
    start = control.kinematics.forward_kinematics(q).copy()
    control.get_orientation_deltas.return_value = (0.0, 0.0)
    moved = run_step(control, q, delta=(0.0, 1.0, 0.0))
    actual = control.kinematics.forward_kinematics(moved).copy()
    heading = q.copy()
    heading[0] = moved[0]
    expected_rotation = control.kinematics.forward_kinematics(heading)[:3, :3].copy()
    np.testing.assert_allclose(actual[:3, 3], start[:3, 3] + [0.0, 0.002, 0.0], atol=1e-5)
    assert np.linalg.norm(Rotation.from_matrix(expected_rotation.T @ actual[:3, :3]).as_rotvec()) < 1e-3


def test_sustained_roll_keeps_the_original_tip_anchor(control):
    start = control.kinematics.forward_kinematics(Q_START).copy()
    control.get_orientation_deltas.return_value = (0.0, 1.0)
    q = Q_START.copy()
    for _ in range(15):
        q = run_step(control, q)
    pose = control.kinematics.forward_kinematics(q).copy()
    assert np.linalg.norm(pose[:3, 3] - start[:3, 3]) < 1e-4
    assert abs(q[4] - Q_START[4]) > 20


def test_gripper_hold_latches_only_the_bounded_command(control):
    q = run_step(control, Q_START, gripper_command=0.0)
    assert q[-1] == Q_START[-1] + 6
    control.is_enabled.return_value = False
    np.testing.assert_allclose(run_step(control, Q_START, gripper_command=2.0), q)


def test_release_holds_arm_and_gripper_even_with_inputs(control):
    control.get_orientation_deltas.return_value = (-1.0, 0.0)
    q = run_step(control, Q_START)
    control.is_enabled.return_value = False
    held = run_step(control, q, delta=(1.0, 1.0, 1.0), gripper_command=0.0)
    np.testing.assert_allclose(held, q)
    control.is_enabled.return_value = True
    control.get_orientation_deltas.return_value = (0.0, 0.0)
    np.testing.assert_allclose(run_step(control, held), held)


def test_blocked_robot_never_accumulates_joint_targets(control):
    control.get_orientation_deltas.return_value = (-1.0, 1.0)
    for _ in range(30):
        q = run_step(control, Q_START, delta=(0.0, 0.0, -1.0))
        assert np.max(np.abs(q[:-1] - Q_START[:-1])) <= 6.0 + 1e-9
        for i, name in enumerate(NAMES[:-1]):
            low, high = np.rad2deg(control.kinematics.robot.get_joint_limits(name))
            assert low <= q[i] <= high


def test_workspace_boundary_does_not_accumulate_or_delay_reversal(control):
    start = control.kinematics.forward_kinematics(Q_START).copy()
    control.end_effector_bounds["max"][0] = start[0, 3]
    for _ in range(5):
        q = run_step(control, Q_START, delta=(1.0, 0.0, 0.0))
    assert control.kinematics.forward_kinematics(q)[0, 3] <= start[0, 3] + 1e-9
    q = run_step(control, q, delta=(-1.0, 0.0, 0.0))
    assert control.kinematics.forward_kinematics(q)[0, 3] < start[0, 3] - 0.001


@pytest.mark.parametrize("fps", [10.0, 30.0])
def test_angular_speed_uses_control_period(control, fps):
    control.fps = fps
    control.get_orientation_deltas.return_value = (0.0, 1.0)
    start = control.kinematics.forward_kinematics(Q_START).copy()
    q = run_step(control, Q_START)
    actual = control.kinematics.forward_kinematics(q).copy()
    angle = np.linalg.norm(Rotation.from_matrix(start[:3, :3].T @ actual[:3, :3]).as_rotvec())
    assert np.rad2deg(angle) == pytest.approx(30.0 / fps, abs=0.01)


@pytest.mark.parametrize("manual", [True, False])
def test_manual_pipeline_selection_does_not_change_recording_schema(control, manual, monkeypatch):
    import torch

    from lerobot.envs import HILSerlRobotEnvConfig
    from lerobot.envs.configs import GripperConfig, HILSerlProcessorConfig, InverseKinematicsConfig
    from lerobot.rl.gym_manipulator import make_processors
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.teleoperators.gamepad.configuration_gamepad import GamepadTeleopConfig
    from lerobot.teleoperators.gamepad.gamepad_utils import SDLGamepadController
    from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop

    pygame = pytest.importorskip("pygame")

    reader = SDLGamepadController()
    cfg = HILSerlRobotEnvConfig(
        robot=SO101FollowerConfig(port="unused", use_degrees=True),
        processor=HILSerlProcessorConfig(
            gripper=GripperConfig(),
            inverse_kinematics=InverseKinematicsConfig(
                urdf_path=str(URDF),
                target_frame_name="gripper_frame_link",
                end_effector_bounds=control.end_effector_bounds,
                end_effector_step_sizes=control.end_effector_step_sizes,
            ),
        ),
    )
    env = Mock()
    env.robot.bus.motors = dict.fromkeys(NAMES)
    teleop = GamepadTeleop(GamepadTeleopConfig(use_sdl_controller=True))
    teleop.gamepad = reader
    _, pipeline = make_processors(env, teleop, cfg, enable_gamepad_pose=manual)
    assert reader.pose_control_enabled == manual
    assert any(isinstance(step, SO101GamepadPoseIK) for step in pipeline.steps) == manual
    assert not any(type(step).__name__ == "WristJogStep" for step in pipeline.steps)
    # Exercise input -> intervention -> XYZ/gripper conversion -> pose IK -> robot action.
    # Holding L + right-stick up must tilt in manual mode, but still means Z for recorded actions.
    monkeypatch.setattr(reader, "update", lambda: None)
    reader.controller = Mock()
    reader.controller.get_axis.side_effect = lambda axis: (
        -16384 if axis == pygame.CONTROLLER_AXIS_RIGHTY else 0
    )
    reader.intervention_flag = True
    reader._orientation_mode = True
    start = control.kinematics.forward_kinematics(Q_START).copy()
    transition = pipeline(
        create_transition(
            action=torch.tensor([0.0, 0.0, 0.0, 1.0]),
            observation={f"{name}.pos": float(value) for name, value in zip(NAMES, Q_START, strict=True)},
        )
    )
    q = transition[TransitionKey.ACTION].cpu().numpy().astype(float)
    pose = control.kinematics.forward_kinematics(q).copy()
    if manual:
        assert np.linalg.norm(pose[:3, 3] - start[:3, 3]) < 1e-4
        assert abs(q[3] - Q_START[3]) > 0.5
    else:
        assert pose[2, 3] > start[2, 3] + 0.0005
