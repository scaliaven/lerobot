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

"""Manual SO-101 pose control, outside the XYZ-only policy/recording action schema."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.model import RobotKinematics
from lerobot.processor import ProcessorStepRegistry, RobotAction, RobotActionProcessorStep, TransitionKey
from lerobot.utils.rotation import Rotation


@ProcessorStepRegistry.register("so101_gamepad_pose_ik")
@dataclass
class SO101GamepadPoseIK(RobotActionProcessorStep):
    """Integrate XYZ, planar tilt and axial roll, then solve for all arm joints together.

    Translation uses base coordinates. Orientation follows the SO-101's attainable manifold: tilt
    in the arm's bending plane and roll around the tool axis; heading follows shoulder pan during
    lateral translation. FK of small virtual wrist motions defines these axes without assuming the
    URDF's tool-frame convention. Virtual motions are never sent directly to the robot.

    Only accepted joint commands become the next reference. Joint limits and a measured-joint lead
    cap prevent unreachable targets from accumulating. Workspace bounds cover the actual command,
    including the follower's per-joint cap. Bounds do not provide collision avoidance.
    """

    kinematics: RobotKinematics
    motor_names: list[str]
    end_effector_step_sizes: dict[str, float]
    end_effector_bounds: dict[str, list[float]]
    get_orientation_deltas: Callable[[], tuple[float, float]]
    is_enabled: Callable[[], bool]
    fps: float = 15.0
    angular_speed_deg_s: float = 30.0
    max_lead_deg: float = 6.0
    max_relative_target: float | dict[str, float] | None = None
    max_gripper_pos: float = 100.0
    position_tolerance_m: float = 0.001
    _q: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_time: float | None = field(default=None, init=False, repr=False)
    _position: np.ndarray | None = field(default=None, init=False, repr=False)

    def action(self, action: RobotAction) -> RobotAction:
        observation = self.transition.get(TransitionKey.OBSERVATION)
        if observation is None:
            raise ValueError("Joints observation is required for gamepad pose IK")
        measured = np.array([float(observation[f"{name}.pos"]) for name in self.motor_names])
        now = time.perf_counter()
        dt = 1.0 / self.fps if self._last_time is None else np.clip(now - self._last_time, 0, 1 / self.fps)
        self._last_time = now
        low, high = self._joint_bounds(measured)
        q = (measured if self._q is None else self._q).copy()
        gripper_index = self.motor_names.index("gripper")
        # Discrete teleop action: 0 closes, 1 holds, 2 opens. Match GripperVelocityToJoint.
        gripper = (
            float(
                np.clip(
                    measured[gripper_index] - (float(action["gripper_vel"]) - 1) * self.max_gripper_pos,
                    0,
                    self.max_gripper_pos,
                )
            )
            if self.is_enabled()
            else q[gripper_index]
        )
        if self.max_relative_target is not None:
            relative = (
                self.max_relative_target["gripper"]
                if isinstance(self.max_relative_target, dict)
                else self.max_relative_target
            )
            gripper = float(
                np.clip(gripper, measured[gripper_index] - relative, measured[gripper_index] + relative)
            )
        # The follower normalizes the gripper to 0..100, whereas arm joints use degrees. Its
        # position is not a pose DOF; keep it out of the kinematics solver and angular limits.
        q[gripper_index] = 0.0

        delta = np.array([action[f"target_{axis}"] for axis in "xyz"], dtype=float)
        tilt, roll = self.get_orientation_deltas() if self.is_enabled() else (0.0, 0.0)
        if self.is_enabled() and (np.any(delta) or tilt or roll):
            bounded_q = np.clip(q, low, high)
            clipped = not np.array_equal(q, bounded_q)
            q = bounded_q
            current = self.kinematics.forward_kinematics(q).copy()
            desired = current.copy()
            # Retain the XYZ anchor across orientation-only commands, so small residual IK errors
            # cannot accumulate into tool-tip drift over a long roll. Rebase after tracking clamps.
            if self._position is None or clipped or np.any(delta):
                self._position = current[:3, 3].copy()
            desired[:3, 3] = np.clip(
                self._position
                + delta * np.array([self.end_effector_step_sizes[axis] for axis in "xyz"]),
                self.end_effector_bounds["min"],
                self.end_effector_bounds["max"],
            )
            # Determine the heading required by XYZ without imposing an independent yaw target.
            if np.any(delta):
                positional_q = self._solve(q, desired, low, high, orientation_weight=0.0)
                heading_q = q.copy()
                pan = self.motor_names.index("shoulder_pan")
                heading_q[pan] = positional_q[pan]
                desired[:3, :3] = self.kinematics.forward_kinematics(heading_q)[:3, :3]

            virtual_q = q.copy()
            virtual_q[self.motor_names.index("wrist_flex")] += tilt * self.angular_speed_deg_s * dt
            virtual_q[self.motor_names.index("wrist_roll")] += roll * self.angular_speed_deg_s * dt
            virtual_rotation = self.kinematics.forward_kinematics(virtual_q)[:3, :3].copy()
            desired[:3, :3] = desired[:3, :3] @ (current[:3, :3].T @ virtual_rotation)

            candidate = self._solve(q, desired, low, high)
            candidate_pose = self.kinematics.forward_kinematics(candidate).copy()
            # At singularities or joint limits, stop rather than translate the tip to satisfy tilt.
            if (
                np.linalg.norm(candidate_pose[:3, 3] - desired[:3, 3]) <= self.position_tolerance_m
                and np.all(
                    self._workspace_violation(candidate_pose) <= self._workspace_violation(current) + 1e-9
                )
            ):
                q = candidate
                self._position = desired[:3, 3].copy()

        q[gripper_index] = gripper
        self._q = q.copy()
        # Also expose the accepted command for observation/debugging consumers.
        complementary = dict(self.transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        complementary["IK_solution"] = q.copy()
        self.transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
        return {f"{name}.pos": float(value) for name, value in zip(self.motor_names, q, strict=True)}

    def _joint_bounds(self, measured: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        low, high = np.full(len(measured), -np.inf), np.full(len(measured), np.inf)
        for i, name in enumerate(self.motor_names):
            if name == "gripper":
                continue
            low[i], high[i] = np.rad2deg(self.kinematics.robot.get_joint_limits(name))
            lead = self.max_lead_deg
            if self.max_relative_target is not None:
                relative = (
                    self.max_relative_target[name]
                    if isinstance(self.max_relative_target, dict)
                    else self.max_relative_target
                )
                lead = min(lead, relative)
            low[i] = max(measured[i] - lead, low[i])
            high[i] = min(high[i], measured[i] + lead)
            if low[i] > high[i]:
                raise ValueError(f"{name} is outside the URDF limits; move the arm into range before teleop")
        return low, high

    def _solve(
        self,
        q: np.ndarray,
        desired: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        orientation_weight: float = 0.01,
    ) -> np.ndarray:
        result = q.copy()
        for _ in range(5):
            # Placo must have updated FK for this seed, not the last virtual wrist/heading probe.
            self.kinematics.forward_kinematics(result)
            candidate = self.kinematics.inverse_kinematics(
                result, desired, orientation_weight=orientation_weight
            )
            if not np.all(np.isfinite(candidate)):
                raise ValueError("Gamepad pose IK returned non-finite joint targets")
            result = np.clip(candidate, low, high)
            actual = self.kinematics.forward_kinematics(result).copy()
            position_error = np.linalg.norm(actual[:3, 3] - desired[:3, 3])
            angle_error = np.linalg.norm(
                Rotation.from_matrix(desired[:3, :3].T @ actual[:3, :3]).as_rotvec()
            )
            if position_error < 1e-5 and (orientation_weight == 0 or angle_error < 1e-4):
                break
        return result

    def _workspace_violation(self, pose: np.ndarray) -> np.ndarray:
        pos = pose[:3, 3]
        return (
            np.maximum(np.array(self.end_effector_bounds["min"]) - pos, 0)
            + np.maximum(pos - np.array(self.end_effector_bounds["max"]), 0)
        )

    def reset(self):
        self._q = None
        self._last_time = None
        self._position = None

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        features[PipelineFeatureType.ACTION] = {
            f"{name}.pos": PolicyFeature(type=FeatureType.ACTION, shape=(1,)) for name in self.motor_names
        }
        return features
