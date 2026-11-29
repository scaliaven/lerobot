#!/usr/bin/env python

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

"""SO-101 robot side of EASG's bridge_server.py (contract easg/robot-rgbd-tcp/paper-tcp-delta/v1).

Each step: read the joints and both cameras, compute the TCP and wrist-camera poses by forward
kinematics, send the observation, then execute the reply. A "move" is turned into joint targets by IK
and played back slowly; "done"/"none" leave the arm still; "end" finishes the episode.

The wrist camera has no depth. If the server's health check reports "wrist_depth": false
(--no-wrist-depth), wrist_depth is left out; otherwise it is sent as all zeros (= invalid). Poses are in the SO-101 base frame (URDF base_link), in metres.

Nothing moves without --arm: each action is printed and skipped, and the arm only holds its pose.
On any rejected or failed move the arm holds its measured position. Your own torque-off / e-stop
must work without this program: a step takes seconds (much longer on a Claude usage-limit wait).

    python examples/easg_so101/client.py --config examples/easg_so101/config.json --check-only
    python examples/easg_so101/client.py --config ... --show-pose            # one observation, no server
    python examples/easg_so101/client.py --config ... --task "pick up the cube"         # no motion
    python examples/easg_so101/client.py --config ... --task "pick up the cube" --arm   # executes

Exit status: 0 ok, 1 the episode ended on an error, 2 bad arguments, config or server.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from remote_policy_bridge import RemotePolicy

LOGGER = logging.getLogger("easg_so101")
CONTRACT = "easg/robot-rgbd-tcp/paper-tcp-delta/v1"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINTS = (*ARM_JOINTS, "gripper")
HERE = Path(__file__).resolve().parent
LIMIT_MARGIN_DEG = 2.0
MAX_REJECTED_OBSERVATIONS = 3
LIMIT_TOLERANCE_M = 0.002  # the server's own limit check is exact; allow rounding and encoder noise
LIMIT_TOLERANCE_DEG = 1.0
IK_ITERATIONS = 100
END_TIMEOUT_S = 600.0  # waiting for the server to finish an interrupted step
CAMERA_TIMEOUT_MS = 2000
BLACK_MEAN = 15.0  # a camera frame darker than this (0..255 mean) is treated as no picture
SAG_STEP_DEG = 2.0  # per settle iteration


class CameraError(RuntimeError):
    """A camera gave no usable picture; EASG must not act on it."""


class MoveRejectedError(RuntimeError):
    """The reply cannot be executed safely; the arm holds and the server is told."""


# ---------------------------------------------------------------------------------------------
# Configuration


def pose(value: Any, name: str) -> np.ndarray:
    mat = np.asarray(value, dtype=float)
    if mat.shape != (4, 4) or not np.isfinite(mat).all() or not np.allclose(mat[3], [0, 0, 0, 1]):
        raise ValueError(f"{name} must be a finite 4x4 homogeneous transform")
    rot = mat[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or np.linalg.det(rot) < 0.99:
        raise ValueError(f"{name} rotation is not orthonormal")
    return mat


def intrinsics(spec: dict, width: int, height: int) -> np.ndarray:
    """3x3 K from {"K": [[...]]} or, as an approximation, {"hfov_deg": 70} at the image size."""
    if spec.get("K") is not None:
        k_mat = np.asarray(spec["K"], dtype=float)
    else:
        f = (width / 2) / math.tan(math.radians(float(spec["hfov_deg"])) / 2)
        k_mat = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    if k_mat.shape != (3, 3) or not np.isfinite(k_mat).all() or k_mat[0, 0] <= 0 or k_mat[1, 1] <= 0:
        raise ValueError("wrist intrinsics must be a 3x3 matrix with positive focal lengths")
    return k_mat


class Config:
    """Everything robot-specific that the observation and execution depend on (see config.example.json)."""

    def __init__(self, data: dict, base: Path):
        self.urdf = str((base / data["urdf"]).resolve())
        self.robot = dict(data.get("robot") or {})  # {"port": ..., "id": ...}; CLI flags override
        self.cameras = dict(data.get("cameras") or {})  # {"wrist": {...}, "external": {...}}
        self.send_width = int(data.get("send_width", 640))  # images are downscaled to this width
        self.T_frame_tcp = pose(data["T_frame_tcp"], "T_frame_tcp")
        if "T_tcp_wrist_cam" in data:  # camera in EASG's TCP frame (preferred: measured from the wrist image)
            tcp_cam = pose(data["T_tcp_wrist_cam"], "T_tcp_wrist_cam")
            self.T_frame_wrist_cam = self.T_frame_tcp @ tcp_cam
        else:
            self.T_frame_wrist_cam = pose(data["T_frame_wrist_cam"], "T_frame_wrist_cam")
        self.wrist_intrinsics = dict(data["wrist_intrinsics"])
        self.gripper_open_pos = float(data["gripper_open_pos"])
        self.gripper_closed_pos = float(data["gripper_closed_pos"])
        self.gripper_max_width_m = float(data["gripper_max_width_m"])
        self.max_translation_m = float(data.get("max_translation_m", 0.03))
        self.max_rotation_deg = float(data.get("max_rotation_deg", 30.0))
        self.ik_position_tol_m = float(data.get("ik_position_tol_m", 0.01))
        self.ik_rotation_tol_deg = float(data.get("ik_rotation_tol_deg", 15.0))
        self.ik_orientation_weight = float(data.get("ik_orientation_weight", 0.01))
        self.max_joint_change_deg = float(data.get("max_joint_change_deg", 30.0))
        self.joint_speed_deg_s = float(data.get("joint_speed_deg_s", 20.0))
        self.settle_tol_deg = float(data.get("settle_tol_deg", 1.0))
        self.max_sag_correction_deg = float(data.get("max_sag_correction_deg", 6.0))
        self.settle_timeout_s = float(data.get("settle_timeout_s", 3.0))
        ready = data.get("ready_joints")  # 5 arm joints (LeRobot degrees) to start each armed episode from
        self.ready_joints = None if ready is None else np.asarray(ready, dtype=float)
        if self.ready_joints is not None and self.ready_joints.shape != (5,):
            raise ValueError("ready_joints must list the 5 arm joints")
        numbers = [v for k, v in vars(self).items() if isinstance(v, float)]
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError("config numbers must be finite")
        if self.gripper_max_width_m <= 0 or self.gripper_open_pos == self.gripper_closed_pos:
            raise ValueError("gripper_max_width_m must be positive and open/closed positions must differ")
        if min(self.max_translation_m, self.joint_speed_deg_s, self.max_joint_change_deg) <= 0:
            raise ValueError("limits and speeds must be positive")

    @classmethod
    def load(cls, path: Path) -> Config:
        return cls(json.loads(path.read_text()), path.resolve().parent)


# ---------------------------------------------------------------------------------------------
# Hardware


class Hardware(Protocol):
    """Raw SO-101 access; SO101Hardware is the LeRobot driver, tests use a fake."""

    limits: dict[str, tuple[float, float]]

    def read_joints(self) -> np.ndarray: ...  # 6 values in JOINTS order, LeRobot degrees / gripper 0..100

    def read_images(self) -> tuple[np.ndarray, np.ndarray]: ...  # wrist, external: HxWx3 uint8 RGB

    def send_joints(self, targets: np.ndarray) -> None: ...

    def hold(self) -> None: ...


class SO101Hardware:
    """The LeRobot SO-101 follower with a "wrist" and an "external" camera. Connecting enables torque."""

    def __init__(self, port: str, robot_id: str, wrist: dict, external: dict, keep_torque: bool):
        import lerobot.cameras.opencv  # noqa: F401  (registers the "opencv" camera type)
        from lerobot.cameras import CameraConfig
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        def camera(spec: dict) -> Any:
            spec = dict(spec)
            return CameraConfig.get_choice_class(spec.pop("type", "opencv"))(**spec)

        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                cameras={"wrist": camera(wrist), "external": camera(external)},
                disable_torque_on_disconnect=not keep_torque,
            )
        )
        self.limits: dict[str, tuple[float, float]] = {}

    def connect(self) -> None:
        self.robot.connect()
        self.limits = joint_limits(self.robot)

    def read_joints(self) -> np.ndarray:
        bus = self.robot.bus
        present = bus.sync_read("Present_Position", num_retry=self.robot.config.num_read_retries)
        return np.array([present[joint] for joint in JOINTS], dtype=float)

    def read_images(self) -> tuple[np.ndarray, np.ndarray]:
        cams = self.robot.cameras
        # Wait for the next new frame from each camera: always fresh, and it tolerates the capture thread
        # being starved for a moment (e.g. while IK or the URDF load holds the interpreter).
        return (
            cams["wrist"].async_read(timeout_ms=CAMERA_TIMEOUT_MS),
            cams["external"].async_read(timeout_ms=CAMERA_TIMEOUT_MS),
        )

    def send_joints(self, targets: np.ndarray) -> None:
        self.robot.bus.sync_write(
            "Goal_Position", {joint: float(v) for joint, v in zip(JOINTS, targets, strict=True)}
        )

    def hold(self) -> None:
        bus = self.robot.bus
        present = bus.sync_read("Present_Position", num_retry=self.robot.config.num_read_retries)
        bus.sync_write("Goal_Position", present)

    def close(self) -> None:
        from lerobot.robots.utils import release_robot

        release_robot(self.robot)


def joint_limits(robot: Any) -> dict[str, tuple[float, float]]:
    """Calibrated encoder endpoints in the driver's degree coordinates (as in keyboard_to_so101)."""
    limits = {}
    for name, motor in robot.bus.motors.items():
        calibration = robot.calibration[name]
        if calibration.range_max <= calibration.range_min:
            raise ValueError(f"Invalid calibration range for {name}")
        if name == "gripper":
            limits[name] = (0.0, 100.0)
        else:
            resolution = robot.bus.model_resolution_table[motor.model] - 1
            half_range = (calibration.range_max - calibration.range_min) * 180.0 / resolution
            limits[name] = (-half_range, half_range)
    return limits


# ---------------------------------------------------------------------------------------------
# EASG robot: observation and execution


def shrink(image: np.ndarray, width: int) -> np.ndarray:
    """Downscale to `width` keeping the aspect ratio (wrist_K is computed at the sent size)."""
    if width <= 0 or image.shape[1] <= width:
        return image
    import cv2

    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def rotation_deg(rot: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(rot) - 1) / 2))))


class EasgSO101:
    """The four Robot methods of EASG's robot_bridge_client.py, for the SO-101."""

    def __init__(
        self, hardware: Hardware, config: Config, kinematics: Any | None = None, send_depth: bool = True
    ):
        if kinematics is None:
            from lerobot.model.kinematics import RobotKinematics

            kinematics = RobotKinematics(config.urdf, "gripper_frame_link", list(ARM_JOINTS))
        self.hw, self.cfg, self.kin = hardware, config, kinematics
        self.send_depth = send_depth  # False when the server runs with --no-wrist-depth

    def frame_pose(self, joints: np.ndarray) -> np.ndarray:
        return np.array(self.kin.forward_kinematics(np.asarray(joints[:5], dtype=float)), dtype=float)

    def tcp_pose(self, joints: np.ndarray) -> np.ndarray:
        return self.frame_pose(joints) @ self.cfg.T_frame_tcp

    def gripper_width(self, gripper_pos: float) -> float:
        c = self.cfg
        fraction = (gripper_pos - c.gripper_closed_pos) / (c.gripper_open_pos - c.gripper_closed_pos)
        return float(np.clip(fraction, 0.0, 1.0) * c.gripper_max_width_m)

    def observe(self) -> dict:
        joints = self.hw.read_joints()
        wrist, external = self.hw.read_images()
        for name, image in (("wrist", wrist), ("external", external)):
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3:
                raise ValueError(f"{name} camera must give HxWx3 uint8 RGB")
            if float(image.mean()) < BLACK_MEAN:
                raise CameraError(f"{name} camera frame is black (mean {image.mean():.0f}); check the camera")
        wrist, external = shrink(wrist, self.cfg.send_width), shrink(external, self.cfg.send_width)
        height, width = wrist.shape[:2]
        frame = self.frame_pose(joints)
        obs = {
            "wrist_rgb": np.ascontiguousarray(wrist),
            "wrist_K": intrinsics(self.cfg.wrist_intrinsics, width, height),
            "T_world_wrist": frame @ self.cfg.T_frame_wrist_cam,
            "external_rgb": np.ascontiguousarray(external),
            "tcp_pose": frame @ self.cfg.T_frame_tcp,
            "gripper_width_m": self.gripper_width(joints[5]),
        }
        if self.send_depth:  # No depth camera: all zeros = invalid, for a server that requires the key.
            obs["wrist_depth"] = np.zeros((height, width), np.float32)
        return obs

    def plan(
        self, target_tcp_world: Any, joints: np.ndarray, reference: np.ndarray | None = None
    ) -> np.ndarray:
        """Check a target TCP pose and solve IK; returns 5 arm joint targets or raises MoveRejectedError.

        reference is the tcp_pose sent with the observation, which the server's move is relative to;
        the limits are checked against it (encoder noise since then is tolerated, not added).
        """
        c = self.cfg
        try:
            target = pose(target_tcp_world, "target_tcp_world")
        except ValueError as error:
            raise MoveRejectedError(str(error)) from None
        current = self.tcp_pose(joints) if reference is None else np.asarray(reference, dtype=float)
        step = float(np.linalg.norm(target[:3, 3] - current[:3, 3]))
        if step > c.max_translation_m + LIMIT_TOLERANCE_M:
            raise MoveRejectedError(
                f"move of {step * 100:.1f} cm exceeds the {c.max_translation_m * 100:.1f} cm limit"
            )
        turn = rotation_deg(current[:3, :3].T @ target[:3, :3])
        if turn > c.max_rotation_deg + LIMIT_TOLERANCE_DEG:
            raise MoveRejectedError(
                f"rotation of {turn:.1f} deg exceeds the {c.max_rotation_deg:.1f} deg limit"
            )
        desired = target @ np.linalg.inv(c.T_frame_tcp)
        q = np.asarray(joints[:5], dtype=float)
        for _ in range(IK_ITERATIONS):  # placo does one solver step per call
            previous = q
            q = np.asarray(
                self.kin.inverse_kinematics(q.copy(), desired, orientation_weight=c.ik_orientation_weight),
                dtype=float,
            )[:5]
            if np.max(np.abs(q - previous)) < 1e-3:  # converged (degrees)
                break
        reached = self.tcp_pose(np.append(q, joints[5]))
        position_error = float(np.linalg.norm(reached[:3, 3] - target[:3, 3]))
        rotation_error = rotation_deg(reached[:3, :3].T @ target[:3, :3])
        if position_error > c.ik_position_tol_m or rotation_error > c.ik_rotation_tol_deg:
            raise MoveRejectedError(
                f"unreachable for the 5-DOF arm: IK misses by {position_error * 100:.1f} cm / {rotation_error:.0f} deg"
            )
        for joint, value, present in zip(ARM_JOINTS, q, joints, strict=False):
            low, high = self.hw.limits[joint]
            if not low - LIMIT_MARGIN_DEG <= value <= high + LIMIT_MARGIN_DEG:
                raise MoveRejectedError(f"{joint} target {value:.1f} is outside [{low:.1f}, {high:.1f}]")
            if abs(value - present) > c.max_joint_change_deg:
                raise MoveRejectedError(
                    f"{joint} would turn {abs(value - present):.0f} deg (limit {c.max_joint_change_deg:.0f})"
                )
        return q

    def _play(self, start: np.ndarray, goal: np.ndarray) -> None:
        """Interpolate in joint space at joint_speed_deg_s, then wait until the joints settle."""
        low, high = np.array([self.hw.limits[joint] for joint in JOINTS], dtype=float).T
        # Planning allows a small encoder-noise margin; commands must still respect exact endpoints.
        goal = np.clip(goal, low, high)
        span = float(np.max(np.abs(goal - start)))
        steps = max(1, math.ceil(span / self.cfg.joint_speed_deg_s * 30))
        for i in range(1, steps + 1):
            self.hw.send_joints(np.clip(start + (goal - start) * i / steps, low, high))
            time.sleep(1 / 30)
        # Gravity sag: the servos stop short of the goal under load. Nudge the arm commands by the remaining
        # error (capped in total, so a blocked arm can't push ever harder); the gripper is never nudged, so it
        # doesn't squeeze an object harder. Without this, each move starts from the sagged pose and the
        # shortfalls add up.
        c = self.cfg
        command = goal.astype(float).copy()
        deadline = time.monotonic() + c.settle_timeout_s
        error = goal[:5] - self.hw.read_joints()[:5]
        while time.monotonic() < deadline:
            time.sleep(0.15)
            error = goal[:5] - self.hw.read_joints()[:5]
            if np.max(np.abs(error)) <= c.settle_tol_deg:
                return
            step = np.clip(error, -SAG_STEP_DEG, SAG_STEP_DEG)
            command[:5] = goal[:5] + np.clip(
                command[:5] - goal[:5] + step, -c.max_sag_correction_deg, c.max_sag_correction_deg
            )
            command = np.clip(command, low, high)
            self.hw.send_joints(command)
        LOGGER.warning(
            "Joints within %.1f deg of the goal only (worst %s); continuing",
            float(np.max(np.abs(error))),
            ARM_JOINTS[int(np.argmax(np.abs(error)))],
        )

    def move_tcp_to(self, target_tcp_world: Any, reference: np.ndarray | None = None) -> None:
        joints = self.hw.read_joints()
        q = self.plan(target_tcp_world, joints, reference)
        self._play(joints, np.append(q, joints[5]))

    def go_to(self, arm_joints: np.ndarray) -> None:
        """Move all 5 arm joints to these angles at joint_speed_deg_s (a large move: armed only)."""
        joints = self.hw.read_joints()
        goal = np.append(np.asarray(arm_joints, dtype=float)[:5], joints[5])
        for joint, value in zip(ARM_JOINTS, goal, strict=False):
            low, high = self.hw.limits[joint]
            if not low - LIMIT_MARGIN_DEG <= value <= high + LIMIT_MARGIN_DEG:
                raise MoveRejectedError(f"{joint}={value:.1f} is outside [{low:.1f}, {high:.1f}]")
        self._play(joints, goal)

    def set_gripper(self, state: Any) -> None:
        if isinstance(state, bool) or not isinstance(state, (int, float)) or not 0 <= state <= 1:
            raise MoveRejectedError(f"gripper_state must be a number in [0, 1], got {state!r}")
        c = self.cfg
        joints = self.hw.read_joints()
        goal = joints.copy()
        goal[5] = c.gripper_closed_pos + float(state) * (c.gripper_open_pos - c.gripper_closed_pos)
        self._play(joints, goal)

    def hold(self) -> None:
        self.hw.hold()


# ---------------------------------------------------------------------------------------------
# Episode loop (same protocol as EASG's robot_bridge_client.py)


def send_end(remote: RemotePolicy, session: str | None, success: bool, reason: str) -> dict:
    """Close the server episode. After an interrupted request the client dropped its session, so reuse it:
    the server answers once it has finished the step it was working on."""
    if session is None:
        return {"success": success, "end_reason": reason, "error": "no server session"}
    remote.session_id = remote.session_id or session
    try:
        return remote.predict({"end": {"success": success, "reason": reason}}, {}, timeout=END_TIMEOUT_S)[0]
    except KeyboardInterrupt:
        LOGGER.warning("End message abandoned; the server episode ends at the next reset")
    except (RuntimeError, ValueError, OSError) as error:
        LOGGER.warning("Could not send the end message: %s", error)
    return {"success": success, "end_reason": reason, "error": "end message not delivered"}


def safe_hold(robot: EasgSO101) -> None:
    try:
        robot.hold()
    except Exception as error:  # A bus error must not stop the end message from being sent.
        LOGGER.error("hold() failed: %s", error)


def run_episode(remote: RemotePolicy, robot: EasgSO101, *, task: str, label: str, armed: bool) -> dict:
    """One EASG episode; returns the server's final result. Every exit sends the server an end message."""
    remote.reset({"task": task, "label": label, "robot": "so101"})
    session = remote.session_id
    try:
        problem = _steps(remote, robot, armed)
        safe_hold(robot)
        if problem is not None:
            return send_end(remote, session, False, problem) | {"error": problem}
        # The server stopped the loop (step cap, done streak or STOP); only the operator knows the outcome.
        try:
            answer = input("Did the robot complete the task? [y/N] ").strip().lower()
        except EOFError:
            answer = "n"
        return send_end(remote, session, answer == "y", "operator verdict")
    except KeyboardInterrupt:
        safe_hold(robot)
        LOGGER.warning(
            "Ctrl-C: ending the episode on the server (it may finish the current step first; Ctrl-C skips)"
        )
        return send_end(remote, session, False, "operator Ctrl-C")
    except Exception as error:
        safe_hold(robot)
        reason = f"client error: {type(error).__name__}: {error}"
        LOGGER.error("%s; holding and ending the episode", reason)
        return send_end(remote, session, False, reason) | {"error": reason}


def _steps(remote: RemotePolicy, robot: EasgSO101, armed: bool) -> str | None:
    """Run steps until the server ends the episode (returns None) or must be stopped (returns why)."""
    last = None
    rejected = 0
    while True:
        obs = robot.observe()
        if last is not None:
            obs["last_execution"] = last
        reply, info = remote.predict(obs, {})
        kind = reply.get("kind")
        seconds = (info.get("inference_ms") or 0) / 1000
        LOGGER.info("%s: %s (%.1f s) %s", reply.get("step"), kind, seconds, reply.get("error") or "")
        if kind == "end":
            return None
        # The server refused the observation itself (no step ran): resending the same format won't help.
        rejected = rejected + 1 if kind == "none" and reply.get("step") is None else 0
        if rejected >= MAX_REJECTED_OBSERVATIONS:
            LOGGER.error("Server rejected %d observations in a row; ending the episode", rejected)
            return f"observation rejected: {reply.get('error')}"
        if kind != "move":
            last = {"kind": kind, "executed": False}
            continue
        motion = reply.get("motion", {})
        LOGGER.info(
            "   move %s rotate %s gripper %s",
            motion.get("translation"),
            motion.get("rotation"),
            reply.get("gripper_state"),
        )
        if not armed:
            try:  # Still check reachability, so a disarmed run shows what would be refused.
                robot.plan(reply.get("target_tcp_world"), robot.hw.read_joints(), obs["tcp_pose"])
                last = {"kind": "move", "executed": False, "reason": "client not armed"}
            except MoveRejectedError as error:
                last = {"kind": "move", "executed": False, "reason": "client not armed", "error": str(error)}
                LOGGER.info("   would be refused: %s", error)
            continue
        try:
            robot.move_tcp_to(reply.get("target_tcp_world"), obs["tcp_pose"])
            robot.set_gripper(reply.get("gripper_state"))
            last = {"kind": "move", "executed": True}
        except MoveRejectedError as error:
            robot.hold()
            last = {"kind": "move", "executed": False, "error": str(error)}
            LOGGER.warning("   not executed: %s", error)


def wait_for_cameras(hardware: Hardware, timeout_s: float = 5.0) -> None:
    """Cameras can give black frames while starting up; wait for a real picture or stop."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            wrist, external = hardware.read_images()
            problem = [
                n for n, im in (("wrist", wrist), ("external", external)) if float(np.mean(im)) < BLACK_MEAN
            ]
            problem = f"{' and '.join(problem)} camera black" if problem else None
        except TimeoutError as error:  # no new frame yet
            problem = str(error)
        if problem is None:
            return
        if time.monotonic() > deadline:
            raise CameraError(
                f"{problem} after {timeout_s:.0f} s: check index_or_path in config.json "
                "(lerobot-find-cameras opencv), the lens cover and the macOS camera permission"
            )
        time.sleep(0.2)


def describe(obs: dict) -> str:
    lines = []
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and value.ndim >= 2 and value.shape[0] > 4:
            lines.append(f"{key}: {value.dtype} {value.shape}")
        else:
            lines.append(f"{key}:\n{np.array2string(np.asarray(value), precision=4, suppress_small=True)}")
    return "\n".join(lines)


def json_object(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=HERE / "config.json", help="Robot config JSON")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18081", help="Tunnel endpoint")
    parser.add_argument("--port", help="Follower serial port")
    parser.add_argument("--id", dest="robot_id", help="Follower calibration ID")
    parser.add_argument(
        "--wrist-camera", type=json_object, help='e.g. \'{"index_or_path": 0, "width": 640, ...}\''
    )
    parser.add_argument("--external-camera", type=json_object, help="Same format as --wrist-camera")
    parser.add_argument("--task", help="Instruction sent to EASG")
    parser.add_argument("--label", default="so101", help="Episode folder prefix on the server")
    parser.add_argument("--arm", action="store_true", help="Execute actions (otherwise print and skip)")
    parser.add_argument("--timeout", type=float, default=8 * 3600, help="HTTP timeout per step (s)")
    parser.add_argument("--keep-torque", action="store_true", help="Keep torque on when exiting")
    parser.add_argument("--check-only", action="store_true", help="Check the server; never touch the arm")
    parser.add_argument("--show-pose", action="store_true", help="Print one observation; no server")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        config = Config.load(args.config)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(f"--config {args.config}: {error!r}")
    remote = server = None
    if not args.show_pose:
        try:
            remote = RemotePolicy(args.endpoint, contract=CONTRACT, timeout=args.timeout)
            server = remote.check()  # Before the arm is connected.
            LOGGER.info("Server: %s", server)
        except (RuntimeError, ValueError) as error:
            parser.error(f"Cannot use the policy server: {error}")
        if args.check_only:
            return 0
        if not args.task:
            parser.error("--task is required to run an episode")
    # Unset flags fall back to config.json's "robot" and "cameras".
    args.port = args.port or config.robot.get("port")
    args.robot_id = args.robot_id or config.robot.get("id")
    args.wrist_camera = args.wrist_camera or config.cameras.get("wrist")
    args.external_camera = args.external_camera or config.cameras.get("external")
    missing = [n for n in ("port", "robot_id", "wrist_camera", "external_camera") if not getattr(args, n)]
    if missing:
        parser.error("set in config.json or pass: " + ", ".join("--" + n.replace("_", "-") for n in missing))

    hardware = SO101Hardware(
        args.port, args.robot_id, args.wrist_camera, args.external_camera, args.keep_torque
    )
    start = None
    try:
        hardware.connect()  # Enables torque: the arm holds its current position.
        send_depth = server.get("wrist_depth", True) is not False if server is not None else True
        robot = EasgSO101(hardware, config, send_depth=send_depth)
        try:
            wait_for_cameras(hardware)  # Before arming: never start an episode on a black camera.
        except CameraError as error:
            LOGGER.error("%s", error)
            return 2
        if args.show_pose:
            print(describe(robot.observe()))
            return 0
        if args.arm:
            input("ARMED: actions will move the arm. Hand on the e-stop, then press Enter (Ctrl-C aborts) ")
            if config.ready_joints is not None:
                start = hardware.read_joints()[:5]
                LOGGER.info("Moving to the ready pose %s", config.ready_joints.tolist())
                robot.go_to(config.ready_joints)
        elif config.ready_joints is not None:
            LOGGER.info("Not armed: staying where the arm is (the ready pose is used only with --arm)")
        try:
            result = run_episode(remote, robot, task=args.task, label=args.label, armed=args.arm)
        finally:
            # Back to the (folded) start pose, so releasing torque doesn't drop the arm.
            if start is not None:
                LOGGER.info("Returning to the start pose %s", np.round(start, 1).tolist())
                robot.go_to(start)
        LOGGER.info("Result: %s", {k: v for k, v in result.items() if k != "kind"})
        return 0 if result.get("error") is None else 1
    finally:
        if not args.keep_torque:
            print("Releasing torque: support the arm.", flush=True)
        hardware.close()


if __name__ == "__main__":
    raise SystemExit(main())
