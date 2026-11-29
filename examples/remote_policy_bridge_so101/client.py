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

"""Drive a local SO-101 follower from a policy served by remote-policy-bridge.

The model runs on the GPU machine behind `python -m remote_policy_bridge serve`; this script runs
beside the arm, with the SSH tunnel open (`bash remote-policy-bridge/tunnel.sh user@gpu-host`).

Wire format (contract `so101/rgb-state/joint-position6/v1` by default; the server must agree):
  observation  {"state": float32[6], "images": {camera: uint8[H, W, 3] RGB}}
               state order = JOINTS below, LeRobot degrees, gripper 0..100
  context      {"task": str, "fps": int, "run_id": str, "episode": int, "step": int}
  action       float[6] absolute joint targets in the same units, or float[N, 6] action chunk

The server is checked before the arm is connected. Each episode waits for Enter to arm. A failed,
late or out-of-range action makes the arm hold its measured position, and the request is never
retried. On exit the driver releases torque (support the arm) unless --keep-torque is given.

Exit status: 0 ok, 1 an episode stopped on an error, 2 bad arguments or an unusable server.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import threading
import time
import uuid
from typing import Any, Protocol

import numpy as np
from remote_policy_bridge import RemoteAgent, RemotePolicy

LOGGER = logging.getLogger("so101_bridge_client")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
DEFAULT_CONTRACT = "so101/rgb-state/joint-position6/v1"
# Degree readings are not clamped by the driver, so a joint resting at its stop reads slightly outside.
LIMIT_MARGIN = 2.0


class SafetyStopError(RuntimeError):
    """The action must not be executed."""


class Arm(Protocol):
    """What the episode loop needs; SO101Arm wraps the LeRobot driver, tests use a fake."""

    limits: dict[str, tuple[float, float]]

    def observe(self) -> dict[str, Any]: ...

    def execute(self, target: np.ndarray) -> None: ...

    def hold(self) -> None: ...


class SO101Arm:
    """LeRobot SO-101 follower behind observe/execute/hold. Connecting enables torque."""

    def __init__(
        self,
        port: str,
        robot_id: str,
        cameras: dict[str, dict],
        max_relative_target: float | None,
        keep_torque: bool,
    ):
        import lerobot.cameras.opencv  # noqa: F401  (registers the "opencv" camera type)
        from lerobot.cameras import CameraConfig
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        camera_configs = {}
        for name, spec in cameras.items():
            spec = dict(spec)
            kind = spec.pop("type", "opencv")
            camera_configs[name] = CameraConfig.get_choice_class(kind)(**spec)
        self.camera_names = tuple(camera_configs)
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                cameras=camera_configs,
                max_relative_target=max_relative_target,
                disable_torque_on_disconnect=not keep_torque,
            )
        )
        self.limits: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()  # hold() may run from the watchdog thread.

    def connect(self) -> None:
        self.robot.connect()
        self.limits = joint_limits(self.robot)

    def observe(self) -> dict[str, Any]:
        with self.lock:
            raw = self.robot.get_observation()
        return {
            "state": np.array([raw[f"{joint}.pos"] for joint in JOINTS], dtype=np.float32),
            "images": {name: np.ascontiguousarray(raw[name], dtype=np.uint8) for name in self.camera_names},
        }

    def execute(self, target: np.ndarray) -> None:
        with self.lock:
            self.robot.send_action(
                {f"{joint}.pos": float(value) for joint, value in zip(JOINTS, target, strict=True)}
            )

    def hold(self) -> None:
        """Command the measured position, so the arm stops where it is with torque still on."""
        bus = self.robot.bus
        with self.lock:
            present = bus.sync_read("Present_Position", num_retry=self.robot.config.num_read_retries)
            bus.sync_write("Goal_Position", present)

    def close(self) -> None:
        from lerobot.robots.utils import release_robot

        with self.lock:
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


def to_chunk(action: Any) -> np.ndarray:
    """Accept float[6] or float[N, 6]; return a finite float64[N, 6] chunk."""
    if not isinstance(action, np.ndarray) or action.dtype.kind not in "iuf":
        raise SafetyStopError(f"Expected a numeric NumPy action, got {type(action).__name__}")
    chunk = action.astype(np.float64).reshape(1, -1) if action.ndim == 1 else action.astype(np.float64)
    if chunk.ndim != 2 or chunk.shape[0] < 1 or chunk.shape[1] != len(JOINTS):
        raise SafetyStopError(f"Expected action shape (6,) or (N, 6), got {action.shape}")
    if not np.isfinite(chunk).all():
        raise SafetyStopError("Action contains non-finite values")
    return chunk


def check_target(target: np.ndarray, state: np.ndarray, limits: dict, max_step: float) -> None:
    """Reject targets outside the calibrated range or too far from the measured position."""
    for joint, value, present in zip(JOINTS, target, state, strict=True):
        low, high = limits[joint]
        if not low - LIMIT_MARGIN <= value <= high + LIMIT_MARGIN:
            raise SafetyStopError(f"{joint} target {value:.1f} is outside [{low:.1f}, {high:.1f}]")
        if abs(value - present) > max_step:
            raise SafetyStopError(
                f"{joint} target {value:.1f} is {abs(value - present):.1f} from measured {present:.1f} "
                f"(limit {max_step})"
            )


def run_episode(
    agent: RemoteAgent,
    arm: Arm,
    *,
    context: dict,
    fps: float,
    max_steps: int,
    actions_per_chunk: int,
    max_action_age: float,
    first_action_age: float,
    max_step: float,
) -> bool:
    """Run one armed episode; return False after holding position on an error.

    KeyboardInterrupt also holds the arm, then propagates.
    """
    period = 1.0 / fps
    queue: list[np.ndarray] = []
    steps = 0
    try:
        agent.reset(context)
        for _ in range(max_steps):
            tick = time.monotonic()
            observation = arm.observe()
            if not queue:
                limit = first_action_age if agent.step == 0 else max_action_age
                # The HTTP timeout only bounds silence between bytes: hold the arm at the deadline
                # even while act() is still waiting for a reply.
                watchdog = threading.Timer(max(0.0, limit - (time.monotonic() - tick)), arm.hold)
                watchdog.start()
                try:
                    action = agent.act(observation, timeout=min(agent.policy.timeout, limit))
                finally:
                    watchdog.cancel()
                    watchdog.join()
                age = time.monotonic() - tick
                if age > limit:
                    raise SafetyStopError(f"Action is {age:.3f}s old (limit {limit}s); not executed")
                queue = list(to_chunk(action)[:actions_per_chunk])
            target = queue.pop(0)
            check_target(target, observation["state"], arm.limits, max_step)
            arm.execute(target)
            steps += 1
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
    except BaseException as error:
        agent.policy.invalidate()  # The server may have advanced; the next episode resets first.
        arm.hold()
        if not isinstance(error, Exception):
            raise
        LOGGER.error("Episode stopped after %d steps, holding position: %s", steps, error)
        return False
    arm.hold()
    LOGGER.info("Episode finished after %d steps", steps)
    return True


def positive(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return value


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def json_object(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--endpoint", default="http://127.0.0.1:18080", help="Tunnel endpoint")
    parser.add_argument("--contract", default=DEFAULT_CONTRACT, help="Must match the server's contract")
    parser.add_argument("--port", help="Follower serial port")
    parser.add_argument("--id", dest="robot_id", help="Follower calibration ID")
    parser.add_argument(
        "--cameras",
        type=json_object,
        default={},
        help='JSON, e.g. \'{"front": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, '
        '"fps": 30}}\'. Names and sizes must match the checkpoint.',
    )
    parser.add_argument("--task", default="", help="Language instruction sent in the context")
    parser.add_argument("--fps", type=positive, default=30.0, help="Control rate; match the training data")
    parser.add_argument("--episodes", type=positive_int, default=1)
    parser.add_argument("--max-steps", type=positive_int, default=300, help="Control steps per episode")
    parser.add_argument(
        "--actions-per-chunk", type=positive_int, default=1, help="Chunk entries executed before re-querying"
    )
    parser.add_argument("--max-action-age", type=positive, default=1.0, help="Seconds observe→first execute")
    parser.add_argument("--first-action-age", type=positive, default=15.0, help="Same, for warm-up request")
    parser.add_argument(
        "--max-step", type=positive, default=15.0, help="Max |target - measured| per joint (deg / %%)"
    )
    parser.add_argument(
        "--max-relative-target", type=positive, default=10.0, help="Driver-side clip per command"
    )
    parser.add_argument("--timeout", type=positive, default=30.0, help="HTTP timeout per request")
    parser.add_argument("--keep-torque", action="store_true", help="Keep torque on when exiting")
    parser.add_argument("--check-only", action="store_true", help="Check the server; never touch the arm")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        remote = RemotePolicy(args.endpoint, args.contract, timeout=args.timeout)
        server = remote.check()  # Before the arm is connected.
    except (RuntimeError, ValueError) as error:
        parser.error(f"Cannot use the policy server: {error}")
    LOGGER.info("Server: %s", server)
    if args.check_only:
        return 0
    if not args.port or not args.robot_id:
        parser.error("--port and --id are required unless --check-only")

    arm = SO101Arm(args.port, args.robot_id, args.cameras, args.max_relative_target, args.keep_torque)
    agent = RemoteAgent(remote)
    run_id = uuid.uuid4().hex[:12]
    failures = 0
    try:
        arm.connect()  # Enables torque; the arm holds its current position.
        for episode in range(args.episodes):
            try:
                input(f"Episode {episode}: press Enter to arm and run the policy (Ctrl-D quits) ")
            except EOFError:
                break
            ok = run_episode(
                agent,
                arm,
                context={"task": args.task, "fps": args.fps, "run_id": run_id, "episode": episode},
                fps=args.fps,
                max_steps=args.max_steps,
                actions_per_chunk=args.actions_per_chunk,
                max_action_age=args.max_action_age,
                first_action_age=args.first_action_age,
                max_step=args.max_step,
            )
            failures += not ok
    finally:
        if not args.keep_torque:
            print("Releasing torque: support the arm.", flush=True)
        arm.close()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
