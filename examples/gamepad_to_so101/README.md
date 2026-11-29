# SO-101 gamepad setup using the existing LeRobot script

This configuration runs `lerobot.rl.gym_manipulator` with Cartesian inverse
kinematics for coordinated position, tilt, and roll control. It uses SDL's standardized
input layout with a Nintendo Switch Pro Controller on macOS. The orientation controller
has numerical URDF tests; physical operation still needs verification. It does not run a learned policy.

For day-to-day operation (controls, pre-run checklist, troubleshooting), see
[USAGE.md](./USAGE.md).

## Setup once

From the repository root, point `BASE_PYTHON` to an environment where LeRobot and
PyTorch already work:

```bash
BASE_PYTHON=/path/to/your/env/bin/python \
  bash examples/gamepad_to_so101/setup.sh
```

The setup creates `.venv-gamepad` inheriting that installation, installs pygame
and the pinned Placo dependencies there, and downloads the unmodified SO-101 URDF,
its meshes, and license from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101).
The downloaded commit is recorded in `outputs/gamepad/SO101/SOURCE.json` and reused
on subsequent setup runs. Setup does not connect to the follower.

## Launch

Copy `.env.example` to `.env` in this folder and set `ROBOT_PORT` (find it with
`lerobot-find-port`) and `ROBOT_ID` (the follower's calibration ID). `.env` is
git-ignored; `run.sh` passes both values over the placeholder port in
`so101_gamepad.json`. The config uses degree coordinates, no cameras, and no fixed
reset pose.

```bash
bash examples/gamepad_to_so101/run.sh
```

Extra arguments pass through to `gym_manipulator`, e.g. `run.sh --env.fps=10`.

The configuration uses `mode: null`, so no dataset is recorded or uploaded.
Movement is expressed in the robot base frame, at up to 2 mm per axis per cycle
(15 Hz). The follower additionally limits joint targets to within 6 degrees of
their current position (6 percentage points for the gripper). Cartesian bounds
are geometric limits, not collision avoidance; check the surrounding workspace.

| Input | Behavior |
| --- | --- |
| Hold R (right shoulder) | Enable operator movement |
| Left stick up/down | X forward/back |
| Left stick left/right | Y left/right |
| Right stick up/down | Z up/down |
| Hold L + right stick up/down | Tilt gripper up/down, with IK compensating tip position |
| Right stick left/right | Roll gripper |
| ZL / ZR while holding R | Open / close gripper |
| D-pad up/down, left/right while holding R | Alternative tilt / roll input through the same pose IK |
| Release R | Hold the last commanded pose and gripper position |
| Minus or Ctrl-C | Exit, disconnect, release motor torque |

Support the arm before exiting. Direction follows the robot base coordinates;
try small stick deflections first. SDL reports face buttons using its standardized
A/B/Y names, which can differ from the Nintendo printed labels. Those buttons
retain the existing episode failure/rerecord/success controls; use Minus to quit.

The original pygame and HID reader defaults remain available. This config selects
`env.teleop.use_sdl_controller=true` to avoid hard-coded raw button indices.

Tilt is in the arm's bending plane; roll is about the gripper's approach axis.
IK moves shoulder, elbow, and wrist together, prioritizing tip position. The arm's
five pose joints cannot realize arbitrary XYZ plus yaw/pitch/roll: heading follows
the base joint during sideways motion. At joint/workspace limits, a requested motion
may stop. Orientation speed is up to 30°/s, scaled by the control period.

Orientation and the L modifier are enabled only for manual `mode: null` operation.
Recording/replay keep the existing XYZ + gripper action format; right-stick vertical
remains Z and orientation inputs are ignored there.

## Startup communication errors

A `Lock` or `Torque_Enable` write can fail if a status packet is lost. The config
sets `env.robot.num_torque_retries=2`: each startup torque/Lock write gets at most
three attempts, and persistent failures still stop startup. The entry point also
attempts to disconnect the robot and controller when environment creation fails.

If motor 5 (`wrist_roll`) still reports no status packet, close other robot-control
processes and check that motor's power and daisy-chain connectors before retrying.
Support the arm and turn off its power before reseating motor cables. SDL/OpenCV
duplicate-class warnings are separate from this serial communication exception.
