# Driving the SO-101 with a gamepad

How to run and operate `so101_gamepad.json` day to day. For one-time setup
(`.venv-gamepad`, URDF download) see [README.md](./README.md).

Uses a Nintendo Switch Pro Controller through SDL's standardized controller layout
(`env.teleop.use_sdl_controller=true`). The new pose IK has numerical URDF tests;
physical operation of the orientation controls still needs verification.

## Before you start

1. The follower is powered, calibrated, and on the port set in `.env` (see README).
2. The controller is paired over Bluetooth or plugged in by USB.
3. **Lift the shoulder a few degrees off its folded rest by hand.** The SO-101
   URDF limits `shoulder_lift` to ±100°, and the folded rest reads about −104°.
   Starting there makes the IK keep pulling the shoulder toward −100°, which
   shows up as repeated `Relative goal position magnitude had to be clamped`
   warnings.
4. Clear the workspace. The Cartesian bounds in the config are geometric limits,
   not collision avoidance.

## Launch

```bash
bash examples/gamepad_to_so101/run.sh
```

Wait for `Starting control loop at 15 FPS` before touching the controller.

## Controls

**Hold R to enable operator movement**, including the gripper. Releasing R holds
the last commanded pose; the arm can finish moving toward that bounded target.

```text
        ZL (open gripper)                 ZR (close gripper)
        L (hold: tilt instead of height)  R  (hold to enable)
   ┌──────────────────────────────────────────────┐
   │   Left stick                    Right stick   │
   │   ↑/↓ forward / back            ↑/↓ up / down │
   │   ←/→ left / right              ←/→ roll     │
   │   D-pad ↑/↓ tilt        ←/→ roll             │
   │            [−] quit                           │
   └──────────────────────────────────────────────┘
```

| Input | Effect |
| --- | --- |
| Hold **R** (right shoulder button, under the index finger) | Enable movement |
| Left stick up / down | Move forward / back (X) |
| Left stick left / right | Move left / right (Y) |
| **Right** stick up / down | Move up / down (Z) |
| Hold **L** + right stick up / down | Tilt gripper up / down, keeping tip position through IK |
| Right stick left / right | Roll gripper around its approach axis |
| ZL (trigger behind L), with R held | Open gripper |
| ZR (trigger behind R), with R held | Close gripper |
| D-pad up / down, with R held | Alternative tilt input (up to 30°/s) |
| D-pad left / right, with R held | Alternative roll input (up to 30°/s) |
| Minus (−) or Ctrl-C | Quit: disconnects and releases torque |

The sticks command the gripper pose; IK coordinates the shoulder, elbow, and wrist
to approximately preserve tip position during tilt/roll and preserve tilt/roll during
translation. Tilt is in the arm's bending plane, even after rolling the gripper.
Heading follows shoulder pan during sideways motion: this five-joint arm cannot
independently control XYZ plus all three orientation angles.

Center the right stick before pressing or releasing L to switch between height and
tilt. L switches velocity commands, so it does not reset the target pose. Both modes
retain right-stick roll and left-stick XY. Near joint limits or singularities the
controller stops a motion if the solver cannot keep tip error within 1 mm in the model.
Physical tracking accuracy depends on calibration and load. Unreachable targets do
not accumulate: the next step starts from the accepted, bounded joint command.

Example: use the sticks to move above an object, center the right stick, hold L and R
to tilt down, then center the stick and release L to lower the gripper. ZR closes it.

Face buttons keep the episode controls from the HIL-SERL workflow (SDL names:
Y = success, A = failure, B = re-record). They are not needed for plain
teleoperation; this config does not record anything (`mode: null`).

For recording/replay, orientation is disabled because the action format contains
only XYZ + gripper. L has no effect on the mapping there; right-stick vertical stays Z.

Motion is in the robot base frame, up to 2 mm per axis per cycle at 15 Hz
(about 3 cm/s). The follower also limits each joint target to 6° from its
current position (6 percentage points for the gripper). Start with small stick
deflections.

**Support the arm before quitting.** Exiting releases motor torque and the arm
drops.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Sticks do nothing | R is not held. Hold R first, then move the stick. |
| "Can't move up" | Up/down is the **right** stick; release L to use height instead of tilt. Near joint limits the requested pose may be unreachable; move back toward the middle of the workspace. |
| Gripper doesn't open/close | Hold R while pressing ZL/ZR. |
| Arm creeps while R is held, sticks untouched | Stick drift. The SDL reader ignores deflections below 0.25. Recalibrate the sticks in the controller's system settings if drift exceeds that. |
| No input at all, even with R held | macOS delivers controller input only to the foreground app. The SDL reader sets `SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS=1` to allow it while Terminal is in front. Close other apps that may hold the controller (Steam, emulators) and reconnect it. |
| `No SDL-compatible gamepad detected` | The controller isn't connected. Re-pair it, or plug it in by USB. |
| `Relative goal position magnitude had to be clamped` repeating while idle | A joint started outside the URDF limits; see step 3 of *Before you start*. Occasional warnings during fast motion are expected. |
| `objc[...] Class ... is implemented in both ...` at startup | Harmless here. OpenCV and PyAV each bundle FFmpeg's capture library, and OpenCV and pygame each bundle SDL. This config uses no cameras. |
| `pkg_resources is deprecated` | Harmless warning from pygame. |
| `There is no status packet` / `Torque_Enable` error at startup | See *Startup communication errors* in [README.md](./README.md). |

## Checking the controller without the robot

This prints what the reader sees for 15 seconds and does not open the serial
port:

```bash
uv run --no-project --python .venv-gamepad/bin/python python - <<'PY'
import time
from lerobot.teleoperators.gamepad.gamepad_utils import SDLGamepadController

pad = SDLGamepadController()
pad.start()
pad.pose_control_enabled = True
print("Connected:", pad.controller.name)
end = time.time() + 15
try:
    while time.time() < end:
        pad.update()
        dx, dy, dz = pad.get_deltas()
        tilt, roll = pad.get_orientation_deltas()
        print(f"R={pad.should_intervene()!s:5} dx={dx:+.2f} dy={dy:+.2f} dz={dz:+.2f} "
              f"tilt={tilt:+.2f} roll={roll:+.2f} gripper={pad.gripper_command():5}",
              end="\r", flush=True)
        time.sleep(0.05)
finally:
    print()
    pad.stop()
PY
```

Holding R should show `R=True`; the sticks should move `dx`, `dy`, `dz` toward
±1.00. Holding L routes right-stick vertical to `tilt` instead of `dz`;
right-stick horizontal changes `roll`. ZL and ZR should show `open` and `close`.
