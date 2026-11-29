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

from unittest.mock import Mock, call

import pytest

from lerobot.robots.utils import release_robot


@pytest.mark.parametrize("disable_torque", [True, False])
def test_partial_startup_releases_bus_and_only_connected_cameras(disable_torque):
    opened, failed = Mock(is_connected=True), Mock(is_connected=False)
    robot = Mock(is_connected=False, cameras={"opened": opened, "failed": failed})
    robot.config.disable_torque_on_disconnect = disable_torque
    robot.bus.is_connected = True

    release_robot(robot)

    robot.disconnect.assert_not_called()
    robot.bus.disconnect.assert_called_once_with(disable_torque)
    opened.disconnect.assert_called_once()
    failed.disconnect.assert_not_called()


@pytest.mark.parametrize("fallback_fails", [False, True])
def test_serial_shutdown_failure_still_releases_cameras(fallback_fails):
    camera = Mock(is_connected=True)
    robot = Mock(is_connected=False, cameras={"front": camera})
    robot.config.disable_torque_on_disconnect = True
    robot.bus.is_connected = True
    robot.bus.disconnect.side_effect = [
        ConnectionError("Torque write failed"),
        ConnectionError("Port close failed") if fallback_fails else None,
    ]

    release_robot(robot)

    assert robot.bus.disconnect.call_args_list == [call(True), call(disable_torque=False)]
    camera.disconnect.assert_called_once()


def test_successful_full_disconnect_uses_driver_cleanup():
    robot = Mock(is_connected=True, cameras={"front": Mock(is_connected=True)})

    release_robot(robot)

    robot.disconnect.assert_called_once()
    robot.bus.disconnect.assert_not_called()
    robot.cameras["front"].disconnect.assert_not_called()


def test_failed_full_disconnect_falls_back_to_each_component():
    opened, broken = Mock(is_connected=True), Mock(is_connected=True)
    broken.disconnect.side_effect = ConnectionError("Camera failed to close")
    robot = Mock(is_connected=True, cameras={"broken": broken, "opened": opened})
    robot.disconnect.side_effect = ConnectionError("Driver disconnect failed")
    robot.bus.is_connected = False

    release_robot(robot)

    robot.bus.disconnect.assert_not_called()
    broken.disconnect.assert_called_once()
    opened.disconnect.assert_called_once()
