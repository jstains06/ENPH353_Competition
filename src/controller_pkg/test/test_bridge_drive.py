"""Regression checks for sampled bridge steering and the tunnel checkpoint."""

from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

import numpy as np
from sensor_msgs.msg import Image

from controller_pkg.bridge_drive import BridgePID, BridgeView, observe_bridge
from controller_pkg import test_controller as controller
from controller_pkg.test_controller import DriverNode
from controller_pkg.tunnel_approach import (
    LineView,
    approach_line,
    at_tunnel_checkpoint,
    observe_pink_line,
)


def test_samples_every_three_camera_periods_even_after_a_drop():
    """One missing camera image does not restart the sampling interval."""
    driver = SimpleNamespace(bridge_sample_stamp=None, bridge_frame=None)
    accepted = []
    for milliseconds in (0, 65, 130, 195, 265, 395, 460, 525, 595):
        message = Image()
        message.header.stamp.nanosec = milliseconds * 1_000_000
        DriverNode.on_bridge_frame(driver, message)
        if driver.bridge_frame[1] is message:
            accepted.append(milliseconds)
    assert accepted == [0, 195, 395, 595]


def test_bridge_steers_toward_the_visible_deck():
    """A deck offset to the left produces a left turn."""
    frame = np.empty((160, 240, 3), dtype=np.uint8)
    frame[:] = (155, 120, 120)
    for row in range(85, 160):
        half_width = min(60, 2 * (row - 80))
        frame[row, 70 - half_width:70 + half_width] = (65, 130, 123)
    view = observe_bridge(frame)
    assert view is not None and not view.open_bank
    forward, turn = BridgePID().steer(view, 1.0)
    assert forward > 0.0
    assert turn > 0.0


def test_bridge_integral_is_bounded_and_resets_after_a_gap():
    """Small errors accumulate within the limit and stale error is discarded."""
    pid = BridgePID()
    for i in range(30):
        pid.steer(BridgeView(-0.12, -0.12, False), 1.0 + i * 0.2)
    assert pid.integral == 0.20
    pid.steer(BridgeView(-0.12, -0.12, False), 7.4)
    assert pid.integral == 0.0


def test_open_bank_does_not_confirm_clearance_while_water_is_beside_robot():
    """The apron may appear before both sides of the crossing have cleared."""
    frame = np.empty((160, 240, 3), dtype=np.uint8)
    frame[:] = (65, 130, 123)
    frame[94:147, :25] = (155, 120, 120)
    view = observe_bridge(frame)
    assert view is not None and view.open_bank
    assert not view.water_clear
    frame[:] = (65, 130, 123)
    assert observe_bridge(frame).water_clear


def test_tunnel_checkpoint_requires_brick_and_a_pink_line():
    """The same pink stripe away from the tunnel must not signal arrival."""
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    frame[111:116, 56:184] = (255, 0, 255)
    assert observe_pink_line(frame, tunnel=True) is None
    frame[32:70, 54:186] = (55, 75, 130)
    view = observe_pink_line(frame, tunnel=True)
    assert view is not None
    assert approach_line(view) == (0.0, 0.0, True)


def test_oblique_tunnel_arrival_turns_before_driving():
    """When the axle reaches the entrance, turn to face the tunnel in place."""
    forward, turn, aligned = approach_line(LineView(0.17, 0.02, -1.1))
    assert forward == 0.0
    assert turn > 0.0
    assert not aligned


def test_practice_stop_accepts_the_entrance_before_the_climb_is_aligned():
    """A near view can confirm arrival while the climb still needs alignment."""
    view = LineView(0.13, -0.08, -0.38)
    assert at_tunnel_checkpoint(view)
    assert not approach_line(view)[2]
    assert not at_tunnel_checkpoint(LineView(0.13, 0.28, -0.38))


def test_clue_scan_is_followed_by_timed_tunnel_entry_and_respawn(monkeypatch):
    """The tunnel handoff needs only a timed drive after the clue scan."""
    monkeypatch.setattr(controller, 'COURSE_ROUTE', ((controller.OPEN_GROUND_SECTION, ()),))
    driver = Mock(bridge_vision=True, stop_at_tunnel=False)
    driver.get_logger = Mock(name='get_logger')

    DriverNode.drive_course(driver)

    assert driver.method_calls == [
        call.approach_tunnel(),
        call.hold_move(ANY, 0.0, 1.6),
        call.scan(7, ANY),
        call.hold_move(ANY, 0.0, -1.6),
        call.hold_move(controller.TUNNEL_ENTRY_SECONDS, controller.TUNNEL_ENTRY_SPEED),
        call.climb_mountain(),
    ]
