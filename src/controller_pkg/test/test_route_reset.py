"""Check that the Gazebo reset restarts driving within the active round."""

from functools import partial
from math import atan2
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from controller_pkg import test_controller as controller
from controller_pkg.test_controller import DriverNode, RouteBlocked, RouteRestart


def test_reset_key_interrupts_an_active_move(monkeypatch):
    """The operator's key interrupts a timed command without changing the clock."""
    driver = SimpleNamespace(
        reset_requested=Event(),
        round_deadline=50 * controller.NANOSECONDS_PER_SECOND,
        sim_time_ns=10 * controller.NANOSECONDS_PER_SECOND,
        fixed_steps=False,
        last_clock_update=monotonic(),
        next_refresh=float('inf'),
    )
    driver.check_route_reset = partial(DriverNode.check_route_reset, driver)
    DriverNode.on_keypress(driver, SimpleNamespace(data=ord('x')))
    assert not driver.reset_requested.is_set()

    def press_reset(node, timeout_sec):
        DriverNode.on_keypress(node, SimpleNamespace(data=ord('r')))

    monkeypatch.setattr(controller.rclpy, 'spin_once', press_reset)
    with pytest.raises(RouteRestart):
        DriverNode.wait_for_sim(driver, 3.0)

    assert not driver.reset_requested.is_set()
    assert driver.sim_time_ns == 10 * controller.NANOSECONDS_PER_SECOND
    assert driver.round_deadline == 50 * controller.NANOSECONDS_PER_SECOND


def test_restarts_preserve_the_competition_round():
    """Restart during a move and after a route error with one score timer."""
    driver = Mock(
        fixed_steps=False,
        mountain_only=False,
        sim_time_ns=10 * controller.NANOSECONDS_PER_SECOND,
    )
    driver.drive_attempts = partial(DriverNode.drive_attempts, driver)
    driver.hold_move.side_effect = [None, None, None, RouteRestart, None, None, None]
    observed_rounds = []

    def attempt():
        observed_rounds.append((driver.round_deadline, driver.scoring_active))
        if len(observed_rounds) == 1:
            raise RouteRestart
        if len(observed_rounds) == 2:
            raise RouteBlocked('Lost camera guidance.')

    driver.drive_course.side_effect = attempt
    DriverNode.drive(driver)

    deadline = round((10 + controller.ROUND_LIMIT) * controller.NANOSECONDS_PER_SECOND)
    assert observed_rounds == [(deadline, True)] * 3
    assert driver.score_timer.call_args_list == [call(0), call(-1)]
    assert driver.set_respawn_pose.call_count == 2
    for respawn in driver.set_respawn_pose.call_args_list:
        position, orientation_z, orientation_w = respawn.args
        assert position == (-5.5, -2.5, 0.1)
        assert 2 * atan2(orientation_z, orientation_w) == pytest.approx(1.57)
    assert driver.hold_move.call_args_list == [
        call(0.20),
        call(0.20),
        call(controller.RESET_SETTLE),
        call(0.20),
        call(0.20),
        call(controller.RESET_SETTLE),
        call(0.25),
    ]
