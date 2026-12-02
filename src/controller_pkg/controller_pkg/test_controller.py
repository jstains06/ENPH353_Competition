#!/usr/bin/env python3
"""Execute the fixed competition route with Twist commands and simulation time."""

from time import monotonic, sleep

from geometry_msgs.msg import Twist
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from ros_gz_interfaces.msg import WorldStatistics
from ros_gz_interfaces.srv import ControlWorld
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Int32, String

from .course_route import COURSE_ROUTE
from .mountain_route import MOUNTAIN_ROUTE


STARTUP_DELAY = 1.0
CLOCK_TIMEOUT = 5.0
COMMAND_REFRESH = 0.15
SCAN_SETTLE = 0.25
ROUND_LIMIT = 239.0
NANOSECONDS_PER_SECOND = 1_000_000_000
WORLD = '/world/fast_world'
STEP_SECONDS = 0.005  # max_step_size in fast_empty.sdf
FRESH_WORLD_SETTLE = 8.0
TRAFFIC_CHECK_INTERVAL = 0.1

# A camera callback running in this process can set this flag to True.
traffic_clear = True


class DriverNode(Node):
    """Drive from the standard spawn using only the competition interfaces."""

    def __init__(self):
        super().__init__('driver_node')
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        # The team's clue reader can process camera frames while this topic is nonzero.
        self.scan_pub = self.create_publisher(Int32, '/clue_scan', 10)
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.team = self.declare_parameter('team_name', 'Team6ix').value
        self.password = self.declare_parameter('team_password', 'multi21').value
        self.move = Twist()
        self.sim_time_ns = None
        self.last_clock_update = None
        self.next_refresh = None
        self.round_deadline = None
        self.fixed_steps = self.declare_parameter('fixed_steps', False).value
        self.mountain_only = self.declare_parameter('mountain_only', False).value
        self.stats = None
        self.relayed_move = None
        if self.fixed_steps:
            self.world_control = self.create_client(ControlWorld, f'{WORLD}/control')
            self.create_subscription(WorldStatistics, f'{WORLD}/stats', self.on_stats, 10)
            self.create_subscription(Twist, '/model/my_robot/cmd_vel', self.on_relayed_move, 10)

    def on_stats(self, message):
        """Keep the latest iteration count from Gazebo."""
        self.stats = message

    def on_relayed_move(self, message):
        """Confirm the velocity reached Gazebo."""
        self.relayed_move = (message.linear.x, message.angular.z)

    def wait_until(self, ready, seconds, error):
        """Process ROS messages while waiting for Gazebo."""
        deadline = monotonic() + seconds
        while not ready():
            if monotonic() >= deadline:
                raise RuntimeError(error)
            rclpy.spin_once(self, timeout_sec=0.05)

    def control_world(self, pause, steps=0):
        """Pause, advance or resume physics during a training run."""
        request = ControlWorld.Request()
        request.world_control.pause = pause
        request.world_control.multi_step = steps
        result = self.world_control.call_async(request)
        error = 'Gazebo did not confirm the world control request.'
        self.wait_until(result.done, 5.0, error)
        if not result.result().success:
            raise RuntimeError(error)

    def on_clock(self, message):
        """Track simulation time and detect a reset during the route."""
        stamp = message.clock
        sim_time_ns = stamp.sec * NANOSECONDS_PER_SECOND + stamp.nanosec
        if self.round_deadline is not None and sim_time_ns < self.sim_time_ns:
            raise RuntimeError('Simulation time moved backwards during the round.')
        if sim_time_ns != self.sim_time_ns:
            self.sim_time_ns = sim_time_ns
            self.last_clock_update = monotonic()

    def send_move(self, forward, turn):
        """Publish the requested forward and angular velocities."""
        self.move.linear.x = forward
        self.move.angular.z = turn
        self.cmd_vel_pub.publish(self.move)
        self.next_refresh = monotonic() + COMMAND_REFRESH

    def wait_for_sim(self, seconds):
        """Hold the current command for the requested simulation duration."""
        if self.fixed_steps:
            stamp = self.stats.sim_time
            now = stamp.sec * NANOSECONDS_PER_SECOND + stamp.nanosec
            if (self.round_deadline is not None
                    and now + round(seconds * NANOSECONDS_PER_SECOND) >= self.round_deadline):
                raise RuntimeError('The route reached the competition time limit.')
            steps = round(seconds / STEP_SECONDS)
            end_iteration = self.stats.iterations + steps
            self.control_world(pause=True, steps=steps)
            self.wait_until(
                lambda: self.stats.iterations >= end_iteration,
                max(8.0, seconds * 3),
                f'Gazebo did not finish the {seconds:.2f} s move.',
            )
            # The stats message can arrive before the last physics step has finished.
            sleep(0.012)
            return

        end = min(self.sim_time_ns + round(seconds * NANOSECONDS_PER_SECOND), self.round_deadline)
        while self.sim_time_ns < end:
            now = monotonic()
            if now - self.last_clock_update >= CLOCK_TIMEOUT:
                raise RuntimeError('No advancing /clock messages for five seconds.')
            if now >= self.next_refresh:
                self.send_move(self.move.linear.x, self.move.angular.z)
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.sim_time_ns >= self.round_deadline:
            raise RuntimeError('The route reached the competition time limit.')

    def hold_move(self, seconds, forward=0.0, turn=0.0):
        """Send a velocity command for a fixed simulation duration."""
        self.relayed_move = None
        self.send_move(forward, turn)
        if self.fixed_steps:
            def delivered():
                if self.relayed_move == (forward, turn):
                    return True
                if monotonic() >= self.next_refresh:
                    self.send_move(forward, turn)
                return False

            self.wait_until(
                delivered, 5.0,
                'The ROS bridge did not deliver /cmd_vel to Gazebo.',
            )
            # Gazebo's drive plugin has its own transport callback.
            sleep(0.012)
        self.wait_for_sim(seconds)

    def wait_for_start(self):
        """Give ROS discovery time and confirm that the simulator and scorer are ready."""
        if self.fixed_steps:
            self.wait_until(
                lambda: (self.stats is not None and self.world_control.service_is_ready()
                         and self.cmd_vel_pub.get_subscription_count()
                         and (self.mountain_only or self.score_pub.get_subscription_count())),
                30.0, 'Start the Gazebo competition world and its bridge first.',
            )
            return

        ready_after = monotonic() + STARTUP_DELAY
        timeout = ready_after + 30.0
        first_clock = None
        while monotonic() < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if first_clock is None or self.sim_time_ns < first_clock:
                first_clock = self.sim_time_ns
            if (monotonic() >= ready_after
                    and first_clock is not None
                    and self.sim_time_ns - first_clock >= NANOSECONDS_PER_SECOND
                    and monotonic() - self.last_clock_update < CLOCK_TIMEOUT
                    and self.cmd_vel_pub.get_subscription_count()
                    and (self.mountain_only or self.score_pub.get_subscription_count())):
                return
        raise RuntimeError('Start the running Gazebo competition world and score tracker first.')

    def score_timer(self, clue_id):
        """Send a start or stop message to the score tracker."""
        self.score_pub.publish(String(data=f'{self.team},{self.password},{clue_id},NA'))

    def scan(self, board, seconds):
        """Let the robot settle before signaling a stationary clue view."""
        self.hold_move(SCAN_SETTLE)
        self.get_logger().info(f'Scanning clue {board}.')
        self.scan_pub.publish(Int32(data=board))
        try:
            self.wait_for_sim(seconds)
        finally:
            self.scan_pub.publish(Int32(data=0))

    def wait_for_traffic(self, location, seconds):
        """Stop and poll the camera flag, with a timed release for testing."""
        global traffic_clear
        traffic_clear = False
        self.get_logger().info(f'Waiting for traffic at the {location}.')
        self.hold_move(TRAFFIC_CHECK_INTERVAL)
        for _ in range(1, round(seconds / TRAFFIC_CHECK_INTERVAL)):
            if traffic_clear:
                return
            self.wait_for_sim(TRAFFIC_CHECK_INTERVAL)
        # Temporary stand-in for the camera clearing the crossing.
        traffic_clear = True

    def drive(self):
        """Run the preset moves, then stop the robot and the competition timer."""
        self.wait_for_start()
        started = False
        resume_world = False
        try:
            if self.fixed_steps:
                resume_world = not self.stats.paused
                if resume_world:
                    self.control_world(pause=True)
                self.wait_until(lambda: self.stats.paused, 5.0, 'Gazebo did not pause.')
                stamp = self.stats.sim_time
                if stamp.sec == 0 and stamp.nanosec == 0:
                    # The route was calibrated with this settling period at the standard spawn.
                    self.hold_move(FRESH_WORLD_SETTLE)
                stamp = self.stats.sim_time
                now = stamp.sec * NANOSECONDS_PER_SECOND + stamp.nanosec
            else:
                now = self.sim_time_ns

            self.round_deadline = now + round(ROUND_LIMIT * NANOSECONDS_PER_SECOND)
            if not self.mountain_only:
                self.score_timer(0)
                started = True
            self.hold_move(0.20)
            route = MOUNTAIN_ROUTE if self.mountain_only else COURSE_ROUTE
            for section, moves in route:
                self.get_logger().info(section)
                for move in moves:
                    if move.traffic_stop is not None:
                        self.wait_for_traffic(move.traffic_stop, move.seconds)
                    elif move.board is not None:
                        self.scan(move.board, move.seconds)
                    else:
                        self.hold_move(move.seconds, move.forward, move.turn)
            self.hold_move(0.25)
            self.get_logger().info('Timed course replay finished.')
        finally:
            try:
                self.send_move(0.0, 0.0)
                if started:
                    self.score_timer(-1)
                    self.score_pub.wait_for_all_acked(Duration(seconds=0.5))
                self.cmd_vel_pub.wait_for_all_acked(Duration(seconds=0.5))
            finally:
                if resume_world:
                    self.control_world(pause=False)


def main():
    """Run the competition controller."""
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    driver = DriverNode()
    try:
        driver.drive()
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        driver.get_logger().error(str(error))
        raise SystemExit(1) from error
    finally:
        driver.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
