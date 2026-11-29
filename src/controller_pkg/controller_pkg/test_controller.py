#!/usr/bin/env python3
"""Drive the course from the normal Gazebo spawn using Twist commands."""

import math
from time import monotonic, sleep

from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from ros_gz_interfaces.msg import WorldStatistics
from ros_gz_interfaces.srv import ControlWorld
from std_msgs.msg import String

from .course_route import COURSE_ROUTE
from .course_waypoints import CLUE_VIEWS
from .course_waypoints import CourseFollower


WORLD = '/world/fast_world'
STEP_SECONDS = 0.005  # The max_step_size configured in fast_empty.sdf.
CLUE_VIEW_SECONDS = 0.65


class Driver_Node(Node):
    """Drive the hard-coded course using Gazebo's fixed physics step."""

    def __init__(self):
        super().__init__('driver_node')
        self.score_pub_ = self.create_publisher(String, '/score_tracker', 10)
        self.cmd_vel_pub_ = self.create_publisher(Twist, '/cmd_vel', 10)
        self.move = Twist()
        self.stats = None
        self.last_command = None
        self.pose = None
        self.use_pose_feedback = self.declare_parameter('use_pose_feedback', True).value
        self.create_subscription(WorldStatistics, f'{WORLD}/stats', self.on_stats, 10)
        self.create_subscription(Twist, '/model/my_robot/cmd_vel', self.on_command, 10)
        if self.use_pose_feedback:
            self.create_subscription(PoseStamped, '/model/my_robot/pose', self.on_pose, 10)
        self.world_control = self.create_client(ControlWorld, f'{WORLD}/control')

    def on_stats(self, stats):
        """Store the latest iteration and pause state from Gazebo."""
        self.stats = stats

    def on_command(self, command):
        """Confirm the ROS bridge relayed the current velocity command."""
        self.last_command = (command.linear.x, command.angular.z)

    def on_pose(self, message):
        """Read the robot's position and heading in the Gazebo world."""
        p, q = message.pose.position, message.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)

    def control_world(self, *, pause, steps=0):
        """Request a pause, resume or fixed number of physics steps."""
        request = ControlWorld.Request()
        request.world_control.pause = pause
        request.world_control.multi_step = steps
        action = f'advance {steps} steps' if steps else ('pause' if pause else 'resume')
        message = f'Gazebo did not confirm the request to {action}.'
        result = self.world_control.call_async(request)
        self.wait_until(result.done, 5, message)
        if not result.result().success:
            raise RuntimeError(message)

    def wait_until(self, is_ready, timeout, message):
        """Wait for a simulator update with a wall-clock deadline."""
        deadline = monotonic() + timeout
        while not is_ready():
            if monotonic() >= deadline:
                raise RuntimeError(message)
            rclpy.spin_once(self, timeout_sec=0.05)

    def send_move(self, forward, turn):
        """Publish a velocity and wait for it to reach Gazebo."""
        self.move.linear.x = forward
        self.move.angular.z = turn
        self.last_command = None
        self.cmd_vel_pub_.publish(self.move)
        self.wait_until(
            lambda: self.last_command == (forward, turn), 2,
            'The ROS bridge did not deliver /cmd_vel to Gazebo.',
        )
        # Give the drive plugin's separate transport callback time to receive it.
        sleep(0.012)

    def hold_move(self, seconds, forward, turn):
        """Advance the simulation while holding one velocity command."""
        self.send_move(forward, turn)
        steps = round(seconds / STEP_SECONDS)
        final_iteration = self.stats.iterations + steps
        self.control_world(pause=True, steps=steps)
        self.wait_until(
            lambda: self.stats.iterations >= final_iteration,
            8,
            f'Gazebo did not finish the {seconds:.2f} s move.',
        )
        # Statistics can arrive before all systems finish the last iteration.
        sleep(0.012)

    def update_pose(self):
        """Process pose messages from the last few physics steps."""
        deadline = monotonic() + 0.025
        while monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.005)

    def turn_to(self, heading):
        """Rotate in place until the camera points in the requested direction."""
        for _ in range(45):
            self.update_pose()
            error = math.remainder(heading - self.pose[2], math.tau)
            if abs(error) < 0.065:
                return
            turn = math.copysign(min(2.8, max(0.45, 3 * abs(error))), error)
            self.hold_move(0.20, 0.0, turn)
        raise RuntimeError('The robot could not turn to the viewing heading.')

    def scan_clue(self, number, targets, exit_heading):
        """Hold still at each heading across a clue board's spawn range."""
        self.get_logger().info(f'Scanning clue {number}.')
        self.hold_move(0.15, 0.0, 0.0)
        for index, (target_x, target_y) in enumerate(targets, start=1):
            self.update_pose()
            x, y, _ = self.pose
            self.turn_to(math.atan2(target_y - y, target_x - x))
            self.get_logger().info(f'Clue {number} view {index}/{len(targets)}: holding still.')
            self.hold_move(CLUE_VIEW_SECONDS, 0.0, 0.0)
        self.turn_to(exit_heading)

    def follow_waypoints(self):
        """Follow the saved centerline while recording velocity commands on /cmd_vel."""
        follower = CourseFollower()
        views = [(follower.distance_at(*position), targets) for position, targets in CLUE_VIEWS]
        pending_views = iter(enumerate(views, start=1))
        next_view = next(pending_views, None)
        self.hold_move(1.0, 0.0, 0.0)
        section = None
        checkpoint = 0.0
        remaining_attempts = 30
        while remaining_attempts:
            self.update_pose()
            stop_at = follower.distances[-1] if next_view is None else next_view[1][0]
            move = follower.next_move(*self.pose, stop_at)
            if move is None:
                if next_view is not None:
                    number, (_, targets) = next_view
                    self.scan_clue(number, targets, follower.heading_ahead())
                    next_view = next(pending_views, None)
                    continue
                self.hold_move(0.45, 0.0, 0.0)
                self.get_logger().info('Reached the finish near clue 8.')
                return
            name, seconds, forward, turn = move
            if name != section:
                section = name
                self.get_logger().info(section)
            if follower.progress - checkpoint >= 0.025:
                checkpoint = follower.progress
                remaining_attempts = 30
            self.hold_move(seconds, forward, turn)
            remaining_attempts -= 1
        x, y, _ = self.pose
        raise RuntimeError(f'The robot stopped making progress near ({x:.2f}, {y:.2f}).')

    def replay_timed_route(self):
        """Replay the saved Twist commands without using position."""
        for section, moves in COURSE_ROUTE:
            self.get_logger().info(section)
            for seconds, forward, turn in moves:
                self.hold_move(seconds, forward, turn)

    def drive(self):
        """Run every route segment for its prescribed simulation duration."""
        self.wait_until(
            lambda: self.stats is not None and self.cmd_vel_pub_.get_subscription_count() > 0
            and self.world_control.service_is_ready()
            and (not self.use_pose_feedback or self.pose is not None),
            15,
            'Start sim353 and wait for the robot and ROS bridge before running the controller.',
        )
        was_paused = self.stats.paused
        if not was_paused:
            self.control_world(pause=True)
        started = False
        try:
            self.wait_until(lambda: self.stats.paused, 3, 'Gazebo did not pause.')
            self.score_pub_.publish(String(data='Team6ix,multi21,0,nothing'))
            started = True
            if self.use_pose_feedback:
                self.follow_waypoints()
            else:
                self.replay_timed_route()
        finally:
            try:
                self.send_move(0.0, 0.0)
            finally:
                if started:
                    self.score_pub_.publish(String(data='Team6ix,multi21,-1,nothing'))
                if not was_paused:
                    self.control_world(pause=False)


def main():
    """Run the timed course driver."""
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    driver = Driver_Node()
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
