#!/usr/bin/env python3
"""Drive the competition route with timed moves and camera steering at the bridge."""

from contextlib import contextmanager
from math import copysign
from time import monotonic, sleep

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node as GazeboNode
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from ros_gz_interfaces.msg import WorldStatistics
from ros_gz_interfaces.srv import ControlWorld
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String

from .bridge_drive import (
    BridgePID,
    CAMERA_RATE,
    CONTROL_PERIOD,
    FRAME_STRIDE,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_FRAME_AGE,
    observe_bridge,
)
from .course_route import (
    COURSE_ROUTE,
    FINAL_SCAN_SECONDS,
    OPEN_GROUND_SECTION,
    TUNNEL_SECTION,
    WATER_CROSSING,
)
from .mountain_route import (
    MOUNTAIN_MOVES,
    MOUNTAIN_SPAWN,
    observe_final_board,
    tunnel_brick_fraction,
)
from .tunnel_approach import (
    TUNNEL_STANDOFF,
    approach_line,
    at_tunnel_checkpoint,
    observe_pink_line,
)


STARTUP_DELAY = 1.0
CLOCK_TIMEOUT = 5.0
COMMAND_REFRESH = 0.15
SCAN_SETTLE = 0.25
ROUND_LIMIT = 239.0
NANOSECONDS_PER_SECOND = 1_000_000_000
WORLD = '/world/fast_world'
STEP_SECONDS = 0.005  # max_step_size in fast_empty.sdf
BRIDGE_SAMPLE_PERIOD = FRAME_STRIDE / CAMERA_RATE - STEP_SECONDS
FRESH_WORLD_SETTLE = 8.0
TRAFFIC_CHECK_INTERVAL = 0.1
TRAFFIC_CLEAR_SECONDS = 0.55
TRAFFIC_WAIT_TIMEOUT = 12.0
BRIDGE_TIMEOUT = 25.0
BRIDGE_LOSS_TIMEOUT = 2.2
BANK_APPROACH_SECONDS = 2.65
BANK_APPROACH_SPEED = 0.23
MIN_CROSSING_TRAVEL = 1.95
ROBOT_MODEL = 'my_robot'
TUNNEL_MIDPOINT_FROM_LINE = 0.80
TUNNEL_ENTRY_SPEED = 0.28
MOUNTAIN_TIMEOUT = 70.0

class DriverNode(Node):
    """Drive the course and handle the tunnel checkpoint respawn."""

    def __init__(self):
        super().__init__('driver_node')
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.scoring_active = False
        self.create_subscription(String, '/clue_submission', self.forward_clue, 10)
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
        self.bridge_vision = self.declare_parameter('bridge_vision', True).value
        self.stop_at_tunnel = self.declare_parameter('stop_at_tunnel', False).value
        self.bridge_frame = None
        self.bridge_sample_stamp = None
        self.image_bridge = CvBridge()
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
        if (self.round_deadline is not None and self.sim_time_ns is not None
                and sim_time_ns < self.sim_time_ns):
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

    def forward_clue(self, message):
        """Keep clue submissions between the timer messages on one publisher."""
        if self.scoring_active:
            self.score_pub.publish(message)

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
        """Wait for consecutive still camera views before entering the crossing."""
        self.get_logger().info(f'Waiting for traffic at the {location}.')
        if not self.bridge_vision:
            self.hold_move(seconds)
            return
        with self.sampled_camera():
            start = self.sim_seconds()
            self.hold_move(SCAN_SETTLE)
            self.bridge_frame = None
            previous = None
            clear_since = None
            while self.sim_seconds() - start < TRAFFIC_WAIT_TIMEOUT:
                sample = self.next_camera_frame()
                if sample is not None:
                    stamp, frame = sample
                    view = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT),
                                      interpolation=cv2.INTER_AREA)
                    view = view[55:145, 12:-12]
                    view = cv2.GaussianBlur(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), (3, 3), 0)
                    if previous is not None:
                        previous_stamp, previous_view = previous
                        motion = cv2.absdiff(view, previous_view)
                        motion = cv2.medianBlur(cv2.threshold(motion, 18, 255, cv2.THRESH_BINARY)[1], 3)
                        if stamp - previous_stamp > MAX_FRAME_AGE or cv2.countNonZero(motion) >= 22:
                            clear_since = None
                        elif clear_since is None:
                            clear_since = previous_stamp
                        elif (stamp - clear_since >= TRAFFIC_CLEAR_SECONDS
                              and self.sim_seconds() - start >= seconds):
                            return
                    previous = stamp, view
                self.hold_move(TRAFFIC_CHECK_INTERVAL)
        raise RuntimeError(f'The camera did not confirm that the {location} was clear.')

    def sim_seconds(self):
        """Return the advancing simulator time in either driving mode."""
        if self.fixed_steps:
            stamp = self.stats.sim_time
            return stamp.sec + stamp.nanosec / NANOSECONDS_PER_SECOND
        return self.sim_time_ns / NANOSECONDS_PER_SECOND

    def on_bridge_frame(self, message):
        """Sample the camera every three frame periods, even if transport drops frames."""
        header = message.header.stamp
        stamp = header.sec + header.nanosec / NANOSECONDS_PER_SECOND
        if (self.bridge_sample_stamp is None
                or stamp - self.bridge_sample_stamp >= BRIDGE_SAMPLE_PERIOD - 1e-6):
            self.bridge_sample_stamp = stamp
            self.bridge_frame = (stamp, message)

    def next_camera_frame(self):
        """Consume the latest sampled camera frame if it is fresh."""
        sample, self.bridge_frame = self.bridge_frame, None
        if sample is None:
            return None
        stamp, message = sample
        if self.sim_seconds() - stamp > MAX_FRAME_AGE:
            return None
        try:
            frame = self.image_bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().warning(f'Skipped an invalid camera frame: {exc}')
            return None
        return stamp, frame

    def next_bridge_view(self):
        """Extract the bridge measurement from the latest usable camera frame."""
        sample = self.next_camera_frame()
        if sample is None:
            return None
        stamp, frame = sample
        return stamp, observe_bridge(frame)

    def acquire_bridge(self, moves):
        """Follow the approach until the camera can see the bridge."""
        start = self.sim_seconds()
        sample = None
        while sample is None and self.sim_seconds() - start < 1.2:
            self.hold_move(CONTROL_PERIOD)
            sample = self.next_bridge_view()
        if sample is None:
            raise RuntimeError('The bridge camera did not provide a fresh frame.')

        for move in moves:
            # The approach replay can get the bridge into view. Require a visual lock
            # before continuing through the narrow part.
            remaining = move.seconds
            while remaining >= STEP_SECONDS / 2:
                if sample is not None:
                    _, view = sample
                    if view and not view.open_bank and abs(view.ahead) < 0.65:
                        return sample
                step = min(remaining, CONTROL_PERIOD)
                self.hold_move(step, move.forward, move.turn)
                remaining -= step
                sample = self.next_bridge_view()
        raise RuntimeError('Bridge edges did not come into view on the approach.')

    @contextmanager
    def sampled_camera(self):
        """Listen for camera frames while a driving segment needs feedback."""
        self.bridge_frame = None
        self.bridge_sample_stamp = None
        camera = self.create_subscription(
            Image, '/camera/image_raw', self.on_bridge_frame,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        try:
            yield
        finally:
            self.send_move(0.0, 0.0)
            self.destroy_subscription(camera)

    def cross_bridge(self, moves):
        """Use camera feedback on the bridge, then return control to the course route."""
        with self.sampled_camera():
            # The leading approach covers the dirt bend before the deck.
            stamp, view = self.acquire_bridge(moves[:12])
            self.get_logger().info('Bridge acquired. Camera steering active.')
            pid = BridgePID()
            start = self.sim_seconds()
            last_valid = stamp
            bank_start = None
            clear_frames = 0
            travel = 0.0
            bank_turn = 0.0
            bank_heading = None
            speed, turn = pid.steer(view, stamp)
            while self.sim_seconds() - start < BRIDGE_TIMEOUT:
                now = self.sim_seconds()
                sample = self.next_bridge_view()
                if sample is not None:
                    stamp, view = sample
                    if view and not view.open_bank and bank_start is None:
                        last_valid = stamp
                        speed, turn = pid.steer(view, stamp)
                    elif view and travel >= MIN_CROSSING_TRAVEL:
                        if bank_start is None:
                            bank_start = stamp
                        # Once on the apron, do not steer from partial water edges.
                        clear_frames = clear_frames + 1 if view.water_clear else 0
                        last_valid = stamp
                        target = 0.0
                        if view.bank_heading is not None:
                            if bank_heading is None:
                                bank_heading = view.bank_heading
                            else:
                                bank_heading += 0.25 * (view.bank_heading - bank_heading)
                            target = max(-0.28, min(0.28, 1.4 * (0.30 - bank_heading)))
                        bank_turn += max(-0.08, min(0.08, target - bank_turn))
                        speed, turn = BANK_APPROACH_SPEED, bank_turn
                        if clear_frames >= 3 and stamp - bank_start >= BANK_APPROACH_SECONDS:
                            self.get_logger().info('Far bank confirmed by camera.')
                            return
                    else:
                        clear_frames = 0
                        speed, turn = 0.0, 0.0
                if now - last_valid > BRIDGE_LOSS_TIMEOUT:
                    raise RuntimeError('Lost the bridge edges. The robot stopped.')
                if now - last_valid > MAX_FRAME_AGE:
                    speed, turn = 0.0, 0.0
                self.hold_move(CONTROL_PERIOD, speed, turn)
                travel += speed * (self.sim_seconds() - now)
            raise RuntimeError('The camera did not confirm a bridge exit in time.')

    def align_on_line(self, landmark, search_turn, *, tunnel=False):
        """Use the camera to approach and line up with a pink checkpoint."""
        with self.sampled_camera():
            start = self.sim_seconds()
            last_valid = None
            last_sample = None
            speed, turn = 0.0, search_turn
            recovery_turn = 0.0
            recovery_speed = 0.0
            aligned_frames = 0
            loss_timeout = 5.0 if tunnel else 2.0
            while self.sim_seconds() - start < 16.0:
                now = self.sim_seconds()
                sample = self.next_camera_frame()
                if sample is not None:
                    stamp, frame = sample
                    last_sample = stamp
                    view = observe_pink_line(frame, tunnel=tunnel)
                    if view is not None:
                        last_valid = stamp
                        speed, turn, aligned = approach_line(view, heading_only=not tunnel)
                        if tunnel and self.stop_at_tunnel and at_tunnel_checkpoint(view):
                            speed, turn, aligned = 0.0, 0.0, True
                        if tunnel and abs(view.heading) > 0.20:
                            recovery_turn = copysign(0.65, -view.heading)
                        else:
                            recovery_turn = 0.0
                        # At the dirt exit the stripe can clip out of the side of the
                        # frame as we turn perpendicular to it. Widen the view in
                        # reverse while the robot is still on the approach.
                        recovery_speed = 0.0 if tunnel else -0.12
                        aligned_frames = aligned_frames + 1 if aligned else 0
                        if aligned_frames >= 2:
                            self.get_logger().info(f'{landmark} confirmed by camera.')
                            return view
                    elif last_valid is not None:
                        speed, turn = recovery_speed, recovery_turn
                        aligned_frames = 0
                if last_valid is None:
                    if now - start > 3.4:
                        raise RuntimeError(f'{landmark} line did not come into view.')
                elif now - last_valid > loss_timeout:
                    raise RuntimeError(f'Lost sight of the {landmark.lower()} line.')
                elif now - last_sample > MAX_FRAME_AGE:
                    speed, turn = 0.0, recovery_turn
                elif tunnel and now - last_valid > MAX_FRAME_AGE:
                    speed, turn = 0.0, recovery_turn
                self.hold_move(CONTROL_PERIOD, speed, turn)
            raise RuntimeError(f'The robot did not align at the {landmark.lower()} in time.')

    def align_at_tunnel(self):
        """Reference the dirt exit line, cross the hill to its left, and find the tunnel."""
        self.hold_move(1.15, -0.22)
        self.hold_move(0.25, 0.0, -1.2)
        exit_line = self.align_on_line('Dirt exit', -0.45)
        # Leave the robot's origin about 12 cm west of the stripe before turning north.
        # The camera is 10 cm ahead of that origin.
        approach_distance = max(0.0, min(0.45, exit_line.forward + TUNNEL_STANDOFF - 0.02))
        if approach_distance >= 0.02:
            self.hold_move(approach_distance / 0.20, 0.20)
        self.hold_move(0.93, 0.0, 1.8)
        self.hold_move(6.65, 0.36)
        # Cross the crest on the left, then go around the south side of clue 7
        # to acquire the entrance from its open (east) side.
        self.hold_move(0.94, 0.0, -1.8)
        self.hold_move(2.27, 0.34)
        self.hold_move(0.95, 0.0, 1.8)
        self.hold_move(1.95, 0.32)
        self.hold_move(0.56, 0.0, 1.8)
        entrance = self.align_on_line('Tunnel entrance', 0.45, tunnel=True)
        return max(0.0, min(0.40, TUNNEL_STANDOFF + entrance.forward))

    def enter_tunnel(self, entrance_distance):
        """Drive toward halfway and confirm a close view of the tunnel arch."""
        travel = entrance_distance + TUNNEL_MIDPOINT_FROM_LINE
        duration = travel / TUNNEL_ENTRY_SPEED
        close_views = 0
        with self.sampled_camera():
            start = self.sim_seconds()
            while self.sim_seconds() - start < duration + 0.60:
                elapsed = self.sim_seconds() - start
                sample = self.next_camera_frame()
                if sample is not None and elapsed >= duration * 0.65:
                    image = cv2.resize(sample[1], (IMAGE_WIDTH, IMAGE_HEIGHT),
                                       interpolation=cv2.INTER_AREA)
                    _, brick_fraction = observe_tunnel(image)
                    if brick_fraction >= 0.28:
                        close_views += 1
                if elapsed >= duration and close_views >= 2:
                    break
                self.hold_move(CONTROL_PERIOD, TUNNEL_ENTRY_SPEED)
        if close_views < 2:
            raise RuntimeError('The camera did not confirm a close view of the tunnel.')
        self.get_logger().info('Camera confirmed a close approach to the tunnel.')
        self.hold_move(1.0)

    def respawn_at_mountain(self):
        """Place the stationary robot on the pink line using the respawn service."""
        self.hold_move(0.25)
        request = Pose(name=ROBOT_MODEL)
        request.position.x, request.position.y, request.position.z = MOUNTAIN_SPAWN
        request.orientation.z = 1.0
        ok, response = GazeboNode().request(
            f'{WORLD}/set_pose/blocking', request, Pose, Boolean, 5000,
        )
        if not ok or not response.data:
            raise RuntimeError('Gazebo did not confirm the pink-line respawn.')
        self.hold_move(0.55)
        self.get_logger().info('Respawned on the tunnel pink line, facing west.')

    def replay_moves(self, moves):
        """Run a section's timed driving and clue stops."""
        for move in moves:
            if move.traffic_stop is not None:
                self.wait_for_traffic(move.traffic_stop, move.seconds)
            elif move.board is not None:
                self.scan(move.board, move.seconds)
            else:
                self.hold_move(move.seconds, move.forward, move.turn)

    def climb_mountain(self):
        """Follow the tunnel opening and marked road using onboard camera frames."""
        self.respawn_at_mountain()
        with self.sampled_camera():
            self.follow_mountain_road()
        self.scan(8, FINAL_SCAN_SECONDS)

    def follow_mountain_road(self):
        """Use camera feedback on straight legs and timed left turns at the switchbacks."""
        deadline = self.sim_seconds() + MOUNTAIN_TIMEOUT
        for leg, (distance, turn_seconds) in enumerate(MOUNTAIN_LEGS, 1):
            self.follow_mountain_leg(distance, leg, deadline)
            if turn_seconds:
                self.get_logger().info(f'Turning at mountain switchback {leg}.')
                self.hold_move(turn_seconds, 0.23, 0.72)
                self.hold_move(0.15)

    def follow_mountain_leg(self, distance, leg, deadline):
        """Center the camera on the road and time the current straight drive."""
        last_frame = last_lane = last_motion = self.sim_seconds()
        travelled = 0.0
        previous_ground = None
        in_tunnel = leg == 1
        clear_views = 0
        board_views = 0
        speed, turn = 0.0, 0.0
        while self.sim_seconds() < deadline:
            now = self.sim_seconds()
            sample = self.next_camera_frame()
            if sample is not None:
                last_frame, frame = sample
                image = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT),
                                   interpolation=cv2.INTER_AREA)
                ground = image[105:155, 55:185]
                ground = cv2.GaussianBlur(cv2.cvtColor(ground, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                if (previous_ground is None or speed < 0.10
                        or cv2.mean(cv2.absdiff(ground, previous_ground))[0] > 1.8):
                    last_motion = last_frame
                previous_ground = ground
                if in_tunnel:
                    opening, brick = observe_tunnel(image)
                    if opening is not None:
                        speed, turn = 0.25, max(-1.0, min(1.0, -0.027 * opening))
                    elif brick < 0.15:
                        speed, turn = 0.21, 0.0
                    clear_views = clear_views + 1 if brick < 0.15 and travelled > 0.70 else 0
                    if clear_views >= 2:
                        in_tunnel = False
                        last_lane = now
                        self.get_logger().info('Tunnel exit visible. Following the road.')
                else:
                    board = observe_final_board(image) if leg == len(MOUNTAIN_LEGS) else None
                    if board is not None:
                        board_views = board_views + 1 if abs(board) < 8 else 0
                        if board_views >= 2:
                            return
                        speed, turn = 0.0, max(-1.0, min(1.0, -0.035 * board))
                        last_lane = now
                    else:
                        board_views = 0
                        lane = observe_road(image)
                        if lane is not None and travelled < distance:
                            last_lane = now
                            desired = max(-0.80, min(0.80, -0.024 * lane))
                            turn = 0.40 * turn + 0.60 * desired
                            speed = 0.28 - 0.06 * abs(turn)
                        elif travelled >= distance:
                            speed, turn = 0.0, 0.25
                        elif now - last_lane > 0.35:
                            speed, turn = 0.15, 0.0
            if travelled >= distance and leg < len(MOUNTAIN_LEGS):
                return
            if now - last_frame > MAX_FRAME_AGE:
                speed, turn = 0.0, 0.0
            if now - last_frame > 2.5:
                raise RuntimeError('No fresh camera frames during the mountain climb.')
            if not in_tunnel and now - last_lane > 2.5:
                raise RuntimeError('Lost sight of the marked mountain road or final clue.')
            if now - last_motion > 1.4:
                raise RuntimeError('The camera stopped showing progress on the mountain road.')
            self.hold_move(CONTROL_PERIOD, speed, turn)
            travelled += speed * (self.sim_seconds() - now)
        raise RuntimeError('The camera did not acquire clue 8 within the climb time.')

    def drive_course(self):
        """Replay the route until its mountain handoff."""
        for section, moves in COURSE_ROUTE:
            if section == TUNNEL_SECTION and self.stop_at_tunnel:
                self.get_logger().info('Stopping before the timed tunnel climb.')
                return
            self.get_logger().info(section)
            if section == WATER_CROSSING and self.bridge_vision:
                self.cross_bridge(moves)
            elif section == OPEN_GROUND_SECTION and self.bridge_vision:
                entrance_distance = self.align_at_tunnel()
                # Clue 7 is on the left as the robot faces the tunnel.
                self.hold_move(0.40, 0.0, 1.6)
                self.scan(7, 1.0)
                self.hold_move(0.40, 0.0, -1.6)
                if not self.stop_at_tunnel:
                    self.enter_tunnel(entrance_distance)
                    self.climb_mountain()
                    return
            else:
                self.replay_moves(moves)

    def enter_tunnel(self, entrance_distance):
        """Drive toward halfway and confirm a close view of the tunnel arch."""
        travel = entrance_distance + TUNNEL_MIDPOINT_FROM_LINE
        duration = travel / TUNNEL_ENTRY_SPEED
        close_views = 0
        with self.sampled_camera():
            start = self.sim_seconds()
            while self.sim_seconds() - start < duration + 0.60:
                elapsed = self.sim_seconds() - start
                sample = self.next_camera_frame()
                if sample is not None and elapsed >= duration * 0.65:
                    image = cv2.resize(sample[1], (IMAGE_WIDTH, IMAGE_HEIGHT),
                                       interpolation=cv2.INTER_AREA)
                    if tunnel_brick_fraction(image) >= 0.28:
                        close_views += 1
                if elapsed >= duration and close_views >= 2:
                    break
                self.hold_move(CONTROL_PERIOD, TUNNEL_ENTRY_SPEED)
        if close_views < 2:
            raise RuntimeError('The camera did not confirm a close view of the tunnel.')
        self.get_logger().info('Camera confirmed a close approach to the tunnel.')
        self.hold_move(1.0)

    def respawn_at_mountain(self):
        """Place the stationary robot on the pink line using the respawn service."""
        self.hold_move(0.25)
        request = Pose(name=ROBOT_MODEL)
        request.position.x, request.position.y, request.position.z = MOUNTAIN_SPAWN
        request.orientation.z = 1.0
        ok, response = GazeboNode().request(
            f'{WORLD}/set_pose/blocking', request, Pose, Boolean, 5000,
        )
        if not ok or not response.data:
            raise RuntimeError('Gazebo did not confirm the pink-line respawn.')
        self.hold_move(0.55)
        self.get_logger().info('Respawned on the tunnel pink line, facing west.')

    def replay_moves(self, moves):
        """Run a section's timed driving and clue stops."""
        for move in moves:
            if move.traffic_stop is not None:
                self.wait_for_traffic(move.traffic_stop, move.seconds)
            elif move.board is not None:
                self.scan(move.board, move.seconds)
            else:
                self.hold_move(move.seconds, move.forward, move.turn)

    def climb_mountain(self):
        """Replay the climb from the pink line and park facing the final board."""
        self.respawn_at_mountain()
        self.get_logger().info('Driving the mountain route from the pink line.')
        move_end = self.sim_seconds()
        for seconds, speed, turn in MOUNTAIN_MOVES:
            move_end += seconds
            remaining = move_end - self.sim_seconds()
            if remaining >= STEP_SECONDS / 2:
                self.hold_move(remaining, speed, turn)
        with self.sampled_camera():
            self.frame_final_board()
        self.scan(8, FINAL_SCAN_SECONDS)

    def frame_final_board(self):
        """Center the final sign from a stationary position on the summit."""
        self.hold_move(0.25)
        start = last_frame = self.sim_seconds()
        turn = 0.0
        centered = 0
        while self.sim_seconds() - start < FINAL_BOARD_TIMEOUT:
            sample = self.next_camera_frame()
            if sample is not None:
                last_frame, frame = sample
                image = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT),
                                   interpolation=cv2.INTER_AREA)
                board = observe_final_board(image)
                if board is not None:
                    centered = centered + 1 if abs(board) < 8 else 0
                    if centered >= 2:
                        return
                    turn = max(-0.65, min(0.65, -0.035 * board))
                else:
                    centered = 0
                    turn = 0.0
            if self.sim_seconds() - last_frame > MAX_FRAME_AGE:
                turn = 0.0
            self.hold_move(CONTROL_PERIOD, turn=turn)
        raise RuntimeError('The camera could not confirm clue 8 at the end of the climb.')

    def drive_course(self):
        """Replay the route until its mountain handoff."""
        for section, moves in COURSE_ROUTE:
            if section == TUNNEL_SECTION and self.stop_at_tunnel:
                self.get_logger().info('Stopping before the timed tunnel climb.')
                return
            self.get_logger().info(section)
            if section == WATER_CROSSING and self.bridge_vision:
                self.cross_bridge(moves)
            elif section == OPEN_GROUND_SECTION and self.bridge_vision:
                entrance_distance = self.align_at_tunnel()
                # Clue 7 is on the left as the robot faces the tunnel.
                self.hold_move(0.40, 0.0, 1.6)
                self.scan(7, 1.0)
                self.hold_move(0.40, 0.0, -1.6)
                if not self.stop_at_tunnel:
                    self.enter_tunnel(entrance_distance)
                    self.climb_mountain()
                    return
            else:
                self.replay_moves(moves)

    def drive(self):
        """Run the course, then stop the robot and the competition timer."""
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
                self.scoring_active = True
                started = True
            self.hold_move(0.20)
            if self.mountain_only:
                self.climb_mountain()
            else:
                self.drive_course()
            self.hold_move(0.25)
            self.get_logger().info('Course drive finished.')
        finally:
            try:
                self.send_move(0.0, 0.0)
                self.scoring_active = False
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
