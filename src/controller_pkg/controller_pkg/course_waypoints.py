"""Course centerline in Gazebo world coordinates (meters)."""

from bisect import bisect_right
import math


WAYPOINT_SECTIONS = (
    ('Spawn and first right-left bends', (
        (-5.500, -2.500),
        (-5.500, -1.660),
        (-5.250, -1.390),
        (-4.690, -1.390),
        (-4.510, -1.200),
    )),
    ('Crosswalk and left-right bends', (
        (-4.510, 0.280),
        (-4.690, 0.460),
        (-5.240, 0.460),
        (-5.500, 0.730),
    )),
    ('Upper paved bend past clue 2', (
        (-5.500, 2.120),
        (-5.300, 2.300),
        (-4.710, 2.300),
        (-4.500, 2.120),
        (-4.500, 1.590),
        (-4.250, 1.380),
    )),
    ('Past clue 3 and around the upper truck loop', (
        (-3.750, 1.380),
        (-3.500, 1.610),
        (-3.500, 2.110),
        (-3.310, 2.310),
        (-1.730, 2.310),
        (-1.500, 2.100),
        (-1.500, 1.610),
        (-1.260, 1.380),
        (-0.720, 1.380),
        (-0.500, 1.170),
    )),
    ('Past clue 4 and onto the dirt', (
        (-0.500, -0.170),
        (-0.720, -0.430),
        (-2.250, -0.450),
        (-2.500, -0.700),
    )),
    ('Dirt hairpin past clue 5', (
        (-2.500, -2.110),
        (-2.290, -2.310),
        (-0.550, -2.310),
        (-0.320, -2.100),
        (-0.320, -1.600),
        (-0.130, -1.390),
        (0.270, -1.390),
    )),
    ('Water crossing and clue 6', (
        (0.490, -1.460),
        (0.690, -1.570),
        (0.870, -1.675),
        (1.030, -1.780),
        (1.190, -1.880),
        (1.350, -1.870),
        (1.670, -1.780),
        (2.140, -1.600),
        (2.660, -1.430),
        (3.180, -1.390),
        (3.500, -1.170),
        (3.500, -0.730),
        (3.730, -0.530),
    )),
    ('Open ground to the hill entrance', (
        (3.830, -0.320),
        (3.820, 1.240),
        (4.040, 1.510),
        (4.200, 1.720),
        (4.200, 2.100),
        (3.910, 2.300),
        (3.590, 2.300),
    )),
    ('Tunnel and first hill ramp', (
        (0.730, 2.300),
        (0.500, 2.100),
        (0.500, -0.200),
        (0.730, -0.430),
    )),
    ('Upper switchbacks to clue 8', (
        (2.260, -0.430),
        (2.500, -0.180),
        (2.500, 1.170),
        (2.300, 1.380),
        (1.620, 1.380),
        (1.430, 1.170),
        (1.430, 0.470),
        (1.230, 0.290),
        (1.030, 0.290),
        (0.840, 0.490),
        (0.900, 0.850),
    )),
)

# Stop on the face side of each board. Sight targets cover the spawn ranges in
# my_robot.launch.py, in order of encounter. Coordinates are in world meters.
CLUE_VIEWS = (
    ((-5.50, -2.07), ((-5.81, -1.64),)),
    ((-5.50, 0.91), ((-5.16, 1.11), (-5.16, 1.355), (-5.16, 1.60))),
    ((-4.42, 1.52), ((-4.00, 1.67),)),
    ((-0.50, 0.90), ((-0.83, 0.63), (-0.83, 0.315), (-0.83, 0.00))),
    ((-0.94, -2.31), ((-0.83, -1.84), (-0.83, -1.64), (-0.83, -1.44))),
    ((2.68, -1.43), ((3.00, -1.71), (3.205, -1.71), (3.41, -1.71))),
    ((4.20, 2.00), ((3.80, 2.01),)),
    ((1.43, 1.13), ((0.90, 1.20),)),
)

CAUTIOUS_SECTIONS = {
    'Water crossing and clue 6',
    'Tunnel and first hill ramp',
    'Upper switchbacks to clue 8',
}


class CourseFollower:
    """Select a nearby point ahead on the course and steer toward it."""

    def __init__(self):
        points = [(name, x, y) for name, section in WAYPOINT_SECTIONS for x, y in section]
        self.segments = []
        self.distances = [0.0]
        for (_, x, y), (name, end_x, end_y) in zip(points, points[1:]):
            dx, dy = end_x - x, end_y - y
            length = math.hypot(dx, dy)
            self.segments.append((name, x, y, dx, dy, length, math.atan2(dy, dx)))
            self.distances.append(self.distances[-1] + length)
        self.progress = 0.0

    def segment_at(self, distance):
        """Return the segment containing the given distance along the course."""
        return min(bisect_right(self.distances, distance) - 1, len(self.segments) - 1)

    def project(self, x, y, index):
        """Return the distance from the robot to a segment and where it projects."""
        _, start_x, start_y, dx, dy, length, _ = self.segments[index]
        offset_x, offset_y = x - start_x, y - start_y
        fraction = (offset_x * dx + offset_y * dy) / length ** 2
        fraction = max(0.0, min(1.0, fraction))
        error = math.hypot(offset_x - fraction * dx, offset_y - fraction * dy)
        return error, index, self.distances[index] + fraction * length

    def distance_at(self, x, y):
        """Project a viewing position onto the course before starting the drive."""
        return min(self.project(x, y, i) for i in range(len(self.segments)))[2]

    def heading_ahead(self):
        """Return the course heading for leaving a viewing stop."""
        return self.segments[self.segment_at(self.progress + 0.07)][-1]

    def next_move(self, x, y, yaw, stop_at):
        """Return a section and a timed Twist command, or None at the finish."""
        index = self.segment_at(self.progress)
        nearby = range(max(0, index - 1), min(len(self.segments), index + 4))
        error_to_path, nearest, projected = min(self.project(x, y, i) for i in nearby)
        if error_to_path > 0.65:
            raise RuntimeError(f'The robot left the course near ({x:.2f}, {y:.2f}).')
        self.progress = max(self.progress, projected)
        remaining = min(stop_at, self.distances[-1]) - self.progress
        if remaining < 0.025:
            return None

        target_distance = self.progress + min(0.20, remaining)
        target_index = self.segment_at(target_distance)
        _, start_x, start_y, dx, dy, length, _ = self.segments[target_index]
        fraction = (target_distance - self.distances[target_index]) / length
        target_x = start_x + fraction * dx - x
        target_y = start_y + fraction * dy - y
        heading_error = math.remainder(math.atan2(target_y, target_x) - yaw, math.tau)

        name, *_, heading = self.segments[nearest]
        future_heading = self.segments[self.segment_at(self.progress + 0.29)][-1]
        curvature = abs(math.remainder(future_heading - heading, math.tau))
        forward = 0.8 if abs(heading_error) < 0.36 else 0.50
        if remaining > 0.5 and name not in CAUTIOUS_SECTIONS and curvature < 0.10:
            if abs(heading_error) < 0.12:
                forward = 1.15
        if remaining < 0.35:
            forward = min(forward, 0.42)
        turn = 2 * 0.39 * forward * math.sin(heading_error) / max(
            0.11, math.hypot(target_x, target_y),
        )
        turn = max(-1.5, min(1.5, turn))
        if abs(heading_error) > 0.9:
            forward, turn = 0.15, math.copysign(1.25, heading_error)
        seconds = 0.55 if abs(turn) < 0.2 and curvature < 0.1 and remaining > 0.45 else 0.23
        if remaining < 0.10:
            seconds = 0.12
        return name, seconds, forward, round(turn, 3)
