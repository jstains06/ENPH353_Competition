"""Locate the course's pink checkpoints with the forward camera."""

from dataclasses import dataclass
from math import atan2, hypot

import cv2
import numpy as np

from .bridge_drive import IMAGE_HEIGHT, IMAGE_WIDTH


# The stock camera has a 90 degree horizontal FOV and sits 9.4 cm above flat ground.
FOCAL_LENGTH = IMAGE_WIDTH / 2
CAMERA_HEIGHT = 0.094
TUNNEL_STANDOFF = 0.34


@dataclass(frozen=True)
class LineView:
    """Goal position and perpendicular heading in camera coordinates."""

    lateral: float
    forward: float
    heading: float


def observe_pink_line(frame, *, tunnel=False):
    """Project a pink line onto the ground, checking for the arch at the tunnel."""
    image = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(image)
    if tunnel:
        brick = (cv2.subtract(red, green) > 24) & (cv2.subtract(green, blue) > 6) & (red > 85)
        if np.count_nonzero(brick[20:113]) < 100:
            return None

    pink = (red > 115) & (blue > 100) & (cv2.subtract(red, green) > 67)
    pink &= cv2.subtract(blue, green) > 55
    pink[:IMAGE_HEIGHT // 2 + 4] = False
    row, col = np.nonzero(pink)
    if len(col) < 8 or np.ptp(col) < 6:
        return None

    forward = FOCAL_LENGTH * CAMERA_HEIGHT / (row - IMAGE_HEIGHT / 2)
    lateral = (col - IMAGE_WIDTH / 2) * forward / FOCAL_LENGTH
    points = np.column_stack((lateral, forward)).astype(np.float32)
    right, ahead, center_x, center_z = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    direction_x, direction_z = ahead, -right
    if direction_x * center_x + direction_z * center_z < 0:
        direction_x, direction_z = -direction_x, -direction_z
    return LineView(
        float(center_x - TUNNEL_STANDOFF * direction_x),
        float(center_z - TUNNEL_STANDOFF * direction_z),
        atan2(direction_x, direction_z),
    )


def approach_line(view, *, heading_only=False):
    """Approach on the near side of the line and turn perpendicular to it."""
    # An oblique camera may see the goal beside or behind it as the axle arrives.
    # Finish the turn before seeking any remaining lateral correction.
    near_line = view.forward < 0.11 and abs(view.lateral) < 0.24
    if heading_only or near_line:
        if abs(view.heading) >= 0.08:
            return 0.0, float(np.clip(-1.6 * view.heading, -0.8, 0.8)), False
        if heading_only or abs(view.lateral) < 0.10:
            return 0.0, 0.0, True
    # The camera is 15 cm ahead of the drive axle.
    angle = atan2(view.lateral, view.forward + 0.15)
    heading_weight = max(0.0, 1.9 * (0.58 - hypot(view.lateral, view.forward)))
    turn = float(np.clip(-2.5 * angle - heading_weight * view.heading, -1.1, 1.1))
    speed = min(0.28, max(0.10, 0.85 * view.forward)) if abs(angle) < 0.65 else 0.0
    speed *= 1.0 - 0.35 * min(1.0, abs(turn))
    return speed, turn, False


def at_tunnel_checkpoint(view):
    """Allow a practice stop near the entrance without exact climb alignment."""
    return (
        -0.30 < view.forward < 0.15
        and abs(view.lateral) < 0.19
        and abs(view.heading) < 0.50
    )
