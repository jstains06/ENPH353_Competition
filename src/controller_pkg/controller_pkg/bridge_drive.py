"""Camera measurements and PD steering for the water crossing."""

from dataclasses import dataclass
from functools import lru_cache
from math import copysign

import cv2
import numpy as np


IMAGE_WIDTH = 240
IMAGE_HEIGHT = 160
FRAME_STRIDE = 3
CAMERA_RATE = 15.0
CONTROL_PERIOD = 0.05
MAX_FRAME_AGE = 0.38


@dataclass(frozen=True)
class BridgeView:
    """Normalized offsets of the deck center from the camera's optical axis."""

    lateral: float
    ahead: float
    open_bank: bool
    water_clear: bool = False
    apron: bool = False
    bank_heading: float | None = None


def _edge_centers(deck, water):
    """Find the deck at several distances using the water along its edges."""
    centers = []
    for row in range(91, 131, 3):
        nominal_width = 4.6 * (row - 80)
        changes = np.flatnonzero(np.diff(np.r_[False, deck[row], False]))
        for left, right in changes.reshape(-1, 2):
            if right - left < max(12, 0.3 * nominal_width):
                continue
            left_water = water[row - 2:row + 3, max(0, left - 32):left]
            right_water = water[row - 2:row + 3, right:right + 32]
            wet_left = np.count_nonzero(left_water) >= 27
            wet_right = np.count_nonzero(right_water) >= 27
            if wet_left and wet_right and right - left <= 1.65 * nominal_width:
                center = (left + right) / 2
            elif wet_right and not wet_left and right < 222:
                center = right - nominal_width / 2
            elif wet_left and not wet_right and left > 18:
                center = left + nominal_width / 2
            else:
                continue
            centers.append(center)
            break
    return centers


@lru_cache(maxsize=1)
def _bank_line_grid():
    """Precompute candidate dirt borders on a flat ground projection."""
    x = np.arange(-0.60, 0.601, 0.005, dtype=np.float32)
    z = np.arange(0.24, 0.721, 0.03, dtype=np.float32)
    ground_x, ground_z = np.meshgrid(x, z)
    map_x = IMAGE_WIDTH / 2 * (1 + ground_x / ground_z)
    map_y = IMAGE_HEIGHT / 2 + (IMAGE_WIDTH / 2 * 0.094) / ground_z
    center, angle, width = np.meshgrid(
        np.arange(-0.34, 0.341, 0.02), np.arange(-0.7, 0.71, 0.10),
        (0.33, 0.37, 0.41, 0.45), indexing='ij',
    )
    line = center[..., None] + angle[..., None] * (z - 0.34)
    indices = np.rint((line[..., None] + width[..., None, None] * [-0.5, 0.5] - x[0])
                      / 0.005).astype(np.intp)
    valid = (indices >= 0) & (indices < len(x))
    indices = np.clip(indices, 0, len(x) - 1)
    penalty = 1.4 * abs(center) + 0.6 * abs(angle)
    return map_x, map_y, indices, valid, penalty, angle


def _bank_heading(blue):
    """Estimate the orientation of the faded painted borders on the far bank."""
    map_x, map_y, columns, valid, penalty, angle = _bank_line_grid()
    ground = cv2.remap(blue, map_x, map_y, cv2.INTER_LINEAR)
    narrow = cv2.GaussianBlur(ground, (5, 3), 0).astype(np.int16)
    contrast = narrow - cv2.blur(ground, (21, 3))
    rows = np.arange(ground.shape[0])[:, None]
    support = (contrast[rows, columns] * valid).mean(axis=-2)
    best = np.unravel_index((support.sum(axis=-1) - penalty).argmax(), angle.shape)
    if max(support[best]) >= 8:
        return float(angle[best])
    return None


def observe_bridge(frame):
    """Measure the deck center and detect open ground on the far bank."""
    image = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(image)
    deck = (cv2.subtract(green, blue) > 13) & (cv2.subtract(red, blue) > 9) & (green > 74)
    water = (cv2.subtract(blue, green) > 15) & (cv2.subtract(blue, red) > 9) & (green > 62)
    deck = cv2.morphologyEx(deck.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    ground_coverage = np.mean(deck[101:138, 42:198])
    center_water = np.mean(water[90:138, 42:198])
    water_clear = bool(np.mean(water[94:147]) < 0.012)
    if ground_coverage > 0.94 and center_water < 0.02:
        heading = _bank_heading(blue) if water_clear else None
        return BridgeView(0.0, 0.0, True, water_clear, bank_heading=heading)
    centers = _edge_centers(deck, water)
    if len(centers) >= 3:
        # Use the closest valid spans for position and farther spans to anticipate the bend.
        half_width = IMAGE_WIDTH / 2
        lateral = np.median(centers[-3:]) / half_width - 1
        ahead = np.median(centers[:3]) / half_width - 1
        if abs(lateral) < 1.0 and abs(ahead) < 1.0:
            return BridgeView(float(lateral), float(ahead), False)
    # The rim can disappear into the bank or the tree's shadow. Check the
    # forward strip of deck separately from the water visible beside it.
    apron = image[103:139, 80:160]
    apron_blue, apron_green, apron_red = cv2.split(apron)
    apron_grass = (cv2.subtract(apron_green, apron_blue) > 7)
    apron_grass &= (cv2.subtract(apron_red, apron_blue) > 6) & (apron_green > 48)
    if np.mean(apron_grass) > 0.92 and np.mean(water[94:137, 76:164]) < 0.04:
        heading = _bank_heading(blue) if water_clear else None
        return BridgeView(0.0, 0.0, True, water_clear, apron=True, bank_heading=heading)
    return None


class BridgePID:
    """Steer from live deck offsets with a bounded integral correction."""

    def __init__(self):
        self.previous_stamp = None
        self.previous_error = 0.0
        self.rate = 0.0
        self.integral = 0.0

    def steer(self, view, stamp):
        """Return linear and angular velocity from one camera measurement."""
        # Leave extra room on the inside of the sharp left bend.
        error = 0.68 * view.lateral + 0.32 * view.ahead + 0.19
        if self.previous_stamp is not None:
            dt = stamp - self.previous_stamp
            if 0 < dt <= 2 * MAX_FRAME_AGE:
                rate = (error - self.previous_error) / dt
                self.rate = 0.55 * self.rate + 0.45 * rate
                if dt > MAX_FRAME_AGE:
                    self.integral = 0.0
                elif abs(error) < 0.22:
                    self.integral = max(-0.20, min(0.20, self.integral + error * dt))
                else:
                    self.integral *= 0.85
            else:
                self.rate = 0.0
                self.integral = 0.0
        self.previous_stamp = stamp
        self.previous_error = error

        steer = -(3.6 * error + 0.10 * self.rate + 0.25 * self.integral)
        turn = copysign(min(abs(steer), 1.65), steer)
        speed = max(0.10, 0.23 - 0.14 * abs(turn))
        return speed, turn
