#!/usr/bin/env python3
"""Dual-signal ROI masking + Option A gates (Crosswalk & Foreground T-Junction)."""

from dataclasses import dataclass
import glob
import os
import cv2
import numpy as np


# Calibrated Crosswalk ROIs (verified working in live runs)
CROSSWALK_ROI = (185, 330, 655, 436)
CROSSWALK_LANE_ROI = (265, 345, 625, 428)

# Foreground T-Junction cross-road band (y >= 290 excludes the distant back-stretch of the loop)
TJUNCTION_BAND_ROI = (280, 335, 650, 455)


def load_sequence(seq_dir: str) -> list[np.ndarray]:
    paths = sorted(glob.glob(os.path.join(seq_dir, "frame_*.png")))
    if len(paths) < 2:
        raise RuntimeError(f"Expected >= 2 frames in {seq_dir}, found {len(paths)}")
    frames = [cv2.imread(p) for p in paths]
    return [f for f in frames if f is not None]


@dataclass
class GateStatus:
    clear: bool
    state: str
    detail: str
    overlay: np.ndarray


class CrosswalkGate:
    """Wait for pedestrian motion, then hold for ~0.33 s (5 frames at 15 Hz) of stillness before Go."""

    def __init__(
        self,
        full_roi: tuple[int, int, int, int] = CROSSWALK_ROI,
        lane_roi: tuple[int, int, int, int] = CROSSWALK_LANE_ROI,
        motion_diff_thresh: int = 22,
        active_motion_thresh: int = 380,
        quiet_motion_thresh: int = 240,
        max_lane_anomaly_px: int = 260,
        required_clear_frames: int = 5,
        timeout_sec: float = 10.0,
    ):
        self.full_roi = full_roi
        self.lane_roi = lane_roi
        self.motion_diff_thresh = motion_diff_thresh
        self.active_motion_thresh = active_motion_thresh
        self.quiet_motion_thresh = quiet_motion_thresh
        self.max_lane_anomaly_px = max_lane_anomaly_px
        self.required_clear_frames = required_clear_frames
        self.timeout_sec = timeout_sec
        self.reset()

    def reset(self) -> None:
        self.prev_gray: np.ndarray | None = None
        self.state = "WAITING_FOR_PED"
        self.active_streak = 0
        self.clear_streak = 0
        self.start_time: float | None = None
        self.peak_motion = 0

    def _count_lane_anomaly_px(self, frame_bgr: np.ndarray) -> int:
        x1, y1, x2, y2 = self.lane_roi
        hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        h, s, _ = cv2.split(hsv)

        is_road_or_stripe = s < 55
        is_green_grass = (h >= 30) & (h <= 95) & (s >= 40)
        is_red_line = ((h <= 14) | (h >= 166)) & (s >= 70)
        is_anomaly = ~(is_road_or_stripe | is_green_grass | is_red_line)
        return int(np.count_nonzero(is_anomaly))

    def update(self, frame_bgr: np.ndarray, now_sec: float) -> GateStatus:
        if self.start_time is None:
            self.start_time = now_sec
        elapsed = now_sec - self.start_time

        x1, y1, x2, y2 = self.full_roi
        gray = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        if self.prev_gray is None:
            self.prev_gray = gray_blur
            motion_px = 0
        else:
            diff = cv2.absdiff(gray_blur, self.prev_gray)
            motion_px = int(np.count_nonzero(diff > self.motion_diff_thresh))
            self.prev_gray = gray_blur

        if elapsed > 0.25:
            self.peak_motion = max(self.peak_motion, motion_px)

        anomaly_px = self._count_lane_anomaly_px(frame_bgr)
        ped_present = (motion_px >= self.active_motion_thresh) or (anomaly_px > self.max_lane_anomaly_px)
        is_quiet = (motion_px <= self.quiet_motion_thresh) and (anomaly_px <= self.max_lane_anomaly_px)

        if self.state == "WAITING_FOR_PED":
            if elapsed > 0.25 and ped_present:
                self.active_streak += 1
                if self.active_streak >= 2:
                    self.state = "PED_CROSSING"
                    self.clear_streak = 0
            else:
                self.active_streak = 0
        elif self.state == "PED_CROSSING":
            if is_quiet:
                self.clear_streak += 1
                if self.clear_streak >= self.required_clear_frames:
                    self.state = "CLEAR"
            else:
                self.clear_streak = 0

        if not self.state.endswith("CLEAR") and elapsed >= self.timeout_sec and is_quiet:
            self.state = "TIMEOUT_CLEAR"

        vis = frame_bgr.copy()
        color = (0, 255, 0) if self.state.endswith("CLEAR") else (0, 165, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        lx1, ly1, lx2, ly2 = self.lane_roi
        cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (255, 255, 0), 1)
        detail = (
            f"CW[{self.state}] M={motion_px} (pk={self.peak_motion}) "
            f"P={anomaly_px} s={self.clear_streak}/{self.required_clear_frames} t={elapsed:.1f}s"
        )
        cv2.putText(vis, detail, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        return GateStatus(
            clear=self.state.endswith("CLEAR"),
            state=self.state,
            detail=detail,
            overlay=vis,
        )


class TJunctionPassGate:
    """Foreground T-Junction Gate: wait for foreground truck pass (M >= 3500), then ~0.40 s stillness."""

    def __init__(
        self,
        band_roi: tuple[int, int, int, int] = TJUNCTION_BAND_ROI,
        motion_diff_thresh: int = 20,
        entry_motion_thresh: int = 1500,
        clear_motion_thresh: int = 160,
        required_clear_frames: int = 8,
        timeout_sec: float = 18.0,
        save_debug_frames: bool = True,
    ):
        self.band_roi = band_roi
        self.motion_diff_thresh = motion_diff_thresh
        self.entry_motion_thresh = entry_motion_thresh
        self.clear_motion_thresh = clear_motion_thresh
        self.required_clear_frames = required_clear_frames
        self.timeout_sec = timeout_sec
        self.save_debug_frames = save_debug_frames
        self.reset()

    def reset(self) -> None:
        self.prev_gray: np.ndarray | None = None
        self.state = "WAITING_FOR_VEHICLE"
        self.entry_streak = 0
        self.clear_streak = 0
        self.start_time: float | None = None
        self.peak_motion = 0
        self.saved_armed = False
        self.saved_exit = False

    def update(self, frame_bgr: np.ndarray, now_sec: float) -> GateStatus:
        if self.start_time is None:
            self.start_time = now_sec
        elapsed = now_sec - self.start_time

        x1, y1, x2, y2 = self.band_roi
        gray = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        if self.prev_gray is None:
            self.prev_gray = gray_blur
            motion_px = 0
        else:
            diff = cv2.absdiff(gray_blur, self.prev_gray)
            motion_px = int(np.count_nonzero(diff > self.motion_diff_thresh))
            self.prev_gray = gray_blur

        # Ignore initial 0.45 s camera pitch settle after stopping
        if elapsed > 0.45:
            self.peak_motion = max(self.peak_motion, motion_px)

        if self.state == "WAITING_FOR_VEHICLE":
            if elapsed > 0.45 and motion_px >= self.entry_motion_thresh:
                self.entry_streak += 1
                if self.entry_streak >= 2:
                    self.state = "VEHICLE_PASSING"
                    self.clear_streak = 0
            else:
                self.entry_streak = 0
        elif self.state == "VEHICLE_PASSING":
            if motion_px < self.clear_motion_thresh:
                self.clear_streak += 1
                if self.clear_streak >= self.required_clear_frames:
                    self.state = "CLEAR"
            else:
                self.clear_streak = 0

        if not self.state.endswith("CLEAR") and elapsed >= self.timeout_sec and motion_px < self.clear_motion_thresh:
            self.state = "TIMEOUT_CLEAR"

        vis = frame_bgr.copy()
        is_active = motion_px >= self.clear_motion_thresh
        box_color = (0, 0, 255) if is_active else ((0, 255, 0) if self.state.endswith("CLEAR") else (0, 165, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        detail = (
            f"TJ[{self.state}] M={motion_px} (pk={self.peak_motion}) "
            f"s={self.clear_streak}/{self.required_clear_frames} t={elapsed:.1f}s"
        )
        cv2.putText(vis, detail, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_color, 2)

        if self.save_debug_frames:
            dbg_dir = os.path.expanduser("~/obstacle_debug")
            os.makedirs(dbg_dir, exist_ok=True)
            if not self.saved_armed and elapsed >= 0.45:
                self.saved_armed = True
                cv2.imwrite(os.path.join(dbg_dir, "live_tj_armed.jpg"), vis)
            if self.state.endswith("CLEAR") and not self.saved_exit:
                self.saved_exit = True
                cv2.imwrite(os.path.join(dbg_dir, "live_tj_exit.jpg"), vis)

        return GateStatus(
            clear=self.state.endswith("CLEAR"),
            state=self.state,
            detail=detail,
            overlay=vis,
        )


def replay_gate(gate, frames: list[np.ndarray], label: str, start_offsets: list[int], out_dir: str) -> None:
    print(f"\n=== REPLAYING {label.upper()} (Option A Gate) ===")
    for start_idx in start_offsets:
        if start_idx >= len(frames):
            continue
        gate.reset()
        triggered_idx = None
        last_status = None
        for idx in range(start_idx, len(frames)):
            sim_t = (idx - start_idx) * 0.15
            status = gate.update(frames[idx], sim_t)
            last_status = status
            if status.clear and triggered_idx is None:
                triggered_idx = idx
                out_path = os.path.join(out_dir, f"{label}_start{start_idx:03d}_go_f{idx:03d}.png")
                cv2.imwrite(out_path, status.overlay)
                print(f"  Arrival at f={start_idx:03d} -> GO triggered at f={idx:03d} ({status.detail})")
                break
        if triggered_idx is None and last_status is not None:
            print(f"  Arrival at f={start_idx:03d} -> Did not clear before end of clip ({last_status.detail})")
