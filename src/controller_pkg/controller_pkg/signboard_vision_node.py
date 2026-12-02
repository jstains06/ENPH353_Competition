#!/usr/bin/env python3
import glob
import os
import sys
import time
from typing import Optional

# Ensure ~/tflite_venv site-packages (ai_edge_litert, numpy<2) are importable under `ros2 run`
for venv_sp in sorted(glob.glob(os.path.expanduser("~/tflite_venv/lib/python*/site-packages"))):
    if venv_sp not in sys.path:
        sys.path.insert(0, venv_sp)

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

from controller_pkg.clue_tracker import (
    CLUE_KEYWORDS,
    ClueTracker,
    SubmissionQueue,
    decode_softmax_row,
    match_clue_header,
    sanitize_clue_value,
)
from controller_pkg.detect_and_warp import detect_and_warp_frame
from controller_pkg.eval_char_cnn import CharCNNClassifier
from controller_pkg.obstacle_detector import CrosswalkGate, GateStatus, TJunctionPassGate
from controller_pkg.segment_chars import segment_board_characters


def resolve_default_model_path() -> str:
    """Locate char_cnn_36cls.tflite in the installed package share dir, with ~/models fallback."""
    try:
        share_dir = get_package_share_directory("controller_pkg")
        pkg_model = os.path.join(share_dir, "models", "char_cnn_36cls.tflite")
        if os.path.isfile(pkg_model):
            return pkg_model
    except Exception:
        pass
    return os.path.expanduser("~/models/char_cnn_36cls.tflite")


class SignboardVisionNode(Node):
    """Live ROS2 signboard detection, character CNN inference, obstacle gates, and /score_tracker node."""

    def __init__(self) -> None:
        super().__init__("signboard_vision_node")

        self.declare_parameter("team_id", "Team6ix")
        self.declare_parameter("password", "multi21")
        self.declare_parameter("model_path", resolve_default_model_path())
        self.declare_parameter("manage_timer", True)
        self.declare_parameter("submission_topic", "/score_tracker")
        self.declare_parameter("max_sim_sec", 236.0)
        self.declare_parameter("debug_rate_hz", 8.0)

        team_id = str(self.get_parameter("team_id").value)
        password = str(self.get_parameter("password").value)
        model_path = str(self.get_parameter("model_path").value)
        self.manage_timer = bool(self.get_parameter("manage_timer").value)
        submission_topic = str(self.get_parameter("submission_topic").value)
        self.max_sim_sec = float(self.get_parameter("max_sim_sec").value)
        debug_rate_hz = float(self.get_parameter("debug_rate_hz").value)
        self.min_debug_period = (1.0 / debug_rate_hz) if debug_rate_hz > 0.0 else 0.125

        # Load 79,484-parameter TFLite classifier and warm up once
        self.classifier = CharCNNClassifier(model_path=model_path)
        self.classifier.predict_batch([np.zeros((32, 32), dtype=np.uint8)])

        # Temporal consensus tracker & rate-limited outbound queue
        startup_delay = 1.05 if self.manage_timer else 1.40
        self.tracker = ClueTracker()
        self.sub_queue = SubmissionQueue(
            team_id=team_id,
            password=password,
            startup_delay_sec=startup_delay,
            cooldown_sec=0.18,
        )

        # On-demand obstacle clearance gates (active only when /nav/obstacle_mode != "none")
        self.crosswalk_gate = CrosswalkGate()
        self.tjunction_gate = TJunctionPassGate()
        self.obstacle_mode: str = "none"
        self.obstacle_clear_logged: bool = False
        self.last_obstacle_state: str = ''

        self.bridge = CvBridge()
        self.sim_time_sec: float = 0.0
        self.stop_sent: bool = False
        self.last_debug_wall: float = 0.0
        self.last_latency_ms: float = 0.0
        self.frame_count: int = 0

<<<<<<< Updated upstream
        # Publishers
        self.score_pub = self.create_publisher(String, "/score_tracker", 10)
=======
        # Publishers: competition score tracker, partner slow-down handshake, and debug view
        self.score_pub = self.create_publisher(String, submission_topic, 10)
>>>>>>> Stashed changes
        self.board_in_view_pub = self.create_publisher(Bool, "/vision/board_in_view", 10)
        self.obstacle_clear_pub = self.create_publisher(Bool, "/vision/obstacle_clear", 10)
        self.debug_img_pub = self.create_publisher(Image, "/vision/debug_image", 1)

        # Subscriptions
        self.cam_sub = self.create_subscription(
            Image, "/camera/image_raw", self._camera_callback, qos_profile_sensor_data
        )
        self.clock_sub = self.create_subscription(
            Clock, "/clock", self._clock_callback, qos_profile_sensor_data
        )
        self.stop_sub = self.create_subscription(
            Bool, "/vision/stop_run", self._stop_run_callback, 10
        )
        self.obstacle_mode_sub = self.create_subscription(
            String, "/nav/obstacle_mode", self._obstacle_mode_callback, 10
        )

        now_wall = time.monotonic()
        self.sub_queue.mark_publisher_ready(now=now_wall)
        if self.manage_timer:
            self.sub_queue.enqueue_start(now=now_wall)

        self.queue_timer = self.create_timer(0.02, self._flush_score_queue)

        self.get_logger().info(
            f"SignboardVisionNode ready | team='{team_id}' | manage_timer={self.manage_timer} | "
            f"model='{model_path}'"
        )

    def _obstacle_mode_callback(self, msg: String) -> None:
        new_mode = msg.data.strip().lower() or "none"
        if new_mode == self.obstacle_mode:
            return
        self.obstacle_mode = new_mode
        self.obstacle_clear_logged = False
        self.last_obstacle_state = ''
        if new_mode == "pedestrian":
            self.crosswalk_gate.reset()
            self.obstacle_clear_pub.publish(Bool(data=False))
            self.get_logger().info("Obstacle gate armed: pedestrian (CrosswalkGate)")
        elif new_mode == "truck":
            self.tjunction_gate.reset()
            self.obstacle_clear_pub.publish(Bool(data=False))
            self.get_logger().info("Obstacle gate armed: truck (TJunctionPassGate)")
        else:
            self.obstacle_clear_pub.publish(Bool(data=True))
            self.get_logger().info("Obstacle gate disarmed (none)")

    def _clock_callback(self, msg: Clock) -> None:
        self.sim_time_sec = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9
        if self.manage_timer and not self.stop_sent and self.sim_time_sec >= self.max_sim_sec:
            self.stop_sent = True
            self.sub_queue.enqueue_stop()
            self.get_logger().info(
                f"Sim time {self.sim_time_sec:.1f}s reached threshold; queued -1,NA stop."
            )

    def _stop_run_callback(self, msg: Bool) -> None:
        if msg.data and not self.stop_sent:
            self.stop_sent = True
            self.sub_queue.enqueue_stop()
            self.get_logger().info("Received /vision/stop_run=True; queued -1,NA stop.")

    def _flush_score_queue(self) -> None:
        payload = self.sub_queue.pop_ready(now=time.monotonic())
        if payload is not None:
            self.score_pub.publish(String(data=payload))
            self.get_logger().info(f"PUB {self.score_pub.topic_name} -> {payload}")

    def _is_clue_already_locked(self, clue_id: int) -> bool:
        slots = getattr(self.tracker, "slots", None)
        if isinstance(slots, dict) and clue_id in slots:
            if getattr(slots[clue_id], "is_locked", False):
                return True
        return self.tracker.summary().get(clue_id) is not None

    def _camera_callback(self, msg: Image) -> None:
        t0 = time.perf_counter()
        self.frame_count += 1

        try:
            frame_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn(f"cv_bridge conversion failed: {exc}")
            return

        # Optional gated obstacle check (0.0 ms overhead while obstacle_mode == "none")
        obs_status: Optional[GateStatus] = None
        now_t = self.sim_time_sec if self.sim_time_sec > 0.0 else time.monotonic()
        if self.obstacle_mode in ("pedestrian", "truck"):
            gate = self.crosswalk_gate if self.obstacle_mode == "pedestrian" else self.tjunction_gate
            obs_status = gate.update(frame_bgr, now_t)
            self.obstacle_clear_pub.publish(Bool(data=obs_status.clear))
            if obs_status.state != self.last_obstacle_state:
                self.last_obstacle_state = obs_status.state
                self.get_logger().info(f"Obstacle state -> {obs_status.detail}")

        # Phase 1: HSV blue mask + quad detection + 320x256 perspective warp
        boards, _ = detect_and_warp_frame(frame_bgr, collect_debug=False)

        unlocked_board_in_view = False
        primary_debug: Optional[dict] = None

        for idx, board in enumerate(boards):
            seg = segment_board_characters(board["warped"])
            top_chars = seg["top_chars"]
            bot_chars = seg["bottom_chars"]

            if not top_chars or not bot_chars:
                if idx == 0:
                    unlocked_board_in_view = True
                    primary_debug = {"board": board, "seg": seg, "read_label": "segmenting..."}
                continue

            n_top = len(top_chars)
            all_probs = self.classifier.predict_batch(top_chars + bot_chars)
            top_probs = all_probs[:n_top]
            bot_probs = all_probs[n_top:]

            raw_top, top_confs = decode_softmax_row(top_probs)
            raw_bot, bot_confs = decode_softmax_row(bot_probs)
            matched_id = match_clue_header(raw_top, top_confs)
            clean_val = sanitize_clue_value(raw_bot, bot_confs)

            if matched_id is None or not self._is_clue_already_locked(matched_id):
                unlocked_board_in_view = True

            locked = self.tracker.observe_from_probs(top_probs, bot_probs, board["area"])
            if locked is not None:
                clue_id, clue_val = locked
                self.sub_queue.enqueue_clue(clue_id, clue_val)
                self.get_logger().info(
                    f"LOCKED Clue {clue_id} ({CLUE_KEYWORDS.get(clue_id, '?')}) -> '{clue_val}'"
                )

            if idx == 0:
                id_tag = (
                    f"{matched_id}:{CLUE_KEYWORDS[matched_id]}"
                    if matched_id in CLUE_KEYWORDS
                    else f"?({raw_top})"
                )
                val_tag = clean_val if clean_val else raw_bot
                primary_debug = {
                    "board": board,
                    "seg": seg,
                    "read_label": f"{id_tag} -> {val_tag}",
                }

        self.board_in_view_pub.publish(Bool(data=unlocked_board_in_view))
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        now_wall = time.monotonic()
        if (
            self.debug_img_pub.get_subscription_count() > 0
            and (now_wall - self.last_debug_wall) >= self.min_debug_period
        ):
            self.last_debug_wall = now_wall
            base_vis = obs_status.overlay if obs_status is not None else frame_bgr
            vis = self._render_debug_frame(
                base_vis, boards, primary_debug, unlocked_board_in_view
            )
            dbg_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
            dbg_msg.header = msg.header
            self.debug_img_pub.publish(dbg_msg)

    def _render_debug_frame(
        self,
        frame_bgr: np.ndarray,
        boards: list[dict],
        primary_debug: Optional[dict],
        board_in_view: bool,
    ) -> np.ndarray:
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]

        for idx, b in enumerate(boards):
            quad = b["quad"].astype(np.int32)
            color = (0, 255, 0) if idx == 0 else (255, 200, 0)
            cv2.polylines(vis, [quad], isClosed=True, color=color, thickness=2)
            tl_x, tl_y = int(quad[0][0]), int(quad[0][1])
            cv2.putText(
                vis,
                f"area:{int(b['area'])}",
                (tl_x, max(16, tl_y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        if primary_debug is not None:
            seg = primary_debug["seg"]
            banner_vis = seg["banner_bgr"].copy()
            for bx, by, bw, bh in seg.get("top_boxes", []):
                cv2.rectangle(banner_vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            for bx, by, bw, bh in seg.get("bottom_boxes", []):
                cv2.rectangle(banner_vis, (bx, by + 120), (bx + bw, by + 120 + bh), (0, 255, 255), 2)

            inset = cv2.resize(banner_vis, (180, 120))
            vis[8:128, 8:188] = inset
            cv2.rectangle(vis, (8, 8), (188, 128), (255, 255, 255), 1)
            cv2.putText(
                vis,
                primary_debug["read_label"],
                (8, 146),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

        hud_color = (0, 220, 255) if board_in_view else (200, 200, 200)
        hud_text = (
            f"dt:{self.last_latency_ms:.1f}ms | sim:{self.sim_time_sec:.1f}s | "
            f"obs:{self.obstacle_mode}"
        )
        cv2.putText(
            vis, hud_text, (w - 340, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 2
        )

        summary = self.tracker.summary()
        locked_items = [
            f"{cid}:{val}" for cid, val in sorted(summary.items()) if val is not None
        ]
        footer = "LOCKED: " + (" | ".join(locked_items) if locked_items else "none")
        cv2.rectangle(vis, (0, h - 26), (w, h), (25, 25, 25), -1)
        cv2.putText(
            vis, footer[:82], (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
        )

        return vis


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SignboardVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
