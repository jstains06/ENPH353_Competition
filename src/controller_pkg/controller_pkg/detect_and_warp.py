import os
import glob
import time
import cv2
import numpy as np

# --- Step 1A Constants: HSV Blue Border Mask ---
LOWER_BLUE = np.array([100, 85, 35], dtype=np.uint8)
UPPER_BLUE = np.array([135, 255, 255], dtype=np.uint8)
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

# --- Step 1B Constants: Contour Filtering & Quad Extraction ---
MIN_CONTOUR_AREA = 7500.0   # ~109x87 px minimum board size for crisp character segmentation
MIN_ASPECT_RATIO = 0.65     # Allows oblique horizontal foreshortening (~55 deg yaw)
MAX_ASPECT_RATIO = 2.30     # Allows slight bottom-edge clipping without rejecting valid signs
MIN_SOLIDITY = 0.85         # Rejects irregular non-rectangular blue artifacts
EDGE_MARGIN_PX = 2          # Margin for left/right/top edge clipping check

# --- Step 1C Constants: Canonical 5:4 Warp Target ---
WARP_W = 320
WARP_H = 256
DST_QUAD = np.array(
    [[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]],
    dtype=np.float32,
)


def get_blue_border_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert a (480, 720, 3) BGR image to a (480, 720) binary mask of blue regions."""
    frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    raw_mask = cv2.inRange(frame_hsv, LOWER_BLUE, UPPER_BLUE)
    clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, CLOSE_KERNEL, iterations=1)
    return clean_mask


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points (4, 2) as [top-left, top-right, bottom-right, bottom-left]."""
    pts = pts.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]   # Top-left: smallest x + y
    ordered[2] = pts[np.argmax(s)]   # Bottom-right: largest x + y

    diff = np.diff(pts, axis=1).ravel()  # y - x
    ordered[1] = pts[np.argmin(diff)]    # Top-right: smallest y - x
    ordered[3] = pts[np.argmax(diff)]    # Bottom-left: largest y - x
    return ordered


def find_board_quads(blue_mask: np.ndarray, collect_debug: bool = False):
    """Extract ordered (4, 2) float32 corner quads for all readable signboards in blue_mask."""
    h, w = blue_mask.shape[:2]
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_boards = []
    rejected = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA:
            if collect_debug and area > 200:
                rejected.append((cnt, f"small:{int(area)}"))
            continue

        _, _, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / float(bh) if bh > 0 else 0.0
        if not (MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO):
            if collect_debug:
                rejected.append((cnt, f"ar:{aspect:.2f}"))
            continue

        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        quad = None
        for eps_factor in (0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06):
            approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = order_quad_points(approx)
                break

        if quad is None:
            if collect_debug:
                rejected.append((cnt, "not_quad"))
            continue

        quad_area = cv2.contourArea(quad)
        solidity = area / quad_area if quad_area > 0 else 0.0
        if solidity < MIN_SOLIDITY:
            if collect_debug:
                rejected.append((cnt, f"sol:{solidity:.2f}"))
            continue

        # Reject only if touching left, right, or top edges (bottom-edge contact is allowed)
        if (
            np.any(quad[:, 0] <= EDGE_MARGIN_PX)
            or np.any(quad[:, 0] >= w - 1 - EDGE_MARGIN_PX)
            or np.any(quad[:, 1] <= EDGE_MARGIN_PX)
        ):
            if collect_debug:
                rejected.append((cnt, "side_top_clip"))
            continue

        valid_boards.append({"quad": quad, "area": area})

    valid_boards.sort(key=lambda b: b["area"], reverse=True)
    return valid_boards, rejected


def warp_board(frame_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Flatten a (4, 2) board quad into an upright (256, 320, 3) BGR image."""
    M = cv2.getPerspectiveTransform(quad, DST_QUAD)
    return cv2.warpPerspective(frame_bgr, M, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)


def detect_and_warp_frame(frame_bgr: np.ndarray, collect_debug: bool = False):
    """End-to-end Phase 1 entry point reusable by Phase 2 and the ROS2 node."""
    mask = get_blue_border_mask(frame_bgr)
    boards, rejected = find_board_quads(mask, collect_debug=collect_debug)
    for b in boards:
        b["warped"] = warp_board(frame_bgr, b["quad"])
    return boards, rejected


def draw_phase1_debug(frame_bgr: np.ndarray, boards: list, rejected: list) -> np.ndarray:
    """Render quads with pixel areas, rejection labels, and an inset of the primary warp."""
    vis = frame_bgr.copy()

    for cnt, reason in rejected:
        cv2.drawContours(vis, [cnt], -1, (0, 215, 255), 1)
        x, y, _, _ = cv2.boundingRect(cnt)
        cv2.putText(vis, reason, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1)

    corner_colors = [(0, 255, 0), (255, 255, 0), (0, 165, 255), (255, 0, 255)]
    for idx, b in enumerate(boards):
        quad = b["quad"].astype(np.int32)
        cv2.polylines(vis, [quad], isClosed=True, color=(0, 255, 0), thickness=2)
        tl_x, tl_y = int(quad[0][0]), int(quad[0][1])
        cv2.putText(vis, f"area:{int(b['area'])}", (tl_x, max(15, tl_y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        for c_idx, (cx, cy) in enumerate(quad):
            cv2.circle(vis, (int(cx), int(cy)), 4, corner_colors[c_idx], -1)

        # Show 160x128 preview of primary warp with Phase 2 inner-banner guide box in top-left
        if idx == 0:
            preview = b["warped"].copy()
            cv2.rectangle(preview, (40, 16), (280, 176), (0, 255, 0), 2)
            thumb = cv2.resize(preview, (160, 128))
            vis[8 : 8 + 128, 8 : 8 + 160] = thumb
            cv2.rectangle(vis, (8, 8), (8 + 160, 8 + 128), (255, 255, 255), 1)

    return vis


if __name__ == "__main__":
    in_dir = os.path.expanduser("~/test_frames")
    out_dir = os.path.expanduser("~/phase1_debug")
    os.makedirs(out_dir, exist_ok=True)

    frames = sorted(glob.glob(os.path.join(in_dir, "*.png")))
    if not frames:
        print(f"No PNG frames found in {in_dir}")
        raise SystemExit(1)

    # Warm up OpenCV allocations once before benchmarking
    detect_and_warp_frame(cv2.imread(frames[0]), collect_debug=False)

    latencies_ms = []
    total_warped = 0

    for path in frames:
        name = os.path.splitext(os.path.basename(path))[0]
        bgr = cv2.imread(path)

        # Measure pure runtime latency without debug drawing or disk I/O
        t0 = time.perf_counter()
        boards, _ = detect_and_warp_frame(bgr, collect_debug=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        # Save debug overlay + clean 320x256 warped crops for Phase 2
        boards_dbg, rejected = detect_and_warp_frame(bgr, collect_debug=True)
        total_warped += len(boards_dbg)

        overlay = draw_phase1_debug(bgr, boards_dbg, rejected)
        cv2.imwrite(os.path.join(out_dir, f"{name}_phase1_overlay.png"), overlay)

        for b_idx, b in enumerate(boards_dbg):
            cv2.imwrite(os.path.join(out_dir, f"{name}_warped_{b_idx}.png"), b["warped"])

        areas = [int(b["area"]) for b in boards_dbg]
        print(f"{name}.png | warped={len(boards_dbg)} (areas={areas}) | {dt_ms:.2f} ms")

    lat = np.array(latencies_ms)
    print("\n--- Phase 1 Benchmark Summary ---")
    print(f"Frames processed : {len(lat)}")
    print(f"Boards warped    : {total_warped}")
    print(f"Mean latency     : {lat.mean():.2f} ms / frame")
    print(f"Max latency      : {lat.max():.2f} ms / frame")
