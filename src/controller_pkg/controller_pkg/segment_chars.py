import os
import glob
import time
import cv2
import numpy as np

# --- Inner Banner Normalization (0.6x scale of the 600x400 banner template) ---
FALLBACK_Y1, FALLBACK_Y2 = 16, 176
FALLBACK_X1, FALLBACK_X2 = 40, 280
BANNER_W, BANNER_H = 360, 240

# --- Outer Blue Backing Mask (for dynamic inner-banner localization) ---
LOWER_OUTER_BLUE = np.array([100, 85, 35], dtype=np.uint8)
UPPER_OUTER_BLUE = np.array([135, 255, 255], dtype=np.uint8)

# --- Text Masking Constants (shadow-invariant blue-excess + hue gate) ---
MIN_BLUE_EXCESS = 48     # Trims faint blur bridges (MO in frame_012) while keeping shadowed 'A' solid
LOWER_TEXT_HUE = 95
UPPER_TEXT_HUE = 140
VERT_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))

# --- Layout Constants (in 360x240 inner-banner coordinates) ---
LOGO_X_MAX = 135
LOGO_Y_MAX = 128
BORDER_TRIM_PX = 3
ROW_SPLIT_Y = 120

# --- Character Contour Gating & Monospace Split Constants ---
MIN_CHAR_H = 24          # Rejects detached top-corner tips (full glyphs are ~32-42 px tall)
MIN_CHAR_W = 4           # Keeps narrow '1' and 'I' glyphs (~6-10 px wide)
MAX_SINGLE_CHAR_W = 30   # Single UbuntuMono glyph in 360x240 space is ~25-28 px wide
MIN_CHAR_PIXELS = 45     # Minimum foreground pixels inside a valid character
MAX_SINGLE_AR = 1.15     # Single chars have w/h <= 0.80; > 1.15 indicates 2 touching chars
MIN_SPLIT_W = 42         # Only split blobs wide enough to be >= 2 characters
CHAR_OUT_SIZE = 32       # Final CNN input dimension (32 x 32 grayscale)
SQUARE_PAD_RATIO = 0.15  # 15% border margin around padded square before resizing


def crop_inner_banner(warped_bgr: np.ndarray) -> np.ndarray:
    """Dynamically locate the inner gray banner inside a (256, 320, 3) warp and resize to (240, 360, 3)."""
    warped_hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    outer_blue = cv2.inRange(warped_hsv, LOWER_OUTER_BLUE, UPPER_OUTER_BLUE)
    inner_candidate = cv2.bitwise_not(outer_blue)

    contours, _ = cv2.findContours(inner_candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 12000.0:
            bx, by, bw, bh = cv2.boundingRect(largest)
            x1 = max(0, bx + 2)
            y1 = max(0, by + 2)
            x2 = min(warped_bgr.shape[1], bx + bw - 2)
            y2 = min(warped_bgr.shape[0], by + bh - 2)
            if (x2 - x1) > 80 and (y2 - y1) > 50:
                crop = warped_bgr[y1:y2, x1:x2]
                return cv2.resize(crop, (BANNER_W, BANNER_H), interpolation=cv2.INTER_LINEAR)

    fallback = warped_bgr[FALLBACK_Y1:FALLBACK_Y2, FALLBACK_X1:FALLBACK_X2]
    return cv2.resize(fallback, (BANNER_W, BANNER_H), interpolation=cv2.INTER_LINEAR)


def get_text_mask(banner_bgr: np.ndarray) -> np.ndarray:
    """Isolate blue text in a (240, 360, 3) banner across both sunlit and shadowed lighting."""
    b, g, r = cv2.split(banner_bgr)
    max_gr = np.maximum(g, r)
    blue_excess = cv2.subtract(b, max_gr)

    hue = cv2.cvtColor(banner_bgr, cv2.COLOR_BGR2HSV)[:, :, 0]
    mask = np.where(
        (blue_excess >= MIN_BLUE_EXCESS) & (hue >= LOWER_TEXT_HUE) & (hue <= UPPER_TEXT_HUE),
        255,
        0,
    ).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, VERT_CLOSE_KERNEL, iterations=1)

    mask[:LOGO_Y_MAX, :LOGO_X_MAX] = 0
    mask[:BORDER_TRIM_PX, :] = 0
    mask[-BORDER_TRIM_PX:, :] = 0
    mask[:, :BORDER_TRIM_PX] = 0
    mask[:, -BORDER_TRIM_PX:] = 0
    return mask


def _merge_character_fragments(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Recombine vertically or horizontally split fragments belonging to the same character."""
    if len(boxes) <= 1:
        return boxes

    boxes = sorted(boxes, key=lambda b: b[0])
    merged = []
    used = [False] * len(boxes)

    for i in range(len(boxes)):
        if used[i]:
            continue
        x1, y1, w1, h1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue
            x2, y2, w2, h2 = boxes[j]
            nx = min(x1, x2)
            ny = min(y1, y2)
            nw = max(x1 + w1, x2 + w2) - nx
            nh = max(y1 + h1, y2 + h2) - ny

            overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            vert_stack = (overlap_x / float(min(w1, w2)) > 0.50) and (nh <= 56)

            horiz_gap = x2 - (x1 + w1)
            same_glyph_split = (horiz_gap <= 1) and (nw <= MAX_SINGLE_CHAR_W) and (nh <= 56)

            if vert_stack or same_glyph_split:
                x1, y1, w1, h1 = nx, ny, nw, nh
                used[j] = True
        merged.append((x1, y1, w1, h1))
    return merged


def _split_wide_box(band_mask: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """Split two touching monospace characters strictly near their 50% midpoint seam."""
    x, y, w, h = box
    if h == 0 or (w / float(h)) <= MAX_SINGLE_AR or w < MIN_SPLIT_W:
        return [box]

    roi = band_mask[y : y + h, x : x + w]
    col_sums = np.count_nonzero(roi, axis=0)
    search_start = int(0.40 * w)
    search_end = max(search_start + 1, int(0.60 * w))
    split_rel = int(np.argmin(col_sums[search_start:search_end])) + search_start

    left_box = (x, y, split_rel, h)
    right_box = (x + split_rel, y, w - split_rel, h)
    return _split_wide_box(band_mask, left_box) + _split_wide_box(band_mask, right_box)


def pad_and_resize_char(gray_crop: np.ndarray, out_size: int = CHAR_OUT_SIZE) -> np.ndarray:
    """Pad a grayscale character crop to a square canvas (preserving aspect ratio) and resize to 32x32."""
    h, w = gray_crop.shape[:2]
    side = int(round(max(h, w) * (1.0 + 2.0 * SQUARE_PAD_RATIO)))
    side = max(side, 8)

    border_pixels = np.concatenate([gray_crop[0, :], gray_crop[-1, :], gray_crop[:, 0], gray_crop[:, -1]])
    bg_val = int(np.median(border_pixels))

    canvas = np.full((side, side), bg_val, dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    canvas[y_off : y_off + h, x_off : x_off + w] = gray_crop

    return cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)


def extract_row_characters(
    band_gray: np.ndarray, band_mask: np.ndarray
) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]]]:
    """Find, clean, sort left-to-right, and extract (32, 32) grayscale characters from one row band."""
    contours, _ = cv2.findContours(band_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < MIN_CHAR_W or h > 65:
            continue
        if np.count_nonzero(band_mask[y : y + h, x : x + w]) < 12:
            continue
        raw_boxes.append((x, y, w, h))

    merged_boxes = _merge_character_fragments(raw_boxes)

    final_boxes = []
    for box in merged_boxes:
        for sub_box in _split_wide_box(band_mask, box):
            sx, sy, sw, sh = sub_box
            if sh >= MIN_CHAR_H and sw >= MIN_CHAR_W:
                if np.count_nonzero(band_mask[sy : sy + sh, sx : sx + sw]) >= MIN_CHAR_PIXELS:
                    final_boxes.append(sub_box)

    final_boxes.sort(key=lambda b: b[0])

    char_patches = []
    for x, y, w, h in final_boxes:
        x1 = max(0, x - 1)
        y1 = max(0, y - 1)
        x2 = min(band_gray.shape[1], x + w + 1)
        y2 = min(band_gray.shape[0], y + h + 1)
        char_patches.append(pad_and_resize_char(band_gray[y1:y2, x1:x2]))

    return char_patches, final_boxes


def segment_board_characters(warped_bgr: np.ndarray) -> dict:
    """End-to-end Phase 2 entry point: extracts top (header) and bottom (clue) 32x32 char lists."""
    banner_bgr = crop_inner_banner(warped_bgr)
    banner_gray = cv2.cvtColor(banner_bgr, cv2.COLOR_BGR2GRAY)
    text_mask = get_text_mask(banner_bgr)

    top_gray, bottom_gray = banner_gray[:ROW_SPLIT_Y, :], banner_gray[ROW_SPLIT_Y:, :]
    top_mask, bottom_mask = text_mask[:ROW_SPLIT_Y, :], text_mask[ROW_SPLIT_Y:, :]

    top_chars, top_boxes = extract_row_characters(top_gray, top_mask)
    bottom_chars, bottom_boxes = extract_row_characters(bottom_gray, bottom_mask)

    return {
        "banner_bgr": banner_bgr,
        "text_mask": text_mask,
        "top_chars": top_chars,
        "top_boxes": top_boxes,
        "bottom_chars": bottom_chars,
        "bottom_boxes": bottom_boxes,
    }


def make_step2b_debug(seg: dict) -> np.ndarray:
    """Render bounding boxes (green=top header, yellow=bottom value) plus extracted 32x32 tiles."""
    vis = seg["banner_bgr"].copy()
    cv2.line(vis, (0, ROW_SPLIT_Y), (BANNER_W - 1, ROW_SPLIT_Y), (255, 255, 0), 1)

    for idx, (x, y, w, h) in enumerate(seg["top_boxes"]):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.putText(vis, str(idx), (x, max(10, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

    for idx, (x, y, w, h) in enumerate(seg["bottom_boxes"]):
        gy = y + ROW_SPLIT_Y
        cv2.rectangle(vis, (x, gy), (x + w, gy + h), (0, 255, 255), 1)
        cv2.putText(vis, str(idx), (x, max(ROW_SPLIT_Y + 10, gy - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    mask_bgr = cv2.cvtColor(seg["text_mask"], cv2.COLOR_GRAY2BGR)
    top_panel = np.hstack([vis, mask_bgr])

    strip_h = 44
    strip = np.zeros((strip_h, top_panel.shape[1], 3), dtype=np.uint8)
    cursor_x = 6
    for ch in seg["top_chars"]:
        if cursor_x + 34 > strip.shape[1]:
            break
        strip[6:38, cursor_x : cursor_x + 32] = cv2.cvtColor(ch, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(strip, (cursor_x - 1, 5), (cursor_x + 32, 38), (0, 255, 0), 1)
        cursor_x += 36

    cursor_x += 12
    for ch in seg["bottom_chars"]:
        if cursor_x + 34 > strip.shape[1]:
            break
        strip[6:38, cursor_x : cursor_x + 32] = cv2.cvtColor(ch, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(strip, (cursor_x - 1, 5), (cursor_x + 32, 38), (0, 255, 255), 1)
        cursor_x += 36

    return np.vstack([top_panel, strip])


if __name__ == "__main__":
    in_dir = os.path.expanduser("~/phase1_debug")
    out_dir = os.path.expanduser("~/phase2_debug")
    os.makedirs(out_dir, exist_ok=True)
    for old_file in glob.glob(os.path.join(out_dir, "*.png")):
        os.remove(old_file)

    warps = sorted(glob.glob(os.path.join(in_dir, "*_warped_*.png")))
    if not warps:
        print(f"No warped board PNGs found in {in_dir}")
        raise SystemExit(1)

    segment_board_characters(cv2.imread(warps[0]))

    latencies_ms = []
    for path in warps:
        name = os.path.splitext(os.path.basename(path))[0]
        warped_bgr = cv2.imread(path)

        t0 = time.perf_counter()
        seg = segment_board_characters(warped_bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        debug_img = make_step2b_debug(seg)
        cv2.imwrite(os.path.join(out_dir, f"{name}_step2b_boxes.png"), debug_img)

        print(
            f"{name}.png | top_chars={len(seg['top_chars'])} "
            f"| bottom_chars={len(seg['bottom_chars'])} | {dt_ms:.2f} ms"
        )

    lat = np.array(latencies_ms)
    print("\n--- Phase 2 Benchmark Summary ---")
    print(f"Warps processed : {len(lat)}")
    print(f"Mean latency    : {lat.mean():.2f} ms / board")
    print(f"Max latency     : {lat.max():.2f} ms / board")
