import os
import sys
import glob
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Import exact Phase 2 preprocessing for 100% training-to-runtime parity
sys.path.insert(0, os.path.expanduser("~"))
from segment_chars import pad_and_resize_char, segment_board_characters

# --- Ground-Truth Competition Font & Class Definitions ---
FONT_PATH = "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf"
RENDER_FONT_SIZE = 90
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # 36 classes: 0-9 -> 0..9, A-Z -> 10..35
NUM_CLASSES = len(CLASSES)
TILE_SIZE = 32

# --- Dataset Split Sizes ---
TRAIN_PER_CLASS = 1000   # 36,000 training tiles
VAL_PER_CLASS = 150      #  5,400 validation tiles


def render_base_glyphs(font_path: str, font_size: int) -> dict[str, np.ndarray]:
    """Render each of the 36 characters once on a 160x160 gray canvas matching Gazebo's banner."""
    if not os.path.exists(font_path):
        raise FileNotFoundError(f"Competition font not found at {font_path}")

    font = ImageFont.truetype(font_path, font_size)
    base_bg = 140
    glyph_canvases = {}

    for ch in CLASSES:
        # Neutral gray background (140, 140, 140) with pure blue text RGB=(0, 0, 255) -> BGR=(255, 0, 0)
        pil_img = Image.new("RGB", (160, 160), (base_bg, base_bg, base_bg))
        draw = ImageDraw.Draw(pil_img)
        draw.text((40, 25), ch, fill=(0, 0, 255), font=font)

        bgr = cv2.cvtColor(np.array(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        glyph_canvases[ch] = gray

    return glyph_canvases


def synthesize_one_tile(base_gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply geometric jitter, Phase 2 square padding, and Gazebo photometric/noise shifts."""
    h, w = base_gray.shape
    base_bg = 140.0

    # 1. Pre-crop geometric jitter (rotation +-5 deg, mild shear, scale jitter)
    angle = rng.uniform(-5.0, 5.0)
    sx = rng.uniform(0.92, 1.08)
    sy = rng.uniform(0.92, 1.08)
    shear_x = rng.uniform(-0.08, 0.08)

    cx, cy = w / 2.0, h / 2.0
    rot_M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    # Combine scale and horizontal shear around glyph center
    aug_M = np.array(
        [
            [sx, shear_x, cx * (1.0 - sx) - cy * shear_x],
            [0.0, sy, cy * (1.0 - sy)],
        ],
        dtype=np.float32,
    )
    # Compose 2x3 affine transforms
    rot_3x3 = np.vstack([rot_M, [0.0, 0.0, 1.0]])
    aug_3x3 = np.vstack([aug_M, [0.0, 0.0, 1.0]])
    M = (aug_3x3 @ rot_3x3)[:2, :]

    warped = cv2.warpAffine(
        base_gray,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=int(base_bg),
    )

    # 2. Tight-crop glyph with slight margin jitter (0..2 px, matching Phase 2's 1 px +- 1 px box)
    ys, xs = np.where(np.abs(warped.astype(np.float32) - base_bg) > 10.0)
    if len(xs) > 0 and len(ys) > 0:
        pad_l = int(rng.integers(0, 3))
        pad_r = int(rng.integers(0, 3))
        pad_t = int(rng.integers(0, 3))
        pad_b = int(rng.integers(0, 3))
        x1 = max(0, int(xs.min()) - pad_l)
        x2 = min(w, int(xs.max()) + 1 + pad_r)
        y1 = max(0, int(ys.min()) - pad_t)
        y2 = min(h, int(ys.max()) + 1 + pad_b)
        crop = warped[y1:y2, x1:x2]
    else:
        crop = warped[30:130, 40:110]

    # 3. Exact Phase 2 square padding + 32x32 INTER_AREA normalization
    tile = pad_and_resize_char(crop, out_size=TILE_SIZE)

    # 4. Distant-board resolution loss / mild Gaussian blur (55% probability)
    blur_roll = rng.random()
    if blur_roll < 0.30:
        low_w = int(rng.integers(15, 26))
        low_h = int(rng.integers(15, 26))
        small = cv2.resize(tile, (low_w, low_h), interpolation=cv2.INTER_AREA)
        tile = cv2.resize(small, (TILE_SIZE, TILE_SIZE), interpolation=cv2.INTER_LINEAR)
    elif blur_roll < 0.55:
        sigma_blur = float(rng.uniform(0.35, 0.85))
        tile = cv2.GaussianBlur(tile, (3, 3), sigmaX=sigma_blur)

    # 5. Sunlit-to-shadowed brightness, contrast compression, and directional gradient
    tile_f = tile.astype(np.float32)
    border_vals = np.concatenate([tile_f[0, :], tile_f[-1, :], tile_f[:, 0], tile_f[:, -1]])
    clean_bg = float(np.median(border_vals))
    stroke_depth = clean_bg - tile_f  # Positive on dark blue strokes, ~0 on gray background

    target_bg = float(rng.uniform(95.0, 190.0))
    # Covers deeply shadowed low-contrast glyphs (0.22x) up to crisp sunlit contrast (1.15x)
    contrast_scale = float(rng.uniform(0.22, 1.15))

    # Subtle directional lighting ramp across the 32x32 patch
    gx = np.linspace(rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), TILE_SIZE, dtype=np.float32)
    gy = np.linspace(rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0), TILE_SIZE, dtype=np.float32)
    grad = gx[None, :] + gy[:, None]

    lit_f = target_bg - contrast_scale * stroke_depth + grad

    # 6. Gaussian camera sensor noise (sigma >= 0.007 in [0, 1] scale per competition rules)
    noise_sigma = float(rng.uniform(0.007, 0.025))
    noise = rng.normal(0.0, noise_sigma * 255.0, size=(TILE_SIZE, TILE_SIZE)).astype(np.float32)

    out_uint8 = np.clip(lit_f + noise, 0, 255).astype(np.uint8)
    return out_uint8


def build_split(glyphs: dict[str, np.ndarray], per_class: int, seed: int):
    """Generate a shuffled (N, 32, 32, 1) uint8 dataset split."""
    rng = np.random.default_rng(seed)
    total = NUM_CLASSES * per_class
    X = np.empty((total, TILE_SIZE, TILE_SIZE, 1), dtype=np.uint8)
    y = np.empty((total,), dtype=np.uint8)

    idx = 0
    for cls_idx, ch in enumerate(CLASSES):
        base_gray = glyphs[ch]
        for _ in range(per_class):
            X[idx, :, :, 0] = synthesize_one_tile(base_gray, rng)
            y[idx] = cls_idx
            idx += 1

    perm = rng.permutation(total)
    return X[perm], y[perm]


def save_preview_grid(X: np.ndarray, y: np.ndarray, out_path: str, cols: int = 12):
    """Save a 36-row x 12-col contact sheet showing augmented samples for every class."""
    cell = 36
    label_w = 28
    canvas = np.full((NUM_CLASSES * cell, label_w + cols * cell, 3), 30, dtype=np.uint8)

    for cls_idx, ch in enumerate(CLASSES):
        y0 = cls_idx * cell
        cv2.putText(
            canvas,
            ch,
            (6, y0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
        matches = np.where(y == cls_idx)[0][:cols]
        for c_idx, sample_idx in enumerate(matches):
            x0 = label_w + c_idx * cell + 2
            tile_bgr = cv2.cvtColor(X[sample_idx, :, :, 0], cv2.COLOR_GRAY2BGR)
            canvas[y0 + 2 : y0 + 2 + TILE_SIZE, x0 : x0 + TILE_SIZE] = tile_bgr

    cv2.imwrite(out_path, canvas)


def save_real_comparison(X_synth: np.ndarray, out_path: str, max_tiles: int = 24):
    """Extract real Gazebo 32x32 tiles via Phase 2 and stack above random synthetic tiles."""
    warps = sorted(glob.glob(os.path.expanduser("~/phase1_debug/*_warped_*.png")))
    real_tiles = []
    for wp in warps:
        res = segment_board_characters(cv2.imread(wp))
        real_tiles.extend(res["top_chars"])
        real_tiles.extend(res["bottom_chars"])
        if len(real_tiles) >= max_tiles:
            break

    if not real_tiles:
        return

    n = min(max_tiles, len(real_tiles))
    cell = 36
    strip = np.full((2 * cell + 24, n * cell, 3), 30, dtype=np.uint8)
    cv2.putText(strip, "Top: Real Gazebo Phase 2 Tiles | Bottom: Augmented Synthetic Tiles",
                (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    rng = np.random.default_rng(999)
    synth_picks = rng.choice(len(X_synth), size=n, replace=False)

    for i in range(n):
        x0 = i * cell + 2
        real_bgr = cv2.cvtColor(real_tiles[i], cv2.COLOR_GRAY2BGR)
        syn_bgr = cv2.cvtColor(X_synth[synth_picks[i], :, :, 0], cv2.COLOR_GRAY2BGR)
        strip[24 + 2 : 24 + 2 + TILE_SIZE, x0 : x0 + TILE_SIZE] = real_bgr
        strip[24 + cell + 2 : 24 + cell + 2 + TILE_SIZE, x0 : x0 + TILE_SIZE] = syn_bgr

    cv2.imwrite(out_path, strip)


if __name__ == "__main__":
    out_dir = os.path.expanduser("~/synth_debug")
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.perf_counter()
    print("Rendering 36 base glyphs with UbuntuMono-R.ttf...")
    glyphs = render_base_glyphs(FONT_PATH, RENDER_FONT_SIZE)

    print(f"Generating {NUM_CLASSES * TRAIN_PER_CLASS} train and {NUM_CLASSES * VAL_PER_CLASS} val tiles...")
    X_train, y_train = build_split(glyphs, TRAIN_PER_CLASS, seed=42)
    X_val, y_val = build_split(glyphs, VAL_PER_CLASS, seed=1337)

    npz_path = os.path.join(out_dir, "synth_dataset_36cls.npz")
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        classes=np.array(list(CLASSES)),
    )

    preview_path = os.path.join(out_dir, "synth_preview.png")
    save_preview_grid(X_val, y_val, preview_path, cols=12)

    compare_path = os.path.join(out_dir, "real_vs_synth_compare.png")
    save_real_comparison(X_val, compare_path, max_tiles=24)

    dt = time.perf_counter() - t0
    size_mb = os.path.getsize(npz_path) / (1024 * 1024)
    print(f"\nDone in {dt:.2f} s!")
    print(f"Dataset saved : {npz_path} ({size_mb:.2f} MB)")
    print(f"X_train shape : {X_train.shape}, dtype={X_train.dtype}")
    print(f"X_val shape   : {X_val.shape}, dtype={X_val.dtype}")
    print(f"Preview grid  : {preview_path}")
    print(f"Real vs Synth : {compare_path}")
