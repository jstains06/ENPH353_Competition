import os
import glob
import time
import cv2
import numpy as np

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MODEL_PATH = os.path.expanduser("~/models/char_cnn_36cls.tflite")


def load_tflite_interpreter(model_path: str):
    """Load TFLite Interpreter using tflite_runtime, ai_edge_litert, or full tensorflow."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"TFLite model not found at {model_path}")

    for mod_name, attr_path in [
        ("tflite_runtime.interpreter", "Interpreter"),
        ("ai_edge_litert.interpreter", "Interpreter"),
        ("tensorflow.lite", "Interpreter"),
    ]:
        try:
            mod = __import__(mod_name, fromlist=[attr_path])
            InterpreterCls = getattr(mod, attr_path)
            return InterpreterCls(model_path=model_path, num_threads=4), mod_name
        except ImportError:
            continue

    raise ImportError(
        "No TFLite runtime found. Install via: pip install tflite-runtime (or tensorflow)"
    )


class CharCNNClassifier:
    """Fast CPU TFLite wrapper for 36-class (32, 32) character classification."""

    def __init__(self, model_path: str = MODEL_PATH):
        self.interpreter, self.backend = load_tflite_interpreter(model_path)
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_idx = self.input_details[0]["index"]
        self.output_idx = self.output_details[0]["index"]
        self._allocated_batch = 1
        self.interpreter.allocate_tensors()

    def predict_batch(self, char_tiles: list[np.ndarray]) -> np.ndarray:
        """Predict (N, 36) softmax probabilities from a list of (32, 32) uint8 tiles."""
        n = len(char_tiles)
        if n == 0:
            return np.empty((0, len(CLASSES)), dtype=np.float32)

        if n != self._allocated_batch:
            self.interpreter.resize_tensor_input(self.input_idx, [n, 32, 32, 1])
            self.interpreter.allocate_tensors()
            self._allocated_batch = n

        batch_x = np.asarray(char_tiles, dtype=np.float32)[..., None] / 255.0
        self.interpreter.set_tensor(self.input_idx, batch_x)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_idx).copy()


def decode_predictions(probs: np.ndarray) -> tuple[str, list[dict]]:
    """Decode (N, 36) probabilities into string + per-character top-1/top-2 diagnostics."""
    chars = []
    details = []
    for row in probs:
        order = np.argsort(row)[::-1]
        i1, i2 = int(order[0]), int(order[1])
        c1, c2 = CLASSES[i1], CLASSES[i2]
        p1, p2 = float(row[i1]), float(row[i2])
        chars.append(c1)
        details.append({"char": c1, "conf": p1, "alt_char": c2, "alt_conf": p2})
    return "".join(chars), details


def render_phase3_debug(
    seg_res: dict,
    top_str: str,
    top_details: list[dict],
    bot_str: str,
    bot_details: list[dict],
) -> np.ndarray:
    """Create visual debug sheet with annotated banner and per-tile confidence strip."""
    vis = seg_res["banner_bgr"].copy()
    h, w = vis.shape[:2]

    # Draw bounding boxes + predicted characters on the 360x240 inner banner
    for (bx, by, bw, bh), info in zip(seg_res["top_boxes"], top_details):
        color = (0, 230, 0) if info["conf"] >= 0.90 else (0, 140, 255)
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, 1)
        cv2.putText(
            vis, info["char"], (bx, max(12, by - 3)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
        )

    for (bx, by, bw, bh), info in zip(seg_res["bottom_boxes"], bot_details):
        color = (0, 230, 0) if info["conf"] >= 0.90 else (0, 140, 255)
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, 1)
        cv2.putText(
            vis, info["char"], (bx, min(h - 4, by + bh + 13)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA
        )

    # Header bar showing decoded strings and mean confidences
    top_mean = np.mean([d["conf"] for d in top_details]) if top_details else 0.0
    bot_mean = np.mean([d["conf"] for d in bot_details]) if bot_details else 0.0
    header = np.full((34, w, 3), 25, dtype=np.uint8)
    cv2.putText(
        header,
        f"TOP: {top_str or '-'} ({top_mean:.3f})  |  BOT: {bot_str or '-'} ({bot_mean:.3f})",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA
    )

    # Bottom tile strip showing every 32x32 input patch + confidence
    all_tiles = seg_res["top_chars"] + seg_res["bottom_chars"]
    all_info = top_details + bot_details
    n_tiles = max(1, len(all_tiles))
    cell_w = 42
    strip_w = max(w, n_tiles * cell_w)
    strip = np.full((60, strip_w, 3), 30, dtype=np.uint8)

    for idx, (tile, info) in enumerate(zip(all_tiles, all_info)):
        x0 = idx * cell_w + 5
        tile_bgr = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        strip[4:36, x0 : x0 + 32] = tile_bgr
        lbl_color = (0, 230, 0) if info["conf"] >= 0.90 else (0, 140, 255)
        cv2.putText(
            strip, f"{info['char']}:{int(info['conf'] * 100)}",
            (x0 - 2, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.34, lbl_color, 1, cv2.LINE_AA
        )

    # Pad top/banner horizontally if tile strip is wider than 360 px
    if strip_w > w:
        pad = np.full((header.shape[0] + vis.shape[0], strip_w - w, 3), 25, dtype=np.uint8)
        top_block = np.hstack([np.vstack([header, vis]), pad])
    else:
        top_block = np.vstack([header, vis])

    return np.vstack([top_block, strip])


if __name__ == "__main__":
    if __package__:
        from .detect_and_warp import detect_and_warp_frame
        from .segment_chars import segment_board_characters
    else:
        from detect_and_warp import detect_and_warp_frame
        from segment_chars import segment_board_characters

    clf = CharCNNClassifier(MODEL_PATH)
    print(f"Loaded {MODEL_PATH} via {clf.backend}")

    # 1. Benchmark CPU inference latency on a realistic 18-character board batch
    dummy_batch = [np.full((32, 32), 128, dtype=np.uint8) for _ in range(18)]
    for _ in range(10):
        clf.predict_batch(dummy_batch)  # Warm-up

    batch_times_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        clf.predict_batch(dummy_batch)
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)
    bt = np.array(batch_times_ms)
    print(f"\n--- 18-Char Batch CPU Inference (100 runs) ---")
    print(f"Mean latency : {bt.mean():.2f} ms  (target < 10.0 ms)")
    print(f"Max latency  : {bt.max():.2f} ms")

    # 2. Evaluate accuracy & confidence on all real Gazebo crops in ~/phase1_debug/
    warp_paths = sorted(glob.glob(os.path.expanduser("~/phase1_debug/*_warped_*.png")))
    out_dir = os.path.expanduser("~/phase3_debug")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n--- Real Gazebo Board Predictions ({len(warp_paths)} boards) ---")
    total_chars = 0
    low_conf_notes = []

    for wp in warp_paths:
        name = os.path.splitext(os.path.basename(wp))[0]
        warped_bgr = cv2.imread(wp)
        seg = segment_board_characters(warped_bgr)

        n_top = len(seg["top_chars"])
        combined_tiles = seg["top_chars"] + seg["bottom_chars"]
        probs = clf.predict_batch(combined_tiles)

        top_str, top_det = decode_predictions(probs[:n_top])
        bot_str, bot_det = decode_predictions(probs[n_top:])
        total_chars += len(combined_tiles)

        for row_name, det_list in [("TOP", top_det), ("BOT", bot_det)]:
            for d in det_list:
                if d["conf"] < 0.90:
                    low_conf_notes.append(
                        f"  [!] {name} ({row_name}): '{d['char']}' ({d['conf']:.3f}), "
                        f"2nd='{d['alt_char']}' ({d['alt_conf']:.3f})"
                    )

        dbg = render_phase3_debug(seg, top_str, top_det, bot_str, bot_det)
        cv2.imwrite(os.path.join(out_dir, f"{name}_phase3_preds.png"), dbg)
        print(f"{name:22s} | TOP: {top_str:<8s} | BOT: {bot_str}")

    print(f"\nTotal real Gazebo characters classified: {total_chars}")
    if low_conf_notes:
        print("Characters below 0.90 confidence:")
        for note in low_conf_notes:
            print(note)
    else:
        print("All real Gazebo characters classified with >= 0.90 confidence!")

    # 3. End-to-End Phase 1 + 2 + 3 Latency on raw ~/test_frames/*.png
    raw_frames = sorted(glob.glob(os.path.expanduser("~/test_frames/*.png")))
    if raw_frames:
        e2e_active_ms = []
        for fp in raw_frames:
            frame = cv2.imread(fp)
            t0 = time.perf_counter()
            boards, _ = detect_and_warp_frame(frame, collect_debug=False)
            for b in boards:
                seg = segment_board_characters(b["warped"])
                clf.predict_batch(seg["top_chars"] + seg["bottom_chars"])
            dt = (time.perf_counter() - t0) * 1000.0
            if boards:
                e2e_active_ms.append(dt)

        if e2e_active_ms:
            arr = np.array(e2e_active_ms)
            print(f"\n--- Full End-to-End Active Frame Latency (Phase 1+2+3, {len(arr)} frames) ---")
            print(f"Mean total time : {arr.mean():.2f} ms / frame")
            print(f"Max total time  : {arr.max():.2f} ms / frame")
