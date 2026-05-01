from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from .record_astra_video import open_camera, print_camera_table, probe_cameras


ROOT = Path(__file__).resolve().parent
from .paths import RUNS_DIR
DEFAULT_MODEL_PATH = RUNS_DIR / "train_lightlabel_20260422_1" / "weights" / "best.pt"
WINDOW_NAME = "LightLabel YOLO Camera"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the trained LightLabel YOLO model on a live camera feed."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained YOLO weights.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera index to use.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe camera indices 0..5 and print the readable ones.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height.")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested capture FPS.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, for example cpu or 0.",
    )
    parser.add_argument(
        "--window-width",
        type=int,
        default=1600,
        help="Preview window width.",
    )
    parser.add_argument(
        "--window-height",
        type=int,
        default=900,
        help="Preview window height.",
    )
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive integers.")
    if args.fps <= 0:
        parser.error("--fps must be greater than 0.")
    if args.imgsz <= 0:
        parser.error("--imgsz must be greater than 0.")
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1.")
    if args.window_width <= 0 or args.window_height <= 0:
        parser.error("--window-width and --window-height must be positive integers.")

    return args


def draw_overlay(
    frame,
    *,
    camera_index: int,
    backend: str,
    weights: Path,
    loop_fps: float,
    infer_ms: float,
    detection_count: int,
) -> object:
    overlay = frame.copy()
    lines = [
        f"Camera Index: {camera_index}",
        f"Backend: {backend}",
        f"Resolution: {frame.shape[1]}x{frame.shape[0]}",
        f"Loop FPS: {loop_fps:.1f}",
        f"Inference: {infer_ms:.1f} ms",
        f"Detections: {detection_count}",
        f"Model: {weights.name}",
        "Keys: Q quit",
    ]

    panel_height = min(frame.shape[0] - 10, 26 + 30 * len(lines))
    cv2.rectangle(overlay, (10, 10), (frame.shape[1] - 10, panel_height), (10, 17, 31), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    y = 40
    for line in lines:
        cv2.putText(
            frame,
            line,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (245, 247, 250),
            2,
            cv2.LINE_AA,
        )
        y += 30

    return frame


def fit_frame_to_window(frame, window_width: int, window_height: int) -> object:
    frame_height, frame_width = frame.shape[:2]
    scale = min(window_width / frame_width, window_height / frame_height)
    scaled_width = max(1, int(frame_width * scale))
    scaled_height = max(1, int(frame_height * scale))
    resized = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA)

    canvas = cv2.copyMakeBorder(
        resized,
        top=(window_height - scaled_height) // 2,
        bottom=window_height - scaled_height - (window_height - scaled_height) // 2,
        left=(window_width - scaled_width) // 2,
        right=window_width - scaled_width - (window_width - scaled_width) // 2,
        borderType=cv2.BORDER_CONSTANT,
        value=(18, 18, 18),
    )
    return canvas


def main() -> int:
    args = parse_args()

    if args.list_cameras:
        probes = probe_cameras(args.width, args.height, args.fps)
        print_camera_table(probes)
        return 0

    weights = args.weights.resolve()
    if not weights.is_file():
        print(f"Error: weights file not found: {weights}", file=sys.stderr)
        return 1

    try:
        model = YOLO(str(weights))
    except Exception as exc:
        print(f"Error: failed to load model: {exc}", file=sys.stderr)
        return 1

    try:
        cap, frame, backend = open_camera(args.camera_index, args.width, args.height, args.fps)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Running live detection on camera {args.camera_index}. Press Q to quit.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, args.window_width, args.window_height)

    loop_counter = 0
    loop_started = time.perf_counter()
    loop_fps = 0.0

    try:
        while True:
            infer_started = time.perf_counter()
            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )
            infer_ms = (time.perf_counter() - infer_started) * 1000.0
            result = results[0]
            detection_count = 0 if result.boxes is None else len(result.boxes)

            plotted = result.plot()
            annotated = draw_overlay(
                plotted,
                camera_index=args.camera_index,
                backend=backend,
                weights=weights,
                loop_fps=loop_fps,
                infer_ms=infer_ms,
                detection_count=detection_count,
            )
            display_frame = fit_frame_to_window(
                annotated,
                window_width=args.window_width,
                window_height=args.window_height,
            )
            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            ok, next_frame = cap.read()
            if not ok or next_frame is None:
                raise RuntimeError("Camera stream ended unexpectedly while reading frames.")
            frame = next_frame

            loop_counter += 1
            now = time.perf_counter()
            elapsed = now - loop_started
            if elapsed >= 1.0:
                loop_fps = loop_counter / elapsed
                loop_counter = 0
                loop_started = now
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
