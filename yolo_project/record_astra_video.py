from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
from .paths import CAPTURES_DIR
DEFAULT_OUTPUT_DIR = CAPTURES_DIR / "videos"
WINDOW_NAME = "ASTRA Pro RGB Recorder"
PROBE_RANGE = range(6)


@dataclass
class CameraProbe:
    index: int
    backend: str
    opened: bool
    readable: bool
    width: int
    height: int
    note: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record RGB video from an ASTRA Pro camera using OpenCV."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="Camera index to open. If omitted, only auto-select when exactly one camera is readable.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe camera indices 0..5 and print which ones can be opened and read.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height.")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested capture FPS.")
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="OpenCV fourcc codec used for the output .mp4 file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where recorded videos are saved.",
    )
    parser.add_argument(
        "--output-name",
        default="session",
        help="Name suffix for the output file.",
    )
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive integers.")
    if args.fps <= 0:
        parser.error("--fps must be greater than 0.")
    if len(args.codec) != 4:
        parser.error("--codec must be a four-character code such as mp4v.")

    return args


def sanitize_output_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value.strip())
    cleaned = cleaned.strip("_")
    return cleaned or "session"


def shorten_path(path: Path, max_length: int = 64) -> str:
    text = str(path)
    if len(text) <= max_length:
        return text
    return "..." + text[-(max_length - 3) :]


def read_warm_frame(cap: cv2.VideoCapture, attempts: int = 10) -> tuple[bool, object]:
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None:
            return ok, frame
        time.sleep(0.05)
    return False, None


@contextmanager
def suppress_opencv_warnings():
    logging_module = getattr(getattr(cv2, "utils", None), "logging", None)
    if (
        logging_module is None
        or not hasattr(logging_module, "getLogLevel")
        or not hasattr(logging_module, "setLogLevel")
    ):
        yield
        return

    previous_level = logging_module.getLogLevel()
    logging_module.setLogLevel(logging_module.LOG_LEVEL_ERROR)
    try:
        yield
    finally:
        logging_module.setLogLevel(previous_level)


def _open_with_backend(index: int, backend: int | None, width: int, height: int, fps: float) -> cv2.VideoCapture:
    with suppress_opencv_warnings():
        if backend is None:
            cap = cv2.VideoCapture(index)
        else:
            cap = cv2.VideoCapture(index, backend)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def open_camera(index: int, width: int, height: int, fps: float) -> tuple[cv2.VideoCapture, object, str]:
    attempts = [
        (cv2.CAP_DSHOW, "CAP_DSHOW"),
        (None, "CAP_ANY"),
    ]
    errors: list[str] = []

    for backend, backend_name in attempts:
        cap = _open_with_backend(index, backend, width, height, fps)
        if not cap.isOpened():
            cap.release()
            errors.append(f"{backend_name}: open failed")
            continue

        ok, frame = read_warm_frame(cap)
        if ok:
            return cap, frame, backend_name

        cap.release()
        errors.append(f"{backend_name}: frame read failed")

    error_text = "; ".join(errors) if errors else "Unknown camera error"
    raise RuntimeError(f"Unable to open camera index {index}. {error_text}")


def probe_camera(index: int, width: int, height: int, fps: float) -> CameraProbe:
    try:
        cap, frame, backend = open_camera(index, width, height, fps)
    except RuntimeError as exc:
        return CameraProbe(
            index=index,
            backend="-",
            opened=False,
            readable=False,
            width=0,
            height=0,
            note=str(exc),
        )

    frame_height, frame_width = frame.shape[:2]
    cap.release()
    return CameraProbe(
        index=index,
        backend=backend,
        opened=True,
        readable=True,
        width=frame_width,
        height=frame_height,
    )


def probe_cameras(width: int, height: int, fps: float) -> list[CameraProbe]:
    return [probe_camera(index, width, height, fps) for index in PROBE_RANGE]


def print_camera_table(probes: list[CameraProbe]) -> None:
    print(f"{'INDEX':<7}{'BACKEND':<12}{'OPENED':<8}{'READABLE':<10}{'SIZE':<12}NOTE")
    for probe in probes:
        size = f"{probe.width}x{probe.height}" if probe.readable else "-"
        note = probe.note if probe.note else "-"
        print(
            f"{probe.index:<7}{probe.backend:<12}{str(probe.opened):<8}"
            f"{str(probe.readable):<10}{size:<12}{note}"
        )


def resolve_camera_index(args: argparse.Namespace, probes: list[CameraProbe]) -> int:
    if args.camera_index is not None:
        return args.camera_index

    readable = [probe for probe in probes if probe.readable]
    if len(readable) == 1:
        selected = readable[0].index
        print(f"Selected the only readable camera: index {selected}")
        return selected

    print_camera_table(probes)
    if not readable:
        raise RuntimeError("No readable cameras were found. Check the ASTRA Pro connection and try again.")

    raise RuntimeError(
        "Multiple readable cameras were found. Re-run with --camera-index <N> to choose the ASTRA Pro manually."
    )


def make_output_path(output_dir: Path, output_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = sanitize_output_name(output_name)
    return output_dir / f"{timestamp}_{safe_name}.mp4"


def draw_overlay(
    frame,
    camera_index: int,
    backend: str,
    preview_fps: float,
    recording: bool,
    output_label: str,
) -> object:
    overlay = frame.copy()
    lines = [
        f"Camera Index: {camera_index}",
        f"Backend: {backend}",
        f"Frame Size: {frame.shape[1]}x{frame.shape[0]}",
        f"Preview FPS: {preview_fps:.1f}",
        f"Status: {'RECORDING' if recording else 'IDLE'}",
        f"Output: {output_label}",
        "Keys: R start/stop recording | Q quit",
    ]

    block_height = 30 + 28 * len(lines)
    cv2.rectangle(overlay, (10, 10), (frame.shape[1] - 10, min(block_height, frame.shape[0] - 10)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    text_color = (30, 220, 30) if recording else (255, 255, 255)
    y = 40
    for index, line in enumerate(lines):
        color = text_color if index == 4 else (255, 255, 255)
        cv2.putText(
            frame,
            line,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 28

    return frame


def create_writer(path: Path, codec: str, fps: float, frame_width: int, frame_height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (frame_width, frame_height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(
            f"Unable to create video writer for {path}. Try a different --codec or output directory."
        )
    return writer


def run_preview(args: argparse.Namespace, camera_index: int) -> int:
    cap, frame, backend = open_camera(camera_index, args.width, args.height, args.fps)
    writer: cv2.VideoWriter | None = None
    output_path: Path | None = None
    recording = False
    fps_frame_counter = 0
    fps_window_started = time.perf_counter()
    preview_fps = 0.0

    print("Preview opened. Press R to start/stop recording, Q to quit.")

    try:
        while True:
            display_frame = frame.copy()
            output_label = str(output_path) if output_path else str(args.output_dir)
            annotated = draw_overlay(
                display_frame,
                camera_index=camera_index,
                backend=backend,
                preview_fps=preview_fps,
                recording=recording,
                output_label=shorten_path(Path(output_label)),
            )
            cv2.imshow(WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                if recording:
                    assert writer is not None
                    writer.release()
                    writer = None
                    print(f"Saved recording to {output_path}")
                    output_path = None
                    recording = False
                else:
                    output_path = make_output_path(args.output_dir, args.output_name)
                    writer = create_writer(
                        path=output_path,
                        codec=args.codec,
                        fps=args.fps,
                        frame_width=frame.shape[1],
                        frame_height=frame.shape[0],
                    )
                    print(f"Recording started: {output_path}")
                    recording = True

            if recording:
                assert writer is not None
                writer.write(frame)

            fps_frame_counter += 1
            now = time.perf_counter()
            elapsed = now - fps_window_started
            if elapsed >= 1.0:
                preview_fps = fps_frame_counter / elapsed
                fps_frame_counter = 0
                fps_window_started = now

            ok, next_frame = cap.read()
            if not ok or next_frame is None:
                raise RuntimeError("Camera stream ended unexpectedly while reading frames.")
            frame = next_frame
    finally:
        if writer is not None:
            writer.release()
            print(f"Saved recording to {output_path}")
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    args = parse_args()

    if args.list_cameras:
        probes = probe_cameras(args.width, args.height, args.fps)
        print_camera_table(probes)
        return 0

    try:
        if args.camera_index is None:
            probes = probe_cameras(args.width, args.height, args.fps)
            camera_index = resolve_camera_index(args, probes)
        else:
            camera_index = args.camera_index
        return run_preview(args, camera_index)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
