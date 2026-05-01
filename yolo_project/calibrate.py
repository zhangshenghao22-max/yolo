from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .meter_pipeline import (
    MeterConfig,
    angle_from_center,
    find_outer_quad,
    load_image,
    resize_square,
    save_image,
    save_meter_config,
    warp_square,
)


ROOT = Path(__file__).resolve().parent
from .paths import METER_CONFIGS_DIR, RUNS_DIR
DEFAULT_SAMPLE = Path(__file__).resolve().parent / "31503be89329fd57459f58b616ec1ee3.png"
DEFAULT_OUTPUT = METER_CONFIGS_DIR / "meter_config.yaml"
DEFAULT_PREVIEW = RUNS_DIR / "calibration" / "canonical_meter.png"
WINDOW_NAME = "Meter Calibration"


class ClickCollector:
    def __init__(self, image):
        self.image = image
        self.points: list[tuple[int, int]] = []

    def callback(self, event, x, y, _flags, _userdata) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 3:
            self.points.append((int(x), int(y)))

    def render(self):
        canvas = self.image.copy()
        labels = ["center", "zero", "full"]
        for index, point in enumerate(self.points):
            cv2.circle(canvas, point, 5, (0, 255, 255), thickness=-1)
            cv2.putText(
                canvas,
                labels[index],
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            "Click center, zero tip, full tip. S=save U=undo R=reset Q=quit",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            lineType=cv2.LINE_AA,
        )
        return canvas


def parse_args() -> argparse.Namespace:
    default_image = str(DEFAULT_SAMPLE) if DEFAULT_SAMPLE.exists() else None
    parser = argparse.ArgumentParser(description="Calibrate the fixed analog meter geometry.")
    parser.add_argument("--image", default=default_image, help="Reference image for calibration.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output meter_config.yaml path.")
    parser.add_argument("--preview-out", default=str(DEFAULT_PREVIEW), help="Where to save the rectified calibration preview.")
    parser.add_argument("--canonical-size", type=int, default=512, help="Canonical square size.")
    parser.add_argument(
        "--rectify-mode",
        default="auto",
        choices=["auto", "resize"],
        help="Use perspective auto-rectification or resize the detected/cropped meter directly.",
    )
    parser.add_argument("--min-value", type=float, default=0.0, help="Minimum meter value.")
    parser.add_argument("--max-value", type=float, default=450.0, help="Maximum meter value.")
    parser.add_argument("--center", nargs=2, type=float, help="Manual center point on the rectified image.")
    parser.add_argument("--zero-tip", nargs=2, type=float, help="Manual minimum pointer tip on the rectified image.")
    parser.add_argument("--full-tip", nargs=2, type=float, help="Manual maximum pointer tip on the rectified image.")
    return parser.parse_args()


def collect_points_interactively(image) -> list[tuple[int, int]]:
    collector = ClickCollector(image)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, collector.callback)

    while True:
        cv2.imshow(WINDOW_NAME, collector.render())
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Calibration canceled.")
        if key == ord("u") and collector.points:
            collector.points.pop()
        if key == ord("r"):
            collector.points.clear()
        if key == ord("s") and len(collector.points) == 3:
            cv2.destroyAllWindows()
            return collector.points


def main() -> None:
    args = parse_args()
    if not args.image:
        raise SystemExit("No calibration image provided. Use --image <path>.")

    image_path = Path(args.image)
    image = load_image(image_path)
    if image is None:
        raise SystemExit(f"Unable to read calibration image: {image_path}")

    rectify_mode = args.rectify_mode
    if rectify_mode == "resize":
        canonical = resize_square(image, args.canonical_size)
    else:
        quad = find_outer_quad(image)
        if quad is None:
            print("Unable to find the meter outer frame; using resize mode for this calibration.")
            rectify_mode = "resize"
            canonical = resize_square(image, args.canonical_size)
        else:
            canonical = warp_square(image, quad, args.canonical_size)
    save_image(Path(args.preview_out), canonical)

    if args.center and args.zero_tip and args.full_tip:
        center = (float(args.center[0]), float(args.center[1]))
        zero_tip = (float(args.zero_tip[0]), float(args.zero_tip[1]))
        full_tip = (float(args.full_tip[0]), float(args.full_tip[1]))
    else:
        center_point, zero_point, full_point = collect_points_interactively(canonical)
        center = (float(center_point[0]), float(center_point[1]))
        zero_tip = (float(zero_point[0]), float(zero_point[1]))
        full_tip = (float(full_point[0]), float(full_point[1]))

    config = MeterConfig(
        min_value=args.min_value,
        max_value=args.max_value,
        center=center,
        zero_angle=angle_from_center(center, zero_tip),
        full_angle=angle_from_center(center, full_tip),
        canonical_size=args.canonical_size,
        rectify_mode=rectify_mode,
    )
    save_meter_config(Path(args.output), config)

    print(f"Saved calibration config to: {args.output}")
    print(f"Saved rectified preview to: {args.preview_out}")
    print(f"center={config.center}")
    print(f"zero_angle={config.zero_angle:.2f}")
    print(f"full_angle={config.full_angle:.2f}")
    print(f"rectify_mode={config.rectify_mode}")


if __name__ == "__main__":
    main()
