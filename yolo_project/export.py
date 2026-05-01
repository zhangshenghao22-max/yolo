from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
from .paths import RUNS_DIR
DEFAULT_MODEL_PATH = RUNS_DIR / "train_meter" / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the trained YOLOv8 detector.")
    parser.add_argument("--weights", default=str(DEFAULT_MODEL_PATH), help="Path to detector weights.")
    parser.add_argument("--format", default="onnx", help="Export format.")
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size.")
    parser.add_argument("--device", default=None, help="Export device, for example cpu or 0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    export_args = {
        "format": args.format,
        "imgsz": args.imgsz,
    }
    if args.device:
        export_args["device"] = args.device
    model.export(**export_args)


if __name__ == "__main__":
    main()
