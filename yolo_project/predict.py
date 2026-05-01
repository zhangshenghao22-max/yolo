from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
from .paths import ACTIVE_DATASET_DIR, RUNS_DIR
DEFAULT_MODEL_PATH = RUNS_DIR / "train_meter" / "weights" / "best.pt"
DEFAULT_SOURCE = ACTIVE_DATASET_DIR / "images" / "test"
PROJECT_DIR = RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run raw YOLOv8 meter detection.")
    parser.add_argument("--weights", default=str(DEFAULT_MODEL_PATH), help="Path to detector weights.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Image, folder, or video source.")
    parser.add_argument("--imgsz", type=int, default=640, help="Prediction image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", default=None, help="Prediction device, for example cpu or 0.")
    parser.add_argument("--name", default="detect_meter", help="Run name under runs/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)

    predict_args = {
        "source": args.source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "save": True,
        "project": str(PROJECT_DIR),
        "name": args.name,
    }
    if args.device:
        predict_args["device"] = args.device

    model.predict(**predict_args)


if __name__ == "__main__":
    main()
