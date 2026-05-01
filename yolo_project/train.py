from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
from .paths import ACTIVE_DATASET_YAML, DEFAULT_BASE_MODEL, RUNS_DIR
DATASET_YAML = ACTIVE_DATASET_YAML
PROJECT_DIR = RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the YOLOv8 meter detector.")
    parser.add_argument("--model", default=str(DEFAULT_BASE_MODEL), help="Base YOLOv8 checkpoint.")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers.")
    parser.add_argument("--device", default=None, help="Training device, for example cpu or 0.")
    parser.add_argument("--name", default="train_meter", help="Run name under runs/.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    train_args = {
        "data": str(DATASET_YAML),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": str(PROJECT_DIR),
        "name": args.name,
        "degrees": 3.0,
        "translate": 0.05,
        "scale": 0.10,
        "shear": 0.0,
        "perspective": 0.0005,
        "fliplr": 0.0,
        "flipud": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.3,
        "mosaic": 0.0,
        "mixup": 0.0,
    }

    if args.device:
        train_args["device"] = args.device

    model.train(**train_args)


if __name__ == "__main__":
    main()
