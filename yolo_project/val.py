from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
from .paths import ACTIVE_DATASET_YAML, RUNS_DIR
DATASET_YAML = ACTIVE_DATASET_YAML
DEFAULT_MODEL_PATH = RUNS_DIR / "train_meter" / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the YOLOv8 meter detector.")
    parser.add_argument("--weights", default=str(DEFAULT_MODEL_PATH), help="Path to detector weights.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--device", default=None, help="Validation device, for example cpu or 0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    val_args = {
        "data": str(DATASET_YAML),
        "split": args.split,
        "imgsz": args.imgsz,
    }
    if args.device:
        val_args["device"] = args.device
    metrics = model.val(**val_args)
    print(metrics.results_dict)


if __name__ == "__main__":
    main()
