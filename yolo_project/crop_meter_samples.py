from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .meter_pipeline import crop_box, expand_box, list_image_files, load_image, save_image


ROOT = Path(__file__).resolve().parent
from .paths import ACTIVE_DATASET_DIR, RUNS_DIR
DEFAULT_WEIGHTS = RUNS_DIR / "train_labelme_20260427_1" / "weights" / "best.pt"
DEFAULT_SOURCE = ACTIVE_DATASET_DIR / "images" / "train"
DEFAULT_OUTPUT_DIR = RUNS_DIR / "calibration_samples"

METER_CLASSES = {
    "voltage": 0,
    "current": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crop voltage/current meter samples for calibration.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to YOLO detector weights.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Image file or folder to process.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for cropped samples.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Prediction image size.")
    parser.add_argument("--device", default=None, help="Prediction device, for example cpu or 0.")
    parser.add_argument("--max-per-meter", type=int, default=3, help="Maximum crops to save for each meter type.")
    parser.add_argument("--margin", type=float, default=0.12, help="Crop margin ratio around the detected meter box.")
    return parser.parse_args()


def relative_image_name(image_path: Path, source_root: Path) -> str:
    if source_root.is_file():
        return image_path.name
    return image_path.relative_to(source_root).as_posix()


def best_box_for_class(result, class_id: int) -> tuple[np.ndarray, float] | None:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None

    cls = boxes.cls.detach().cpu().numpy().astype(int)
    conf = boxes.conf.detach().cpu().numpy()
    xyxy = boxes.xyxy.detach().cpu().numpy()
    indexes = np.flatnonzero(cls == class_id)
    if indexes.size == 0:
        return None

    best_index = int(indexes[np.argmax(conf[indexes])])
    return xyxy[best_index], float(conf[best_index])


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    image_paths = list_image_files(source_path)
    if not image_paths:
        raise SystemExit(f"No images found in source: {source_path}")
    if args.max_per_meter <= 0:
        raise SystemExit("--max-per-meter must be positive.")

    model = YOLO(args.weights)
    output_dir = Path(args.output_dir)
    for meter_type in METER_CLASSES:
        (output_dir / meter_type).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    saved_counts = {meter_type: 0 for meter_type in METER_CLASSES}

    for image_path in image_paths:
        if all(count >= args.max_per_meter for count in saved_counts.values()):
            break

        image = load_image(image_path)
        image_name = relative_image_name(image_path, source_path)
        if image is None:
            rows.append(
                {
                    "image": image_name,
                    "meter_type": "",
                    "det_conf": "",
                    "crop_path": "",
                    "status": "image_load_failed",
                }
            )
            continue

        predict_args = {
            "source": image,
            "conf": args.conf,
            "imgsz": args.imgsz,
            "verbose": False,
        }
        if args.device:
            predict_args["device"] = args.device
        result = model.predict(**predict_args)[0]

        for meter_type, class_id in METER_CLASSES.items():
            if saved_counts[meter_type] >= args.max_per_meter:
                continue

            detection = best_box_for_class(result, class_id)
            if detection is None:
                rows.append(
                    {
                        "image": image_name,
                        "meter_type": meter_type,
                        "det_conf": "",
                        "crop_path": "",
                        "status": "no_detection",
                    }
                )
                continue

            raw_box, det_conf = detection
            expanded_box = expand_box(raw_box, image.shape, margin_ratio=args.margin)
            crop = crop_box(image, expanded_box)
            if crop.size == 0:
                rows.append(
                    {
                        "image": image_name,
                        "meter_type": meter_type,
                        "det_conf": f"{det_conf:.6f}",
                        "crop_path": "",
                        "status": "crop_failed",
                    }
                )
                continue

            saved_counts[meter_type] += 1
            crop_name = f"{image_path.stem}_{meter_type}_{saved_counts[meter_type]:02d}.jpg"
            crop_path = output_dir / meter_type / crop_name
            save_image(crop_path, crop)
            rows.append(
                {
                    "image": image_name,
                    "meter_type": meter_type,
                    "det_conf": f"{det_conf:.6f}",
                    "crop_path": str(crop_path),
                    "status": "ok",
                }
            )

    index_path = output_dir / "index.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "meter_type", "det_conf", "crop_path", "status"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved calibration crops to: {output_dir}")
    print(f"Saved index to: {index_path}")
    print(f"voltage={saved_counts['voltage']} current={saved_counts['current']}")


if __name__ == "__main__":
    main()
