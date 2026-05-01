from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .meter_pipeline import list_image_files, load_image, load_meter_config, read_meter_from_box, save_image


ROOT = Path(__file__).resolve().parent
from .paths import ACTIVE_DATASET_DIR, METER_CONFIGS_DIR, RUNS_DIR
DEFAULT_WEIGHTS = RUNS_DIR / "train_labelme_20260427_1" / "weights" / "best.pt"
DEFAULT_SOURCE = ACTIVE_DATASET_DIR / "images" / "test"
DEFAULT_VOLTAGE_CONFIG = METER_CONFIGS_DIR / "meter_config_voltage.yaml"
DEFAULT_CURRENT_CONFIG = METER_CONFIGS_DIR / "meter_config_current.yaml"
DEFAULT_OUTPUT = RUNS_DIR / "readings" / "dual_predictions.csv"
DEFAULT_DEBUG_DIR = RUNS_DIR / "readings" / "dual_debug"

METER_SPECS = {
    "voltage": {"class_id": 0, "unit": "V"},
    "current": {"class_id": 1, "unit": "A"},
}

FIELDNAMES = [
    "image",
    "meter_type",
    "value",
    "unit",
    "det_conf",
    "status",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "pointer_angle",
    "pointer_method",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read voltage and current meters from the same image.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to YOLO detector weights.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Image file or folder to process.")
    parser.add_argument("--voltage-config", default=str(DEFAULT_VOLTAGE_CONFIG), help="Voltage meter config path.")
    parser.add_argument("--current-config", default=str(DEFAULT_CURRENT_CONFIG), help="Current meter config path.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output CSV path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Prediction image size.")
    parser.add_argument("--device", default=None, help="Prediction device, for example cpu or 0.")
    parser.add_argument("--margin", type=float, default=0.12, help="Crop margin ratio around each detected meter box.")
    parser.add_argument("--save-debug", action="store_true", help="Save rectified debug overlays.")
    parser.add_argument("--debug-dir", default=str(DEFAULT_DEBUG_DIR), help="Directory for debug images.")
    return parser.parse_args()


def relative_image_name(image_path: Path, source_root: Path) -> str:
    if source_root.is_file():
        return image_path.name
    return image_path.relative_to(source_root).as_posix()


def debug_name(image_name: str, meter_type: str) -> str:
    safe_name = image_name.replace("/", "__").replace("\\", "__")
    return f"{Path(safe_name).stem}_{meter_type}_debug.png"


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


def empty_row(image_name: str, meter_type: str, unit: str, status: str) -> dict[str, str]:
    return {
        "image": image_name,
        "meter_type": meter_type,
        "value": "",
        "unit": unit,
        "det_conf": "",
        "status": status,
        "bbox_x1": "",
        "bbox_y1": "",
        "bbox_x2": "",
        "bbox_y2": "",
        "pointer_angle": "",
        "pointer_method": "",
    }


def result_row(image_name: str, meter_type: str, unit: str, result) -> dict[str, str]:
    bbox = result.bbox or ("", "", "", "")
    value = "" if result.value is None else f"{result.value:.6f}"
    det_conf = "" if result.det_conf is None else f"{result.det_conf:.6f}"
    pointer_angle = "" if result.pointer_angle is None else f"{result.pointer_angle:.6f}"
    return {
        "image": image_name,
        "meter_type": meter_type,
        "value": value,
        "unit": unit,
        "det_conf": det_conf,
        "status": result.status,
        "bbox_x1": str(bbox[0]),
        "bbox_y1": str(bbox[1]),
        "bbox_x2": str(bbox[2]),
        "bbox_y2": str(bbox[3]),
        "pointer_angle": pointer_angle,
        "pointer_method": result.pointer_method or "",
    }


def load_configs(args: argparse.Namespace):
    try:
        return {
            "voltage": load_meter_config(Path(args.voltage_config)),
            "current": load_meter_config(Path(args.current_config)),
        }
    except FileNotFoundError as exc:
        raise SystemExit(f"Missing calibration config: {exc.filename}") from exc
    except ValueError as exc:
        raise SystemExit(f"Invalid calibration config: {exc}") from exc


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    image_paths = list_image_files(source_path)
    if not image_paths:
        raise SystemExit(f"No images found in source: {source_path}")

    configs = load_configs(args)
    model = YOLO(args.weights)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    debug_dir = Path(args.debug_dir)
    if args.save_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    ok_count = 0
    fail_count = 0

    for image_path in image_paths:
        image_name = relative_image_name(image_path, source_path)
        image = load_image(image_path)
        if image is None:
            for meter_type, spec in METER_SPECS.items():
                rows.append(empty_row(image_name, meter_type, spec["unit"], "image_load_failed"))
                fail_count += 1
            continue

        predict_args = {
            "source": image,
            "conf": args.conf,
            "imgsz": args.imgsz,
            "verbose": False,
        }
        if args.device:
            predict_args["device"] = args.device
        prediction = model.predict(**predict_args)[0]

        for meter_type, spec in METER_SPECS.items():
            unit = spec["unit"]
            detection = best_box_for_class(prediction, int(spec["class_id"]))
            if detection is None:
                rows.append(empty_row(image_name, meter_type, unit, "no_detection"))
                fail_count += 1
                continue

            raw_box, det_conf = detection
            result = read_meter_from_box(
                image,
                raw_box,
                configs[meter_type],
                det_conf=det_conf,
                margin_ratio=args.margin,
            )
            rows.append(result_row(image_name, meter_type, unit, result))
            if result.status == "ok":
                ok_count += 1
            else:
                fail_count += 1

            if args.save_debug and result.debug_image is not None:
                debug_path = debug_dir / debug_name(image_name, meter_type)
                save_image(debug_path, result.debug_image)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved predictions to: {output_path}")
    print(f"images={len(image_paths)} meter_rows={len(rows)} ok={ok_count} failed={fail_count}")


if __name__ == "__main__":
    main()
