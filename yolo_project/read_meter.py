from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

from .meter_pipeline import list_image_files, load_image, load_meter_config, read_meter_from_image, save_image


ROOT = Path(__file__).resolve().parent
from .paths import ACTIVE_DATASET_DIR, METER_CONFIGS_DIR, RUNS_DIR
DEFAULT_WEIGHTS = RUNS_DIR / "train_meter" / "weights" / "best.pt"
DEFAULT_SOURCE = ACTIVE_DATASET_DIR / "images" / "test"
DEFAULT_CONFIG = METER_CONFIGS_DIR / "meter_config.yaml"
DEFAULT_OUTPUT = RUNS_DIR / "readings" / "predictions.csv"
DEFAULT_DEBUG_DIR = RUNS_DIR / "readings" / "debug"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read values from analog meter images.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to detector weights.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Image file or folder to process.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to meter_config.yaml.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output CSV path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold.")
    parser.add_argument("--device", default=None, help="Prediction device, for example cpu or 0.")
    parser.add_argument("--save-debug", action="store_true", help="Save rectified debug overlays.")
    parser.add_argument("--debug-dir", default=str(DEFAULT_DEBUG_DIR), help="Directory for debug images.")
    return parser.parse_args()


def relative_image_name(image_path: Path, source_root: Path) -> str:
    if source_root.is_file():
        return image_path.name
    return image_path.relative_to(source_root).as_posix()


def debug_name(image_name: str) -> str:
    return image_name.replace("/", "__").replace("\\", "__")


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    image_paths = list_image_files(source_path)
    if not image_paths:
        raise SystemExit(f"No images found in source: {source_path}")

    config = load_meter_config(Path(args.config))
    model = YOLO(args.weights)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    debug_dir = Path(args.debug_dir)
    if args.save_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    ok_count = 0
    fail_count = 0

    for image_path in image_paths:
        image = load_image(image_path)
        image_name = relative_image_name(image_path, source_path)
        if image is None:
            rows.append({"image": image_name, "value": "", "det_conf": "", "status": "image_load_failed"})
            fail_count += 1
            continue

        result = read_meter_from_image(image, model, config, conf_threshold=args.conf, device=args.device)
        value_text = "" if result.value is None else f"{result.value:.6f}"
        conf_text = "" if result.det_conf is None else f"{result.det_conf:.6f}"
        rows.append(
            {
                "image": image_name,
                "value": value_text,
                "det_conf": conf_text,
                "status": result.status,
            }
        )

        if result.status == "ok":
            ok_count += 1
        else:
            fail_count += 1

        if args.save_debug and result.debug_image is not None:
            debug_path = debug_dir / f"{Path(debug_name(image_name)).stem}_debug.png"
            save_image(debug_path, result.debug_image)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "value", "det_conf", "status"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved predictions to: {output_path}")
    print(f"images={len(rows)} ok={ok_count} failed={fail_count}")


if __name__ == "__main__":
    main()
