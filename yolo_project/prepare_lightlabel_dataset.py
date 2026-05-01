from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
from .paths import ACTIVE_DATASET_DIR, DATASETS_DIR, PROJECT_ROOT
DEFAULT_IMAGE_DIR = DATASETS_DIR / "WIN_20260421_18_18_08_Pro"
DEFAULT_JSON_DIR = DATASETS_DIR / "lightlabel" / "lightlabel"
DATA_DIR = ACTIVE_DATASET_DIR
IMAGES_DIR = DATA_DIR / "images"
LABELS_DIR = DATA_DIR / "labels"
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LightLabel/LabelMe JSON annotations into a YOLO dataset and split it."
    )
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGE_DIR, help="Directory containing source JPG images.")
    parser.add_argument("--json-dir", type=Path, default=DEFAULT_JSON_DIR, help="Directory containing LabelMe-style JSON files.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for the split.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Training split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Test split ratio.")
    parser.add_argument("--summary", type=Path, default=PROJECT_ROOT / "local" / "logs" / "lightlabel_prepare_summary.json", help="Where to write the conversion summary JSON.")
    return parser.parse_args()


def clear_split_dirs() -> None:
    for base in (IMAGES_DIR, LABELS_DIR):
        for split in SPLITS:
            split_dir = base / split
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)


def yolo_line_from_shape(shape: dict, image_width: int, image_height: int, class_index: int) -> str:
    if shape.get("shape_type") != "rectangle":
        raise ValueError(f"Unsupported shape_type {shape.get('shape_type')!r}; only rectangle is supported.")

    points = shape.get("points", [])
    if len(points) != 2:
        raise ValueError(f"Rectangle annotation must contain exactly 2 points, got {len(points)}.")

    (x1, y1), (x2, y2) = points
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise ValueError("Encountered a zero-area rectangle annotation.")

    x_center = (left + right) / 2.0 / image_width
    y_center = (top + bottom) / 2.0 / image_height
    box_width = width / image_width
    box_height = height / image_height
    return f"{class_index} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def compute_split_sizes(total: int, train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, int]:
    if total <= 0:
        raise ValueError("Need at least one matched image/annotation pair.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError("train-ratio + val-ratio + test-ratio must equal 1.0")

    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = total - train_count - val_count

    if train_count == 0 or val_count == 0 or test_count == 0:
        raise ValueError("Split ratios produced an empty split. Adjust the ratios or provide more data.")

    return {"train": train_count, "val": val_count, "test": test_count}


def assign_splits(stems: list[str], seed: int, train_ratio: float, val_ratio: float, test_ratio: float) -> dict[str, str]:
    shuffled = list(stems)
    random.Random(seed).shuffle(shuffled)
    sizes = compute_split_sizes(len(shuffled), train_ratio, val_ratio, test_ratio)

    split_map: dict[str, str] = {}
    cursor = 0
    for split in SPLITS:
        count = sizes[split]
        for stem in shuffled[cursor : cursor + count]:
            split_map[stem] = split
        cursor += count
    return split_map


def write_dataset_yaml(class_names: list[str]) -> None:
    dataset = {
        "path": ".",
        "train": "data/images/train",
        "val": "data/images/val",
        "test": "data/images/test",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    with (ROOT / "dataset.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dataset, handle, sort_keys=False, allow_unicode=False)


def main() -> None:
    args = parse_args()
    image_dir = args.images.resolve()
    json_dir = args.json_dir.resolve()

    if not image_dir.is_dir():
        raise SystemExit(f"Image directory does not exist: {image_dir}")
    if not json_dir.is_dir():
        raise SystemExit(f"JSON directory does not exist: {json_dir}")

    image_paths = {path.stem: path for path in sorted(image_dir.glob("*.jpg"))}
    json_paths = {path.stem: path for path in sorted(json_dir.glob("*.json"))}

    matched_stems = sorted(set(image_paths) & set(json_paths))
    missing_json = sorted(set(image_paths) - set(json_paths))
    extra_json = sorted(set(json_paths) - set(image_paths))

    if not matched_stems:
        raise SystemExit("No matching image/json pairs were found.")

    raw_annotations: dict[str, dict] = {}
    class_counter: Counter[str] = Counter()
    for stem in matched_stems:
        data = json.loads(json_paths[stem].read_text(encoding="utf-8"))
        raw_annotations[stem] = data
        for shape in data.get("shapes", []):
            class_counter[shape["label"]] += 1

    class_names = sorted(class_counter)
    class_to_index = {name: index for index, name in enumerate(class_names)}
    split_map = assign_splits(matched_stems, args.seed, args.train_ratio, args.val_ratio, args.test_ratio)

    clear_split_dirs()

    split_counts: Counter[str] = Counter()
    image_class_presence: Counter[str] = Counter()
    for stem in matched_stems:
        image_path = image_paths[stem]
        annotation = raw_annotations[stem]
        image_width = int(annotation["imageWidth"])
        image_height = int(annotation["imageHeight"])
        split = split_map[stem]

        image_dest = IMAGES_DIR / split / image_path.name
        label_dest = LABELS_DIR / split / f"{stem}.txt"

        shutil.copy2(image_path, image_dest)

        lines: list[str] = []
        labels_seen_in_image: set[str] = set()
        for shape in annotation.get("shapes", []):
            label = shape["label"]
            labels_seen_in_image.add(label)
            lines.append(yolo_line_from_shape(shape, image_width, image_height, class_to_index[label]))

        label_dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        split_counts[split] += 1
        for label in labels_seen_in_image:
            image_class_presence[label] += 1

    write_dataset_yaml(class_names)

    summary = {
        "image_dir": str(image_dir),
        "json_dir": str(json_dir),
        "matched_image_count": len(matched_stems),
        "missing_json_count": len(missing_json),
        "missing_json": missing_json,
        "extra_json_count": len(extra_json),
        "extra_json": extra_json,
        "class_names": class_names,
        "box_count_by_class": dict(class_counter),
        "image_count_by_class_presence": dict(image_class_presence),
        "split_counts": dict(split_counts),
        "seed": args.seed,
    }

    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
