from __future__ import annotations

import argparse
import csv
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
from .paths import CAPTURES_DIR
DEFAULT_OUTPUT_DIR = CAPTURES_DIR / "frames"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class ExtractionConfig:
    output_dir: Path
    sample_fps: float | None
    every_n: int | None
    jpg_quality: int
    start_sec: float
    end_sec: float | None
    limit: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract JPG frames from recorded videos for later YOLO labeling."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to a video file or a directory containing top-level videos.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory where extracted frame folders are created.",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=None,
        help="Extract frames at this sampling rate. Defaults to 2.0 when --every-n is not used.",
    )
    parser.add_argument(
        "--every-n",
        type=int,
        default=None,
        help="Extract every Nth frame inside the selected time range.",
    )
    parser.add_argument(
        "--jpg-quality",
        type=int,
        default=95,
        help="JPEG quality for saved images, from 0 to 100.",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=0.0,
        help="Start extracting at or after this timestamp in seconds.",
    )
    parser.add_argument(
        "--end-sec",
        type=float,
        default=None,
        help="Stop extracting after this timestamp in seconds.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of frames to extract per video.",
    )
    args = parser.parse_args()

    if args.sample_fps is not None and args.every_n is not None:
        parser.error("--sample-fps and --every-n are mutually exclusive.")
    if args.sample_fps is None and args.every_n is None:
        args.sample_fps = 2.0

    if args.sample_fps is not None and args.sample_fps <= 0:
        parser.error("--sample-fps must be greater than 0.")
    if args.every_n is not None and args.every_n <= 0:
        parser.error("--every-n must be a positive integer.")
    if not 0 <= args.jpg_quality <= 100:
        parser.error("--jpg-quality must be between 0 and 100.")
    if args.start_sec < 0:
        parser.error("--start-sec must be greater than or equal to 0.")
    if args.end_sec is not None and args.end_sec <= args.start_sec:
        parser.error("--end-sec must be greater than --start-sec.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer.")

    return args


def resolve_videos(source: Path) -> list[Path]:
    if source.is_file():
        return [source.resolve()]

    if not source.exists():
        raise RuntimeError(f"Source path does not exist: {source}")

    if not source.is_dir():
        raise RuntimeError(f"Source must be a file or directory: {source}")

    videos = sorted(
        path.resolve()
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise RuntimeError(f"No top-level videos found in {source}. Supported extensions: {supported}")

    return videos


def ensure_unique_output_dirs(videos: list[Path], output_root: Path) -> None:
    seen: dict[str, Path] = {}
    for video in videos:
        stem = video.stem.lower()
        if stem in seen:
            raise RuntimeError(
                "Two source videos would map to the same output folder: "
                f"{seen[stem].name} and {video.name} -> {output_root / video.stem}"
            )
        seen[stem] = video

    for video in videos:
        destination = output_root / video.stem
        if destination.exists():
            raise RuntimeError(
                f"Output folder already exists for {video.name}: {destination}. "
                "Remove it or choose a different --output-dir."
            )


def make_temp_output_dir(output_root: Path, stem: str) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    base = output_root / f"{stem}__tmp__"
    candidate = base
    counter = 1
    while candidate.exists():
        candidate = output_root / f"{stem}__tmp__{counter}"
        counter += 1
    candidate.mkdir(parents=True)
    return candidate


def should_save_by_interval(current_time: float, next_capture_time: float, epsilon: float = 1e-9) -> bool:
    return current_time + epsilon >= next_capture_time


def format_timestamp(value: float) -> str:
    return f"{value:.6f}"


def extract_video(video_path: Path, config: ExtractionConfig) -> tuple[int, Path]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if config.sample_fps is not None and native_fps <= 0:
        cap.release()
        raise RuntimeError(f"Video reports an invalid FPS and cannot be sampled by time: {video_path}")

    final_output_dir = config.output_dir / video_path.stem
    temp_output_dir = make_temp_output_dir(config.output_dir, video_path.stem)

    saved_rows: list[dict[str, str]] = []
    saved_count = 0
    frame_index = 0
    frames_in_range = 0
    next_capture_time = config.start_sec

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if native_fps > 0:
                timestamp_sec = frame_index / native_fps
            else:
                timestamp_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            if timestamp_sec < config.start_sec:
                frame_index += 1
                continue

            if config.end_sec is not None and timestamp_sec > config.end_sec:
                break

            save_frame = False
            if config.every_n is not None:
                if frames_in_range % config.every_n == 0:
                    save_frame = True
            else:
                assert config.sample_fps is not None
                if should_save_by_interval(timestamp_sec, next_capture_time):
                    save_frame = True
                    next_capture_time += 1.0 / config.sample_fps

            if save_frame:
                image_name = f"{video_path.stem}_{saved_count + 1:06d}.jpg"
                image_path = temp_output_dir / image_name
                success = cv2.imwrite(
                    str(image_path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), config.jpg_quality],
                )
                if not success:
                    raise RuntimeError(f"Failed to save frame image: {image_path}")

                saved_rows.append(
                    {
                        "image": image_name,
                        "source_video": str(video_path),
                        "frame_index": str(frame_index),
                        "timestamp_sec": format_timestamp(timestamp_sec),
                    }
                )
                saved_count += 1

                if config.limit is not None and saved_count >= config.limit:
                    break

            frame_index += 1
            frames_in_range += 1

        if saved_count == 0:
            raise RuntimeError(
                f"No frames matched the selection for {video_path.name}. "
                "Adjust the time range or sampling parameters."
            )

        csv_path = temp_output_dir / "frames.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["image", "source_video", "frame_index", "timestamp_sec"],
            )
            writer.writeheader()
            writer.writerows(saved_rows)

        temp_output_dir.rename(final_output_dir)
        return saved_count, final_output_dir
    except Exception:
        shutil.rmtree(temp_output_dir, ignore_errors=True)
        raise
    finally:
        cap.release()


def main() -> int:
    args = parse_args()
    config = ExtractionConfig(
        output_dir=args.output_dir.resolve(),
        sample_fps=args.sample_fps,
        every_n=args.every_n,
        jpg_quality=args.jpg_quality,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        limit=args.limit,
    )

    try:
        videos = resolve_videos(args.source)
        ensure_unique_output_dirs(videos, config.output_dir)

        total_frames = 0
        for video in videos:
            saved_count, output_dir = extract_video(video, config)
            total_frames += saved_count
            print(f"{video.name}: saved {saved_count} frames -> {output_dir}")

        print(f"Done. Extracted {total_frames} frames from {len(videos)} video(s).")
        return 0
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
