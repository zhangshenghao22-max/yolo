from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
LOCAL_DIR = PROJECT_ROOT / "local"
DATASETS_DIR = LOCAL_DIR / "datasets"
ACTIVE_DATASET_DIR = DATASETS_DIR / "data"
RUNS_DIR = LOCAL_DIR / "runs"
MODELS_DIR = LOCAL_DIR / "models"
DIST_DIR = LOCAL_DIR / "dist"
LOGS_DIR = LOCAL_DIR / "logs"
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATASET_CONFIGS_DIR = CONFIGS_DIR / "datasets"
METER_CONFIGS_DIR = CONFIGS_DIR / "meters"
SIMULATOR_CONFIGS_DIR = CONFIGS_DIR / "simulator"
ASSETS_DIR = PROJECT_ROOT / "assets"
RAW_ASSET_PHOTOS_DIR = PROJECT_ROOT / "tupian"
CAPTURES_DIR = LOCAL_DIR / "captures"

DEFAULT_BASE_MODEL = MODELS_DIR / "yolov8n.pt"
ACTIVE_DATASET_YAML = PROJECT_ROOT / "dataset.yaml"
