# Data and Artifact Layout

This repository keeps source code and small configuration files in Git. Large local files stay under `local/` and are ignored by Git.

## Local-only folders

- `local/datasets/data`: active YOLO dataset used by `dataset.yaml`.
- `local/datasets/lightlabel`: original LabelMe/LightLabel JSON annotations.
- `local/datasets/WIN_20260421_18_18_08_Pro`: original extracted indicator-light frames.
- `local/runs`: training, validation, prediction, calibration, and reading outputs.
- `local/models`: base weights and other model files.
- `local/dist`: portable packages and exported model bundles.
- `local/logs`: temporary debug logs and one-off run scripts.

## Git-tracked files

- `yolo_project/`: Python implementation.
- Root `*.py`: compatibility wrappers for old commands.
- `configs/`: dataset templates, meter calibration configs, simulator specs.
- `assets/` and `tupian/`: small simulator/reference assets needed by the app.
