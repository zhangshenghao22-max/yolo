# YOLO Project

This repository contains YOLOv8 tooling for three related tasks:

- Indicator-light detection: `green_off`, `green_on`, `red_off`, `red_on`.
- Digit detection: numeric classes `0-9`.
- Analog meter reading: YOLO detection plus geometric pointer reading.

The repository is organized as a normal Git project: source, configs, docs, and small required assets are tracked; datasets, training outputs, models, logs, and portable packages stay under `local/` and are ignored.

## Layout

```text
yolo/
?? yolo_project/          # Python implementation package
?? configs/               # Dataset configs, meter calibration, simulator specs
?? assets/                # Small simulator assets tracked by Git
?? tupian/                # Small reference photos for simulator asset generation
?? docs/                  # Project notes and training instructions
?? scripts/               # Utility scripts
?? local/                 # Ignored local datasets, models, runs, dist, logs
?? train.py               # Compatibility wrapper
?? predict.py             # Compatibility wrapper
?? val.py                 # Compatibility wrapper
?? read_meter.py          # Compatibility wrapper
?? read_dual_meters.py    # Compatibility wrapper
?? dataset.yaml           # Active local dataset config
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Common Commands

Train with the active local dataset:

```powershell
python train.py --model local\models\yolov8n.pt --epochs 100 --imgsz 640 --batch 8 --workers 0 --device cpu
```

Run prediction:

```powershell
python predict.py --weights localuns	rain_digits_20260428_133656\weightsest.pt --source local\datasets\data\imagesal
```

Read voltage/current analog meters:

```powershell
python read_dual_meters.py --weights localuns	rain_labelme_20260427_1\weightsest.pt --save-debug
```

Run the simulator:

```powershell
python meter_simulator_app.py
```

## Notes

- Do not commit `local/`; it contains large local-only files.
- Put active YOLO images and labels under `local/datasets/data`.
- Put trained weights under `local/runs/.../weights` or `local/models`.
- See `docs/DATA_LAYOUT.md` and `docs/TRAINING.md` for details.
