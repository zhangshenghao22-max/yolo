# Training and Inference

## Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Active dataset

`dataset.yaml` points to `local/datasets/data`, which is the local active YOLO dataset. It is intentionally ignored by Git.

Dataset templates are kept in `configs/datasets/`:

- `digits.yaml`: digit detector classes `0-9`.
- `lightlabel.yaml`: indicator light classes `green_off`, `green_on`, `red_off`, `red_on`.
- `meter.yaml`: panel meter detector classes.

## Commands

The root scripts are wrappers, so existing commands still work:

```powershell
python train.py --epochs 100 --imgsz 640 --batch 8 --workers 0 --device cpu
python val.py --weights localuns	rain_digits_20260428_133656\weightsest.pt
python predict.py --weights localuns	rain_digits_20260428_133656\weightsest.pt --source local\datasets\data\imagesal
python read_dual_meters.py --save-debug
```

Outputs are written to `local/runs/` by default.
