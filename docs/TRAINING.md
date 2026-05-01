# 训练与预测说明

## 1. 安装环境

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. 数据集配置

根目录 `dataset.yaml` 是当前 active 数据集配置，默认指向：

```text
local/datasets/data/images/train
local/datasets/data/images/val
local/datasets/data/images/test
local/datasets/data/labels/train
local/datasets/data/labels/val
local/datasets/data/labels/test
```

`configs/datasets/` 下保留了不同任务的配置模板：

- `digits.yaml`：数字检测，类别为 `0-9`。
- `lightlabel.yaml`：指示灯检测，类别为 `green_off`、`green_on`、`red_off`、`red_on`。
- `meter.yaml`：仪表相关检测，类别为 `yakuang`、`liukuang`、`dianya`、`dianliu`。

## 3. 训练

使用当前 active 数据集训练：

```powershell
python train.py --model local\models\yolov8n.pt --epochs 100 --imgsz 640 --batch 8 --workers 0 --device cpu
```

训练输出默认写到：

```text
local/runs/<训练名称>/
```

其中最重要的模型文件通常是：

```text
local/runs/<训练名称>/weights/best.pt
local/runs/<训练名称>/weights/last.pt
```

## 4. 验证

```powershell
python val.py --weights local\runs\train_digits_20260428_133656\weights\best.pt
```

## 5. 预测

```powershell
python predict.py --weights local\runs\train_digits_20260428_133656\weights\best.pt --source local\datasets\data\images\val
```

预测结果默认写到 `local/runs/`。

## 6. 仪表读数

单仪表读数：

```powershell
python read_meter.py --weights local\runs\train_meter\weights\best.pt --save-debug
```

电压表和电流表双仪表读数：

```powershell
python read_dual_meters.py --weights local\runs\train_labelme_20260427_1\weights\best.pt --save-debug
```

标定配置在：

```text
configs/meters/meter_config.yaml
configs/meters/meter_config_voltage.yaml
configs/meters/meter_config_current.yaml
```

## 7. 注意事项

- 当前环境如果没有 CUDA，会自动使用 CPU，训练速度会慢一些。
- 不要把 `local/` 中的数据、权重、日志提交到 Git。
- 文档统一使用 UTF-8，Windows 路径写在代码块或反引号中。
