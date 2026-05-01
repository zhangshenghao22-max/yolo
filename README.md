# YOLO 项目说明

这个仓库用于管理 YOLOv8 相关工具，当前包含三类任务：

- 指示灯检测：识别 `green_off`、`green_on`、`red_off`、`red_on`。
- 数字检测：识别数字类别 `0-9`。
- 指针式仪表读数：先用 YOLO 定位仪表，再用几何方法计算指针读数。

仓库只提交源码、配置、文档和少量必要资源。数据集、训练结果、模型权重、日志和打包文件统一放在 `local/`，并通过 `.gitignore` 排除，不进入 Git。

## 目录结构

```text
D:\project\yolo
|-- yolo_project/          # Python 实现代码包
|-- configs/               # 数据集配置、仪表标定配置、模拟器配置
|-- assets/                # 仪表模拟器需要的小型资源
|-- tupian/                # 生成模拟器资源用的参考图片
|-- docs/                  # 中文说明文档
|-- scripts/               # 批处理或 PowerShell 辅助脚本
|-- local/                 # 本机数据、模型、训练结果；不提交 Git
|-- train.py               # 兼容旧命令的入口脚本
|-- predict.py             # 兼容旧命令的入口脚本
|-- val.py                 # 兼容旧命令的入口脚本
|-- read_meter.py          # 单仪表读数入口
|-- read_dual_meters.py    # 电压表/电流表双仪表读数入口
|-- dataset.yaml           # 当前本机 active 数据集配置
`-- requirements.txt       # Python 依赖
```

## 安装依赖

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 常用命令

训练当前 active 数据集：

```powershell
python train.py --model local\models\yolov8n.pt --epochs 100 --imgsz 640 --batch 8 --workers 0 --device cpu
```

使用训练好的数字模型预测验证集：

```powershell
python predict.py --weights local\runs\train_digits_20260428_133656\weights\best.pt --source local\datasets\data\images\val
```

读取电压表和电流表：

```powershell
python read_dual_meters.py --weights local\runs\train_labelme_20260427_1\weights\best.pt --save-debug
```

启动仪表模拟器：

```powershell
python meter_simulator_app.py
```

## 重要约定

- 不要提交 `local/`，里面是本机数据、模型、输出和日志。
- 当前 YOLO active 数据集默认放在 `local/datasets/data`。
- 训练输出默认写入 `local/runs`。
- 模型权重可以放在 `local/runs/.../weights` 或 `local/models`。
- 文本文档统一使用 UTF-8 编码，避免中文乱码。

更多说明见：

- `docs/DATA_LAYOUT.md`
- `docs/TRAINING.md`
