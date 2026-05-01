# 数据与产物目录说明

本仓库把“可版本管理的项目文件”和“本机大文件”分开存放。

Git 只跟踪源码、配置、文档和少量必要资源。图片数据集、训练结果、模型权重、ONNX 导出文件、日志和打包文件都放在 `local/`，并被 `.gitignore` 忽略。

## `local/` 目录

```text
local/
|-- datasets/      # 本机数据集和原始标注
|-- runs/          # 训练、验证、预测、读数、标定输出
|-- models/        # 基础模型和手动保存的模型权重
|-- dist/          # portable 打包产物和导出包
`-- logs/          # 调试日志、临时脚本、历史输出摘要
```

## 主要数据位置

- `local/datasets/data`：当前 active YOLO 数据集，供根目录 `dataset.yaml` 使用。
- `local/datasets/lightlabel`：指示灯任务的 LabelMe/LightLabel 标注 JSON。
- `local/datasets/WIN_20260421_18_18_08_Pro`：指示灯任务的原始抽帧图片。
- `local/runs/train_digits_20260428_133656`：数字检测训练结果。
- `local/runs/train_lightlabel_20260422_1`：指示灯检测训练结果。
- `local/runs/train_labelme_20260427_1`：仪表检测训练结果。
- `local/runs/readings`：仪表读数 CSV、调试图和带读数的可视化图。
- `local/models/yolov8n.pt`：YOLOv8n 基础权重。

## Git 跟踪内容

```text
yolo_project/      # Python 实现
configs/           # YAML 配置
assets/            # 小型模拟器资源
tupian/            # 小型参考图片
docs/              # 中文文档
scripts/           # 辅助脚本
```

根目录的 `train.py`、`predict.py`、`val.py` 等文件是兼容入口，实际实现代码在 `yolo_project/`。

## 编码规则

- 文档和源码统一使用 UTF-8。
- 不要用会把反斜杠路径解释成转义字符的方式生成文档。
- Markdown 里的 Windows 路径建议写在代码块或反引号中，例如 `local\runs\...\best.pt`。
