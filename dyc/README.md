# IMU 手势识别：最佳四模型融合版

本包只包含模型与代码，不包含训练集或 `test_1.csv`。

## 模型

- `runs/a9-20261130-180852/model.pt`：9 类手势，9 通道。
- `runs/a9-20261130-181016/model.pt`：9 类手势 + 无动作，9 通道。
- `runs/a9-20261130-181233/model.pt`：10 类，角度通道固定尺度归一化。
- `runs/a9-20261130-181743/model.pt`：10 类，类别加权 + focal loss。

四个模型均只使用 `features(3)` 新数据训练。`test_1.csv` 仅用于训练结束后的外部检验，未参与训练。

外部检验：四模型概率融合为 16/20；其中 18 段手势命中 15 段（83%）。这是离线整段检验口径，不等同于实时流式触发率。

## 环境

```bash
pip install -r requirements.txt
```

## 单窗口推理

输入为 `(400, 9)`：

- 第 1–3 列：三轴加速度，m/s²。
- 第 4–6 列：三轴角速度，rad/s。
- 第 7–9 列：设备 AngleX/Y/Z，单位为度。

```python
import numpy as np
from imu_gesture.engine import RecognitionEngine

runs = [
    "runs/a9-20261130-180852",
    "runs/a9-20261130-181016",
    "runs/a9-20261130-181233",
    "runs/a9-20261130-181743",
]
engine = RecognitionEngine(runs)
window = np.load("your_window.npy").astype(np.float32)  # (400, 9)
probs = engine.classify(window)
idx = int(probs.argmax())
print(engine.cfg.gestures[idx].label, float(probs[idx]))
```

如果只有 6 轴输入，引擎会用陀螺仪积分近似角度通道；有设备角度时应优先提供真实 `AngleX/Y/Z`。

## 启动服务

```bash
python -m imu_gesture.serve --port 8000 --runs runs/a9-20261130-180852,runs/a9-20261130-181016,runs/a9-20261130-181233,runs/a9-20261130-181743
```

## 离线融合脚本

`tools/ensemble_a9.py` 默认读取桌面上的 `test_1.csv`，用于复现本次外部检验。使用自己的数据时，请先修改脚本中的 CSV 路径；不要将该文件的标签用于训练或调参。
