# imu_gesture/ —— 核心包

| 文件                                                 | 用途                                                                                                             |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `model.py`                                         | `IMUNet`：Conv1d×3 + BiGRU(64) + 拼接(正/反最后一步 + 均值) + Linear；新增 `FusionNet` late fusion（序列 + 全局特征）                 |
| `data.py`                                          | 读 CSV → `Trial` → 切窗口（`WindowCfg`）→ 增强 → 划分（`split_random`/`kfold_random`/按被试）                                 |
| `train.py`                                         | 训练入口（CLI 见 `--help`）                                                                                           |
| `feature_extract.py`                               | 从 400 点窗口提取 153 个统计/角度/强度 + 60 个 stage4 全局特征                                                                   |
| `features_data.py`                                 | 读取 `features/*.csv`、逐行对齐、同步增强（增强后重新提特征）、标准化                                                              |
| `train_features.py`                                | late-fusion 训练入口：6 通道序列 + 213 维全局特征                                                                              |
| `predict_features.py`                              | late-fusion 预测入口：对离线特征目录逐行预测                                                                                     |
| `engine.py`                                        | 流式推理：缓冲、去重力（角度/滤波）、静止门控、EMA、去抖、冷却、重新武装                                                                         |
| `serve.py`                                         | HTTP 服务：`/`、`/live`、`/api/demo`、`/api/live`、`/api/replay*`、`/api/predict`、`/api/model_info`、`/api/stream`(SSE) |
| `actions.py`                                       | 执行电脑指令（`ctypes` 发虚拟键），默认关闭                                                                                     |
| `orientation.py`                                   | 互补滤波 `GravityRemover`                                                                                          |
| `replay.py`                                        | 回放单个 CSV 并画图                                                                                                   |
| `synthetic.py`                                     | 合成数据生成器                                                                                                        |
| `config.py`                                        | 配置 dataclass（`Config.from_dict` 读 json）                                                                        |
| `grouped.py` `train_groups.py` `predict_groups.py` | 九通道整组模型（严格 11 列输入，离线预测）                                                                                        |

## late fusion（features/ 目录）

```powershell
# 训练：6 通道序列 + 213 维全局特征；每个训练窗同步生成 2 份增强样本
python -m imu_gesture.train_features --features features --epochs 35 --aug-copies 2 --batch 128 --verbose

# 预测：特征目录必须包含 seq_lin_acc / seq_gyro / seq_angle_rel / seq_masks /
#       global_scalars / global_stage4
python -m imu_gesture.predict_features --features features \
    --checkpoint runs/features-<时间戳>/model.pt --out predictions.json

# Web demo：serve 会自动识别 fusion checkpoint，实时窗口会现算全局特征
python -m imu_gesture.serve --run runs/features-<时间戳> --port 8765 --no-browser
```

- 序列单位：`lin_acc` 用 `g`，`gyro` 用 `deg/s`；不再经过 `m/s²` 往返。
- 全局特征：`global_scalars` 的统计/角度/强度 153 列 + `global_stage4` 60 列，共 213 列。
- 训练增强在传感器窗口上做（幅值、旋转、噪声、占空比/时间伸缩、平移），随后用 `feature_extract.py` 重新提取全局特征，保证两个分支看到同一个窗口。
- 当前 `features/` 是 2373 个窗口（10 类），不是 `FEATURES_GUIDE.md` 旧版写的 1220；以 CSV 实际行数为准。

改代码后至少跑一遍：

```powershell
python -m tools.smoke_f3 --port 8766
python -m unittest tests.test_features_fusion tests.test_grouped tests.test_live_resampler -v
```
