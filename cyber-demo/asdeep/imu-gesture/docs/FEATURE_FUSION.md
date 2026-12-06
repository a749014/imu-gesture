# Late-fusion 特征模型

## 1. 输入

每个 400 点窗口（2 s @ 200 Hz）有两个输入：

| 分支 | 形状 | 内容 | 单位 |
|---|---|---|---|
| 序列分支 | `(6, 400)` | `seq_lin_acc` xyz + `seq_gyro` xyz | `g` / `deg/s` |
| 全局分支 | `(213,)` | 统计/角度/强度 153 + stage4 60 | 与特征 CSV 一致 |

不使用频谱、小波、事件、自相关、相关/相位，也不使用 `win_mode` / `pad_*`
这些预处理 bookkeeping 列。

## 2. 模型

```text
seq (6x400) -> Conv1d x3 + BiGRU -> 256-d seq embedding
global (213) -> MLP 213->256->128 -> 128-d global embedding
concat(256, 128) -> Linear -> 10 类
```

序列分支复用 `IMUNet.encode()`；全局分支是普通表格 MLP。两个分支用同一个
交叉熵 loss 端到端训练。

## 3. 同步增强

训练集每个窗口额外生成 `--aug-copies` 份增强样本：

- 幅值缩放；
- 小角度 3D 旋转（同时作用于 acc / gyro / angle）；
- 高斯噪声；
- 占空比 / 时间伸缩 + 零填充（模拟实时窗口）；
- 小范围时间平移。

增强后的窗口会重新调用 `imu_gesture.feature_extract.extract_global_features()`
计算 213 维全局特征，保证序列分支和全局分支描述的是同一个增强窗口。

## 4. 训练

```bash
python -m imu_gesture.train_features \
    --features features \
    --epochs 35 --aug-copies 2 --batch 128 --verbose
```

主划分是按类别分层的行级 60/20/20（seed=42）。当前 `features/` 没有
被试/录制 ID，因此这个指标是同一批数据内部的自洽度，不是跨人泛化。

参考结果（`runs/features-20261122-113627`）：

| 指标 | 值 |
|---|---:|
| test accuracy | 0.9958 |
| test macro-F1 | 0.9954 |
| best epoch | 11 |

## 5. 预测

```bash
python -m imu_gesture.predict_features \
    --features features \
    --checkpoint runs/features-20261122-113627/model.pt \
    --out predictions.json
```

预测目录必须包含与训练时同名的 6 个 CSV：

```text
seq_lin_acc.csv
seq_gyro.csv
seq_angle_rel.csv
seq_masks.csv
global_scalars.csv
global_stage4.csv
```

如果输入是原始分组 CSV，需要先走清洗（去重力/去噪）和
`sliding_window_features.py` 特征提取，再调用本预测入口。

## 5.1 Web demo

实时服务会自动识别 fusion checkpoint：

```bash
python -m imu_gesture.serve --run runs/features-20261122-113627 --port 8765 --no-browser
```

- `/api/model_info` 会返回 `arch="fusion"`、`in_ch=6`、`n_global=213`。
- 网页实时流仍按 `m/s² + rad/s` 发送；引擎内部转换为 `g + deg/s` 后再送序列分支。
- 网页提供设备角度时，引擎把角度 unwrap 后转成相对角，复现训练时的 `seq_angle_rel`；没有角度时退回陀螺仪积分。
- 去重力仍由网页/服务端用设备角度完成，或由 `GravityRemover` 兜底；`push()` 的输入单位固定为 `m/s² + rad/s`。

## 6. 跨会话备注

用清洗后的 `test_1` 特征测试当前 fusion checkpoint 得到 17/20；纯 6 通道
checkpoint 在同一批特征上是 19/20。20 组样本太小，不能据此判断融合一定更好；
但可以确定：

- 清洗 / 去重力 / 单位对齐比“是否加全局特征”更关键；
- 全局特征主要提升同分布精度和可解释性，跨会话仍需要更多数据验证。
