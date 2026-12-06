# 九通道完整动作识别

在项目目录运行：

```powershell
python -m imu_gesture.train_groups --data D:/data_1_cleaned.csv
python -m imu_gesture.predict_groups --data D:/data_1_cleaned.csv --checkpoint runs/<训练目录>/model.pt --out predictions.json
python -m unittest test_grouped -v
```

CSV 必须保留指定的十一列表头，每组为一次完整动作，空白行或时间从正数归零分组。训练时标签必须为 1–9 且组内恒定；预测入口也用相同的带标签 CSV 格式，但标签不参与预测，所以允许 1–9 之外的标签（如 10=无动作），不必为了过校验而改动原始数据。

预测时会先做组级静止判据：整组陀螺仪标准差 < 0.10 rad/s 且加速度模长标准差 < 0.25 m/s² 时直接输出第 10 类「无动作」（`movement_id=10`、`idle=true`），不交给九类模型。阈值可用 `--idle-gyro-std`、`--idle-accel-std` 调整，`--no-idle-gate` 可关闭。该判据只是运动能量规则，模型本身仍只有九个手势类别。

`runs/2026*` 是六通道滑窗模型，不能用于 `predict_groups`（会报 `Expected nine-channel complete-gesture checkpoint`）；它要用 `python -m imu_gesture.serve --run runs/<目录>` 或 `python -m imu_gesture.replay --file <csv>`。

每组按样本顺序插值为 256 点；时间仅用于验证与统计，不插值时间戳。加速度转换为 m/s²，角速度转换为 rad/s，角度解缠后减去组首角度。不开启去重力与随机旋转。每组是一条训练样本，不使用滑窗。

按类别独立分组划分约 60/20/20；每类至少三组。data_report.json 包含逐组长度、时长、时间间隔和平均采样率；split.json 记录划分。metrics.json 和混淆矩阵按完整动作评估。模型记录输入通道与预处理版本。

原六通道训练和流式识别保留。九通道整组模型只能用于已知起止的动作片段，不提供静止拒识，不代表跨用户泛化能力。动作编号顺序沿用原配置的前九类。
