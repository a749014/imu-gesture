# 数据检查记录

数据源：`features(3).zip`

- 11 个 CSV 文件均成功读取。
- 每个 CSV 均为 2373 条记录。
- 所有 CSV 的 MovementId 标签顺序完全一致。
- 类别覆盖 1–10。
- 检查到的 NaN 总数：0。
- 检查到的 Inf 总数：0。
- 模型输入为 22 个序列通道 × 400 点，以及 382 个全局特征。
- 未对任何方向类别进行手动重映射或序列符号翻转。

## 类别分布

- MovementId 1: 231
- MovementId 2: 226
- MovementId 3: 272
- MovementId 4: 256
- MovementId 5: 266
- MovementId 6: 240
- MovementId 7: 232
- MovementId 8: 202
- MovementId 9: 175
- MovementId 10: 273

## 与旧压缩包的样本数差异

- 旧数据 `features(1).zip`：2386 条。
- 新数据 `features(3).zip`：2373 条。
- 变化：-13 条。
- 各类别变化：仅 MovementId 9 从 188 条变为 175 条；其他 MovementId 数量不变。

本检查只验证数据结构、标签顺序和数值有效性；动作方向的语义是否与采集端定义一致，仍以你确认的新数据标注规则为准。
