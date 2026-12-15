# lopo_new_user — 新用户 LOPO 留出测试数据

> 生成脚本：`../prepare_lopo_new_user.py`
> 输入：`../data_new_user.csv`（52 个整行空行分组，`MovementId` 为真值）
> 性质：**未增强**的留出测试集，用于给五个模型补充 LOPO 的“新被试”测试折。
> 注意：`../features_new_user/` 是增强后的 156 窗微调数据，不能拿来当本目录使用。

## 1. 生成流程与口径

1. 原始 52 组（202.5 Hz，已 ≥ 196 Hz，未重采样）→ `clean_imu.py` 清洗（含 pre-clean，异常组保留）；
2. `sliding_window_features.py` → 2 s @ 200 Hz = 400 点，`stretch_ratio=1.0`（52 组全部 stretch）；
3. **不做增强**，每空白行组对应一行特征 / 一个测试窗口。

| 项 | 值 |
|---|---|
| 窗口数 | 52 |
| 类别分布 | MovementId 1：7 窗；2–10：各 5 窗 |
| 标签映射 | 1 向上滑 / 2 向下滑 / 3 顺时针画圈 / 4 逆时针画圈 / 5 双击 / 6 单击 / 7 向左滑 / 8 向右滑 / 9 连续左右滑 / 10 无动作 |
| 文件校验 | 11 个特征 CSV 行数/标签一致、无 NaN/Inf；各模型 NPZ 形状与标签已校验 |

## 2. 目录结构

```text
lopo_new_user/
├── manifest.json                 # 机器可读清单：数量、标签、每个产物路径与校验
├── cleaned_new_user.csv          # 清洗后的空白行分组 CSV（52 组）
├── cleaned_new_user_report.json  # clean_imu 报告
├── features/                     # 共享 11 表特征（由 sliding_window_features 生成，52 行）
├── windows_400x6.npz             # 统一输入（五个 adapter 通用）
│   ├─ windows  (52,400,6)  m/s² + rad/s，重力已去除
│   ├─ labels / movement_id (52,)  int64（真值）
│   ├─ group_id (52,)               1..52
│   ├─ angles_deg (52,400,3)        deg
│   ├─ active_mask / loss_mask (52,400)；valid = ~loss_mask
│   └─ fs = 200.0
├── asdeep/
│   └── features/                 # 11 表特征（predict_features.py 直接读）
├── dxz/
│   ├── features/                 # 11 表特征（infer.py --data 直接读）
│   ├── new_user_windows.npz      # seq (52,11,400)，movement_id (52,)
│   ├── npz/                      # 每窗一个 new_user_gNN_movement_M.npz (seq (11,400))
│   └── windows.csv               # 组号、真值、原始行数、active_fraction、npz 文件名
├── dyc/
│   ├── cleaned_new_user.csv      # 清洗后原始 CSV（空白行分组）
│   ├── new_user_windows.npz      # windows (52,400,6) m/s²+rad/s，movement_id
│   └── new_user_seq9ch_raw.npz   # seq (52,9,400) 归一化前：acc(m/s²)+gyro(rad/s)+陀螺积分角度(deg)
├── lqc/
│   └── new_user_seq20ch.npz      # seq (52,20,400)，valid (52,400)，labels/movement_id
└── syf/
    ├── features/                 # 11 表特征（predict.py --features-dir 直接读）
    └── new_user_signals4ch.npz   # signals (52,4,400)，channels，labels，active/loss mask
```

## 3. 五个模型怎么用

### 3.1 统一适配层（推荐做五模型横向对比）

```python
import numpy as np
from model_registry import registry, LABELS

z = np.load("lopo_new_user/windows_400x6.npz", allow_pickle=False)
windows, labels = z["windows"], z["labels"]

for model_id in ["asdeep_fusion", "dxz_seqonly", "dxz_random", "dyc_a9",
                 "lqc_tcnlstm", "syf_minirocket"]:
    predict = registry.load(model_id)
    preds = [int(np.argmax(predict(w.astype(np.float32))) + 1) for w in windows]
    acc = float((np.asarray(preds) == labels).mean())
    print(model_id, acc)
```

### 3.2 各模型原生入口

- **asdeep_fusion**：`features` 表直接喂
  `python -m imu_gesture.predict_features --features ../../lopo_new_user/asdeep/features --checkpoint runs/features-20261122-113627/model.pt`
- **dxz_seqonly / dxz_random**：
  `python dxz/infer.py --ckpt dxz/moe_seqonly_best.pth --data lopo_new_user/dxz/features --dir --limit 52`
  或读 `dxz/new_user_windows.npz` 的 `seq (N,11,400)`。
- **dyc_a9**：用统一 `windows_400x6.npz` / `dyc/new_user_windows.npz` 走 `dyc_adapter`，
  或读 `dyc/new_user_seq9ch_raw.npz`（注意 9 通道模型仍需按 `engine.py` 做逐窗 z-score + checkpoint mean/std）。
- **lqc_tcnlstm**：`lqc/new_user_seq20ch.npz` 是 `lqc_adapter.sequence_from_window` 配方生成的
  20 通道原始序列（**未标准化**），送网络前需用 `norm_stats.npz` 标准化；直接走 adapter 则传 `windows_400x6.npz`。
- **syf_minirocket**：
  `python code/predict.py --model models/minirocket.joblib --features-dir ../../lopo_new_user/syf/features --output predictions.csv`
  或读 `syf/new_user_signals4ch.npz` 的 4 通道信号。

## 4. 重新生成

```bash
cd cyber-demo
conda activate guanganzhiyi
python prepare_lopo_new_user.py --input data_new_user.csv --out-dir lopo_new_user --overwrite
```

脚本会重新执行清洗、`sliding_window_features`、五模型格式转换和全部结构校验。
