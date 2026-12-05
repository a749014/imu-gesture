# data/ —— 数据

按加工顺序：**原始录制 → 特征表 → 单窗口 CSV → 训练**。

| 子目录 | 一句话 | 数量 |
|---|---|---|
| `raw/` | 一次带 MovementId 的原始导出（含重力+角度），用来验证减重力算法 | 1 个 CSV |
| `real/` | 原始录制，一行一个采样，文件名单动作：`subj01_t001_swipe_up.csv` | 2536 个 |
| `synthetic/` | 合成数据，`python -m imu_gesture.synthetic` 生成 | 400 个 |
| `features_v1/` | 第一批特征表（1505 个 2 秒窗口；实际目录 `features_v1/features/`） | 11 个特征 CSV（另有 `fx_subject_map.csv`） |
| `features_v2/` | **当前特征表**（2373 个 2 秒窗口，10 类；实际目录 `features_v2/features/`） | 11 个特征 CSV |
| `windows_v1/` | features_v1 还原的单窗口 CSV（401 行/个） | 1505 个 |
| `windows_v2/` | **当前训练集**：features_v2 还原的单窗口 CSV | 2373 个 |
| `holdout_exp/v1`、`v2` | 另一份「留出 1/4」的窗口副本，只给泄漏实验用 | 1505 / 2373 |
| `mixed/` | junction：`real` + `windows_v2`，混训时 `--data data/mixed` | 0 个（链接） |
| `split_f3.npz` | 固定划分（seed=42） | 1 个 |

> ⚠️ 路径提醒：`features_v1/`、`features_v2/` 本身**不是**特征目录，真正要传给
> `--src` / `--features` 的是里面的 **`features/` 子目录**，例如
> `data/features_v2/features`。

## 路径与转换命令速查

> 以下命令都在**仓库根目录**（`imu-gesture/`）执行。Python 需要带 pandas/torch；
> 本机可直接用 `/home/arisa/anaconda3/envs/guanganzhiyi/bin/python`。

### 0.1 先确认 `features/` 路径

`--src` / `--features` 必须指向**包含 `seq_lin_acc.csv` 的那一层**：

| 用途 | 典型路径 | 说明 |
|---|---|---|
| imu-pipeline 原始输出 | `/home/arisa/Desktop/engineering_tofirst/data_wash/imu_pipeline/features` | 特征提取脚本直接写这里 |
| 仓库内当前副本 | `data/features_v2/features` | 2373 个窗口，10 类 |
| 仓库内旧版副本 | `data/features_v1/features` | 1505 个窗口 |
| 单用户测试特征 | `features_test_1` | 20 个窗口 |

**特征源和输出目录要配套**，不要混版本：

| 特征源 | 转换输出 | 训练数据 |
|---|---|---|
| `data/features_v2/features` | `data/windows_v2` | `--data data/windows_v2` |
| `data/features_v1/features` | `data/windows_v1` | `--data data/windows_v1` |
| `/home/arisa/Desktop/engineering_tofirst/data_wash/imu_pipeline/features` | `data/windows_v2`（或自定义目录） | 对应的 `--data` 目录 |
| `features_test_1` | `data/windows_test_1` | 一般只用于推理 |

路径变化时，只改命令里的 `--src` / `--features`，不要改 `--out` 的语义。

后续命令默认复用下面两个变量（请在同一个 shell 会话中执行）：

```bash
PY=/home/arisa/anaconda3/envs/guanganzhiyi/bin/python
FEATURES=data/features_v2/features   # 按 0.1 改成实际路径
```

### 0.2 从 imu-pipeline 同步到仓库（可选）

```bash
mkdir -p data/features_v2/features
cp /home/arisa/Desktop/engineering_tofirst/data_wash/imu_pipeline/features/*.csv \
   data/features_v2/features/
```

同步后特征路径变为 `data/features_v2/features`；后续所有 `--src` / `--features`
都要跟着改。如果 pipeline 重新生成了特征，也要重跑这一步并重新转换 `windows_v2`，
否则训练用的仍是旧窗口。

### 0.3 校验特征表（FusionNet 直接可读）

```bash
$PY - "$FEATURES" <<'PY'
import sys
import numpy as np
import pandas as pd

root = sys.argv[1]
files = ["seq_lin_acc.csv", "seq_gyro.csv", "seq_angle_rel.csv", "seq_masks.csv",
         "global_scalars.csv", "global_stage4.csv"]
frames = {f: pd.read_csv(f"{root}/{f}", encoding="utf-8-sig") for f in files}
rows = {f: len(df) for f, df in frames.items()}
assert len(set(rows.values())) == 1, rows
labels = frames["seq_lin_acc.csv"]["MovementId"].to_numpy()
assert all(np.array_equal(df["MovementId"].to_numpy(), labels)
           for df in frames.values()), "MovementId 行顺序不一致"
print("OK:", rows["seq_lin_acc.csv"], "windows")
PY
```

### 0.4 FusionNet：零转换训练/推理

FusionNet 不需要把特征表改成逐采样 CSV，直接把 `features/` 传给 `--features`：

```bash
# 训练
$PY -m imu_gesture.train_features --features "$FEATURES" \
    --epochs 40 --aug-copies 2 --verbose

# 推理（示例：单用户测试特征）
$PY -m imu_gesture.predict_features \
    --features features_test_1 \
    --checkpoint runs/features-YYYYmmdd-HHMMSS/model.pt \
    --out features_predictions.json
```

### 0.5 IMUNet：转换为单窗口 CSV

```bash
# v2：当前训练集（确认 FEATURES 指向 data/features_v2/features）
$PY -m tools.build_feature_csvs --src "$FEATURES" --out data/windows_v2

# 直接从 imu-pipeline 输出转换，不先复制到仓库
$PY -m tools.build_feature_csvs \
    --src /home/arisa/Desktop/engineering_tofirst/data_wash/imu_pipeline/features \
    --out data/windows_v2

# v1：旧版特征（1505 个窗口）
$PY -m tools.build_feature_csvs \
    --src data/features_v1/features --out data/windows_v1

# 单用户测试特征（20 个窗口）
$PY -m tools.build_feature_csvs \
    --src features_test_1 --out data/windows_test_1

# 可选：每 4 个窗口留一个作为 FXB，用于伪造按“被试”划分
$PY -m tools.build_feature_csvs \
    --src data/features_v2/features --out data/windows_v2_holdout \
    --holdout-every 4 --holdout-name FXB

# 可选：只转前 10 个窗口，做冒烟测试
$PY -m tools.build_feature_csvs \
    --src data/features_v2/features --out data/windows_smoke --limit 10
```

> `build_feature_csvs` 的默认值是 `--src data/features_v1/features --out data/windows_v1`；
> 转 v2 时必须显式传 `--src` / `--out`，否则会继续用旧版路径。

### 0.6 检查窗口数与划分

```bash
$PY -m tools.split_report --data data/windows_v2 --window-size 400 --seed 42
```

### 0.7 IMUNet 训练

```bash
$PY -m imu_gesture.train --data data/windows_v2 --epochs 40 \
    --window-size 400 --split random --test-ratio 0.2 --val-ratio 0.2 \
    --seed 42 --verbose
```

⚠️ 不要手动改 `windows_*/` 里的 CSV（它们和 `features_*` 一一对应，改了就对不上划分了）。

---

## `features/` → 模型可读格式

这里说的 `features/` 指 imu-pipeline 产出的特征目录，例如：

- 仓库内的副本：`data/features_v2/features/`
- 原始 pipeline 输出：`/home/arisa/Desktop/engineering_tofirst/data_wash/imu_pipeline/features/`

`features/` 里一共有 **11 个 CSV**。注意：**两个模型吃的数据格式不同**，不要混用入口。

| 模型 | 训练/推理入口 | 需要的输入 | `features/` 要转换吗 |
|---|---|---|---|
| **FusionNet**（当前主模型，序列 + 213 维全局特征） | `python -m imu_gesture.train_features` / `predict_features` | 6 个行对齐的 `seq_*.csv` / `global_*.csv` | **不用**，loader 直接读 |
| **IMUNet**（网页 `/live`、实时 6 通道模型） | `python -m imu_gesture.train` | 每个窗口一个 CSV（`AccX/GyroX/...`） | **要**，用 `tools.build_feature_csvs` |

一句话：

> **喂 FusionNet：直接把 `features/` 目录传给 `--features`；喂 IMUNet：先把 `features/` 还原成 `windows_v2/` 单窗口 CSV。**

### A. 直接喂 FusionNet（推荐，零转换）

FusionNet 的每一条样本就是 `features/` 里的一行。`imu_gesture/features_data.py` 的
`load_feature_table()` 会读下面 6 个文件：

| 文件 | 用途 | 进入模型的形状 |
|---|---|---|
| `seq_lin_acc.csv` | 线性加速度 xyz | `(400, 3)` |
| `seq_gyro.csv` | 角速度 xyz | `(400, 3)` |
| `seq_angle_rel.csv` | 相对姿态角 xyz；用于增强时重算全局特征，不是直接输入通道 | `(400, 3)` |
| `seq_masks.csv` | 第二块 `loss_mask` → 有效样本掩码；第一块 `active_mask` 仅保留追溯 | `(400,)` |
| `global_scalars.csv` | 只选 153 列统计/角度/强度特征 | `(153,)` |
| `global_stage4.csv` | 4 个阶段 × 13 个量 + 8 个投影极值 | `(60,)` |

另外 5 个文件**当前模型不读**，可以留在目录里：
`global_events.csv`、`seq_magnitude.csv`、`seq_axis_projection.csv`、
`seq_jerk.csv`、`seq_gyro_rate.csv`。

#### A.1 行对齐与物理存储

- **一行 = 一个 2 s 窗口 = 400 点 @ 200 Hz**，不是一次采样。
- 第一列固定是 `MovementId`（1–10），它是标签，不是特征。
- 记录之间可以有**空行**，pandas 会跳过；不要删掉列、不要改列顺序。
- 6 个文件必须满足：
  1. 行数完全相同；
  2. `MovementId` 逐行完全相同；
  3. **第 i 行在所有文件里描述同一个窗口**。
  否则 `load_feature_table()` 会直接报 `feature CSV row counts disagree` / `MovementId columns disagree`。

#### A.2 列布局：序列特征是“轴优先”

`seq_lin_acc.csv` / `seq_gyro.csv` / `seq_angle_rel.csv` 去掉 `MovementId` 后都是
**1200 列 = 3 轴 × 400 点**，顺序固定为：

```text
x[0:400] → y[400:800] → z[800:1200]
```

列名形如 `lin_acc_x_0000 … lin_acc_x_0399`。
`features_data.py` 的反变换是：

```python
values.reshape(N, 3, 400).transpose(0, 2, 1)   # → (N, 400, 3)
```

因此**不能把 1200 列当成 400 个三轴采样交错排列**；列顺序必须是 x 全段、y 全段、z 全段。
`seq_masks.csv` 则是两块 400 列：`active_mask_*` 在前，`loss_mask_*` 在后。

#### A.3 单位与标签

| 信号 | 单位 | 说明 |
|---|---|---|
| `lin_acc_*` | **g** | 已去重力；静止时接近 0 |
| `gyro_*` | **deg/s** | 已去零偏 |
| `angle_rel_*` | **deg** | 相对窗口起点的角度，已 unwrap |
| `loss_mask` | 0/1 | `1` = 补零/无效样本，**不是真实动作** |

`MovementId` 与模型类别下标的关系是 `y = MovementId - 1`：

| MovementId | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 类别 | 向上滑 | 向下滑 | 顺时针 | 逆时针 | 双击 | 单击 | 向左滑 | 向右滑 | 连续左右滑 | 无动作 |
| 模型下标 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |

> 如果 imu-pipeline 以后改了单位（例如把 `lin_acc` 改成 m/s²），必须先换算回 **g** 再喂
> FusionNet，否则序列分支的数值尺度会整体差约 9.8 倍。

#### A.4 全局特征如何拼成 213 维

`global_scalars.csv` 有 302 个特征列，loader 通过 `select_feature_columns()` 丢掉 149 列：

| 丢弃的列 | 数量 | 原因 |
|---|---:|---|
| `win_mode`、`pad_head_n`、`pad_tail_n` | 3 | 窗口拼装记录，不是动作特征 |
| `*_domfreq/centroid/bandwidth/rolloff/flatness/entropy/flux_*/band1–5` | 70 | 频谱类 |
| `*_wpack_*`、`*_wcoef_*` | 48 | 小波包/小波系数 |
| `*_ac_max`、`*_ac_lag` | 10 | 自相关 |
| `corr_*`、`phase_*` | 18 | 通道相关/相位 |

剩下的 **153 列** + `global_stage4.csv` 的 **60 列** = **213 维**。
拼接顺序固定为“先 153 维 scalars，再 60 维 stage4”；checkpoint 里的
`global_columns` 保存了这个顺序，`predict_features` 推理时会按列名重排。
但 `newuser_ft` 的 checkpoint 兼容性检查要求**列名集合完全一致**，增删列会直接报错。

#### A.5 模型内部还会做什么

不需要手工归一化，`FeatureDataset` 会自动做：

1. 序列分支：按 **通道** 减均值、除标准差（统计量只在训练集上拟合）；
2. 全局分支：先按训练集 1%/99% 分位裁剪，再标准化；
3. 返回张量：`x_seq=(6, 400)`、`x_glob=(213,)`、`y`；
   其中 6 个通道顺序是 `lin_acc_x, lin_acc_y, lin_acc_z, gyro_x, gyro_y, gyro_z`；
4. NaN/Inf 统一置 0。

归一化参数会存进 `model.pt`，`predict_features` 直接复用，**不会**在新数据上重新拟合。

#### A.6 校验 + 训练 + 推理

在仓库根目录执行。先做一次行对齐检查（`root` 按 0.1 的实际 `features/` 路径修改）：

```bash
$PY - <<'PY'
import pandas as pd, numpy as np
root = "data/features_v2/features"   # 路径变化时只改这一行
files = ["seq_lin_acc.csv", "seq_gyro.csv", "seq_angle_rel.csv", "seq_masks.csv",
         "global_scalars.csv", "global_stage4.csv"]
frames = {f: pd.read_csv(f"{root}/{f}", encoding="utf-8-sig") for f in files}
rows = {f: len(df) for f, df in frames.items()}
assert len(set(rows.values())) == 1, rows
labels = frames["seq_lin_acc.csv"]["MovementId"].to_numpy()
assert all(np.array_equal(df["MovementId"].to_numpy(), labels)
           for df in frames.values()), "MovementId 行顺序不一致"
print("OK:", rows["seq_lin_acc.csv"], "windows")
PY
```

训练 FusionNet：

```bash
$PY -m imu_gesture.train_features --features "$FEATURES" \
    --epochs 40 --aug-copies 2 --verbose
```

推理：

```bash
$PY -m imu_gesture.predict_features \
    --features features_test_1 \
    --checkpoint runs/features-YYYYmmdd-HHMMSS/model.pt \
    --out features_predictions.json
```

> ⚠️ 特征表里**没有被试/trial 列**，所以 `train_features` 只能按行做随机分层划分
> （`val=0.2, test=0.2, seed=42`），不能做留一被试（LOPO）。要按人评估，请用
> `data/real/` 的原始 CSV，或先用 `build_feature_csvs --holdout-every` 伪造 `DeviceName`。

### B. 转成 `windows_v2/` 给 IMUNet（网页/实时模型）

IMUNet 只吃 **6 通道 × 400 点** 的单窗口 CSV。转换脚本如下；
如果 `features/` 路径变了，只改 `--src`，`--out` 仍指向对应版本的窗口目录：

```bash
$PY -m tools.build_feature_csvs \
    --src "$FEATURES" \
    --out data/windows_v2
```

它实际只读 `seq_lin_acc.csv` + `seq_gyro.csv`，把每一行写成一个 CSV：

```text
ProgramRuntime(s),MovementId,AccX(g),AccY(g),AccZ(g),
GyroX(deg/s),GyroY(deg/s),GyroZ(deg/s),
AngleX(deg),AngleY(deg),AngleZ(deg),LinearAcc,DeviceName
```

关键点：

- 每个文件 **400 行数据 + 1 行表头**，正好是一个窗口；文件名 `fx_00000_m1.csv`（`m1` = MovementId）；
- `LinearAcc=1` 是给 `data.py` 的标记：**这段信号已经去过重力，不要再减一次**；
- `AngleX/Y/Z` 写 0（IMUNet 不用角度）；
- `DeviceName=FXA` 是占位被试名，因为特征表里没有被试信息；
- 全球 213 维特征在这一步被丢弃，所以 IMUNet 只看到 6 通道序列，效果通常弱于 FusionNet。

> 换算细节：`build_feature_csvs` 会把 `seq_lin_acc` 的数值除以 9.80665 再写进 `AccX(g)`，
> `data.py` 读到 `(g)` 后又乘回 9.80665；净效果是 IMUNet 看到的加速度数值与
> `seq_lin_acc.csv` 原值一致。自己写转换脚本时不要再额外乘/除 G，否则会多换算一次。

然后按窗口训练：

```bash
$PY -m imu_gesture.train --data data/windows_v2 --epochs 40 \
    --window-size 400 --split random --test-ratio 0.2 --val-ratio 0.2 --seed 42 --verbose
```

> `--window-size` 必须是 **400**。每个窗口 CSV 只有 400 行，窗口设小会产生大量重叠切片，
> 设大则无法切出样本。由于 `DeviceName` 全是 `FXA`，这里只能用 `--split random`，不能 LOPO。

### C. 常见错误对照

| 现象 | 原因 | 正确做法 |
|---|---|---|
| `imu_gesture.train --data data/features_v2/features` 报找不到 `AccX` 列 | `train` 吃单窗口 CSV，不吃特征表 | 改用 `train_features`，或先跑 `build_feature_csvs` |
| `train_features --features data/windows_v2` 报缺 `seq_lin_acc.csv` | `train_features` 只吃特征表 | 改用 `train`，或指向真正的 `features/` |
| `feature CSV row counts disagree` | 6 个文件行数不同 | 重新导出，保证同一批窗口 |
| `MovementId columns disagree` | 文件行顺序被打乱/单独排序过 | 所有文件保持相同行序，不要单独 shuffle |
| 精度异常低 | 把 1200 列当成 400×3 交错排列 | 按 x[0:400]、y[400:800]、z[800:1200] 还原 |
| 静止被识别成手势 | 对已去重力的 `lin_acc` 又减了一次重力 | 转换时写 `LinearAcc=1`；推理时不要重复去重力 |
| 推理时全局特征对不上 | `global_scalars.csv` 列名/顺序被改 | 保持原列名；checkpoint 按 `global_columns` 重排 |
