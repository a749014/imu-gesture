# IMU 数据清洗 / 分析流水线

在 conda 环境 `guanganzhiyi` 中运行（Python 3.11，已装 numpy / pandas /
scipy / matplotlib / PyWavelets / PyYAML，无需额外安装）。

## 文件说明

| 文件                           | 作用                                                                                                                          |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `imu_common.py`              | 公共加载模块：按**空行分组**读取 CSV、逐组估计采样率、分组迭代                                                                                         |
| `packet_loss_analysis.py`    | **丢包分析**：丢包率 + 零散/连续丢包判定（含 BLE 抖动校验）→ `packet_loss_events.csv`、`packet_loss_timeline.png`                                   |
| `check_median_filter.py`     | 判断是否需要中值滤波（尖刺检测）                                                                                                            |
| `check_butter_filter.py`     | 判断是否需要巴特沃斯低通（输出 `psd.png`）                                                                                                  |
| `check_mean_filter.py`       | 判断是否需要滑动均值平滑                                                                                                                |
| `gravity_removal.py`         | 用 AngleX/Y/Z 去重力 → `acc_linear.csv`、`gravity_removed.png`                                                                   |
| `gyro_bias_removal.py`       | 静态零偏扣除 → `gyro_debiased.csv`                                                                                                |
| `six_face_calibration.py`    | 六面静态标定 → `imu_calibration.yaml`（`--interactive` 接硬件）                                                                        |
| `allan_variance.py`          | Allan 方差（ARW / 零偏不稳定性）→ `allan.png`                                                                                         |
| `wavelet_denoise.py`         | 小波阈值去噪 → `wavelet.png`                                                                                                      |
| `sliding_window_features.py` | 滑窗时域特征 + 防泄漏划分 → `features_train.csv`、`features_test.csv`                                                                   |
| `augment_imu.py`             | **多方式数据增强**：jitter / scale / yaw / stretch / dropout / biasdrift（仅 stretch 改变时间轴），按 `MovementId` 均匀分配 → `augmented_imu.csv` |
| `clean_imu.py`               | **统一清洗脚本**：异常组剔除 → 丢包插值 → 中值 → 低通/小波 → 均值 → 去重力 → `cleaned_imu.csv`                                                         |
| `diagnose_flip.py`           | **戴反（安装姿态反了）诊断**：类内模板相关 + 重力方向 + kNN 复核，只打印结论（不写文件），定位戴反的组别 / 类别 / 转轴                                                       |
| `CLEANING_GUIDE.md`          | `clean_imu.py` 的详细使用指南（参数表、两种时间轴方案对比、推理注意事项）                                                                                |
| `run_pipeline.sh`            | 按推荐顺序一次跑完                                                                                                                   |

## 用法

```bash
cd imu_pipeline

# 推荐：分析全部 1473 个动作组、全部 9 种动作
PYTHON=/home/arisa/anaconda3/envs/guanganzhiyi/bin/python bash run_pipeline.sh

# 只看某种动作（该动作的全部重复组）
PYTHON=/home/arisa/anaconda3/envs/guanganzhiyi/bin/python GROUP=3 bash run_pipeline.sh

# 单个脚本也支持：
python check_butter_filter.py            # 全部动作组
python check_butter_filter.py --group 3  # 只要 MovementId = 3 的组
python gravity_removal.py --group 1
python sliding_window_features.py

# 丢包 / 抖动诊断（按空行分组，组间停顿不计入丢包）
python packet_loss_analysis.py data_1.csv
python packet_loss_analysis.py data_1.csv --nominal-rate 200 --no-plot
```

## 一键清洗（推荐）

日常使用只需要 `clean_imu.py`，所有参数都在文件开头的 `CONFIG` 里：

```bash
conda activate guanganzhiyi
python clean_imu.py                          # → cleaned_imu.csv / cleaning_steps.png / cleaning_report.json
python clean_imu.py --dry-run                # 只看统计，不写文件
python clean_imu.py --lowpass wavelet        # 第 2 步换成小波阈值
python clean_imu.py --group 3                # 只清洗 MovementId = 3 的 162 个组
python clean_imu.py --time-axis index_uniform # 时间轴重建为等间隔
python clean_imu.py --drop-gyro-outliers drop # 角速度异常组自动剔除，不再询问
python clean_imu.py --duration-action drop   # 时长异常组也自动剔除（默认是询问）
python clean_imu.py --duration-max-seconds 3.5 # 自定义绝对最长时长阈值
python clean_imu.py --no-pre-clean           # 关闭清洗前异常组检测
```

流程：**pre-clean** 时长异常与角速度异常列出后询问（可全剔除 / 只挑几个）→ **0** 蓝牙丢包
线性插值（丢包过多整组剔除）→ **1** 中值滤波 → **2** 巴特沃斯低通或小波阈值
（配置切换）→ **3** 均值滤波（AccX/Y/Z + GyroY）→ **4** 去重力。

pre-clean 默认在 `data_1.csv` 上列出 **8 组**时长异常数据（2 组过短、6 组过长）和
**4 组**角速度远超同类范围的组，逐条询问是否剔除；交互时 `y` 全剔除、`n` 全保留，
或直接输入要剔除的 `group_id`（可只挑一部分）。输出只保留合格组，剔除/告警明细
写入 `cleaned_imu_rejected.csv`（含组号、动作、原因、时长、角速度、丢包率）。

⚠ 输出文件的 `AccX/Y/Z` 已是线性加速度，**推理时必须做同样的去重力**，
详见 [`CLEANING_GUIDE.md`](CLEANING_GUIDE.md) 第 8 节。

## 数据增强（清洗之后、滑窗之前）

`augment_imu.py` 读取 `cleaned_imu.csv`，按 `MovementId` 统计组数，再为**每个
源组的每一份增强副本**随机选择一种方式。每个 `MovementId` 内所有增强方式的
出现次数被强制拉平（极差 ≤ 1），单组内也尽量不重复。

```bash
# 每个动作的「每个组」各生成 5 个增强副本（未列出的动作默认 3 个）
python augment_imu.py --counts "1=5,2=5,3=4,4=4,5=5,6=4,7=4,8=4,9=5"

# 只统计并打印分组/方法分配，不写文件
python augment_imu.py --counts "1=5,2=4" --dry-run

# 默认单独保存到 augmented_imu.csv；--merge 则把原组+增强组写进同一个文件
python augment_imu.py --counts-file counts.json --merge

# 抽样测试某个动作
python augment_imu.py --group 3 --counts 3=5 --out /tmp/aug3.csv
```

`counts.json`（也支持 YAML）：

```json
{"default": 3, "counts": {"1": 5, "2": 4, "3": 6}}
```

| 方式 | 作用 | 关键参数 |
| --- | --- | --- |
| `jitter` | 加性高斯噪声，σ = 通道 std × 3%~10% | `--jitter-min/max` |
| `scale` | 整组乘一个随机幅度因子 | `--scale-min/max`（默认 0.9~1.1） |
| `yaw` | 绕**重力轴**旋转，同步更新 `AngleZ`，重力投影严格不变 | `--yaw-max`（默认 ±180°） |
| `stretch` | 截取 90%~100% 的连续片段，线性插值到**严格 2 s、200 Hz**（每块 401 行） | `--stretch-slice-min/max`、`--stretch-target`、`--stretch-fs` |
| `dropout` | 5% 整通道失联；20% 局部 5%~15% 长度置零/噪声 | `--dropout-p`、`--local-dropout-p` |
| `biasdrift` | 陀螺 `b0 + k·t` 零偏漂移 | `--bias-max`、`--bias-drift-max` |

> `stretch` 是**唯一**改变时间轴的方式：片段起点随机、长度取原组的 90%~100%，
> 然后按 `np.interp` 线性插值到固定网格 `t = 0, 0.005, …, 2.000 s`
> （`--stretch-fs` 默认 200 Hz、`--stretch-target` 默认 2 s），所以每块恒为
> `2·200+1 = 401` 行、时长严格 2.000 s（`ProgramRuntime(s)` 重写为 `首值 + t_new`）。
> 典型组约 1.9 s 轻微拉长；4.8 s 的组被压缩、0.2 s 的短组被拉长（插值较重）。
> `AngleZ` 先 unwrap 再插值，避免 ±180° 跳变被插成 0°。
> **不能**用 `1/median(dt)` 估频率：BLE 包内时间戳只差约 0.04 ms，会把 200 Hz
> 误判成约 2.8 万 Hz（旧版正是这样把 2 s 块写成 5.6 万行）。
> 其余 5 种方式仍**不改变行长、时间戳和时长**；`timewarp` 式随机变速和
> `magwarp` 幅值弯曲依旧不提供。

实现细节：

* 输出仍是**空行分组**，可直接 `load_groups()` 读回；默认追加
  `aug_method`、`source_group_id` 两列（`--no-tag` 关闭），合并模式下原组标为
  `none`。
* `yaw` 使用 `R_new^T R_old`（`R_new = Rz(θ)R_old`），等价于绕机体坐标系下的
  重力方向旋转，`|a|`、`|gyro|` 和重力投影都保持不变；输入缺少 `AngleX/Y/Z`
  时该方式自动跳过。
* 如果输入还含重力（`--gravity present`），`scale` 只缩放去重力后的动态分量
  再加固重力，避免把 1 g 缩放成 0.9 g 破坏后续去重力。
* 运行后生成 `augmentation_report.json`，记录每类组数、每组合成数、方法分布。

## 数据格式注意事项（重要）

1. **空行 = 一组 = 一个完整动作（最关键）**
   `data_1.csv` 用**整行空行**分组，实测共 **1473 组**，每组只含**一个**
   `MovementId`（无混合组），组长 32~976 行（中位 384）。
   同一个动作（例如 id 1）会分散在 **160 个不同的组**里，贯穿整个文件。

   > 旧版本用 `pd.read_csv` 读入（空行被丢弃），再按 `ProgramRuntime` 的
   > 回跳切"录制段"，只切出 5 段、每段是几千行的**连续不同动作拼接**。
   > 结果 `--group 1/2/3` 返回同一份 163967 行数据，FFT/滤波/滑窗特征全部
   > 被跨动作拼接伪影污染。现已全部改为按空行分组。

   现在的 API：

   ```python
   from imu_common import load_groups, segments
   groups = load_groups()            # 1473 个组
   groups = load_groups(group=1)     # 160 个「动作 1」的重复组
   for mid, seg in segments(groups): # 逐组迭代，绝不合并
       ...
   ```

   每组返回 `(group_id, MovementId, recording_id, DataFrame)`，并带组内从 0
   开始的 `t_sec`。

2. **所有分析都是「组内计算 → 组间汇总」**
   滤波、PSD、去重力、零偏、小波、滑窗特征均在单个组内完成；跨组只做
   平均/中位数统计。输出图只画一个有代表性的组，避免把多个动作拼在同一
   条时间轴上。`acc_linear.csv` / `gyro_debiased.csv` 保留空行分组，可直接
   用 `load_groups()` 读回。

3. **采样率不是靠 `1/median(dt)` 估出来的。**
   `ProgramRuntime(s)` 是蓝牙批量到达时写入的时间戳：约 88% 的相邻间隔只有
   0.02~0.05 ms（同一批包），直接取中位数会算出约 22 kHz 的荒谬结果。
   设备真实输出率是 **200 Hz**（每秒到达行数上限就是 200），
   `imu_common.estimate_sample_rate()` 用"每秒行数峰值"来判定，
   `estimate_group_sample_rate()` 则对每个组单独估计。

4. **蓝牙丢包严重**：实际送达率约 70~120 行/秒，并非满 200 Hz。因此
   `t_sec` 只是在组内单调，不能当成严格等间隔时间轴；做频域/积分类分析时
   要先过 `ensure_single_signal()`（它会把重复时间戳推开成严格单调）。

5. **5 段录制**：`ProgramRuntime` 回跳 4 次，且每次回跳都**恰好落在空行组
   边界上**（不会切断某个组）。`recording_id` 列标明每组属于哪段录制：
   第 1 段只有 40 组且仅含动作 1，第 2~5 段都含全部 9 种动作。

6. **列名**：真实文件是 `Timestamp, ProgramRuntime(s), MovementId, ...`，
   不是原文假设的 `timestamp` 小写列。

