# `clean_imu.py` 使用指南

> 一句话：把 `data_1.csv` 交给它，得到一份**已去尖刺、已限带、已去重力**的
> `cleaned_imu.csv`。所有参数都写在脚本开头的 `CONFIG` 里，改配置不用改代码。

---

## 0. 30 秒上手

```bash
conda activate guanganzhiyi
cd ~/Desktop/engineering_tofirst/data_wash/imu_pipeline

python clean_imu.py            # 用 CONFIG 默认参数，跑全部 1473 组
```

跑完会得到三样东西：

| 文件 | 内容 |
| --- | --- |
| `cleaned_imu.csv` | 清洗后的数据，**列名与 `data_1.csv` 完全一致**，空行分组保留 |
| `cleaning_steps.png` | 一个代表性动作组的逐级对比图（原始 → ①中值 → ②低通 → ③均值 → ④去重力） |
| `cleaning_report.json` | 本次运行的参数、数据统计、每步效果，可直接贴进报告 |
| `cleaned_imu_rejected.csv` | 仅在存在异常/剔除组时生成：组号、动作、原因、时长、角速度、丢包率 |

默认会在 step 0 之前列出**时长异常组**与**角速度异常组**，逐条询问是否剔除：
`y` 全剔除、`n` 全保留，或直接输入要剔除的 `group_id`（可只挑一部分）。
终端里会打印每个步骤的效果表，最后是一段**推理部署提醒**（见第 8 节，最重要）。

---

## 1. 它到底做了什么

```mermaid
flowchart LR
    A[data_1.csv<br/>空行=1个动作组] --> P[pre-clean<br/>时长异常与角速度异常<br/>列出后询问/剔除]
    P --> B[step 0<br/>丢包检测+线性插值<br/>丢包过多直接剔除]
    B --> C[step 1<br/>中值滤波 3 点<br/>Acc+Gyro 6 通道]
    C --> D{step 2 二选一}
    D -->|butter 默认| E1[Butterworth 15 Hz 4阶<br/>零相位]
    D -->|wavelet| E2[小波 db4 4层<br/>软阈值]
    E1 --> F[step 3<br/>均值滤波 3 点<br/>AccXYZ + GyroY]
    E2 --> F
    F --> G[step 4<br/>去重力<br/>AngleXYZ → R → a − Rᵀg]
    G --> H[cleaned_imu.csv<br/>+ 对比图 + 报告]
```

**顺序不能换**，原因写在脚本顶部注释里，简要版：

1. 先中值：尖刺必须被中值滤波“看见”。先低通会把尖刺摊到整个卷积核上，之后再也去不掉。
2. 再低通：压制中值滤波去不掉的宽带噪声。
3. 再均值：3 点滑动平均相当于一个很轻的低通（-3 dB 约 30 Hz），把第 2 步之后
   残留的单点台阶抹平；用均值而不是再做一次中值，是因为它**不会跳值**，对已经
   连续的信号扰动最小。
4. 最后去重力：在**已滤波**的加速度上减重力，避免把原始噪声折进线性加速度。

所有步骤都是**逐组独立**执行的（一组 = 一次完整动作），滤波器瞬态绝不会从
一个动作串到下一个动作。

> **坏组直接整组剔除，不做样本级修复。** 一组就是一次完整手势，缺头少尾或
> 中途丢了 20% 的组，插值出来的是“编造的动作”。pre-clean 和 step 0 都会把这类
> 组从输出中移除，并写入 `cleaned_imu_rejected.csv`。

---

## 2. 配置区：`CONFIG` 逐项说明

打开 `clean_imu.py`，第 60 行左右开始就是 `CONFIG`。常用的几个：

### 2.1 输入输出 `CONFIG["io"]`

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `input_csv` | `data_1.csv` | 输入文件 |
| `output_csv` | `cleaned_imu.csv` | 输出文件 |
| `report_json` | `cleaning_report.json` | 运行报告 |
| `figure_png` | `cleaning_steps.png` | 对比图 |
| `figure_group_id` | `1` | 画第几个空行组（1..1473），`None` = 不画图 |
| `save_csv` | `True` | `False` = 只统计不写文件 |

### 2.2 清洗前异常组 `CONFIG["pre_clean"]`

在 step 0 之前运行，处理两类“整组不可用”的数据：

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `True` | 关掉则完全跳过 pre-clean |
| `duration.enabled` | `True` | 时长异常检测 |
| `duration.group_by` | `"MovementId"` | 每个动作单独统计；`"global"` 用全局分布 |
| `duration.min_groups_for_stats` | `8` | 组数不足时回退到全局分布 |
| `duration.mad_threshold` | `4.0` | `|duration − median| / (1.4826·MAD)` 超过即异常（长/短都算） |
| `duration.hard_min_seconds` | `None` | 可选的绝对最短时长保护（低于它一律标记异常） |
| `duration.hard_max_seconds` | `None` | 可选的绝对最长时长保护（高于它一律标记异常） |
| `duration.action` | `"ask"` | `ask` 列出后询问 / `drop` 全剔除 / `keep` 全保留 |
| `gyro_shake.enabled` | `True` | 角速度异常检测 |
| `gyro_shake.percentile` | `99` | 用每组 `|ω|` 的 p99（不用 max，避免单点尖刺误伤） |
| `gyro_shake.mad_threshold` | `4.0` | 同类单侧 MAD z 阈值 |
| `gyro_shake.abs_limit_dps` | `800` | p99 绝对上限（deg/s） |
| `gyro_shake.min_samples` | `32` | 更短的组只按绝对上限判断 |
| `gyro_shake.action` | `"ask"` | `ask` 询问 / `drop` 全剔除 / `keep` 全保留 |

时长异常用**稳健 z 分数**而不是 `mean ± 3σ`：均值本身会被异常值拉偏，MAD
在少量坏组存在时仍然稳定。`data_1.csv` 默认阈值下命中 8 组（2 组过短、
6 组过长），见 3.0 节。

两类异常都可以只剔除其中一部分：脚本打印候选 `group_id` 清单（带动作号、
点数、时长、同类中位数），输入 `y` / `n` / 逗号分隔的 `group_id` 即可。
非交互终端（CI / 管道）下 `ask` 会退化为**保留**，避免脚本卡住。

### 2.3 第 0 步丢包 `CONFIG["step0_ble"]`

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `True` | 关掉就完全不做丢包检测 |
| `method` | `"linear"` | 线性插值 |
| `loss_threshold` | `0.05` | 缺失比例 > 5% 才补点 |
| `min_missing` | `12` | 至少缺 12 个点才补点 |
| `min_group_seconds` | `0.5` | 短于 0.5 s 的组不参与判定 |
| `max_fill_ratio` | `0.15` | 缺失 > 15% 不做插值 |
| `drop_too_lossy` | `True` | 丢包过多时**整组剔除**（而不是带着残缺数据继续） |
| `drop_loss_threshold` | `0.15` | 总缺失比例 ≥ 15% 即剔除 |
| `max_consecutive_missing` | `40` | 单次连续缺失 > 40 点即剔除（150 ms 正常批间隔最多藏 29 点） |
| `time_axis` | `"fill_only"` | 见第 4 节 |

### 2.4 第 1 步中值 `CONFIG["step1_median"]`

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `True` | |
| `window` | `3` | 奇数点数。5 = 更强，但开始削峰；点数↔毫秒换算见第 2.8 节 |
| `scope` | `"acc_gyro"` | 6 通道；改成 `"all"` 或列名列表则包含 Angle |
| `filter_angle_channels` | `False` | 单独把 Angle 也纳入滤波 |

### 2.5 第 2 步低通/小波 `CONFIG["step2_lowpass"]`

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `method` | `"butter"` | `"butter"` 或 `"wavelet"` |
| `scope` | `"acc_gyro"` | 同第 1 步 |
| `fs_source` | `"reference"` | 用全数据集的 `fs_ref` 设计滤波器（推荐）；`"per_group"` 则每组各算各的 |
| `butter.cutoff_hz` | `15.0` | 截止频率 |
| `butter.order` | `4` | 阶数 |
| `butter.zero_phase` | `True` | `filtfilt` 零相位（离线）；`False` = 因果滤波，能用于实时 |
| `wavelet.wavelet` | `"db4"` | 也可 `sym6` |
| `wavelet.level` | `4` | 超过上限会自动截断 |
| `wavelet.mode` | `"soft"` | `hard` 保幅值但会振铃 |
| `wavelet.threshold_scale` | `1.0` | 阈值放大系数，越小越温和 |

### 2.6 第 3 步均值滤波 `CONFIG["step3_mean"]`

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `True` | |
| `method` | `"mean"` | `"mean"` 居中滑动平均；改成 `"median"` 则原位换成中值核 |
| `window` | `3` | 点数。3 点 ≈ 14.8 ms（≈30 Hz 等效低通）；5 点 ≈ 24.7 ms；换算见第 2.7 节 |
| `channels` | `AccX/Y/Z + GyroY` | 想加通道直接往列表里加列名 |

### 2.7 第 4 步去重力 `CONFIG["step4_gravity"]`

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `True` | **强烈建议保持 True** |
| `method` | `"angles"` | 用设备融合角；`"lowpass"` = 用加速度低通估重力方向 |
| `g_value` | `1.0` | 因为加速度单位是 g |
| `gravity_cutoff_hz` | `0.5` | 仅 `method="lowpass"` 时使用 |
| `keep_raw_acc` | `False` | True 时额外输出 `AccX_raw(g)` 等原始加速度列 |

### 2.8 窗口点数 ↔ 毫秒换算（第 1 步中值、第 3 步均值通用）

`window` 填的是**点数**，不是毫秒。换算公式：

$$
N=\operatorname{round}\!\left(\frac{t_{ms}}{1000}\,f_s\right)\ \xrightarrow{\text{若为偶数则}+1}
\qquad\qquad
t_{ms}=\frac{N}{f_s}\times 1000
$$

- $N$ = `window`（点）；$t_{ms}$ = 窗口时长（ms）；
- $f_s$ 取 **`fs_ref` = 202.80 Hz**（本数据集的实测值，见 `cleaning_report.json`；
  设备标称是 200 Hz）；
- 结果必须是奇数：偶数核没有中心样本，会让整条信号平移半个点（代码会自动 +1）。

常用对照（按 `fs_ref = 202.80 Hz`，括号内是假设按标称 200 Hz 计算）：

| 想要的时长 | 精确点数 | 应填 `window` | 实际时长 |
| --- | --- | --- | --- |
| 10 ms | 2.03 | 3 | 14.8 ms（15） |
| 15 ms | 3.04 | 3 | 14.8 ms（15） |
| 25 ms | 5.07 | 5 | 24.7 ms（25） |
| **30 ms** | **6.08** | **7** | **34.5 ms**（35） |
| 30 ms（宁短勿长） | 6.08 | 5 | 24.7 ms |
| 40 ms | 8.11 | 9 | 44.4 ms（45） |
| 50 ms | 10.14 | 11 | 54.2 ms（55） |

> **想要 30 ms 就填 `window: 7`**（34.5 ms）。填 6 也会被自动改成 7；填 5 则是 24.7 ms。

改成 7 点后在这套数据上的代价（全量 1473 组实测，第 1 步中值滤波）：

| 窗口 | 实际时长 | AccX 改动量 / 改动比例 | AccY | AccZ | GyroY |
| --- | --- | --- | --- | --- | --- |
| 3（当前默认） | 14.8 ms | 0.0038 g / 19% | 0.0086 g / 22% | 0.0069 g / 22% | 0.82 deg/s / 21% |
| 5 | 24.7 ms | 0.0120 g / 37% | 0.0209 g / 36% | 0.0201 g / 39% | 2.64 deg/s / 38% |
| **7（≈30 ms）** | 34.5 ms | 0.0223 g / 51% | 0.0306 g / 46% | 0.0343 g / 50% | 4.41 deg/s / 50% |

7 点中值会改动**一半**的样本，手势峰值开始被削平——这就是默认用 3 点的原因。

第 3 步均值滤波同理：7 点 ≈ 34.5 ms，等效 -3 dB 约 13 Hz，在 15 Hz 低通之上会再
去掉 9%~15% 的 σ（AccX 0.0148 g、GyroY 2.55 deg/s），比 3 点（2%~3%）激进得多。

---

## 3. 每一步的原理、判据和**这套数据的实测结果**

> 下面的数字都是 `data_1.csv` 全量（1473 组 / 576,520 行）跑出来的，可作为
> 你以后调参的基线。

### 3.0 pre-clean：清洗前剔除坏组

**时长异常**：对每个 `MovementId` 计算组时长的中位数与 MAD，
`|d − median| / (1.4826·MAD) > 4` 即判为异常（过长和过短都算，方向会在表里
标出）。默认参数在 `data_1.csv` 上命中 **8 组**：

| group | MovementId | 时长(s) | z | 原因 |
| --- | --- | --- | --- | --- |
| 845 | 3 | 0.180 | 7.22 | 过短（截断） |
| 903 | 4 | 0.451 | 6.82 | 过短（截断） |
| 743/742/748/744/749 | 1 | 4.29~4.86 | 4.23~5.30 | 过长（疑似多录/未及时结束） |
| 1380 | 7 | 3.092 | 4.22 | 过长 |

脚本随后把这些组全部列出并询问：`y` 全剔除、`n` 全保留、或输入要剔除的
`group_id`（例如只剔 3 个过长组就填 `743,742,1380`）。想调松/调紧阈值可以在
命令行改：`--duration-mad 6`（更大 = 更宽松）、`--duration-max-seconds 3.5`
（绝对上限，超过就标记）、`--duration-group-by global`（不按动作分别统计）。

**角速度异常**：`|ω|` 的每组 p99 先与同类动作比较（单侧 MAD z > 4），再叠加
绝对上限 800 deg/s。默认命中 **4 组**：1193/1192（动作 3，p99≈795，max≈1060）、
883（动作 4，p99≈669）、940（动作 5，p99≈649）。脚本会把这些组**全部列出**，
然后询问：`y` 全剔除、`n` 全保留、或输入要剔除的 `group_id`。

> 非交互终端（CI / 管道）下默认**保留**，避免脚本卡住；需要自动剔除请加
> `--drop-gyro-outliers drop`。

### 3.1 step 0：蓝牙丢包

**为什么不能用 `dt > 1.5×周期` 判丢包？**

WT901 每包推 8 个样本，`ProgramRuntime(s)` 是**收包时刻**写的，所以：

- 同一包内 8 个样本的时间戳几乎相同（dt ≈ 0.04 ms）；
- 包与包之间是 30 ms 或 60 ms（BLE 连接间隔量化）。

如果按 `dt > 7.5 ms` 判丢包，会把 **12%** 的正常包间隔当成丢包，每组凭空插
331 个假样本。旧 README 里“实际送达率 70~120 行/秒”的结论就是被这个假象误导的。

**正确判据**（行数预算）：

$$
\text{missing} = \text{duration}\times f_{s,ref} + 1 - n
$$

- $f_{s,ref}$ 由全数据集中位得到（本文件 **202.80 Hz**，因为设备时钟比
  `ProgramRuntime` 快约 1.4%）；
- `missing` 同时满足 `> min_missing` 且 `> loss_threshold` 才补点；
- 补的位置：按“每个间隔覆盖了多少个标称周期”给权重，把缺失数分摊到最长的
  几个包间隔上（丢包在物理上就发生在这些间隔里）。

**实测结果**：pre-clean 剔除 12 组后剩 **1461 组**，其中 1426 组判定无缺失、
35 组因时长 < 0.5 s 跳过、**0 组被插值**；观测到的最大缺失比例 3.25%，低于
5% 阈值。

原因是时间戳量化到 30 ms：一个 1~3 s 的组，时长误差 ±30~60 ms ≈ ±6~12 个样本
（约 1.5%），所以**低于 2%~3% 的缺失在原理上无法与量化噪声区分**。真实丢包
明显（≥5%）时会自动触发插值。

想自己核实有没有丢包，可以跑：

```python
import sys; sys.path.insert(0, '.')
from imu_common import load_groups
g = load_groups('data_1.csv', group=1)[0][3]
dur = g['t_sec'].iloc[-1] - g['t_sec'].iloc[0]
print(f'到达率 {len(g)/dur:.1f} 行/秒（设备标称 200 Hz）')
```

≈ 200 行/秒 → 没丢包；明显低于 200 → 丢包。

### 3.2 step 1：中值滤波（3 点）

- 实现：`scipy.ndimage.median_filter(mode='nearest')`，**不用** `signal.medfilt`
  （后者补零，在只有 32 行的短组两端会造出假尖刺）。
- 3 点窗口能干掉单点尖刺，又不会削平手势峰值；5 点更强但会开始圆滑峰值。

**实测**：平均改动 19.5% 的 AccX 样本，|Δ| = 0.0038 g；GyroY 改 21.1%，|Δ| = 0.82 deg/s。

### 3.3 step 2：低通（默认 Butterworth 15 Hz / 4 阶）

- 零相位 `sosfiltfilt`：无群延迟，但需要整段数据（离线）。
- 滤波器用 `fs = fs_ref`（202.8 Hz）设计，**所有组用同一套系数**，保证同一动作
  的不同重复被完全一样地滤波。如果改成 `fs_source="per_group"`，每组用自己的
  时长估 fs，而时长的 ±30 ms 量化误差会让截止频率抖动 ±4%。

**实测（butter 15 Hz）**被滤除成分的 RMS：

| 通道 | RMS | 占原始 σ |
| --- | --- | --- |
| AccX | 0.0715 g | 42.7% |
| AccY | 0.1268 g | 47.5% |
| AccZ | 0.1541 g | 62.1% |
| GyroX | 14.35 deg/s | 21.8% |
| GyroY | 13.37 deg/s | 42.2% |
| GyroZ | 4.66 deg/s | 21.5% |

分频段 RMS（各组中位）说明 15 Hz 以上确实还有能量，且随频率衰减（不是纯白噪声）：

| 通道 | 15–30 Hz | 30–50 Hz | 50–75 Hz | 75–100 Hz |
| --- | --- | --- | --- | --- |
| AccX | 0.065 g | 0.031 g | 0.011 g | 0.004 g |
| AccZ | 0.112 g | 0.089 g | 0.044 g | 0.016 g |
| GyroX | 10.1 deg/s | 6.1 deg/s | 3.1 deg/s | 1.2 deg/s |
| GyroY | 10.6 deg/s | 7.0 deg/s | 2.6 deg/s | 0.8 deg/s |

**小波（db4/4 层/soft）实测**：只去掉 1%~5% 的 σ（AccX 0.0088 g、GyroY 1.51 deg/s）。
因为 Donoho 通用阈值把“白噪声”当噪声，而这里的 15 Hz 以上大部分是真实运动成分，
所以小波非常保守。

> 结论：想要**统一的带限特征**用 `butter`（默认）；想要**尽量不动波形、只削明显
> 噪声**用 `wavelet`。两者不要同时开——那会重复削减。

调 cutoff 的客观依据：先跑一次 `python check_butter_filter.py`，看 `psd.png`
里噪声平台从哪里开始，以及表格里不同 cutoff 的 RMS。

### 3.4 step 3：均值滤波（AccX/Y/Z + GyroY）

实现是 `scipy.ndimage.uniform_filter1d(mode='nearest')`——居中 boxcar 平均，
边缘复值而不是补零，所以 32 行的短组两端也不会出现假的“塌陷”。

长度 $N$ 的滑动平均，-3 dB 点约在 $0.443 f_s/N$：**3 点 ≈ 30 Hz**，只是很轻的一道
平滑；`check_mean_filter.py` 里分析的 **50 ms 窗口（10 个点）** 等效 -3 dB ≈ 9 Hz，
会连带削弱 10~20 Hz 的手势细节，激进得多。

**实测**（在已经过 中值→低通 的数据上再平滑，全量 1473 组均值）：

| 窗口 | 点数≈时长 | AccX 被滤除 RMS | AccY | AccZ | GyroY |
| --- | --- | --- | --- | --- | --- |
| **3（默认）** | 14.8 ms | 0.0027 g（2.2% σ） | 0.0039 g（2.5%） | 0.0050 g（2.9%） | 0.46 deg/s（1.7%） |
| 5 | 24.7 ms | 0.0076 g（6.2%） | 0.0114 g（7.1%） | 0.0145 g（8.3%） | 1.34 deg/s（4.9%） |
| 10 | 49.3 ms | 0.0318 g（26.0%） | 0.0480 g（30.1%） | 0.0603 g（34.6%） | 5.63 deg/s（20.7%） |

> 表中的百分比是“平均 RMS ÷ 平均 σ”；控制台打印的是“先按组算比例再平均”，所以
> 窗 3 时终端会显示 1.9% / 1.9% / 2.8% / 1.7%，与表格差零点几个百分点，属正常。

也就是说默认的 3 点只动了 2%~3% 的能量，属于“抹平台阶”级别；如果你想让
`GyroY` 更平滑（它是单轴抖动最大的通道），可以试 5 点，代价是削弱一部分 10~20 Hz
的手势细节。

> 为什么这一步用均值而不是中值：中值滤波会“跳值”（输出永远是某个原始样本），
> 对已经连续的信号来说反而制造台阶；均值的输出是邻域的平均，连续性好。

### 3.5 step 4：去重力

$$
\mathbf{a}_{linear} = \mathbf{a}_{raw} - R(\text{roll},\text{pitch},\text{yaw})^{\top}\,[0,0,g]^{\top}
$$

`R` 用的是设备融合输出的 `AngleX/Y/Z`（ZYX 内旋）。

**实测**：`|a|` 均值 **1.0167 g → 0.1922 g**；三轴均值 0.0586 / 0.6247 / 0.7189 g
→ -0.0007 / 0.0224 / -0.0297 g。去重力后不为 0 是正常的，剩下的就是手势的
动态加速度。

**角度来源的可靠性检查**：Yaw 置零前后结果差 0（重力在导航系是竖直的，绕竖直轴
旋转不改变它），脚本的单元测试里固定验证了这一点。

---

## 4. 时间轴：两种方案怎么选（这是目前唯一没定下来的参数）

BLE 的时间戳是“按包到达时刻”写的，所以原始 `t_sec` 是**突发型非均匀序列**：
8 个样本挤在 0.04 ms 内，然后跳 30~60 ms。`CONFIG["step0_ble"]["time_axis"]`
控制怎么处理它。

### 方案 A：`fill_only`（当前默认）

只把**判定为丢失**的样本补上；没丢包就一个字节都不动，时间戳原样保留。

**优点**

- 最保守：除真正的丢包外，不引入任何插值误差，每一行仍对应一次真实观测；
- 不会改变点数、不会改变 `ProgramRuntime` 的语义，原始记录可追溯；
- 对本文件（0 丢包）**完全零改动**，`diff` 能直接对比前后差异。

**缺点**

- `t_sec` 仍是非均匀的突发序列，**不能**直接拿它做积分（速度/位移）或严格等间隔
  假设下的算法；
- 采样率只能取一个组级标量（`fs_ref` ≈ 202.8 Hz），时间戳抖动没有反映进去；
- 如果推理端按“每 5 ms 取一个点”的固定节奏处理，训练/推理的时间轴形态不一致。

**什么时候选它**：数据几乎不丢包、下游是滑窗统计特征（当前用法），或者你需要
保留最原始的时间信息。

### 方案 B：`index_uniform`

在 A 的基础上，把时间轴重标为 $t_k = k / f_{s,ref}$（**样本值一律不改**，只改时间
标签，同时 `ProgramRuntime(s)` 也按等间隔重写）。

**优点**

- 时间轴严格等间隔、严格单调，可直接积分求速度/位移，窗口 0.3 s 就是固定 60 点；
- 滤波截止频率、窗长、采样率在训练与推理两端完全一致，不会因为组时长抖动
  （±1.4%）而漂移；
- 复现性最好：`estimate_sample_rate()` 在清洗后文件上稳定返回 200/202.8 Hz。

**缺点**

- 时间标签是“按平均速率重构”的，**不是**真实到达时刻；如果以后要用到达时间分析
  BLE 链路质量，得保留原始文件；
- 每组的时间轴各自从 0 开始，组与组之间的真实时间间隔信息丢失（本流水线本来
  就是逐组处理，影响很小）；
- 如果某些组真实丢包多，等间隔轴会把“时间被拉长”这个事实掩盖掉。

**什么时候选它**：要做速度/位移积分、要做严格定长窗口训练、或者要在嵌入式端按
固定采样率复现。

### 方案 C：插值重采样到严格 200 Hz —— **没有实现**，原因如下

技术上可以按 200 Hz 网格对数值做插值，但在这份数据上不建议：

- 包内 8 个样本共享同一个时间戳，重构每包内部的真实时刻必须**假设**设备速率，
  等于把假设当成数据；
- 重采样会在原有滤波之上再叠一层线性插值低通，进一步削弱高频；
- 时长本身有 ±30 ms 量化误差，重采样会把这个误差固化成点数误差（每组差 ±6 点）。

如果你确实需要固定的 200 Hz 网格，更干净的做法是：先用 `index_uniform` 拿到
等间隔轴，再在**下游**用 `scipy.signal.resample_poly` 一次性转换，这样哪一步做了
插值一目了然。

### 当前选择

默认 `fill_only`（最保守）。**如果你更看重训练/推理的一致性，把这一行改成：**

```python
"time_axis": "index_uniform",     # CONFIG["step0_ble"]
```

两种模式在样本值上**完全一致**（已验证逐点 diff = 0），区别只在时间标签。

---

## 5. 命令行参数

`CONFIG` 是主入口；下面这些只是常用项的临时覆盖，不改文件也能试：

| 参数 | 作用 | 例子 |
| --- | --- | --- |
| `--path` | 换输入文件 | `--path other.csv` |
| `--out` | 换输出文件 | `--out run2/cleaned.csv` |
| `--group` | 只处理某个 `MovementId` 的组 | `--group 3` |
| `--lowpass` | 临时切第 2 步方法 | `--lowpass wavelet` |
| `--time-axis` | 临时切时间轴策略 | `--time-axis index_uniform` |
| `--no-pre-clean` | 跳过清洗前的异常组检测 | |
| `--drop-gyro-outliers {ask,drop,keep}` | 角速度异常组的处置方式 | `--drop-gyro-outliers drop` |
| `--duration-action {ask,drop,keep}` | 时长异常组的处置方式（默认 `ask` 询问） | `--duration-action drop` |
| `--keep-duration-outliers` | 保留时长异常组（等价 `--duration-action keep`） | |
| `--duration-mad` | 时长异常 MAD z 阈值 | `--duration-mad 4.5` |
| `--duration-max-seconds` | 绝对最长时长（秒），超过即标记 | `--duration-max-seconds 3.5` |
| `--duration-min-seconds` | 绝对最短时长（秒），短于即标记 | `--duration-min-seconds 0.6` |
| `--duration-min-groups` | 某动作至少多少组才用该类自己的统计 | `--duration-min-groups 20` |
| `--duration-group-by {MovementId,global}` | 时长阈值按动作还是全局统计 | `--duration-group-by global` |
| `--gyro-mad` / `--gyro-limit` | 角速度异常阈值 / 绝对上限 | `--gyro-limit 700` |
| `--keep-lossy-groups` | step 0 丢包过多时保留整组 | |
| `--no-figure` | 不画对比图（批量跑时更快） | |
| `--dry-run` | 只统计不写文件 | |

常用组合：

```bash
# 只看看效果，不产生任何文件
python clean_imu.py --dry-run

# 换成小波，输出到另一个文件
python clean_imu.py --lowpass wavelet --out cleaned_wavelet.csv

# 只清洗动作 3（162 个重复组）
python clean_imu.py --group 3 --no-figure

# 自动剔除所有异常组，不再询问
python clean_imu.py --drop-gyro-outliers drop --duration-action drop

# 只提示不剔除，先把异常组看一遍
python clean_imu.py --duration-action keep --drop-gyro-outliers keep --dry-run
```

> 指定 `--out` 时，报告和图会跟着输出文件走：`--out run2/cleaned.csv` 会生成
> `run2/cleaned_report.json` 和 `run2/cleaned_steps.png`，**不会**覆盖默认的那两份。

---

## 6. 输出文件说明

### `cleaned_imu.csv`

- 列名与 `data_1.csv` **完全一致**（共 14 列），可直接被现有脚本 `--path` 读回；
- 空行分组保留，`load_groups()` 读回后仍是 1473 组，组内 `t_sec` 从 0 开始；
- `AccX/Y/Z` 已是**线性加速度**（去重力后），`Gyro*` 已滤波，`Angle*` 默认未动；
- 数值统一保留 6 位小数；插值出来的行，文本列（`Timestamp` 等）用前一行填充。

### `cleaning_steps.png`

三行：AccX 逐级对比、GyroY 逐级对比、`|a|` 去重力前后对比。用来看滤波器有没有
把真实瞬态削掉、去重力有没有把 `|a|` 压到 1 g 以下。

### `cleaning_report.json`

包含：组数、输入/输出行数、`fs_ref`、耗时、每步参数、丢包统计、`|a|` 前后均值、
完整 `CONFIG` 副本，以及 `inference_notes`（推理注意事项）。做实验记录时直接
引用即可。

---

## 7. 接下游：从清洗结果造特征

```bash
# 现有的滑窗特征脚本支持 --path，直接吃清洗结果
python sliding_window_features.py --path cleaned_imu.csv
```

注意：`features_*.csv` 里的 `acc_*` 特征从此是**线性加速度**特征，和旧版
（含重力）不可混用、不可对比。

---

## 8. ⚠ 推理部署：**推理时也必须去重力分量**（最重要的一节）

`cleaned_imu.csv` 里的 `AccX/Y/Z` 已经减掉了重力。训练集里 `AccY` 均值是
+0.62 g、`AccZ` 均值是 +0.72 g，去重力后变成 +0.02 g / −0.03 g。也就是说：

> 如果推理时喂给模型的是**原始**加速度，输入分布在 Y、Z 轴上会整体偏移
> 0.6~0.7 g，而模型训练时的 AccY 标准差只有 0.16 g —— 相当于偏了 4 个标准差，
> 准确率会直接崩掉，而且**不会报错**。

### 推理端必须做的事

1. **同一步去重力**：

   ```python
   import numpy as np
   from clean_imu import remove_gravity        # 与训练时同一份实现

   acc = np.array([[ax, ay, az]], float)      # 原始加速度 (g)
   ang = np.array([[roll, pitch, yaw]], float)  # AngleX/Y/Z (deg)
   a_lin = remove_gravity(acc, ang, g_value=1.0)
   ```

2. **同样的滤波顺序**：中值 → 低通/小波 → 均值 → 去重力，一步都不能少、不能换。
   少任何一步，特征分布都会和训练集不一致。
3. **实时性对不上的两处**，二选一，保持两端一致：
   - `butter.zero_phase=True`（默认）用的是 `filtfilt`，需要整段数据。实时端要么
     缓存够长的数据做零相位滤波，要么**训练时就把 `zero_phase` 改成 `False`**
     用因果滤波；
   - `method="wavelet"` 是整段非因果处理，**不能用于实时**。要实时就用 `butter`。
4. **采样率一致**：推理端按 200 Hz（或与 `fs_ref` 相同）出数；若用
   `index_uniform`，训练与推理的时间轴定义完全相同。

### 自检脚本

```python
import numpy as np
from imu_common import load_groups
from clean_imu import apply_group_steps, estimate_reference_rate, CONFIG

fs_ref = estimate_reference_rate(load_groups('data_1.csv'))   # 全量，与清洗时一致
raw = load_groups('data_1.csv', group=1)
cl = load_groups('cleaned_imu.csv', group=1)
same, _ = apply_group_steps(raw[0][3], CONFIG, fs_ref)
diff = np.abs(same['AccX(g)'].to_numpy() - cl[0][3]['AccX(g)'].to_numpy())
print('最大差异', diff.max())      # 约 5e-7，只是 CSV 保留 6 位小数的舍入
```

> 注意 `fs_ref` 必须用**全量数据**求，不能用 `--group` 过滤后的子集，否则滤波器
> 系数会差一点（202.33 vs 202.80 Hz），复现时会出现 ~1e-3 g 的差异。

反过来也建议做一次对照实验：把去重力这一步关掉
（`CONFIG["step4_gravity"]["enabled"] = False`），重新训练/推理，观察准确率是否
明显下降。下降越多，说明模型越依赖线性加速度，这条一致性要求就越关键。

---

## 9. 常见问题

**Q1：输出里 `AccX` 变成 0 附近了，是不是坏了？**
不是。第 4 步去重力后，静止时 `|a| ≈ 0`，`|a|` 均值从 1.017 g 降到 0.192 g 是
正常且预期的结果（剩下的 0.19 g 是手势动态加速度）。

**Q2：组数变少了？**
默认 `load_groups(min_rows=20)` 会丢掉少于 20 行的组；本文件最短 32 行，所以
1473 组全在。用了 `--group` 就只输出该动作的组（组号会按空行顺序重排）。

**Q3：图上中文变成方块？**
装一个中文字体即可：`sudo apt install fonts-noto-cjk`。脚本会自动挑选
Noto Sans CJK / 文泉驿等字体。

**Q4：跑得慢？**
全量 1473 组约 24 s（主要是逐组 `sosfiltfilt`）。批量试参数时加
`--no-figure --dry-run`，或先用 `--group 3` 只跑一个动作。

**Q5：想关掉某一步？**
把对应子字典的 `"enabled"` 改成 `False`。关掉第 4 步会打印一条警告——因为输出
就和已训练的模型不一致了。

**Q6：和以前的脚本什么关系？**
`check_*.py`、`gravity_removal.py`、`wavelet_denoise.py` 这些是**判断/演示**
脚本，用来回答“需不需要这一步、参数取多少”；`clean_imu.py` 是**执行**脚本，
把结论固化成一条可复现的流水线。`run_pipeline.sh` 仍然可以单独跑那些分析脚本，
两者互不冲突。

---

## 10. 还需要你确认的参数（问题清单）

下面这些我按“数据实测 + 常见做法”给了默认值，但最终应该由你的分类效果来定。
你回答后我可以直接改进 `CONFIG`：

| # | 问题 | 现在的默认 | 备选 / 我的建议 |
| --- | --- | --- | --- |
| 1 | 第 2 步截止频率用 15 Hz 还是 20 Hz？ | 15 Hz | 15–30 Hz 仍有 AccX 0.065 g、GyroY 10.6 deg/s 的能量。若分类准确率偏低、瞬态被削，改 20 Hz |
| 2 | 第 3 步均值窗口 3 还是 5？ | 3 | 3 点只去掉 2~3% 的能量；若 `GyroY` 仍抖，可试 5 点（6~8%）。若你实验用的是 30 ms 窗口，对应 `window: 7`（见第 2.7 节） |
| 3 | 要不要让 Angle 也参与滤波（`filter_angle_channels`）？ | 不参与 | 参与后重力估计更平滑但会滞后，通常不需要 |
| 4 | 时间轴选 `fill_only` 还是 `index_uniform`？ | `fill_only` | 要做积分/严格定长窗口就选后者 |
| 5 | 要不要把**六面标定**（`imu_calibration.yaml`）接进流程？ | 没接 | 若 `acc_bias_g` 已稳定，接入可去掉约 0.008 g 的零偏 |
| 6 | 要不要把**陀螺零偏扣除**接进流程？ | 没接 | 组首并非完全静止（首 20 点 GyroY 标准差中位 2.5 deg/s），静态法估零偏可能被污染，建议用 Allan 方差结论再定 |
| 7 | 要不要顺带输出滑窗特征？ | 不做 | 现在是清洗脚本只做清洗，特征交给 `sliding_window_features.py` |
| 8 | `keep_raw_acc` 要不要开？ | 关 | 开着会多 3 列 `AccX_raw(g)` 等，方便排查但没有下游用途 |

---

## 附：这次全量运行的实测摘要

| 项目 | 数值 |
| --- | --- |
| 组数 / 行数 | 1473 组 / 576,520 行（清洗后同） |
| `fs_ref` | 202.80 Hz（设备标称 200 Hz） |
| 丢包 | 0 组触发插值；最大观测缺失 3.25%（低于 5% 阈值） |
| 第 1 步 | 改动 19.5%~22.1% 的 Acc 样本，平均改动 ≤ 0.0086 g |
| 第 2 步 | butter 15 Hz：去掉 0.07~0.15 g、4.7~14.4 deg/s |
| 第 3 步 | 均值 3 点：去掉 0.0027~0.0050 g、0.46 deg/s（占 σ 1.7%~2.9%） |
| 第 4 步 | `|a|` 1.0167 g → 0.1922 g |
| 耗时 | ≈ 24 s（全量） |
