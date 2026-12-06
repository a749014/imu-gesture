# lqc · Takamatsu Tomori（g2 TCN + LSTM）

`cyber-demo` 的第 6 个适配模型（页面下拉框显示名 **Takamatsu Tomori**），
模型 ID `lqc_tcnlstm`，输入与其它成员一致：**400×6**（三轴线加速度 m/s² + 三轴角速度 rad/s）。

来源：`~/Desktop/engineering_tofirst/lqc/model/work/runs/g2_s42`（seed 42，g2 特征组）。
仓库内只随包携带推理所需的文件，训练脚本与特征缓存仍留在原工程。

## 文件

| 文件 | 作用 |
| --- | --- |
| `model/net.py` | `GestureNet`：pointwise stem → 2 层 TCN（k=5，dilation 1/2）→ LSTM → 分类头 |
| `model/work/runs/g2_s42/model.pt` | 权重 + 训练配置（g2，20 通道 × 400 点，无全局特征分支） |
| `model/work/runs/g2_s42/norm_stats.npz` | 训练集每个通道的均值 / 标准差（推理时必须使用） |
| `model/work/runs/g2_s42/{config,metrics,classification_report_val}.json` | 训练配置与指标 |
| `model/work/runs/g2_s42/test1_predictions.csv` | 外部检验集 test_1 的 20 组预测 |

指标（`metrics.json`）：val 99.44% / test 99.79% / test_1 20-20 全对。

## 适配层

`../lqc_adapter.py` 把实时窗口复原成训练时的 20 条序列通道，顺序见
`lqc_adapter.CHANNELS`：

1. 加速度 m/s² → g，角速度 rad/s → deg/s；
2. 用窗口内最安静的 0.15 s 估测并扣除零偏（与流水线 `estimate_recording_bias` 同思路）；
3. 反算相对姿态角 `angle_rel`（陀螺积分）；
4. 派生幅值、主成分投影 `axis_proj`、活跃段内才保留的 `jerk` / `gyro_rate`；
5. 用 `norm_stats.npz` 逐通道标准化后送入网络。

与 `data_wash/imu_pipeline/sliding_window_features.py` 的 `build_signals` 对齐；
在 test_1 的 20 个窗口上直接跑适配层可复现 20/20。

## 重新生成归一化统计

当权重或训练特征表更新后（在 `cyber-demo` 目录执行）：

```bash
python lqc_adapter.py --write-norm \
  --cache ../../lqc/model/work/cache/features.npz \
  --out lqc/model/work/runs/g2_s42/norm_stats.npz
```

`--cache` 指向训练工程的 `model/work/cache/features.npz`，脚本会按
`config.json` 的 seed 复现 80/15/20 分层划分，只在训练集上拟合均值 / 标准差。
