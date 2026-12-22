# WritingRing 轨迹重建改造 — 完成记录

更新时间：2026-12-18

## 原始数据端到端管线（新增，wr_process_raw.py）

从 HF 原始数据（`D:\data\data`，21 用户 × 6 动作）按论文 4.4 + 5.2 自动构建训练样本：

- `*_ring_0.bin`：float64 reshape(-1,7)。时间戳按 BLE 包粒度打点（~58 包/s），行率稳定 ~201Hz → 用行索引均匀时间轴（与清洗版 ~200.9Hz 一致）。
- `*_board_*.gz`：gzip+pickle（`core.sensel_lib` 引用需 stub 模块）；只需 timestamp+contacts（最强接触点），忽略 force_array。
- 论文 4.4 处理：笔画内指数平滑 α=0.5（S_t=αX_t+(1-α)S_{t-1}）；IMU/触控板恒定时钟偏移自动校准；坐标线性插值到 IMU 帧时间。
- 论文 5.2：Madgwick（β=0.041）姿态估计去重力，输出 (lin_acc m/s², gyr rad/s) 6 通道。
- 米制换算：Sensel Morph 240×165mm，y 取 1-y（向上）。
- **校准两阶段**（关键经验）：粗对齐用"笔画内 IMU 运动能量"评分（噪声大，±0.3s 跳动）；精对齐用"真值速度与 6 通道 IMU 帧级互相关"（峰尖到帧级，视觉裁决确认可靠）。粗→精平均修正 ~0.2s。
- 输出与 `wr_data.scan_samples` 兼容的 npy（_x/_y/_mask/_timestamp/_board）+ `process_log.json`（含每样本 delta 与 align_score）。
- 结果：594 成功 / 24 永久跳过（12 个 ring 0 行录制失败、12 个文件缺失；11 个 board 时间戳抖动已用 stable sort 挽回）。清洗数据在 `D:\login\clean`。

## 用原始数据重训结果（D:\login\runs\）

| 运行                  | 数据              | abs_err cm (mean/median) | norm_err  | vel_rmse mm/s |
| ------------------- | --------------- | ------------------------ | --------- | ------------- |
| traj_raw_s42 (v1)   | 粗校准             | 0.907 / 0.734            | 0.296     | 87.3          |
| traj_raw_s42_v2     | 两阶段校准           | 0.520 / 0.378            | 0.165     | 57.2          |
| **traj_raw_s42_v3** | 两阶段 + 150 轮     | **0.528 / 0.386**        | **0.166** | **57.2**      |
| traj_raw_s42_v4     | v3 + 剔除低分 40 样本 | （GPU 被占中止，val 与 v3 相当）   |           | 56.3          |

- v2→v3 无提升（best epoch 71 后过拟合），训练已收敛；精校准带来 0.91→0.52cm 的主要收益。
- 与旧清洗版（0.154cm）差距源于作者逐点人工校准 vs 本管线自动全局恒定偏移；剩余误差主要来自残余对齐噪声（BLE 时间戳 ±0.14s 抖动）与复杂环状轨迹的积分漂移。
- 评估图：`D:\login\runs\traj_raw_s42_v3\cdf_norm_err.png`、`recon_samples.png`、`training_curve.png`；88% 笔画 norm_err<0.3。
- demo 加载新模型：`set TRAJ_RUN_DIR=D:\login\runs\traj_raw_s42_v3` 后运行 `demo.py`。
- `wr_data.load_all(root, min_align_score=)` 支持按 align_score 过滤样本（train_traj.py `--min-align-score`）。
- 训练环境：Python 3.14（D:\python.exe）+ torch 2.11.0+cu128（RTX 5060 Laptop 8GB，batch 8×2 累积）。

## 目标（2026-12-16 原始记录）
在 `net.py` 现有分类网络基础上，新增论文 5.3 的**流式速度回归 + 轨迹重建**模型：
两个 TCN 膨胀卷积块 → 一个 LSTM → 线性层输出 (vx, vy)，积分得到指尖轨迹。

## 代码改动（C:\Users\dyc\Desktop\model）
- `net.py`：新增 `VelocityNet`（原 `GestureNet` 保留不动）
  - tcn1: kernel 5, dilation 1, 6→128；tcn2: kernel 5, dilation 2, 128→128（居中 padding，感受野 13 帧 = 论文窗口长度）
  - LSTM(hidden 128, 1 层) → Linear(128)+ReLU → Linear(→2)
  - 逐帧输出 (B,T,2) 速度；stride=1，全序列一次前向等价于流式逐帧；参数量 236,290
- `wr_data.py`：扫描 npy、速度目标 v=dy/dt（接触帧中心差分）、缩放器、70/10/20 划分、15000 帧长片段（短样本左侧补零、长样本居中裁剪；训练时每轮随机裁剪偏移）
- `wr_metrics.py`：逐笔画积分重建，归一化误差 ‖p̂−p‖/L（L=笔画 bbox 对角线）+ cm 绝对误差 + 速度 RMSE；支持整样本流式评估
- `train_traj.py`：masked MSE（仅触地帧）、Adam 1e-3、batch 8×梯度累积 2（=论文 batch 16；batch 16 显存 7GB 会使 cuDNN LSTM 回退慢路径）、15000 帧、早停
- `eval_traj.py`：测试集评估 + 生成 CDF 图、重建样例图、训练曲线

## 数据
- 位置：`C:\Users\dyc\Desktop\data`（= HF `dBHz/WritingRing` 的 clean_data_delete_g 清洗版）
- 21 用户 × 6 动作 = 566 样本；x: (T,6) 已去重力线加速度+角速度；y: (T,2) 米制、每笔画归零的位移；mask: 触地帧；约 200.9 Hz
- 划分（seed 42）：训练 396 / 验证 57 / 测试 113

## 最终结果（`work\runs\traj_s42\`，best epoch 24，训练 36 轮早停）
- 测试集（整样本流式推理，8137 个笔画）
  - 归一化误差 mean 0.1464，median 0.1240，p90 0.242，p95 0.303
  - 绝对误差 mean 0.154 cm / median 0.122 cm（论文 0.164 cm）
  - 帧级速度 RMSE 64.8 mm/s
- 说明：论文 0.073 是按完整字母/单词轨迹的 bbox 对角线归一化；本数据每条样本是一个书写 block，只能按笔画归一化（L 更小），因此归一化值不可直接对比，cm 级绝对误差可比。
- 另一个 120 轮实验 `work\runs\traj_s42_long`：第 18 轮后过拟合，测试 0.1486，略差，未采用。

## 产物
- 模型权重：`work\runs\traj_s42\model.pt`（含 scaler 与 config）
- 指标：`work\runs\traj_s42\metrics.json`、`test_strokes.csv`
- 图：`cdf_norm_err.png`、`recon_samples.png`、`training_curve.png`
- 训练日志：`work\runs\traj_s42_train.log`