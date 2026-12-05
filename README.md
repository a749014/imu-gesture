# 夜间赛车场 · 七模型 Demo

用 IMU（WT9011DCL-BT50 / BWT901BLE5.0）做 **10 类手势识别**，并在网页端把它们映射成赛车操作（加速、刹车、漂移、氮气、鸣笛、换道、绕桩）。页面有两块：

- **实时赛道** `/live.html`：蓝牙实时识别 + 夜间试车场动画 + 虚拟试驾；
- **离线分析** `/`：上传特征包做批量识别（也可只连设备做 2 秒窗口实时识别）。

演示服务集成了团队 7 个手势模型，可在页面下拉框中切换（默认 `KPY · ResNet-1D`）。

另外，`asdeep/imu-gesture` 是成员 ASDeep 的**独立工程**（IMUNet，9 手势 + 无动作），未接入上述 7 模型 Demo，需单独启动。

---

## 一、目录总览

```text
夜间赛车场_七模型_Demo/
├─ start.cmd                  # Windows 一键启动（转调 demo_kpy/start-racing.cmd）
├─ 使用说明.txt                # 原版一句话说明
├─ requirements.txt           # Demo 依赖（与 demo_kpy/requirements.txt 一致）
├─ kpy-racing/demo_kpy/       # ★ 演示服务（唯一入口）：HTTP 服务 + 网页 + 7 模型接入
├─ cyber-demo/                # 多模型适配层 + 6 个模型的权重与推理代码
├─ dxz/                       # 成员 DXZ：MoE（混合专家）手势模型
├─ dyc/                       # 成员 DYC：四模型融合 + Windows 指令映射
├─ kpy/                       # 成员 KPY：ResNet-1D 训练成果包
├─ syf/                       # 成员 SYF：MiniRocket（4 通道）成果包
├─ asdeep/imu-gesture/        # 成员 ASDeep：IMUNet 指尖手势（独立工程，未接入 Demo）
└─ data_wash/                 # IMU 数据清洗 / 分析流水线（训练前的数据准备）
```

| 目录 | 作用 | 是否 Demo 入口 |
| --- | --- | --- |
| `kpy-racing/demo_kpy` | 启动 Web 服务、加载模型、蓝牙桥接、实时/离线页面 | ✅ 是 |
| `cyber-demo` | 6 个成员模型的统一预测适配层与权重（输入 400×6 → 10 类概率）；第 7 个 KPY 由 Demo 直连 | ❌ 被 `server.py` 引用 |
| `dxz` | MoE 序列模型与单文件推理脚本 | ❌ 独立推理 |
| `dyc` | 9/10 类手势引擎、训练/分组训练、指令执行、实验报告 | ❌ 独立服务 |
| `kpy` | ResNet-1D 的训练脚本、权重、指标与实验报告 | ❌ 训练/复现 |
| `syf` | 单 MiniRocket + Ridge，仅选 4 条物理通道，含报告 | ❌ 训练/复现 |
| `asdeep` | IMUNet（3×Conv1d + BiGRU）独立工程：训练、流式推理、Web 演示与指令执行 | ❌ 独立服务 |
| `data_wash` | 丢包分析、滤波、去重力、标定、增强、滑窗特征 | ❌ 数据准备 |

> `cyber-demo` 不是独立入口：`kpy-racing/demo_kpy/server.py` 会在运行时把 `cyber-demo` 加入 `sys.path`，通过 `model_registry` 懒加载 6 个模型。

---

## 二、各目录详解

### 1. `kpy-racing/demo_kpy` — 演示服务（主程序）

| 文件 / 目录 | 说明 |
| --- | --- |
| `server.py` | HTTP 服务：静态页面 + `/api/models`、`/api/model_info`、`/api/live/*`、`/api/ble/*`、`/api/predict_features` |
| `model/imu_model.py` | ResNet-1D 结构、checkpoint 读取、特征包读取、归一化 |
| `model/live_features.py` | 实时流式特征：去重力、22 通道序列 + 382 维全局特征 |
| `models/best_resnet1d_imu.pth` | 默认模型（KPY ResNet-1D + 全局特征 MLP，22×400 + 382，测试准确率 98.31%） |
| `metrics/metrics_summary.json` | 训练数据量、划分方式、准确率 / Macro-F1 等 |
| `web/index.html` | 离线分析页（上传 `features` 特征 ZIP） |
| `web/live.html` | 实时赛道页（夜间试车场 + 虚拟试驾） |
| `web/race.js` | 手势 → 赛车动作映射与赛车动画 |
| `web/paddock.css` | 夜间主题样式 |
| `web/sample_features.zip` | 可直接上传的示例特征包（8 个 `seq_*.csv` + 3 个 `global_*.csv`） |
| `ble_bridge.py` + `BWT901BLE5.0_python_sdk/` | 浏览器不支持 Web Bluetooth 时的**服务端蓝牙兜底** |
| `local_deps/` | 随包携带的 PyWavelets（`pywt`），通过 `PYTHONPATH` 注入 |
| `requirements.txt` | Demo 服务依赖（numpy / pandas / torch / scipy / PyWavelets / bleak） |
| `smoke_test.py` | 用示例特征包做端到端自检 |
| `verify_live_features.py` | 校验实时特征与离线特征一致 |
| `start-racing.cmd` | 设置 `PYTHONPATH=local_deps` 后执行 `py -3.12 server.py --port 18767` |

**接入的 7 个模型**（由 `cyber-demo/models.json` 定义，页面下拉框可切换）：

| 模型 ID | 名称 | 权重位置 |
| --- | --- | --- |
| `kpy` | KPY · ResNet-1D（默认） | `demo_kpy/models/best_resnet1d_imu.pth` |
| `current` | CNN–GRU · 20261120 | `cyber-demo/run/model.pt` |
| `features4` | CNN–GRU · features(4) 候选 | `cyber-demo/training_features4/gru.pt` |
| `features4_cnn` | 小型 CNN · 五段均值池化 | `cyber-demo/training_features4/cnn.pt` |
| `pool_best` | 池化优选 · 端点与均值 | `cyber-demo/training_features4/pool_best.pt` |
| `dxz_seq` | 组员 DXZ · MoE 序列模型 | `cyber-demo/member_ver2/dxz/moe_seqonly_best.pth` |
| `multiscale` | 多尺度 CNN–BiGRU · 六通道 | `cyber-demo/multiscale_run/best.pt` |

### 2. `cyber-demo` — 多模型适配层

- `model_registry.py`：把各成员模型统一成 `predict(samples) -> 10 类概率`。输入固定为 **400×6**（三轴加速度 m/s²、三轴角速度 rad/s），内部负责单位换算、去重力、通道扩展和标签对齐。
- `models.json`：模型清单（ID、显示名、权重路径、适配器）。
- 适配器：
  - `retrained_adapter.py`：GRU / 小型 CNN（features4 系列）；
  - `pool_adapter.py`：序列池化变体；
  - `member_adapter.py`：调用 `dxz/infer.py` 的 `GestureClassifier`；
  - `multiscale.py`：多尺度 CNN + BiGRU，自动扩成 10 通道。
- `imu_gesture/`：`RecognitionEngine`（9/10 类、256/400 点窗口、姿态与指令配置），供 `current` 模型加载；与 `dyc/imu_gesture` 同源。
- `run/config_used.json`：`current` 模型的 10 类手势配置与归一化元数据。
- `requirements.txt`：仅需 numpy + torch（推理适配层，不含训练代码）。

### 3. `dxz` — 成员 DXZ：MoE 手势模型

| 文件 | 说明 |
| --- | --- |
| `infer.py` | **单文件**推理脚本（网络定义 + 归一化 + 原始录制适配），只依赖 numpy / torch |
| `moe_seqonly_best.pth` | 推荐权重，MoE 4 专家 top-2，仅序列分支（测试 99.37%） |
| `moe_random_best.pth` | 序列 + 382 维窗口特征，精度略低但整轮留出更稳 |
| `csv_to_npz.py` | 把按空行分组的 WT901 CSV 转成 `[11,400]` 的 NPZ 窗口 |
| `npz/` | 已转换的 20 段示例窗口（`windows.csv` 为索引） |
| `test_1.csv` | 原始录制示例 |
| `使用说明.md` | 输入格式（11 通道顺序 / 单位）、Python API 与命令行用法 |
| `requirements.txt` | 推理依赖（numpy / torch / scipy / PyWavelets；读特征表另需 pandas） |

### 4. `dyc` — 成员 DYC：四模型融合

- `imu_gesture/`：核心引擎（`engine.py` 识别、`model.py` 网络、`data.py` 读取、`orientation.py` 姿态、`actions.py` 执行 Windows 指令）。
  - `serve.py`：本地推理服务，可把识别结果直接映射为按键/媒体/热键/URL/命令。
  - `train.py` / `train_groups.py` / `grouped.py`：单模型与分组训练。
  - `replay.py` / `predict_groups.py` / `synthetic.py`：回放、整组预测、合成数据。
- `runs/`：4 个 `a9-*` 训练结果（9 类、9 类+无动作、10 类归一化、10 类 focal loss）。
- `config/gestures.json`：手势 → 指令映射与推理阈值（可在网页修改）。
- `requirements.txt`：训练与服务依赖（torch / numpy / pandas / scikit-learn / matplotlib / scipy）。
- `tools/`：`ensemble_a9.py`（四模型融合评估）、`make_charts.py`、`analyze_runs.py` 等。
- `report/`、`out/`：实验日志与图表。

### 5. `kpy` — 成员 KPY：ResNet-1D 训练成果包

`resnet1d_features_v2_project/`：

- `train.py` / `predict.py` / `imu_model.py`：训练、预测、模型与特征读取；
- `results/`：`best_resnet1d_imu.pth`、逐轮日志、指标、混淆矩阵、曲线；
- `docs/`、`experiment_report.md`：数据说明与实验报告（测试准确率 98.31%，Macro-F1 98.32%）；
- `data/`：放置 `features(3).zip` 后可复现训练；
- `prepared_test_1/`：从 `test_1.csv` 准备出的测试特征；
- `requirements.txt`：训练 / 预测依赖（numpy / pandas / scikit-learn / matplotlib / torch）。

### 6. `syf` — 成员 SYF：MiniRocket（4 通道）

`minirocket_selected/`：

- `models/minirocket.joblib`：唯一部署模型（单 MiniRocket + Ridge，9996 维 PPV 编码）；
- 输入只用 4 条时序通道：`lin_acc_x`、`lin_acc_z`、`lin_acc_mag`、`angle_rel_z`；
- `code/`：`select_train.py`（选通道 + 训练）、`predict.py`、`warmup.py`、`make_report.py`；
- `results/`、`report.html`、`RESULTS.txt`：分组 5 折 90.63%±4.33%，同一留出集 85.44%；
- `requirements.txt`：固定版本依赖（numpy / scipy / pandas / scikit-learn / numba / llvmlite / joblib）。

### 7. `asdeep` — 成员 ASDeep：IMUNet 指尖手势（独立工程）

`asdeep/imu-gesture/` 是完整可独立运行的工程，自带 `README.md`、`使用说明.md`、`目录说明.md`；**未接入 7 模型 Demo**，需要单独启动。

- `imu_gesture/`：核心包
  - `model.py`：IMUNet（3 层 Conv1d + BiGRU + 拼接池化，约 7.6 万参数）；
  - `data.py` / `train.py`：CSV → 切窗 → 归一化/增强 → 按被试 LOPO / K 折划分与训练；
  - `engine.py`：流式推理（缓冲、去重力、静止门控、EMA、稳定窗口、冷却、重新武装）；
  - `serve.py`：HTTP + SSE 服务（`/api/gestures`、`/api/live`、`/api/replay_csv` 等）；
  - `actions.py`：按键/媒体指令执行（默认 dry-run）；
  - `feature_extract.py` / `features_data.py` / `train_features.py` / `predict_features.py`：特征表 → 窗口的融合链路；
  - `grouped.py` / `train_groups.py` / `predict_groups.py`：九通道“整组”模型（离线，完整动作跑完才预测）。
- `config/gestures.json`：10 类（9 手势 + `无动作`）、置信度、冷却、静止门控与指令映射。
- `web/`：`index.html` 回放页 + `live.html` 蓝牙实时页。
- `runs/`：训练产物；`20261120-131814` 为当前部署模型（10 类 / 2 秒窗口，测试 macro-F1 0.9781）。
- `data/`：本包只带 `README.md` 与 `split_f3.npz`，约 640 MB 的 `real/`、`features_v2/`、`windows_v2/` 需自行准备。
- `tools/` / `tests/` / `docs/`：数据准备与诊断脚本、单元测试、长文档与报告。
- `requirements.txt`：torch / numpy / pandas / scikit-learn / matplotlib / scipy。

关键指标：LOPO（逐人留出）平均 macro-F1 **0.771 ± 0.152**；2 秒窗口模型（`20261120-131814`）测试 macro-F1 **0.9781**。上下滑与点按类是短板，详见其 `README.md`。

### 8. `data_wash` — IMU 数据清洗 / 分析流水线

- `imu_pipeline/`：训练前的标准流程，详见其 `README.md` 与 `CLEANING_GUIDE.md`。
  - 质量诊断：`packet_loss_analysis.py`（丢包/抖动）、`check_median_filter.py`、`check_butter_filter.py`、`check_mean_filter.py`；
  - 校正与去噪：`gravity_removal.py`、`gyro_bias_removal.py`、`six_face_calibration.py`、`wavelet_denoise.py`、`allan_variance.py`；
  - 一键清洗：`clean_imu.py`（异常组剔除 → 丢包插值 → 中值 → 低通/小波 → 均值 → 去重力）；
  - 特征与增强：`sliding_window_features.py`、`augment_imu.py`；
  - 反戴诊断：`diagnose_flip.py`；
  - `run.sh`：按推荐顺序跑完（合并 CSV → 反戴诊断 → 一键清洗 → 滑窗特征 → 打包 `features.zip`），需先激活 `guanganzhiyi` conda 环境。
- `analyze_movements.py`：按空行分组统计动作组数与 MovementId 分布。
- `vqf_orientation.py`：用 VQF 逐组估计姿态，与设备 `AngleX/Y/Z` 对比（需额外 `pip install vqf`）。
- `requirements.txt`：清洗流水线依赖（numpy / pandas / scipy / matplotlib / PyYAML / PyWavelets）。

---

## 三、运行 Demo

### 环境要求

- **Python 3.12**（Windows 使用 `py -3.12`；已验证 torch 2.x / numpy 2.x）；
- 首次运行需安装依赖；
- 建议使用 **Chrome / Edge**（Web Bluetooth 需要）；
- 可选硬件：WT9011DCL-BT50 / BWT901BLE5.0，不接硬件也可用页面上的虚拟试驾。

### 各目录 requirements.txt 一览

| 用途 | requirements 文件 | 安装命令（在仓库根目录执行） |
| --- | --- | --- |
| 运行 Demo | `requirements.txt`（内容与 `kpy-racing/demo_kpy/requirements.txt` 一致） | `python -m pip install -r requirements.txt` |
| Demo 服务（直接安装） | `kpy-racing/demo_kpy/requirements.txt` | `python -m pip install -r kpy-racing/demo_kpy/requirements.txt` |
| 多模型适配层 | `cyber-demo/requirements.txt` | `python -m pip install -r cyber-demo/requirements.txt` |
| DXZ 推理（本包未含训练代码） | `dxz/requirements.txt` | `python -m pip install -r dxz/requirements.txt` |
| DYC 训练 / 服务 | `dyc/requirements.txt` | `python -m pip install -r dyc/requirements.txt` |
| KPY 训练 / 预测 | `kpy/resnet1d_features_v2_project/requirements.txt` | `python -m pip install -r kpy/resnet1d_features_v2_project/requirements.txt` |
| SYF 训练 / 预测 | `syf/minirocket_selected/requirements.txt` | `python -m pip install -r syf/minirocket_selected/requirements.txt` |
| ASDeep 训练 / 服务 | `asdeep/imu-gesture/requirements.txt` | `python -m pip install -r asdeep/imu-gesture/requirements.txt` |
| data_wash 数据清洗 | `data_wash/requirements.txt` | `python -m pip install -r data_wash/requirements.txt` |

### 方式 A：Windows 一键启动

1. 完整解压本目录；
2. 首次安装依赖（在解压目录执行，二选一）：

   ```bat
   py -3.12 -m pip install -r requirements.txt
   :: 或者只装 Demo 服务自己的依赖
   py -3.12 -m pip install -r kpy-racing/demo_kpy/requirements.txt
   ```

3. 双击根目录 `start.cmd`（等价于运行 `kpy-racing/demo_kpy/start-racing.cmd`）；
4. 浏览器会自动打开 `http://127.0.0.1:18767/`。

### 方式 B：手动启动（Windows / Linux / macOS）

```bash
# 安装依赖（在仓库根目录执行，已在方式 A 装过可跳过）
python -m pip install -r requirements.txt
# 或：python -m pip install -r kpy-racing/demo_kpy/requirements.txt

cd kpy-racing/demo_kpy

# 启动（Windows 可用 py -3.12 代替 python）
python server.py --port 18767
```

Linux / macOS 若想让 `local_deps` 里的 PyWavelets 生效：

```bash
PYTHONPATH=./local_deps python server.py --port 18767
```

启动后终端会打印地址，手动打开：

- 离线分析：<http://127.0.0.1:18767/>
- 实时赛道：<http://127.0.0.1:18767/live.html>

**常用参数**

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--port` | `8000`（启动脚本用 `18767`） | HTTP 端口 |
| `--host` | `127.0.0.1` | 监听地址，局域网访问可设 `0.0.0.0` |
| `--no-browser` | 关 | 不自动打开浏览器 |
| `--step-sec` | `0.5` | 实时窗口平移步长（窗口固定 2 秒） |
| `--threshold` | `0.55` | 低于该置信度视为“无明显手势” |
| `--gravity-by` | `auto` | 去重力方式：`auto` / `angle` / `lowpass` |

### 页面使用

**离线分析 `/`**

1. 上传训练时同结构的特征 ZIP：8 个 `seq_*.csv` + 3 个 `global_*.csv`（可带 `MovementId` 标签）；
2. 可先用 `web/sample_features.zip` 试跑；
3. 返回每行的 Top-3 预测、置信度、类别统计；带标签时给出命中率。

**实时赛道 `/live.html`**

1. 在右上角选择识别模型（7 个模型之一）；
2. 点击“连接设备”，通过 Web Bluetooth 连接 IMU；浏览器不支持时会走服务端 BLE 兜底；
3. 填满 2 秒窗口后开始逐窗识别，页面显示实时类别、Top-3、采样率、单窗推理耗时；
4. 不接硬件时，可直接点击“虚拟试驾 · 手势对照”里的按钮玩赛车。

**手势 → 赛车动作**

| 手势 | MovementId | 赛车动作 |
| --- | --- | --- |
| 向上滑 | 1 | 加速 |
| 向下滑 | 2 | 刹车 |
| 顺时针画圈 | 3 | 顺时针漂移 360° |
| 逆时针画圈 | 4 | 逆时针漂移 360° |
| 双击 | 5 | 氮气加速 |
| 单击 | 6 | 鸣笛 |
| 向左滑 | 7 | 左换道 |
| 向右滑 | 8 | 右换道 |
| 连续左右滑 | 9 | 绕桩 |
| 无动作 | 10 | 不触发 |

### 自检（可选）

```bash
cd kpy-racing/demo_kpy
python smoke_test.py          # 用 sample_features.zip 端到端跑一遍
python verify_live_features.py  # 校验实时特征与离线特征一致
```

---

## 四、单独运行各子项目（可选）

**DXZ · MoE**

```bash
cd dxz
python -m pip install -r requirements.txt          # numpy / torch / scipy / PyWavelets
python infer.py --ckpt moe_seqonly_best.pth --npz npz/test_1_g01_movement_1.npz
python infer.py --ckpt moe_seqonly_best.pth --raw-csv test_1.csv
python infer.py --ckpt moe_seqonly_best.pth --data <features目录> --index 42
```

**DYC · 四模型融合服务**

```bash
cd dyc
python -m pip install -r requirements.txt          # torch / numpy / pandas / scikit-learn / matplotlib / scipy
python -m imu_gesture.serve --port 8000 \
  --runs runs/a9-20261130-180852,runs/a9-20261130-181016,runs/a9-20261130-181233,runs/a9-20261130-181743
```

**KPY · ResNet-1D 训练 / 预测**

```bash
cd kpy/resnet1d_features_v2_project
python -m pip install -r requirements.txt          # numpy / pandas / scikit-learn / matplotlib / torch
python train.py --data "data/features(3).zip" --output results
python predict.py --model results/best_resnet1d_imu.pth --data "new_features.zip" --row 0
```

**SYF · MiniRocket**

```bash
cd syf/minirocket_selected
python -m pip install -r requirements.txt          # 固定版本：numpy / scipy / pandas / scikit-learn / numba / joblib
python code/warmup.py
python code/predict.py --model models/minirocket.joblib --features-dir /你的路径/features --output predictions.csv
```

**ASDeep · IMUNet（独立工程）**

```bash
cd asdeep/imu-gesture
python -m pip install -r requirements.txt          # torch / numpy / pandas / scikit-learn / matplotlib / scipy

# 1) 无数据时先跑通流程：生成合成数据并训练
python -m imu_gesture.synthetic --out data/synthetic --subjects 10 --trials 4
python -m imu_gesture.train --data data/synthetic --epochs 40

# 2) 真实数据训练（需自行准备 data/windows_v2 或 data/real）
python -m imu_gesture.train --data data/windows_v2 --epochs 40
python -m imu_gesture.train --data data/real --epochs 40 --window-size 400   # 2 秒窗口，供 /live 使用

# 3) 留一被试交叉验证（LOPO）
python -m imu_gesture.train --data data/real --cv lopo

# 4) 启动网页演示（默认自动选 runs/ 下最新的六通道模型）
python -m imu_gesture.serve --port 8000
# 指定模型：python -m imu_gesture.serve --port 8000 --run runs/20261120-131814
```

打开 `http://127.0.0.1:8000/`（CSV 回放）与 `http://127.0.0.1:8000/live`（蓝牙实时）。

**data_wash · 一键清洗**

```bash
cd data_wash
python -m pip install -r requirements.txt   # numpy / pandas / scipy / matplotlib / PyYAML / PyWavelets
cd imu_pipeline
# 如果使用现成的 conda 环境：conda activate guanganzhiyi
python clean_imu.py                # → cleaned_imu.csv / cleaning_steps.png / cleaning_report.json
python clean_imu.py --dry-run      # 只看统计
```

---

## 五、注意事项

- 各模型的**输入约定不同**：Demo 服务统一使用 `400×6`（m/s²、rad/s）再内部换算；`dxz` 需要 11 通道 `[400, 11]`（g、deg/s，已去重力）；`dyc` 使用 `(400, 9)`（m/s²、rad/s、度）。单独调用时请按各自 README / 使用说明对齐单位与通道顺序。
- 模型指标多为**样本级随机划分**结果（数据无被试 ID），不等于跨被试泛化性能；引用准确率时请注明口径。
- `data_wash` 输出的 `AccX/Y/Z` 已去重力，推理时必须做同样的去重力处理，详见 `data_wash/imu_pipeline/CLEANING_GUIDE.md` 第 8 节。
- `asdeep/imu-gesture` 是独立工程，不参与 7 模型 Demo 的模型切换；其 `data/` 目录未包含大体量数据集，训练前请先按 `asdeep/imu-gesture/data/README.md` 准备。
- 端口被占用时用 `--port` 换一个；Windows 首次运行蓝牙相关功能会提示授权。
