# 夜间赛车场 · 七模型 Demo

用 IMU（WT9011DCL-BT50 / BWT901BLE5.0）做 **10 类手势识别**，并在网页端把它们映射成赛车操作（加速、刹车、漂移、氮气、鸣笛、换道、绕桩）。页面有两块：

- **实时赛道** `/live.html`：蓝牙实时识别 + 夜间试车场动画 + 虚拟试驾；
- **离线分析** `/`：上传特征包做批量识别（也可只连设备做 2 秒窗口实时识别）。

演示服务集成了团队 **7 个手势模型**（KPY 直连 + `cyber-demo` 里 6 个成员适配模型），可在页面下拉框中随时切换；服务端蓝牙模式下切换模型**不会断开设备连接**。

---

## 一、目录总览

```text
夜间赛车场_七模型_Demo/
├─ start.cmd                    # Windows 一键启动（转调 demo_kpy/start-racing.cmd）
├─ 使用说明.txt                  # 原版一句话说明
├─ requirements.txt             # Demo 依赖（与 demo_kpy/requirements.txt 一致）
├─ kpy-racing/demo_kpy/         # ★ 演示服务（唯一入口）：HTTP + 网页 + 起止门控 + 7 模型接入
└─ cyber-demo/                  # 多模型适配层 + 6 个成员模型的工程与权重
   ├─ model_registry.py         # 统一 predict(400×6) → 10 类概率
   ├─ models.json               # 模型清单（ID / 显示名 / 适配器 / 权重路径）
   ├─ *_adapter.py              # asdeep / dxz / dyc / lqc / syf 五个成员适配器
   ├─ imu_gesture/              # checkpoint 适配器用的旧版引擎包
   ├─ asdeep/imu-gesture/       # 成员 ASDeep：IMUNet 特征融合（独立工程 + 适配接入）
   ├─ dxz/                      # 成员 DXZ：MoE 序列模型（两套权重）
   ├─ dyc/                      # 成员 DYC：四权重概率平均 + Windows 指令映射
   ├─ kpy/                      # 成员 KPY：ResNet-1D 训练成果包
   ├─ lqc/                      # 成员 LQC：TCN + LSTM（20 通道特征）
   └─ syf/                      # 成员 SYF：MiniRocket（4 通道）成果包
```

| 目录 | 作用 | 是否 Demo 入口 |
| --- | --- | --- |
| `kpy-racing/demo_kpy` | 启动 Web 服务、起止门控、蓝牙桥接、实时/离线页面 | ✅ 是 |
| `cyber-demo` | 6 个成员模型的统一预测适配层与权重（输入 400×6 → 10 类概率）；第 7 个 KPY 由 Demo 直连 | ❌ 被 `server.py` 引用 |
| `cyber-demo/asdeep` | IMUNet 特征融合：训练、流式推理、Web 演示，同时作为 `asdeep_fusion` 接入 Demo | ❌ 独立服务 / 被适配 |
| `cyber-demo/dxz` | MoE 序列模型与单文件推理脚本 | ❌ 独立推理 / 被适配 |
| `cyber-demo/dyc` | 9/10 类手势引擎、训练/分组训练、指令执行、实验报告 | ❌ 独立服务 / 被适配 |
| `cyber-demo/kpy` | ResNet-1D 的训练脚本、权重、指标与实验报告 | ❌ 训练/复现 |
| `cyber-demo/lqc` | TCN + LSTM（20 通道特征）推理包 | ❌ 被适配 |
| `cyber-demo/syf` | 单 MiniRocket + Ridge，仅选 4 条物理通道，含报告 | ❌ 训练/复现 / 被适配 |

> `cyber-demo` 不是独立入口：`kpy-racing/demo_kpy/server.py` 会在运行时把 `cyber-demo` 加入 `sys.path`，通过 `model_registry` 懒加载 6 个模型。
>
> 训练前的数据清洗流水线（`data_wash`）与大部分原始数据集不在本仓库，需要时请按各自说明另行准备。

---

## 二、各目录详解

### 1. `kpy-racing/demo_kpy` — 演示服务（主程序）

| 文件 / 目录 | 说明 |
| --- | --- |
| `server.py` | HTTP 服务：静态页面 + `/api/models`、`/api/model_info`、`/api/live/*`、`/api/ble/*`（含 `/api/ble/model` 热切换模型）、`/api/predict_features` |
| `model/imu_model.py` | ResNet-1D 结构、checkpoint 读取、特征包读取、归一化 |
| `model/live_features.py` | 实时流式特征：去重力、22 通道序列 + 382 维全局特征 |
| `online_detection/gesture_detector.py` | 因果起止门控：落桌冲击 → 持续动作 → 抬指确认 → 只分类一次；说明见其 `README.md` |
| `config/active_thresholds.json` | “动作检测”阈值（加速度 / 角速度门限、前后留白），网页可调并回写 |
| `config/gate_thresholds.json` | 起止门控参数（冲击峰值、静止确认、抬指判定、合并窗口），网页可调 |
| `config/*.default.json` | 上述两份配置的出厂默认值，页面 `reset` 时恢复 |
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

**接入的 7 个模型**（`kpy` 由 Demo 直连，其余 6 个由 `cyber-demo/models.json` 注册；页面下拉框可切换）：

| 模型 ID | 页面显示名 | 权重位置 |
| --- | --- | --- |
| `kpy` | `kpy_ResNet-1D`（下拉框默认） | `kpy-racing/demo_kpy/models/best_resnet1d_imu.pth` |
| `asdeep_fusion` | `asdeep_IMUNet-Fusion` | `cyber-demo/asdeep/imu-gesture/runs/features-20261122-113627` |
| `dxz_seqonly` | `dxz_MoE-SeqOnly` | `cyber-demo/dxz/moe_seqonly_best.pth` |
| `dxz_random` | `dxz_MoE-Random` | `cyber-demo/dxz/moe_random_best.pth` |
| `dyc_a9` | `dyc_A9-Ensemble` | `cyber-demo/dyc/runs/a9-20261130-180852` 等 4 个 run |
| `syf_minirocket` | `syf_MiniRocket` | `cyber-demo/syf/minirocket_selected/models/minirocket.joblib` |
| `lqc_tcnlstm` | `Takamatsu Tomori` | `cyber-demo/lqc/model/work/runs/g2_s42` |

> `models.json` 的 `default` 字段为 `asdeep_fusion`（适配层直接调用时的缺省）；网页下拉框默认仍取第一项 `kpy`。蓝牙会话中切换模型会清空门控与缓冲，但不会断开连接。

### 2. `cyber-demo` — 多模型适配层

- `model_registry.py`：把各成员模型统一成 `predict(samples) -> 10 类概率`。输入固定为 **400×6**（三轴加速度 m/s²、三轴角速度 rad/s），内部负责单位换算、去重力、通道扩展和标签对齐，并校验标签集合与概率归一化。
- `models.json`：模型清单（ID、显示名、适配器、权重路径），当前注册 6 个成员模型。
- 适配器（每个成员一个，均实现 `predict_proba(samples)`）：
  - `asdeep_adapter.py`：以私有包名 `asdeep_imu_gesture` 导入 ASDeep 引擎，加载特征融合 checkpoint；
  - `dxz_adapter.py`：直接加载 `dxz/infer.py`，按 11 通道 `[400, 11]` 约定推理；
  - `dyc_adapter.py`：以 `dyc_imu_gesture` 别名导入 DYC 引擎，对 4 个 `a9-*` 权重做概率平均（实时窗口已去重力，`gravity=False`）；
  - `syf_adapter.py`：加载 MiniRocket + Ridge 的 joblib 包，只取 4 条物理通道；
  - `lqc_adapter.py`：把实时窗口复原成训练时的 20 条通道，并用 `norm_stats.npz` 做训练集标准化。
- `imu_gesture/`：旧版 `RecognitionEngine`（9/10 类、256/400 点窗口、姿态与指令配置），供 `model_registry` 的 `checkpoint` 分支使用。
- `retrained_adapter.py`、`multiscale.py`：早期候选模型（GRU / 小型 CNN / 多尺度 CNN–BiGRU）的适配器，当前未在 `models.json` 注册，保留备用。
- `requirements.txt`：numpy / torch / scipy / joblib / pandas / numba / scikit-learn / threadpoolctl（推理适配层，不含训练代码）。

### 3. `cyber-demo/dxz` — 成员 DXZ：MoE 手势模型

| 文件 | 说明 |
| --- | --- |
| `infer.py` | **单文件**推理脚本（网络定义 + 归一化 + 原始录制适配），只依赖 numpy / torch |
| `moe_seqonly_best.pth` | 推荐权重，MoE 4 专家 top-2，仅序列分支（测试 99.37%） |
| `moe_random_best.pth` | 序列 + 382 维窗口特征，精度略低但整轮留出更稳 |
| `csv_to_npz.py` | 把按空行分组的 WT901 CSV 转成 `[11,400]` 的 NPZ 窗口 |
| `npz/` | 已转换的 20 段示例窗口（`windows.csv` 为索引） |
| `test_1.csv` | 原始录制示例 |
| `使用说明.md` | 输入格式（11 通道顺序 / 单位）、Python API 与命令行用法 |
| 依赖 | 无单独 `requirements.txt`：仅需 numpy + torch（读特征表另需 pandas） |

### 4. `cyber-demo/dyc` — 成员 DYC：四权重概率平均

- `dyc_adapter.py`（在 `cyber-demo/` 下）用 `dyc_imu_gesture` 包名加载本目录引擎，对 `runs/` 中 4 个 `a9-*` 权重取概率平均后交给 Demo。
- `imu_gesture/`：核心引擎（`engine.py` 识别、`model.py` 网络、`data.py` 读取、`orientation.py` 姿态、`actions.py` 执行 Windows 指令）。
  - `serve.py`：本地推理服务，可把识别结果直接映射为按键/媒体/热键/URL/命令。
  - `train.py` / `train_groups.py` / `grouped.py`：单模型与分组训练。
  - `replay.py` / `predict_groups.py` / `synthetic.py`：回放、整组预测、合成数据。
- `runs/`：4 个 `a9-*` 训练结果（9 类、9 类+无动作、10 类归一化、10 类 focal loss）。
- `config/gestures.json`：手势 → 指令映射与推理阈值（可在网页修改）。
- `requirements.txt`：训练与服务依赖（torch / numpy / pandas / scikit-learn / matplotlib / scipy）。
- `tools/`：`ensemble_a9.py`（四模型融合评估）、`make_charts.py`、`analyze_runs.py` 等。
- `report/`、`out/`：实验日志与图表。

### 5. `cyber-demo/kpy` — 成员 KPY：ResNet-1D 训练成果包

`resnet1d_features_v2_project/`（Demo 实际加载的是复制到 `demo_kpy/models/` 的同一权重）：

- `train.py` / `predict.py` / `imu_model.py`：训练、预测、模型与特征读取；
- `results/`：`best_resnet1d_imu.pth`、逐轮日志、指标、混淆矩阵、曲线；
- `docs/`、`experiment_report.md`：数据说明与实验报告（测试准确率 98.31%，Macro-F1 98.32%）；
- `data/`：放置 `features(3).zip` 后可复现训练；
- `prepared_test_1/`：从 `test_1.csv` 准备出的测试特征；
- `requirements.txt`：训练 / 预测依赖（numpy / pandas / scikit-learn / matplotlib / torch）。

### 6. `cyber-demo/syf` — 成员 SYF：MiniRocket（4 通道）

`minirocket_selected/`：

- `models/minirocket.joblib`：唯一部署模型（单 MiniRocket + Ridge，9996 维 PPV 编码）；
- 输入只用 4 条时序通道：`lin_acc_x`、`lin_acc_z`、`lin_acc_mag`、`angle_rel_z`；
- `code/`：`select_train.py`（选通道 + 训练）、`predict.py`、`warmup.py`、`make_report.py`；
- `results/`、`report.html`、`RESULTS.txt`：分组 5 折 90.63%±4.33%，同一留出集 85.44%；
- `requirements.txt`：固定版本依赖（numpy / scipy / pandas / scikit-learn / numba / llvmlite / joblib）。

### 7. `cyber-demo/lqc` — 成员 LQC：TCN + LSTM

`lqc/` 只带推理所需文件，训练脚本与特征缓存留在原工程，详见 `lqc/README.md`。

- `model/net.py`：`GestureNet`，pointwise stem → 2 层 TCN（k=5，dilation 1/2）→ LSTM → 分类头；
- `model/work/runs/g2_s42/`：权重 `model.pt`、训练集归一化 `norm_stats.npz`、`config` / `metrics` 与 test_1 预测；
- 指标：val 99.44% / test 99.79%，test_1 的 20 个窗口全对；
- 适配：`lqc_adapter.py` 重建 20 条通道（去零偏、积分求相对姿态、幅值 / 主轴投影 / jerk / 角加速度），再用 `norm_stats.npz` 标准化。

### 8. `cyber-demo/asdeep` — 成员 ASDeep：IMUNet 指尖手势

`asdeep/imu-gesture/` 既是完整可独立运行的工程（自带 `README.md`、`使用说明.md`、`目录说明.md`），也通过 `asdeep_adapter` 作为 `asdeep_fusion` 接入 Demo。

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
- `runs/`：训练产物；`features-20261122-113627` 为 Demo 部署的特征融合模型（10 类 / 2 秒窗口），`20261120-131814` 为早期纯序列模型。
- `data/`：本包只带 `README.md` 与 `split_f3.npz`，约 640 MB 的 `real/`、`features_v2/`、`windows_v2/` 需自行准备。
- `tools/` / `tests/` / `docs/`：数据准备与诊断脚本、单元测试、长文档与报告。
- `requirements.txt`：torch / numpy / pandas / scikit-learn / matplotlib / scipy。

关键指标：LOPO（逐人留出）平均 macro-F1 **0.771 ± 0.152**（早期纯序列版本）；特征融合版本 `features-20261122-113627` 为样本级随机划分，val macro-F1 **0.9927**、test **0.9954**。详见其 `README.md`。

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
| DXZ 独立推理（本包未含训练代码） | 无单独文件（仅需 numpy + torch） | 随 Demo 依赖即可 |
| LQC 独立推理 | 无单独文件（仅需 numpy + torch） | 随 Demo 依赖即可 |
| DYC 训练 / 服务 | `cyber-demo/dyc/requirements.txt` | `python -m pip install -r cyber-demo/dyc/requirements.txt` |
| KPY 训练 / 预测 | `cyber-demo/kpy/resnet1d_features_v2_project/requirements.txt` | `python -m pip install -r cyber-demo/kpy/resnet1d_features_v2_project/requirements.txt` |
| SYF 训练 / 预测 | `cyber-demo/syf/minirocket_selected/requirements.txt` | `python -m pip install -r cyber-demo/syf/minirocket_selected/requirements.txt` |
| ASDeep 训练 / 服务 | `cyber-demo/asdeep/imu-gesture/requirements.txt` | `python -m pip install -r cyber-demo/asdeep/imu-gesture/requirements.txt` |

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

1. 在右上角选择识别模型（7 个模型之一，默认 `kpy_ResNet-1D`）；
2. 点击“连接设备”，通过 Web Bluetooth 连接 IMU；浏览器不支持时会走服务端 BLE 兜底；
3. 连接后可随时切换模型：服务端蓝牙走 `/api/ble/model` 热切换，链路不断开，只重置门控与缓冲；
4. 按“落桌 → 做动作 → 抬指”完成一次手势，状态栏依次显示 `等待手指落桌` → `确认接触中` → `动作进行中` → `抬指已确认 · 等待分类` → `已完成手势`（每次手势只分类一次）；
5. 页面同时显示实时类别、Top-3、采样率、单窗推理耗时；
6. 不接硬件时，可点“模拟数据”生成落桌/动作/抬指信号，或直接点“虚拟试驾 · 手势对照”里的按钮玩赛车。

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
cd cyber-demo/dxz
# 仅需 numpy + torch（随 Demo 依赖已安装）
python infer.py --ckpt moe_seqonly_best.pth --npz npz/test_1_g01_movement_1.npz
python infer.py --ckpt moe_seqonly_best.pth --raw-csv test_1.csv
python infer.py --ckpt moe_seqonly_best.pth --data <features目录> --index 42
```

**DYC · 四权重融合服务**

```bash
cd cyber-demo/dyc
python -m pip install -r requirements.txt          # torch / numpy / pandas / scikit-learn / matplotlib / scipy
python -m imu_gesture.serve --port 8000 \
  --runs runs/a9-20261130-180852,runs/a9-20261130-181016,runs/a9-20261130-181233,runs/a9-20261130-181743
```

**KPY · ResNet-1D 训练 / 预测**

```bash
cd cyber-demo/kpy/resnet1d_features_v2_project
python -m pip install -r requirements.txt          # numpy / pandas / scikit-learn / matplotlib / torch
python train.py --data "data/features(3).zip" --output results
python predict.py --model results/best_resnet1d_imu.pth --data "new_features.zip" --row 0
```

**SYF · MiniRocket**

```bash
cd cyber-demo/syf/minirocket_selected
python -m pip install -r requirements.txt          # 固定版本：numpy / scipy / pandas / scikit-learn / numba / joblib
python code/warmup.py
python code/predict.py --model models/minirocket.joblib --features-dir /你的路径/features --output predictions.csv
```

**ASDeep · IMUNet（独立工程 / Demo 默认备选模型）**

```bash
cd cyber-demo/asdeep/imu-gesture
python -m pip install -r requirements.txt          # torch / numpy / pandas / scikit-learn / matplotlib / scipy

# 1) 无数据时先跑通流程：生成合成数据并训练
python -m imu_gesture.synthetic --out data/synthetic --subjects 10 --trials 4
python -m imu_gesture.train --data data/synthetic --epochs 40

# 2) 真实数据训练（需自行准备 data/windows_v2 或 data/real）
python -m imu_gesture.train --data data/windows_v2 --epochs 40
python -m imu_gesture.train --data data/real --epochs 40 --window-size 400   # 2 秒窗口，供 /live 使用

# 3) 留一被试交叉验证（LOPO）
python -m imu_gesture.train --data data/real --cv lopo

# 4) 启动网页演示（默认自动选 runs/ 下最新的可用模型）
python -m imu_gesture.serve --port 8000
# 指定模型：python -m imu_gesture.serve --port 8000 --run runs/features-20261122-113627
```

打开 `http://127.0.0.1:8000/`（CSV 回放）与 `http://127.0.0.1:8000/live`（蓝牙实时）。

---

## 五、注意事项

- 各模型的**输入约定不同**：Demo 服务统一使用 `400×6`（m/s²、rad/s）再内部换算；`dxz` 需要 11 通道 `[400, 11]`（g、deg/s，已去重力）；`dyc` 使用 `(400, 9)`（m/s²、rad/s、度）。单独调用时请按各自 README / 使用说明对齐单位与通道顺序。
- 模型指标多为**样本级随机划分**结果（数据无被试 ID），不等于跨被试泛化性能；引用准确率时请注明口径。
- **起止门控**：普通的空中晃动、急停或断线不会被当成一次手势；落桌 / 抬指阈值分别在 `kpy-racing/demo_kpy/config/gate_thresholds.json` 与 `kpy-racing/demo_kpy/config/active_thresholds.json`，可在网页上调节（`reset` 恢复默认），不同桌面材质或安装方向可能需要重新标定，详见 `kpy-racing/demo_kpy/online_detection/README.md`。
- `cyber-demo/asdeep/imu-gesture` 既可作为独立工程启动，也是 Demo 的 `asdeep_fusion` 模型；其 `data/` 只带 `README.md` 与 `split_f3.npz`，训练前请按 `data/README.md` 准备数据。
- 数据清洗流水线（`data_wash`）不在本仓库；它输出的 `AccX/Y/Z` 已去重力，直接拿来推理时必须做同样的去重力处理。
- 端口被占用时用 `--port` 换一个；Windows 首次运行蓝牙相关功能会提示授权。
