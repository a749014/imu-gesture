# cyber-demo 接口摘要（INTERFACES.md）

> 供 AI / 人类快速定位代码。**修改任何功能前先读本文对应章节**，只有摘要不足时
> 才用 `read_file` 打开「定位」里给出的文件与行号，避免整文件读取浪费 token。
> 本文与源码同步维护：改了接口签名请顺手更新对应条目。

---

## 0. 一句话架构

`demo_kpy/server.py`（仓库外）→ `model_registry.registry.load(model_id)` 拿到
`predict(samples) -> np.ndarray(10,)` → 各 `*_adapter.py` 把统一输入
`(400, 6)` 窗口改造成各自模型需要的特征 → 模型 forward → 统一 10 类概率。

**统一契约（所有 adapter 必须满足）**

| 项 | 约定 |
|---|---|
| 输入 | `samples: (400, 6) = lin_acc[m/s²]×3 + gyro[rad/s]×3`，**重力已由上游管线去除** |
| 输出 | `(10,)` float，顺序 = `LABELS`，和为 1 |
| 窗口 | 400 samples @ 200 Hz |
| 标签集 | `model_registry.LABELS`（10 个中文手势名） |
| 单位换算 | m/s² → g 用 `9.80665`；rad/s → deg/s 用 `np.rad2deg` |

`LABELS` 定义在 `model_registry.py:10`（`向上滑, 向下滑, 顺时针画圈, 逆时针画圈, 双击,
单击, 向左滑, 向右滑, 连续左右滑, 无动作`）。**MovementId 1..10 对应 `LABELS[i-1]`**。

---

## 1. `model_registry.py` — 注册与调度（改调度先看这里）

| 符号 | 行 | 作用 |
|---|---|---|
| `LABELS` | 10 | 全局 10 类中文标签，全项目唯一定义 |
| `Registry.__init__` | 14 | 读 `models.json`（`encoding='utf-8-sig'`），保存 `default` |
| `Registry.load(model_id)` | 20 | **核心**：按 adapter 字符串加载模型，返回闭包 `predict(samples)`；结果按 id 缓存 |
| `Registry.adapters` / `Registry.get_adapter(model_id)` | — | 保留 adapter/engine 实例并取回（供 demo_kpy 对 torch 模块做后台 compile 替换） |
| `Registry.info(model_id)` | 51 | 返回前端展示信息（labels/threshold=0.65/window/fs） |
| `registry` | 56 | 模块级单例，server 直接用 |

`models.json` 的 `adapter` 字段两种形式：
- `"checkpoint"` → 用根目录 `imu_gesture.RecognitionEngine` 直接读 run 目录，
  并**强制校验** `window==400, fs==200, gravity==False`。
- `"module:Factory"` → `importlib.import_module(module).Factory(spec, ROOT)`。
  工厂返回对象须有 `.labels`（list[str]）与 `.predict_proba(samples)`。

`load()` 里的通用校验（改 adapter 时会被它拦下）：
1. labels 唯一、是 `LABELS` 子集、≥2 个；
2. 首次调用 `predict(zeros(400,6))` 做冒烟测试；
3. 概率必须 finite、非负、`sum≈1`（atol 1e-4）、shape 正确。

`models.json` 当前 11 个条目（default=`asdeep_fusion`）：
`asdeep_fusion` / `dxz_seqonly` / `dxz_random` / `dyc_a9`（4 个 run 路径 list）/
`syf_minirocket` / `lqc_tcnlstm`（显示名 `Takamatsu Tomori`）/
`lqc_tcnlstm_aug` / `kpy_g2_aug` / `kpy_g2_noaug` / `kpy_g5_aug` / `kpy_g5_noaug`。
注意：`retrained_adapter.py`、`multiscale.py` 的 `MultiScale` **未在 models.json 注册**，
`multiscale` 只作 `retrained_adapter` 的备选网络实现。

---

## 2. 共享包 `imu_gesture/`（根目录，asdeep/dyc 有各自私有副本）

| 文件 | 关键符号 | 作用 |
|---|---|---|
| `config.py` | `Gesture`(10), `InferenceCfg`(21), `Config`(40), `load_config`(127) | 配置数据类。`InferenceCfg`: confidence/stable_windows/cooldown_s/ema_alpha/rearm_threshold/motion_gate |
| `model.py` | `ConvBlock`(10), `IMUNet`(22), `build_model`(50), `save/load_checkpoint` | 1D-CNN 主模型，`build_model(10)` 输出 10 logits |
| `orientation.py` | `GravityRemover`(56), `remove_gravity`(113), 四元数工具 | 去重力（运行时才用；demo 传入已去重力的数据） |
| `engine.py` | `Detection`(16), `RecognitionEngine`(32) | 流式引擎，见下 |

`RecognitionEngine` 方法速查（`engine.py`）：
- `__init__(run_dir, config_path=None, device="cpu", gravity=None)` @35：读 `model.pt`，
  要求 `in_ch==6`；若模型含 `is_idle` 类则不启用运动门控；`gravity_auto` 用前 100 样本
  模长中位数自动判断是否去重力。
- `classify(window_raw)` @135：**单窗口无状态分类**，adapter 用这个；内部把 m/s²/rad/s
  转成模型单位再归一化。
- `push(raw, gravity_removed=False)` @148：流式，返回 `list[Detection]`（含 EMA、去抖、冷却）。
- `set_sensitivity(sens)` @88 / `reset()` @108 / `enable_gravity_filter()` @97 / `time` @105。

---

## 3. 各 adapter（按 models.json 的 model_id 对应）

| model_id | 文件 | 输入重建 | 模型 | 关键行 |
|---|---|---|---|---|
| `asdeep_fusion` | `asdeep_adapter.py` | 无需重建，原样 400×6 | asdeep 副本 `RecognitionEngine`（晚融合 IMUNet） | `_load_engine_class`@13, `Adapter`@43 |
| `dxz_seqonly`/`dxz_random` | `dxz_adapter.py` | 400×6 → **11 通道** `sequence_from_window`@29 | `dxz/infer.py:GestureClassifier`（MoE，4 expert top-2） | `Adapter`@76 |
| `dyc_a9` | `dyc_adapter.py` | 无需重建，原样 400×6（内部自动补角度块） | dyc 副本 `RecognitionEngine`，4 checkpoint 概率平均 | `_load_engine_class`@13, `Adapter`@42 |
| `lqc_tcnlstm` | `lqc_adapter.py` | 400×6 → **20 通道** `sequence_from_window`@128 | TCN+LSTM，`lqc/model/net.py:GestureNet` | `_estimate_bias`@72, `_principal_axis`@98, `Adapter`@193 |
| `syf_minirocket` | `syf_adapter.py` | 400×6 → **4 物理通道** `signals_from_window`@35 | MiniRocket + Ridge，`joblib` bundle | `Adapter`@63, `_decision_scores`@124 |
| `lqc_tcnlstm_aug` | `lqc_adapter.py` | 同 `lqc_tcnlstm` 的 20 通道；复用同 seed/split 的训练归一化统计 | LQC 增强版 TCN+LSTM | `Adapter`@193 |
| `kpy_g2_aug` / `kpy_g2_noaug` | `kpy_adapter.py` | 400×6 → **22 通道**，含 active/loss mask；全局分支为占位零值 | KPY ResNet1D，序列特征组 G2 | `Adapter` |
| `kpy_g5_aug` / `kpy_g5_noaug` | `kpy_adapter.py` | 同 G2 序列 + **199 全局量**（139 active-only 统计 + 60 阶段量） | KPY ResNet1D，组合特征组 G5 | `Adapter`, `_global_feature_map` |
| （未注册） | `retrained_adapter.py` | 原样 400×6 | `kind=='gru'` 用根 `build_model`，否则内置小 CNN | `network`@8, `Adapter`@12 |
| （未注册） | `multiscale.py` | 400×6 →6 或 12 通道 `features`@6 | `MultiScale`: 双尺度 Conv+BiGRU | `features`@6, `MultiScale`@19, `Adapter`@32 |

### 3.1 各 adapter 特征重建差异（改特征时最易踩坑）

- **dxz 11 通道**（`dxz_adapter.py:29`）：`lin/9.80665` 后**全局去均值**；gyro→deg/s；
  追加 `acc_mag, gyro_mag, axis_proj(SVD 主轴), jerk_mag, gyro_rate_mag`。
  与 `dxz/infer.py:sequence_from_raw`@316 对应。`predict_features(seq, None)` 无 glob 特征，
  会置 `degraded_missing_glob=True`（zeros 代替）。
- **lqc 20 通道**（`lqc_adapter.py:128`）：比 dxz 多 **gyro bias 去除**（`_estimate_bias`，
  取最静止 0.15s）、**相对姿态角积分**（`cumsum(gyro/fs)`）、jerk/gyro_rate 分轴 + 模长，
  并做 **morphological closing**（`scipy.ndimage.binary_closing`）。需 `norm_stats.npz`
  （`write_norm_stats`@295 生成，CLI: `python lqc_adapter.py --write-norm --cache --out`）。
- **kpy G2/G5 22 通道**（`kpy_adapter.py`）：沿用 LQC 的 20 路基礎序列並追加 `active_mask`、`loss_mask`；
  G2 使用 checkpoint 的 1 維零值佔位全局輸入，G5 則按 checkpoint 欄名順序生成 139 個全局統計與 60 個階段量。
  增強與非增強只切換 checkpoint，不改推理特徵計算。
- **syf 4 通道**（`syf_adapter.py:35`）：只用 `lin_acc_x, lin_acc_z, lin_acc_mag, angle_rel_z`；
  Ridge 无 `predict_proba`，用 `_decision_scores` 手动 `scaler_` + `coef_` + softmax。
- **asdeep / dyc**：不做特征重建，直接 `engine.classify`（内部完成单位换算/归一化）。
  `gravity=False` 硬编码，因为上游已去重力。

### 3.2 模块隔离套路（新增 adapter 照抄）

多个成员都有名为 `imu_gesture` / `net` / `model` 的模块，同进程会撞名。
- asdeep/dyc：用 `importlib.util.spec_from_file_location("asdeep_imu_gesture"/"dyc_imu_gesture", ...)`
  注册**私有包别名**，再 `import_module(f"{alias}.engine")`。
- lqc/syf/dxz：用 `_load_module("lqc_net"/"syf_predict"/"dxz_infer", path)` 以私有名加载单文件。
- syf 还需先把 `code_dir` 加入 `sys.path`，并预加载 `model`、`data` 供 pickle 反序列化。

---

## 4. 依赖（`requirements.txt`）
numpy / torch / scipy(lqc) / joblib+pandas+numba+scikit-learn+threadpoolctl(syf)。
numba 要求 Python ≤ 3.13。

---

## 5. 阅读路线（典型任务 → 只看这些行）

- 加/换模型 → `model_registry.py:20-55` + `models.json` + 对应 adapter 的 `Adapter.__init__`。
- 改输入特征 → 对应 adapter 的 `sequence_from_window`/`signals_from_window`。
- 改流式识别/灵敏度/去抖 → `imu_gesture/engine.py:35-270`。
- 改标签/类别顺序 → `model_registry.py:10`（全局唯一，慎改）。
- 改 dyc 集成策略 → `dyc/imu_gesture/engine.py`（副本）。
- 改 dxz 网络结构 → `dxz/infer.py:55-260`。

---

## 6. 新用户微调 `finetune/`（2026-12-14）

**入口**：`finetune.adjust.adjust(target, features_dir="features_new_user", ...)`；
CLI：`python -m finetune.adjust --model <id|path>` 或 `--all`。
完整调用说明（含返回字段与前端展示建议）：`finetune/API.md`。

**分层（改特征时只看前两层）**

| 层 | 文件 | 职责 |
|---|---|---|
| 特征契约 | `feature_contract.json` + `finetune/contracts.py` | 声明每个逻辑通道的文件名/列模式与别名；缺列时给出候选 |
| 数据源 | `finetune/source.py` | **唯一**知道 CSV 布局的模块；输出 `raw (N,400,6)` m/s²+rad/s、`angles_deg`、`masks`、`channels`、`globals` |
| 模型输入 | `finetune/models/*_ft.py` | 默认 parity：调用推理 adapter 自己的预处理；direct 为 fallback：直接读通道 |
| 训练 | `finetune/trainer.py` | 分层划分、类别权重、早停、macro-F1；只训练 `head` |
| 保存 | `finetune/storage.py` | 事务式替换 + `_bak` 备份 + `manifest.json` |
| JSON | `finetune/json_policy.py` | `none`（默认）/ `append` / `replace` |

`finetune_registry.json` 把 `models.json` 的 `adapter` 字符串映射到微调类，
新增模型只需要加一个 `*_ft.py` 和注册表一行。

**逐模型可训练部分**

| model_id | 可训练 | 输入 |
|---|---|---|
| `asdeep_fusion` | `head` 384→10 | parity `_prepare_fusion`（6 通道 + 213 全局特征） |
| `dxz_seqonly` | `head` | 11 通道 `sequence_from_window` |
| `dxz_random` | `head` | 11 通道 + **零 global**（与部署一致；`--dxz-random-global real` 可用真实 382 维） |
| `dyc_a9` | 4 × `head` | 9 通道；`--dyc-angle 6` 默认（引擎积分），`9` 用 `seq_angle_rel` |
| `lqc_tcnlstm` | `head` | 20 通道 + `norm_stats.npz` |
| `syf_minirocket` | `scaler_` + `classifier_` | 4 通道 + MiniRocket（`parameters_` 冻结，`--syf-alpha` 默认 300） |

**备份与回滚**：旧权重移到
`weights_backup/<model_id>/<原相对路径>/<stem>_bak<.suffix>`，新权重原子写回原路径；
`weights_backup/manifest.json` 记录 SHA256、时间、参数和指标。
`models.json` 默认完全不动（`--json-policy none`），原条目自动加载同名新权重。
从备份恢复：`python -m finetune.restore --model <id|path>`（先复制当前权重到
`weights_backup/_restore_previous/`，再加 `--dry-run` 只看不写）。

**老用户对照**：默认 `--control-features finetune/features`（原始数据 30% 抽样，
**只评测、不训练**）。每个 epoch 同时在对照集上算 macro-F1；若比原始模型下降超过
`--control-max-drop`（默认 0.02），该 epoch 被拒绝。所有 epoch 都被拒绝时保留原
head（`not_updated=True`，不写权重）。报告里的 `control.before/after/delta` 就是
老用户准确率变化。

**常用命令**

```bash
conda activate guanganzhiyi
python -m finetune.adjust --all --features features_new_user --dry-run
python -m finetune.adjust --model dxz_seqonly --check-parity --no-save
python -m finetune.adjust --model asdeep_fusion --features features_new_user
python -m finetune.restore --model asdeep_fusion --dry-run
python -m finetune.restore --all
```

校验：`python -m compileall finetune`；`--dry-run` 只建输入不写文件；
`--no-save` 只训练不落盘。dyc 的 `a9-20261130-180852` 是 9 类（无“无动作”），
另外 3 个是 10 类，`dyc_ft` 会按每个 head 的类别集自动过滤窗口。

---

## 7. 新用户 LOPO 测试数据（2026-12-15）

**入口**：`prepare_lopo_new_user.py`（`cyber-demo/` 根目录）。
CLI：`python prepare_lopo_new_user.py --input data_new_user.csv --out-dir lopo_new_user`。

流程：`data_new_user.csv`（空白行分组，`MovementId` 真值）→ `clean_imu`（不增强）
→ `sliding_window_features`（2 s@200 Hz，`stretch_ratio=1`，52 窗）→ 转成五个模型
各自测试格式。**不是** `features_new_user/`（后者为增强后的 156 窗微调数据）。

输出 `lopo_new_user/`：`features/`（11 表）、`windows_400x6.npz`（统一 adapter 输入
`(52,400,6)` + labels/masks）、`asdeep/features/`、`dxz/{features,new_user_windows.npz,npz/}`、
`dyc/{cleaned_new_user.csv,new_user_windows.npz,new_user_seq9ch_raw.npz}`、
`lqc/new_user_seq20ch.npz`、`syf/{features,new_user_signals4ch.npz}`，以及
`manifest.json` 与 `README.md`。测试方式见 `lopo_new_user/README.md`。
