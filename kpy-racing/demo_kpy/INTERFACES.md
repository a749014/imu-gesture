# demo_kpy 接口摘要

> 依据各文件顶部注释、函数 docstring 与公开签名整理；只列“对外可用的接口”，不展开内部实现。
> 单位约定：线性加速度 `g`，角速度 `deg/s`，姿态角 `deg`，时间 `ms`（`*_s` 为秒）。

## 目录

- [整体数据流](#整体数据流)
- [1. server.py](#1-serverpy)
- [2. ble_bridge.py](#2-ble_bridgepy)
- [3. model/imu_model.py](#3-modelimu_modelpy)
- [4. model/live_features.py](#4-modellive_featurespy)
- [5. online_detection/gesture_detector.py](#5-online_detectiongesture_detectorpy)
- [6. web/*（前端）](#6-web-前端)
- [7. config/*.json](#7-configjson)
- [8. 脚本与辅助文件](#8-脚本与辅助文件)

---

## 整体数据流

```
IMU (WT9011DCL-BT50, 100/200 Hz)
  ├─ Web Bluetooth ───────────────► web/live.js 解析 0x55 0x61 帧
  │                                    └─ POST /api/live/push ─┐
  └─ Python SDK (BWT901BLE5.0) ─► ble_bridge.BleBridge ───────┤
                                                              ▼
                                       server.LiveInferenceEngine.push()
                                         ├─ OnlineDetector（起止门控，逐样本因果）
                                         └─ extract_window_features + ResNet1D
                                                              │
                        响应 detections ──────────────────────┘
                          └─ web/live.js → web/race.js / web/motion.js（动作指令）
离线批量：app.js → POST /api/predict_features → predict_bundle()
```

两套阈值/模式开关（都可持久化到 `config/`）：

| 组 | 作用位置 | 文件 |
| --- | --- | --- |
| `active` 活动段掩码 | `live_features` 特征提取 | `active_thresholds[.default].json` |
| `gate` 起止门控 | `OnlineDetector`（服务端因果门控） | `gate_thresholds[.default].json` |
| `motion` 动作门控 | 浏览器 `web/motion.js` | `motion_thresholds[.default].json` |

三种识别模式（由 `gate_enabled` / `window_enabled` 组合决定）：

| gate_enabled | window_enabled | 行为 | `window_mode` |
| --- | --- | --- | --- |
| `true` | `true` | 每个完整「落桌→动作→抬指」只切一个手势窗口 | `gesture` |
| `true` | `false` | 每个确认抬指，多个 2 s 滑窗 + 运动量加权多数票 | `slide_vote` |
| `false` | （关闭） | 固定步长滑窗连续识别，浏览器动作门控兜底 | 无（`sliding_window=true`） |

---

## 1. server.py

HTTP 服务 + 实时推理引擎 + 三组阈值管理。所有状态放在单例 `LIVE`（`LiveInferenceEngine`）与 `BRIDGE`（`BleBridge`）中。

### 阈值工具函数

| 函数 | 说明 |
| --- | --- |
| `sanitize_active(values) -> dict` | 校验/夹取 `active` 五项（`acc_thr_g, gyro_thr_dps, rel_frac, close_sec, min_samples`） |
| `sanitize_gate(values) -> dict` | 校验/夹取 15 项 `gate`，并要求 `min_gesture_sec < max_gesture_sec` |
| `sanitize_motion(values) -> dict` | 校验/夹取 4 项 `motion`（毫秒） |
| `_as_bool(value, name) -> bool` | JSON 值转布尔（`true/1/on/yes` 等） |
| `_write_json_atomic(path, payload)` | 临时文件 + `replace` 原子写 JSON |
| `ensure_*_default_backup() -> dict` | 读取/创建/升级 `*.default.json` 初始值备份（永不覆盖已有完整键） |
| `load_saved_*()` / `save_*(...)` | 读取 / 持久化 `config/*.json` |
| `active_payload() / gate_payload() / motion_payload()` | 组装给前端的 “当前值 / 初始值 / 已保存值 / 路径” 字段快照 |
| `outside_vote_factor(outside_ratio, outside_strength=None) -> float` | 窗口外运动 → 投票权重衰减 `1/(1+4·r+2·s)`，下限 0.2；`r`=段外运动占比，`s`=段外运动强度（加速度/角速度） |
| `json_bytes(data) -> bytes` | 紧凑 UTF-8 JSON 序列化 |

阈值边界常量：`ACTIVE_BOUNDS`（5 项）、`GATE_BOUNDS`（15 项，`DetectorConfig` 可调子集）、`MOTION_BOUNDS`（4 项）。

### `class LiveInferenceEngine`

单例 `LIVE`。构造：

```python
LiveInferenceEngine(model, checkpoint, device="cpu", fs=200.0, window_sec=2.0,
                    step_sec=0.1, threshold=0.55, active_cfg=None, gate_cfg=None,
                    gate_enabled=True, window_enabled=True,
                    window_norm_enabled=False)   # 默认关闭，页面勾选开启
```

公开方法：

| 方法 | 作用 |
| --- | --- |
| `push(samples, times=None, device_rate=None, session=None, model_id="kpy") -> dict` | 追加一批 `N×9` 样本（`ax,ay,az,gx,gy,gz,roll,pitch,yaw`），返回状态 + 新完成的 `detections` |
| `reset(step_sec=None, threshold=None, session=None) -> dict` | 清空缓冲并可选更新设置 |
| `configure(step_sec=None, threshold=None, gravity_by=None, window_norm=None) -> dict` | 更新设置但保留缓冲；`gravity_by ∈ auto/angle/lowpass`；`window_norm` 布尔开关逐窗口 z-score |
| `set_active_cfg(values) -> dict` | 替换活动段阈值（下一个窗口生效） |
| `set_gate_config(values=None, gate_enabled=None, window_enabled=None) -> dict` | 替换门控阈值/模式开关（会重建检测器，丢弃进行中的手势） |
| `status() -> dict` | 当前状态快照 |
| `predict_arrays(acc, gyro, ang, model_id="kpy") -> dict` | 对一次性外部窗口做推理，不改动缓冲 |
| `gate_mode_message() -> (state, message)` | 当前门控模式的说明文案 |

内部关键步骤（了解行为时看）：`_feed_gesture_gate()` 逐样本喂 `OnlineDetector`；`_predict_ready_gestures()` 手势完成后分类；`_slide_plan_ms()` 规划滑窗；`_advance_slide_vote()` 逐窗推理；`_vote_slides()` 加权投票；`_build_window()` 重采样到 `(400,3)`；`_predict_window()` 提特征 + ResNet 前向 +（非 `kpy` 模型走 `model_registry`）。

`status()` / `push()` 响应常用字段：

```
ok, received, buffered, buffered_seconds, windows, detections, last,
gesture_count, gate_enabled, window_enabled, gate_state, gate_message,
gate_rejected, rejected_impacts, rejected_lifts, pending_gestures,
measured_rate, next_window_in_ms, config{fs,window_sec,window_samples,
step_sec,threshold,gravity_by}
```

逐窗口归一化：`_predict_window()` 在去重力后的 6 轴上做每通道 z-score（kpy 在 `preprocess_window` → `build_signals` 内、活动掩码仍用物理量算；其它模型对 `(400,6)` 的 `inputs` 做 `zscore_window_columns`），开关为 `LIVE.window_norm_enabled`（默认 `false`），状态/推送响应带 `window_norm` 字段；页面 `web/live.html` 的 `#windowNorm` 复选框（默认不勾选）变更后 `live.js applyConfig()` 自动提交 `window_norm`。

`detections[]` 单条常用字段：

```
model_id, predicted_MovementId, confidence, top3[], is_gesture, threshold,
window_start_ms/end_ms, window_start_s/end_s, samples_in_window, latency_ms,
gravity_by（meta）, gate_passed, gesture_index, gesture_start_s/end_s,
gesture_duration_s, gesture_raw_samples, gesture_reactivations,
start_score, end_score, gate_end_reason, window_mode,
# 仅 slide_vote：
slide_count, slide_step_s, slide_votes, slide_vote_counts,
slide_vote_share, slide_windows[], active_ratio, outside_motion_ratio
```

`slide_windows[]` 每项另含 `outside_motion_strength`（段外运动强度）与 `vote_weight`；投票权重 = `active_ratio × outside_vote_factor(outside_motion_ratio, outside_motion_strength)`，即**运动段（起始/终止标志之间）之外加速度/角速度越大，该窗口权重越低**。

### HTTP 路由

| 方法 | 路径 | 处理 |
| --- | --- | --- |
| GET | `/api/health` | 模型/设备/SDK/`LIVE.status()`/`compile` 状态 |
| GET | `/api/compile/status` | `torch.compile` 各模型状态与缓存信息（`CompileManager.status()`） |
| POST | `/api/compile/cache` | `{action:"clear"}` 清空编译缓存并返回重新编译提示 |
| GET | `/api/models` | 可切换模型列表（`kpy` + `model_registry`）；兼容 `models/model_list/available_models` 下的对象或列表，以及 `id/model_id/key`、`name/label/display_name/model_name/title` 字段变化，统一返回 `{models:{id:label}}` |
| GET | `/api/model_info` | 通道数、时间步、指标（`metrics_summary.json`） |
| GET | `/api/live/config`、`/api/live/status` | 状态 + `active/gate/motion` 三组 payload + `classes` |
| POST | `/api/live/push` | `{samples, times?, device_rate?, session?, model_id?}` → `LIVE.push()` |
| POST | `/api/live/reset` | `{step_sec?, threshold?, session?}` → `LIVE.reset()` |
| POST | `/api/live/config` | 见下 |
| POST | `/api/live/predict_window` | `{acc, gyro, angle}` → `predict_arrays()` |
| POST | `/api/predict_features` | 请求体为 ZIP 特征包（`X-Filename` 头）→ `predict_bundle()` |
| GET | `/api/ble/status` | `BRIDGE.status()` |
| GET | `/api/ble/poll?session&cursor&since_t` | `BRIDGE.poll()` |
| POST | `/api/ble/connect` / `model` / `disconnect` / `command` / `pause` / `scan` | `BleBridge` 对应方法 |
| GET | 其它路径 | `web/` 静态文件（`/` → `index.html`） |

`POST /api/live/config` body：

```
step_sec, threshold, gravity_by          # 通用设置
window_norm                              # 布尔：逐窗口 z-score 开关
active | active_reset: true              # 活动段阈值 / 恢复初始
gate | gate_reset: true                  # 门控阈值（重建检测器）/ 恢复初始
gate_enabled, window_enabled             # 模式开关
motion | motion_reset: true              # 浏览器动作门控阈值
persist: true                            # 同时写回 config/ 持久化
```

### 其它

- `predict_bundle(zip_path, filename) -> dict`：离线批量推理，返回 `n / average_confidence / class_counts / results[]`（含 `top3`、可选 `true_MovementId`、`label_match_rate`）。
- `class Handler(BaseHTTPRequestHandler)`：`send_json`、`send_static`、`read_json_body`、`do_GET`、`do_POST` 及各 `_handle_*`。
- `class QuietThreadingHTTPServer`：`daemon_threads=True`，`handle_error()` 静默 `BrokenPipe/ConnectionReset`（关标签页的 `sendBeacon`）。
- `main()`：参数 `--host --port --no-browser --step-sec --threshold --gravity-by --window-norm --no-compile --clear-compile-cache`；端口 8000 起自动顺延 10 个。
- 后台编译：`_start_compilation()` 建 `CompileManager`（`model/compile_utils.py`），`_bootstrap_compilation()` 先提交 kpy、再逐个加载 `models.json` 可选模型并串行编译其 torch 模块；编译完成前用未编译模型，完成后通过 swap 切换；失败的模型保留 eager 并记录 `failed`。

---

## 2. ble_bridge.py

服务端蓝牙桥（Safari/Firefox 无 Web Bluetooth 时的回退）。SDK 在独立线程的 asyncio loop 中运行，样本入队后由消费者线程批量喂给 `LiveInferenceEngine`；HTTP 只读锁内快照。

```python
class BleBridge:
    def __init__(self, engine, session_prefix="ble")
    def start(address=None, name_keyword="WT", model_id="kpy", session=None,
              step_sec=None, threshold=None, gravity_by=None,
              scan_timeout=None, connect_timeout=None) -> dict
    def set_model(model_id, step_sec=None, threshold=None, gravity_by=None) -> dict
    def stop() -> dict
    def scan(timeout=8.0) -> dict
    def set_paused(paused: bool) -> dict
    def command(action: str, value=None) -> dict
    def status() -> dict
    def poll(session=None, cursor=0, since_t=0.0) -> dict
    def is_running() -> bool
```

- `start`：后台扫描/连接；省略 `address` 时按 `name_keyword` 选第一台设备；返回 `{ok, session, ...}`。
- `set_model`：**不断开 BLE** 切换分类模型（重置引擎缓冲与旧检测）。
- `command`：通过写特征值下发 WitMotion 命令（如输出速率、保存设置）。
- `status()` 字段：`ok, sdk_available, sdk_error, state, message, session, running, connected, name, address, mtu, frames, samples, device_rate, paused, stats, engine`。
- `poll()` 返回：`detections`（`seq > cursor`）、`wave`（`t > since_t` 的波形样本）、`engine` 状态、`next_cursor`；`session` 不匹配时不返回检测。
- 模块常量：`SDK_DIR`、`LOGGER`、`BLE_SDK_AVAILABLE / BLE_SDK_ERROR`（由 `server.py` 导入）。

---

## 2b. model/compile_utils.py（新增）

后台 `torch.compile` 与磁盘缓存：

| 接口 | 说明 |
| --- | --- |
| `torch_compile_supported() -> bool` / `environment_info() -> dict` | 是否支持 compile / 环境指纹（torch、CUDA、Python、平台、backend） |
| `prepare_cache(cache_root=None) -> dict` | 建 `<demo_kpy>/.torch_compile_cache/`，指纹不一致时清空旧缓存并记录新指纹，设 `TORCHINDUCTOR_CACHE_DIR` |
| `clear_cache(cache_root=None, quiet=False) -> dict` | 清空编译缓存并提示下次重新编译 |
| `is_compiled(module) -> bool` | 是否已是 `torch.compile` 包装 |
| `find_module_slots(root_obj, max_depth=5) -> list` / `assign_slot(owner, key, value)` | 在 adapter/engine 中查找所有 `torch.nn.Module` 及引用位置并替换 |
| `CompileManager(enabled=True, cache_root=None)` | `submit(name, module, swap, warmup)` 后台编译（先深拷贝→compile→dummy warmup→swap）；`wait(name)`/`wait_all()`；`set_state()`；`clear_cache()`；`status()`（状态：eager/compiling/compiled/failed/skipped） |

`model/live_features.py` 新增 `window_norm {"enabled": false, "eps": 1e-6}` 配置、`zscore_window_columns(values, eps)`、`build_signals(..., window_norm=None)`（先物理量算 bias/活动掩码，启用时再对去重力 6 轴逐通道 z-score 并重算派生信号）。

## 3. model/imu_model.py

特征包读取 + ResNet1D 模型定义。

| 接口 | 说明 |
| --- | --- |
| `load_feature_bundle(source, require_labels=True) -> (seq[N,22,400], glob[N,382], labels[N], seq_names, global_names)` | 从 ZIP 或已解压目录读 8 个 `seq_*.csv` + 3 个 `global_*.csv`；推理时可无标签（`labels = -1`） |
| `fit_normalizers(seq_train, global_train) -> stats` | 计算训练集 per-channel 均值/方差 |
| `normalize_inputs(seq, global_features, stats) -> (seq, glob)` | 标准化并裁剪到 ±10 |
| `FeatureDataset(seq, global_features, labels, augment=False, noise_channels=None)` | `torch.utils.data.Dataset`，支持通道噪声增强 |
| `ResidualBlock1D(in_channels, out_channels, stride=1, dropout=0.10)` | 残差块 |
| `ResNet1D(in_channels=22, global_dim=382, num_classes=10, width=32, dropout=0.12)` | `forward(sequence, global_features) -> logits`；序列骨干 + 全局特征 MLP |
| `load_checkpoint(path, device="cpu") -> (model, checkpoint)` | 载入权重，`checkpoint` 内含 `classes / sequence_channels / global_features / seq_mean… / in_channels / global_dim` |

常量：`SEQ_FILES`（8 个序列 CSV）、`GLOBAL_FILES`（3 个全局 CSV）、`SEQ_COLUMN_RE`（`name_0000` 列名解析）。

---

## 4. model/live_features.py

单个 2 s / 400 点 @ `fs` 窗口的运行时特征提取，复刻离线 `imu_pipeline`，产出训练时一致的 **22 序列通道 + 382 全局特征**。

主入口：

```python
extract_window_features(acc, gyro, ang, sequence_names, global_names,
                        fs=200.0, cfg=None, gravity_by=None)
    -> (sequence[22,400], globals[382], meta)
```

- `acc/gyro/ang` 均为 `(400,3)`；`ang` 全 NaN 时自动用低通估计重力。
- `gravity_by`：`'angle'` / `'lowpass'` 强制方式，`None` 自动判定。
- `meta` 含 `gravity_by`、活动段统计（如 `active_ratio`、`outside_motion_ratio`）等诊断字段。

配置与信号构建：

| 接口 | 说明 |
| --- | --- |
| `DEFAULT_CONFIG` / `default_config()` | 运行时配置（窗口长度、`active` 活动段阈值、各特征块参数） |
| `preprocess_window(acc, gyro, ang, fs, cfg) -> (sig, gravity_by)` | 按离线顺序清洗：小波去噪 → 去重力 |
| `build_signals(a_lin, gyro, ang, fs, active_cfg, remove_bias=True) -> sig` | 派生全部分析信号与活动掩码 |
| `global_features(sig, fs, cfg) -> dict` | 汇总全部单值全局特征（382 维） |
| `event_features(sig, fs, cfg)` / `stage_features(sig, fs, cfg)` | 事件描述子 / 四阶段统计 |
| `spectral_features(x, fs, cfg)` / `wavelet_features(x, cfg)` / `autocorr_features(x, fs, cfg)` / `phase_difference(x, y, fs, fmin=0.5, fmax=25.0)` | 各特征块 |
| `remove_gravity(acc_xyz, angles, g_value=1.0)` / `lowpass_gravity_estimate(acc_xyz, fs, cutoff_hz=0.5, order=2)` | 去重力两种方式（`server.py` 也直接用于非 `kpy` 模型） |
| `wavelet_denoise(x, wavelet="db4", level=4, mode="soft", threshold_scale=1.0)` | Donoho 通用软阈值去噪 |
| `butter_lowpass(x, fs, cutoff_hz, order=4, zero_phase=True)` | Butterworth 低通 |
| `estimate_gyro_bias(gyro, fs, static_sec=0.15)` | 由最静止片段估计零偏 |
| `mask_segments(mask) / longest_segment(segs) / masked_derivative(x, segs, fs) / principal_axis(v, active) / segment_stats(x, segs, dt, signed=True)` | 掩码与段统计工具 |
| `rpy_to_rotation(roll, pitch, yaw)` / `unwrap_angles(ang)` | 姿态工具 |

---

## 5. online_detection/gesture_detector.py

因果（只用过去样本）的手指落桌/抬起检测状态机：`start` = 桌面撞击瞬态 + 持续动作；`end` = 抬指前最后一次动作。全部公开符号见 `__all__`。

```python
@dataclass
DetectorConfig(fs=200.0, lowpass_hz=15.0, median_width=3, env_tau_sec=0.030, ...)
```

主要可调字段（`server.py` 的 `GATE_BOUNDS` 只暴露其中 15 个）：

- 起始：`persist_sec, min_persist_frac, start_score_thr, impact_peak_min_g, impact_width_max_sec, impact_vertical_ratio_min, impact_hf_ratio_min, impact_post_quiet_frac`
- 结束：`end_confirm_sec, merge_window_sec, lift_pre_vertical_var_max, lift_start_speed_max, lift_min_displacement_cm`
- 长度/节奏：`min_gesture_sec, max_gesture_sec, refractory_sec, reset_gap_sec, min_idle_sec`
- 结构性：`fs, vertical_mode("body_z"/"world_z"), start_features, stop_features, ...`

核心类：

| 类 | 作用 |
| --- | --- |
| `StreamSample(group, t, movement_id, acc, gyro, angles)` | 单个输入样本（组内局部时间 `t`，秒） |
| `Gesture` | 一次 start→end 区间及证据（`start_t, end_t, start_score, end_score, end_reason, valid, reactivations`） |
| `OnlineDetector(cfg)` | 主状态机：`start_group(group, movement_id)`、`finish_group(reason="group_end")`、`process(sample)`、`run(stream)`；公开属性 `state`（`IDLE/ACTIVE/...`）、`pending`、`gestures`、`last_gesture`、`rows`、`rejected_impacts`、`rejected_lifts` |
| `OnlinePreprocessor(cfg)` | `process(acc, gyro, angles, ...)`、`update_gyro_bias(gyro, quiet)`：中值滤波 + 去重力 + 低通 |
| `TransientAnalyzer(cfg)` | 高频瞬态环形缓冲：`push(t, acc, gyro, ...)`、`rows_in(t0,t1)`、`row_at(t)`、`impact_features(t0,t1)`、`reset()` |
| `CausalMedian(width)` / `CausalLowpass(fs, cutoff_hz, order=4)` / `CausalHighpass(fs, cutoff_hz, order=2)` | 因果滤波器（`__call__` 逐样本） |
| `RunningBaseline(window_sec, fs, min_samples)` | 静息基线：`update(value, quiet)`、`stats() -> (median, spread)` |
| `CausalActiveMask(close_sec, fs)` | 阈值 + 闭运算的因果近似：`update(t, raw_active)`、`reset()` |

辅助：`parse_feature_list(text, valid)`、`rpy_to_rotation(roll, pitch, yaw)`、常量 `CUE_WEIGHTS`、`ACC_COLS/GYRO_COLS/ANGLE_COLS`、`START_FEATURE_NAMES/STOP_FEATURE_NAMES`。

---

## 6. web/*（前端）

| 文件 | 角色 | 主要接口 |
| --- | --- | --- |
| `index.html` + `app.js` + `style.css` | 离线特征包批量识别页 | `init()`、`loadSample()`、`predictFile(file)`、`renderResults()`、`renderTable()`、`exportResults()`、`showError/hideError/toast`；`state{file,payload,results,page,pageSize,selectedRow,filterClass,search}` |
| `live.html` + `live.js` + `live.css` | 蓝牙实时识别页（Web Bluetooth + 服务端 BLE + 模拟） | 见下 |
| `motion.js` | 浏览器端动作门控（仅滑窗模式生效） | `window.motionGate` |
| `race.js` | 赛车动画与动作映射 | `window.race`（内部 `race`） |
| `paddock.css` | 赛车页样式 | — |
| `i18n.js` | 多语言运行时（无依赖） | `window.I18N`：`t(msgid, params)`、`setLang(lang)`、`onChange(cb)`、`apply(root)`、`ready`、`lang`、`SUPPORTED`、`LABELS` |
| `i18n/*.json` | 统一语言包 | 键为简体中文 msgid；`zh-TW.json`、`en.json`，`zh-CN.json` 为空（源语言恒等）；用法见 `i18n/README.md` |
| `fonts.css` + `fonts/MiSans-Demibold.ttf` | 全站字体 | `@font-face` 载入 MiSans（来自 `../fonts/`），`body *` 强制使用 |

**多语言（i18n）约定**

- HTML：静态文案加 `data-i18n` / `data-i18n-html`（含标签）/ `data-i18n-placeholder` / `data-i18n-title` / `data-i18n-aria-label`；语言选择器为 `<select data-lang-select>`（两页头部各一个，`i18n.js` 自动绑定）。
- JS：动态文案用 `I18N.t("简体中文 {param}", {param})`；`I18N.onChange(cb)` 注册切换后的重渲染（`app.js refreshI18n`、`live.js refreshI18n`、`race.js refreshButtons`、`motion.js setStatus` 已接入）。
- 持久化：`localStorage["kpy.lang"]`（`zh-CN`/`zh-TW`/`en`），缺键回退简体；`<html lang>` 同步。
- 内部结果码（`race.detect()` 返回值、`recorder.reply()` 参数、`gateLabels` 键值等）保持简体原文作键，仅在展示处 `I18N.t()`，避免逻辑比较被翻译破坏。

### web/live.js 主要函数

- 连接：`connectBLE()`、`connectWebBLE()`、`connectServerBLE()`、`disconnectServer()`、`discover()`、`disconnectGatt()`、`onDisconnected()`
- 帧解析：`onNotify(event)` → `parseBuffer()` → `handleFrame(frame)` → `flushPending()` → `emitSample(acc, gyro, angle)`；常量 `FRAME_LEN`、`le16`、`sumOk`、`handleFrame` 支持 `0x51/0x52/0x53/0x61`
- 上传/轮询：`pushLoop()`、`serverPollLoop(generation)`、`applyServerPoll(data)`、`postJSON(path, body)`、`pollStatus()`、`resetServer()`
- 阈值 UI：`fillActiveInputs/readActiveInputs/applyActivePayload/pushActive/resetActive`、`fillGateInputs/readGateInputs/applyGatePayload/pushGate/resetGate`、`fillMotionInputs/readMotionInputs/applyMotionPayload/pushMotion/resetMotion`、`applyConfig()`、`scheduleConfig()`
- 展示：`render(res)`、`showDetection(det)`、`addLogRow(det)`、`updateServerStats(res)`、`updateStatus()`、`draw()`、`drawTelemetry(gyroChart)`
- 命令与设置：`writeCommand(bytes, label)`、`sendOutputRate(showToast)`、`saveSettings()`、`switchRaceModel()`
- 模拟：`startSimulation()`、`simTick()`、`togglePause()`、`stopAll(disconnect)`
- 工具：`feedMotionGate(t,a,g)`、`syncMotionGate(payload)`、`gravityBody(angle)`、`linearAcc(sample)`、`hexBytes`、`makeSession()`、`describeError(err)`、`toast(message)`、`showError/clearError`、`renderDiag/diagNote`、`shortUuid`
- 状态对象：`S`（会话、连接、缓冲、计数等）

### web/motion.js（`window.motionGate`）

```js
motionGate.sample({ t, a:[ax,ay,az], g:[gx,gy,gz] })  // 每个样本
motionGate.take(det) -> det | null                    // 判定该检测是否可作为指令
motionGate.reset(message)                             // 清空动作状态
motionGate.setEnabled(on) / isEnabled()
motionGate.configure({ quietMs, maxMoveMs, startHighMs, minLeadMs }) -> cfg
motionGate.getConfig() / getStats()  // {accepted, rejected, phase, start, reason}
```

默认阈值（ms）：`quietMs 350`、`maxMoveMs 5000`、`startHighMs 20`、`minLeadMs 100`；仅在 `gate_enabled === false` 时由 `live.js syncMotionGate()` 启用。

### web/race.js（`window.race`）

```js
race.detect(det)   // 按 predicted_MovementId 播放对应动作，内部经 motionGate.take()
race.reset()       // 停止动画、回中车道、重置 motionGate
```

支持 9 个动作类（1 上滑加速 … 9 连续左右滑绕桩），带按钮手动试驾与 `prefers-reduced-motion` 降级。

---

## 7. config/*.json

| 文件 | 结构 | 说明 |
| --- | --- | --- |
| `active_thresholds.default.json` | `{note, active:{acc_thr_g, gyro_thr_dps, rel_frac, close_sec, min_samples}}` | 活动段“恢复初始值”来源，勿删 |
| `active_thresholds.json` | `{active:{...}, updated_at}` | 永久保存的活动段阈值 |
| `gate_thresholds.default.json` | `{note, gate:{15 项}}` | 门控初始值备份 |
| `gate_thresholds.json` | `{gate:{15 项}, enabled, window_enabled, updated_at}` | 门控阈值 + 两个模式开关 |
| `motion_thresholds.default.json` | `{note, motion:{quiet_ms, max_move_ms, start_high_ms, min_lead_ms}}` | 动作门控初始值备份 |
| `motion_thresholds.json` | `{motion:{...}, updated_at}` | 永久保存的动作门控阈值 |

手改这些 JSON 需要重启服务；页面保存（`persist: true`）则即时生效并落盘。

---

## 8. 脚本与辅助文件

| 文件 | 接口 |
| --- | --- |
| `racing_sdk.py` | 外部 Python HTTP SDK：`RacingSDK(base_url, poll_interval, request_timeout, on_detection, on_error)`；`models()` 动态读取 `/api/models` JSON 并兼容对象/列表模型清单；`scan(timeout)`；`configure(persist=False, **settings)` 临时/永久修改实时配置；`start(address, name_keyword, model_id, device_rate, scan_timeout, connect_timeout, config, persist)` 开始 BLE 识别并后台派发检测；`set_model(model_id, step_sec, threshold, gravity_by)` 保持连接切换模型；`pause()/resume()/continue_session()/stop()` 控制会话；`bind_command(1..10, callback|{"type":"keyboard","key":...})` / `unbind_command()` 绑定结果命令；`add_detection_listener()/remove_detection_listener()` 管理检测回调；`status()/poll_once()` 查询状态与手动轮询；支持 `with` 自动停止。键盘动作需可选安装 `pynput`。 |
| `SDK.md` | 外部 Python SDK 安装前提、启动示例、实时配置、模型切换和 10 类操作映射说明 |
| `smoke_test.py` | 无参数自检：加载 `models/best_resnet1d_imu.pth` + `web/sample_features.zip`，比对通道名后打印预测与参考标签 |
| `verify_live_features.py` | `signals_from_bundle_row(seq, seq_names, row)`、`rebuild_globals(sig, cfg, global_names)`、`synthetic_raw_window(fs=200.0, win_sec=2.0, seed=0)`、`main() -> int`；校验 `live_features` 与离线流水线一致 |
| `verify_live_features.py`（CLI） | `python verify_live_features.py`，需 conda 环境 `webmanager` |
| `start-racing.cmd` | Windows 启动脚本 |
| `requirements.txt` | Python 依赖 |
| `local_deps/` | 内置 `pywt`（PyWavelets），避免额外安装 |
| `.torch_compile_cache/` | Inductor 磁盘编译缓存（含 `environment.json` 指纹；`--clear-compile-cache` 或 `POST /api/compile/cache` 清空） |
| `BWT901BLE5.0_python_sdk/` | 官方 BLE SDK：`ble_config.py`、`device_model.py`、`test.py` |
| `metrics/experiment_report.md` + `metrics_summary.json` | 训练/测试指标报告与数值（由 `/api/model_info` 读取） |
| `online_detection/README.md` | 门控模块原理与参数说明 |

---

### 快速自查清单

- 改活动段阈值 → `LIVE.set_active_cfg()` / `POST /api/live/config {active}`。
- 改起止门控 → `LIVE.set_gate_config()` / `POST {gate, gate_enabled, window_enabled}`（会重置检测器状态）。
- 改动作门控 → `POST {motion}`，浏览器下次加载/推送生效。
- 新增模型 → `cyber-demo/model_registry.py` + `web/live.js` 的模型下拉；引擎侧 `_predict_window(..., model_id)`。
- 前端改动后记得更新 `live.html` 里的 `live.js?v=` 版本号（浏览器缓存）。
