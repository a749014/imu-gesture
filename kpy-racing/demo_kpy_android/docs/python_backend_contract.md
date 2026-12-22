# Python 後端介面（`bridge.py`）

Python 後端放在 `android/app/src/main/python/`，由 Chaquopy 打包進 App。
Kotlin 的 `PythonBridge` 會在專屬執行緒上依序呼叫模組 `bridge` 的五個函式；
Dart 端只透過 MethodChannel `demo_kpy/python` 與 Kotlin 往來。

所有輸入與輸出（blob 除外）都是 JSON 字串，欄位名稱即為下表的 key。

## 函式

| 函式 | 輸入 | 回傳 |
| --- | --- | --- |
| `info()` | — | JSON：`{"ok": true, "python": "3.11.x", "numpy": "1.26.2", ...}` |
| `init(config_json: str)` | 設定 JSON（見下） | JSON：`{"ok": true}` |
| `push(payload_json: str)` | 一批藍牙通知（見下） | JSON：`{"ok": true, "events": [...]}` |
| `take_blob(blob_id: int)` | 視窗特徵的編號 | `bytes`：little-endian float32，共 9182 個 |
| `reset()` | — | JSON：`{"ok": true}` |

找不到模組 `bridge` 時，App 會把後端標示為「未就緒」，不影響其他功能。

## `init` 的設定

```json
{
  "fs": 200.0,
  "window_sec": 2.0,
  "step_sec": 0.1,
  "threshold": 0.55,
  "rate_hz": 200,
  "gate_enabled": true,
  "window_enabled": false,
  "gate": { "...config/gate_thresholds.json 的 gate 欄位..." },
  "active": { "...config/active_thresholds.json 的 active 欄位..." }
}
```

## `push` 的輸入

```json
{
  "data_b64": "base64 編碼的原始通知位元組",
  "sizes": [20, 40, 20],
  "arrivals_ms": [12.5, 18.0, 23.5],
  "rate_hz": 200
}
```

- `sizes[i]` 是第 i 個通知的位元組數，`sum(sizes) == len(data)`。
- `arrivals_ms[i]` 是第 i 個通知的到達時間（單調時鐘，毫秒）。
- 幀解析與時間軸合成在後端做，對應 `device_model.py` 與 `ble_bridge.py::_on_frame`。

## 事件

**`status`** — 串流與門控狀態

```json
{"type": "status", "received": 1200, "buffered": 1000, "measured_rate": 198.6,
 "gate_state": "waiting_contact|confirming_start|active|settling|wait_release",
 "gate_message": "…", "gesture_count": 3, "gate_rejected": 1}
```

**`window`** — 一個 2 s 滑窗的特徵已算好

```json
{"type": "window", "gesture_id": 7, "start_ms": 1500.5, "samples": 400, "blob_id": 42,
 "active_ratio": 0.62, "outside_motion_ratio": 0.11, "outside_motion_strength": 0.12,
 "gravity_by": "angle"}
```

**`gesture_final`** — 手勢已確認結束，可以投票

```json
{"type": "gesture_final", "gesture_id": 7, "start_s": 1.5, "end_s": 2.4, "duration_s": 0.9,
 "start_score": 0.81, "end_score": 0.77, "end_reason": "quiet",
 "windows": [{"start_ms": 400.0, "weight": 0.48, "blob_id": 41},
             {"start_ms": 1500.5, "weight": 0.30, "blob_id": 42}]}
```

**`gesture_rejected`** — 門控通過但無法分類

```json
{"type": "gesture_rejected", "gesture_id": 8, "reason": "no_window"}
```

同一個手勢的 `window` 事件一定早於它的 `gesture_final`。
`blob_id` 在兩者之間用來對應；Dart 端以 `blob_id` 為鍵暫存各窗的預測。

## blob 格式

9182 個 little-endian float32（36,728 bytes）：

1. 序列 `[22, 400]`，channel-major 展平（通道 0 的 400 個時間點，接著通道 1…）
2. 全局特徵 `[382]`

這是 `extract_window_features` 的原始輸出，尚未標準化；
標準化（mean/std、clip ±10）與模型推論在 Dart 端做。

## 投票權重

`weight` 由後端算好，等同 `server.py::_vote_slides`：

```
weight = max(0, active_ratio) × outside_vote_factor(outside_motion_ratio, outside_motion_strength)
```

若所有權重總和 ≤ 1e-9，後端應先退回只乘 `outside_vote_factor` 再送出；
Dart 端在權重仍為零時會以等權投票。

## 執行環境

- App 內的 Python 3.11，numpy 1.26.2（Chaquopy 套件庫中 Python 3.11 的最後一版）。
- Chaquopy 套件庫沒有 Python 3.11 的 scipy，也沒有 PyWavelets；
  `bridge.py` 會先嘗試匯入真正的 scipy / pywt，缺少時呼叫 `compat.install()`，
  以 numpy 相容層提供 `scipy.signal` / `scipy.ndimage` / `scipy.stats` 與 `pywt`
  （`compat.py`），並在匯入 `gesture_detector` / `live_features` 之前註冊到 `sys.modules`。
