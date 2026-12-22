# KPY 手勢遙控（Android / Flutter）

用 WT9011DCL-BT50 藍牙 IMU 做手勢辨識，並把 10 個手勢綁定到手機操作
（媒體控制、系統導覽）。推理完全在手機上跑，邏輯與模型和 PC 端的 `demo_kpy` 相同。

## 目前狀態

| 部分                                      | 狀態                                            |
| --------------------------------------- | --------------------------------------------- |
| Dart：藍牙、後端客戶端、ONNX 推論、投票、綁定、UI          | 已完成                                           |
| Kotlin：Python 橋接、媒體控制、無障礙服務、Chaquopy 建置 | 已完成                                           |
| Python 後端（起止門控、特徵提取）                    | 已完成：`android/app/src/main/python/` 內含 `bridge.py`、`gesture_detector.py`、`live_features.py`、`kpy_features.py`、`compat.py` |
| ONNX 模型（`assets/model/`）                | 已放入 `kpy_resnet1d.onnx` 與 `kpy_meta.json`（源自 `cyber-demo/kpy/resnet1d_features_v2_project`） |
| scipy / PyWavelets 相容層                  | 已完成：`compat.py` 以 numpy 實作所需子集，已於 conda `guanganzhiyi` 環境對齊 scipy 1.17 / PyWavelets 1.8 |
| 實機藍牙測試                                  | 尚未做（模擬器沒有藍牙周邊）                                |

模型與後端都沒到位時，App 仍可開啟；連接頁的「系統狀態」會標示哪一項未就緒。

## 1. 環境

| 項目                  | 位置 / 版本                                                                                                                     |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Flutter             | 3.50.3（`~/flutter`）                                                                                                         |
| Android SDK         | `~/Android/Sdk`：platform-tools、platforms;android-36、build-tools;36.0.0、emulator、system-images;android-36;google_apis;x86_64 |
| JDK                 | 17（`/usr/lib/jvm/java-17-openjdk-amd64`）                                                                                    |
| Chaquopy 建置用 Python | `~/chaquopy-build-env`（Python 3.11 的 venv）                                                                                  |
| 模擬器                 | AVD `kpy_test`（Pixel 6，API 36，x86_64）                                                                                       |

PATH 與 `ANDROID_HOME` 已寫進 `~/.bashrc`：

```bash
export PATH="$HOME/flutter/bin:$PATH"
export ANDROID_HOME="$HOME/Android/Sdk"
export PATH="$ANDROID_HOME/cmdline-tools/latest/bin:$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH"
```

Chaquopy 要求建置機的 Python 次版號與 App 內的版本一致（目前是 3.11）。
換位置時用環境變數覆寫：`export CHAQUOPY_BUILD_PYTHON=/path/to/python3.11`。

## 2. 專案結構

```
demo_kpy_android/
  lib/
    ble/ble_service.dart            藍牙掃描、連接、訂閱、下發取樣率
    backend/python_backend.dart     Dart ↔ Kotlin 的 Python 通道
    backend/backend_events.dart     後端事件模型
    model/onnx_classifier.dart      ONNX 推論
    model/feature_normalizer.dart   特徵標準化（mean/std、clip ±10）
    pipeline/gesture_pipeline.dart  視窗 → 模型 → 投票
    pipeline/vote.dart              加權多數票
    actions/                        手機操作、綁定儲存
    state/app_state.dart            流程協調與 UI 狀態
    ui/                             連接、即時、設定三個頁面
  android/app/src/main/
    kotlin/com/kpy/demo_kpy_android/
      MainActivity.kt               註冊兩個 MethodChannel
      PythonBridge.kt               Chaquopy 執行緒與呼叫
      MediaBridge.kt                媒體鍵、音量
      GestureAccessibilityService.kt 返回、主畫面、最近應用
    python/                         Python 後端：bridge.py、gesture_detector.py、live_features.py、kpy_features.py、compat.py
    AndroidManifest.xml             藍牙權限、無障礙服務
  assets/config/                    門控與活動段參數（複製自 demo_kpy/config）
  assets/model/                     ONNX 模型 kpy_resnet1d.onnx 與 kpy_meta.json
  docs/python_backend_contract.md   Python 後端介面定義
  test/                             單元與 widget 測試
```

## 3. 怎麼運行

```bash
# 1. 開模擬器（無畫面；-no-window 拿掉就會開視窗）
~/Android/Sdk/emulator/emulator -avd kpy_test -no-window -no-audio -no-boot-anim -gpu swiftshader_indirect &

# 2. 開發模式（可熱重載）
cd demo_kpy_android
flutter run -d emulator-5554
```

`flutter run` 裡的按鍵：`r` 熱重載、`R` 熱重啟、`q` 離開。

不安裝 Flutter CLI 的話，可以直接編譯再裝：

```bash
flutter build apk --debug
adb install -r build/app/outputs/flutter-apk/app-debug.apk
adb shell am start -n com.kpy.demo_kpy_android/.MainActivity
```

實機：手機開 USB 偵錯後，`adb devices` 會看到裝置，`flutter run -d <裝置序號>`。

## 4. 模擬器調試

```bash
adb devices                               # 確認模擬器在線
adb exec-out screencap -p > shot.png      # 截圖
adb shell input tap 540 2256              # 點擊（座標為實體像素，模擬器是 1080×2400）
adb logcat | grep -iE "flutter|python|chaquo|kpy"   # 看日誌
adb emu kill                              # 關閉模擬器
```

- Python 端的例外會以 `PYTHON_ERROR: ...` 傳回 Dart，顯示在連接頁的「系統狀態」。
- 模擬器沒有藍牙周邊，掃描結果會是空的；要測藍牙需用實機。
- App 內「即時」頁的「模擬手勢」只更新畫面，不會觸發任何手機操作。
- `KpyApp(mock: true)` 不碰藍牙、後端與操作，只用假資料（widget 測試用）。

靜態檢查與測試：

```bash
flutter analyze
flutter test
```

已知會遇到的情況：

- **Gradle 下載中斷**（`Unexpected end of file from server`）：改用 curl 下載
  `https://services.gradle.org/distributions/gradle-9.5.0-all.zip`，放到
  `~/.gradle/wrapper/dists/gradle-9.5.0-all/aca6g93cdtcf0oapcfka748qh/`。
- **`flutter doctor` 報 `maven.google.com` 連不上**：Gradle 實際走 `dl.google.com`，不影響編譯。
- **首次編譯很久**：會自動下載 NDK（約 700 MB）並安裝 CMake。

## 5. 打包

```bash
flutter build apk --debug        # build/app/outputs/flutter-apk/app-debug.apk
flutter build apk --release      # build/app/outputs/flutter-apk/app-release.apk
flutter build appbundle --release  # build/app/outputs/bundle/release/app-release.aab
```

- **簽章**：`android/app/build.gradle.kts` 的 release 目前仍用 debug 簽章，正式發佈前要換成自己的 keystore。
- **ABI**：`arm64-v8a`（實機）與 `x86_64`（模擬器）。Chaquopy 的 Python 直譯器與 numpy 會讓 APK 偏大。
- **minSdk 24**：Chaquopy 17.2 的下限。

## 6. 架構與接口

```
WT9011DCL-BT50
   │ BLE notify（0x55 0x61 幀）
   ▼
Dart  ImuBleService ──▶ AppState（批次、事件分派）
                             │ MethodChannel  demo_kpy/python
                             ▼
Kotlin  PythonBridge（HandlerThread）
                             │ Chaquopy
                             ▼
Python  bridge.py ── gesture_detector.py（起止門控）
                 ├─ live_features.py（特徵提取）
                 └─ engine.py（緩衝、滑窗、權重）
                             │ 事件 JSON + float32 blob
                             ▼
Dart  GesturePipeline ── OnnxClassifier（flutter_onnxruntime）
                     └─ weightedVote
                             │ Detection
                             ▼
       AppState._trigger（門檻、綁定、0.3 秒冷卻）
                             │ MethodChannel  demo_kpy/actions
                             ▼
Kotlin  MediaBridge / GestureAccessibilityService
```

### 6.1 藍牙（`lib/ble/ble_service.dart`）

| 項目 | 值 |
| --- | --- |
| Service | `0000ffe5-0000-1000-8000-00805f9a34fb` |
| Notify | `0000ffe4-0000-1000-8000-00805f9a34fb` |
| Write | `0000ffe9-0000-1000-8000-00805f9a34fb` |
| 取樣率指令 | `FF AA 03 0A 00`（200 Hz）、`FF AA 03 09 00`（100 Hz） |

Dart 只收原始位元組與到達時間，不解析幀；幀解析與時間軸合成在 Python 後端。

### 6.2 MethodChannel `demo_kpy/python`

Dart `PythonBackend` ↔ Kotlin `PythonBridge`。所有呼叫排進同一條 Python 執行緒，結果回到主執行緒。

| 方法 | 參數 | 對應的 Python 函式 | 作用 |
| --- | --- | --- | --- |
| `info` | — | `info()` | 取得後端版本；後端不存在時回報未就緒 |
| `init` | `config`（JSON 字串） | `init(config_json)` | 帶入門控、活動段、取樣率等設定 |
| `push` | `payload`（JSON 字串） | `push(payload_json)` | 送一批通知，回傳事件清單 |
| `takeBlob` | `blobId` | `take_blob(blob_id)` | 取一個滑窗的特徵（float32） |
| `reset` | — | `reset()` | 清空後端緩衝 |

Python 端的函式、事件與 blob 格式定義在 `docs/python_backend_contract.md`。

### 6.3 後端事件（Dart `BackendEvent`）

| 事件 | 意義 | Dart 端處理 |
| --- | --- | --- |
| `status` | 串流與門控狀態 | 更新即時頁 |
| `window` | 一個 2 s 滑窗的特徵已算好 | 取 blob → 標準化 → ONNX → 暫存機率 |
| `gesture_final` | 手勢確認結束 | 依權重投票 → `Detection` |
| `gesture_rejected` | 門控通過但無法分類 | 記錄日誌 |

### 6.4 ONNX 模型（`lib/model/onnx_classifier.dart`）

| 項目 | 規格 |
| --- | --- |
| 模型 | `assets/model/kpy_resnet1d.onnx` |
| 輸入 | `sequence [1,22,400]`、`global_features [1,382]` |
| 輸出 | `logits [1,10]` |
| 設定 | `assets/model/kpy_meta.json`：`classes`、`seq_mean`、`seq_std`、`global_mean`、`global_std` |

輸入名稱若不是 `sequence` / `global_features`，會依名稱包含 `seq` / `global` 猜測。
blob 是未標準化的原始特徵；標準化與 softmax 在 Dart 端做。

### 6.5 MethodChannel `demo_kpy/actions`

Dart `PhoneActionDispatcher` ↔ Kotlin `MainActivity`。

| 方法 | 參數 | 作用 |
| --- | --- | --- |
| `perform` | `action` | 執行操作。媒體類走 `MediaBridge`；導覽類走無障礙服務 |
| `accessibilityEnabled` | — | 無障礙服務是否已開啟 |
| `openAccessibilitySettings` | — | 開啟系統的無障礙設定頁 |

`action` 的值：`play_pause`、`next`、`previous`、`volume_up`、`volume_down`（媒體）；
`back`、`home`、`recents`（導覽，需無障礙服務）。
未開啟無障礙服務時，導覽類操作會回 `ACCESSIBILITY` 錯誤，設定頁會顯示「未開啟」。

### 6.6 一次手勢的資料流

1. 感測器送通知 → `ImuBleService` 記下位元組與到達時間。
2. `AppState` 把佇列中的通知合成一批，`push` 給後端。
3. 後端解析幀、逐樣本餵入起止門控。
4. 門控確認起點後，後端每算完一個滑窗就送 `window` 事件。
5. Dart 取 blob，標準化後跑 ONNX，機率以 `blobId` 暫存。
6. 抬指確認後，後端送 `gesture_final`，附各窗權重。
7. `weightedVote` 投票：每窗投 top-1，權重 = `active_ratio × outside_vote_factor`；平票比加權機率和。
8. 信心 ≥ 門檻、該手勢已綁定、且距上次觸發超過 0.3 秒 → 執行操作並震動。

## 7. scipy 與 PyWavelets

Chaquopy 的套件庫沒有 Python 3.11 的 scipy（scipy 只到 Python 3.10 的 1.8.1），也沒有 PyWavelets。
目前的建置設定只安裝 `numpy==1.26.2`：

```kotlin
chaquopy {
    defaultConfig {
        version = "3.11"
        pip { install("numpy==1.26.2") }
    }
}
```

`gesture_detector.py` 與 `live_features.py` 用到的 scipy / PyWavelets 函式如下，
已由 `android/app/src/main/python/compat.py` 以 numpy 實作，並在匯入這兩個檔案之前註冊到 `sys.modules`：

| 模組 | 用到的呼叫 |
| --- | --- |
| `scipy.signal` | `butter`、`sosfilt`、`sosfiltfilt`、`sosfilt_zi`、`find_peaks` |
| `scipy.ndimage` | `binary_closing`、`uniform_filter1d` |
| `scipy.stats` | `skew`、`kurtosis` |
| `pywt` | `Wavelet`、`dwt_max_level`、`wavedec`、`waverec`、`threshold`、`WaveletPacket.get_level(order="freq")` |

相容層已在 conda `guanganzhiyi` 環境與真正的 scipy / PyWavelets 做數值對照：
事件序列一致，特徵 blob 最大絕對誤差 0。`compat.py` 的 `pywt` 目前只提供本專案使用的
`db4` 小波與 `symmetric` 邊界模式。另一種做法是把 App 的 Python 改成 3.10，直接用真正的
scipy 1.8.1，但建置機上需要有 Python 3.10（目前只有 3.11、3.12、3.14）。

## 8. 已知限制

- **背景執行**：目前需要 App 在前景。要在背景繼續收藍牙並推理，需另加前景服務。
- **媒體鍵**：部分品牌 ROM 會攔截 `dispatchMediaKeyEvent`，實機要逐一確認。
- **藍牙套件**：使用 `universal_ble`（BSD-3）。`flutter_blue_plus` 對營利組織商用需付費授權。
