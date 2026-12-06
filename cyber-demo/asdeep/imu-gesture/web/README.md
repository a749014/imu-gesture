# web/ —— 页面

| 文件 | 用途 |
|---|---|
| `index.html` `app.js` `style.css` | 主页面（`/`）：上传 CSV 回放、波形、Top-3、混淆矩阵、整组模型预测 |
| `live.html` `live.js` | 蓝牙实时页（`/live`）：Web Bluetooth 连 WT9011、2 秒滚动窗口、手势演示舞台 |

改完 JS 一定要把 HTML 里 `live.js?v=yyyyMMddx` 的版本号加一，否则浏览器用旧缓存（Ctrl+F5 也行）。

`live.js` 里关键的几处：
- 帧解析：0x61 是 20 字节（加速度/角速度/角度，无校验），0x51/0x52/0x53 是 11 字节带累加和
- 量纲：`raw/32768*16` g、`raw/32768*2000` °/s、`raw/32768*180` °
- 去重力：优先用帧里的角度（roll/pitch）算 `g_body`，精确减；没有角度才走互补滤波
- 舞台：`STAGE_ACTIONS` + `stagePlay()`，连续左右滑 = 彩蛋
