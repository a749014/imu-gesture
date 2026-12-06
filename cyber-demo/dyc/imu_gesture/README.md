# imu_gesture/ —— 核心包

| 文件 | 用途 |
|---|---|
| `model.py` | `IMUNet`：Conv1d×3 + BiGRU(64) + 拼接(正/反最后一步 + 均值) + Linear，约 7.6 万参数，CPU ~3.7 ms/窗口 |
| `data.py` | 读 CSV → `Trial` → 切窗口（`WindowCfg`）→ 增强 → 划分（`split_random`/`kfold_random`/按被试） |
| `train.py` | 训练入口（CLI 见 `--help`） |
| `engine.py` | 流式推理：缓冲、去重力（角度/滤波）、静止门控、EMA、去抖、冷却、重新武装 |
| `serve.py` | HTTP 服务：`/`、`/live`、`/api/demo`、`/api/live`、`/api/replay*`、`/api/predict`、`/api/model_info`、`/api/stream`(SSE) |
| `actions.py` | 执行电脑指令（`ctypes` 发虚拟键），默认关闭 |
| `orientation.py` | 互补滤波 `GravityRemover` |
| `replay.py` | 回放单个 CSV 并画图 |
| `synthetic.py` | 合成数据生成器 |
| `config.py` | 配置 dataclass（`Config.from_dict` 读 json） |
| `grouped.py` `train_groups.py` `predict_groups.py` | 九通道整组模型（严格 11 列输入，离线预测） |

改代码后至少跑一遍：

```powershell
python -m tools.smoke_f3 --port 8766
python -m unittest tests.test_grouped tests.test_live_resampler -v
```
