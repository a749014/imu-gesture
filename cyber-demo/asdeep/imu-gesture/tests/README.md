# tests/ —— 单元测试

```powershell
python -m unittest tests.test_grouped -v
python -m unittest tests.test_live_resampler -v
```

- `test_grouped.py`：九通道整组模型的列校验、CSV 解析、checkpoint 保存/加载
- `test_live_resampler.py`：直播流的线性重采样器
