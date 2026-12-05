# tools/ —— 脚本

都不参与线上运行，删了不影响训练/服务（但有些很有用，别乱删）。

## 数据准备
- `build_feature_csvs.py`：`features_v*/features/seq_*.csv` → `windows_v*/` 单窗口 CSV
- `build_grouped_csv.py`：原始导出 → 整组模型要的 11 列 CSV
- `split_report.py`：复现训练划分，打印 Markdown 划分表（`--save` 存 npz）
- `inspect_csv.py` / `inspect_labeled.py` / `inspect_real_dir.py`：数据体检

## 冒烟 / 验证（服务起来后用）
- `smoke_f3.py --port 8766`：拿 `windows_v2` 的真实窗口逐个打 `/api/live`（30 个）
- `smoke_real.py <run目录>`：离线逐文件过模型
- `test_live.py` / `test_live_angles.py`：HTTP 端到端；`test_idle_gate.py`：静止不误触
- `eval_stream.py` / `eval_threshold.py`：流式命中率、阈值扫描

## 诊断探针（当时排查用，保留作证据）
- `probe_live_gap.py`：动作占空比压缩后准确率（发现「动作只占半窗」的错配）
- `probe_angle_gravity.py`：用角度减重力 vs 互补滤波的残差
- `probe_align.py`、`probe_energy.py`、`probe_frame.py`、`probe_gravity.py`、`probe_sens.py`
- `debug_real.py`、`debug_double_tap.py`、`check_gravity.py`、`check_updown.py`
- `show_model.py`、`show_metrics.py`、`show_cm.py`、`overfit_test.py`、`match_fx_subjects.py`

## ble_probe/（蓝牙排查）
`gatt_dump.ps1` 枚举服务/特征值；`gatt_notify.ps1` 订阅通知看原始字节；`ble_scan.ps1` 扫广播。
PowerShell 5.1 下这些 .ps1 **必须是纯 ASCII**，写中文会解析失败。
