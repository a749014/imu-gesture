# config/ —— 配置

| 文件 | 内容 |
|---|---|
| `gestures.json` | **手势表 + 推理阈值**。10 个类别（9 手势 + `无动作`），每个有 `id/name/label/is_idle/aliases/action` |
| `gestures_grouped.json` | 九通道整组模型的类别配置 |

`gestures.json` 里常调的几项：

```json
"inference": {
  "confidence": 0.4,          // 触发阈值（页面「灵敏度」滑杆会动态改它）
  "stable_windows": 2,        // 连续几次窗口都超阈值才触发
  "cooldown_s": 0.8,          // 两次触发最小间隔
  "rearm_threshold": 0.2,     // 低于它就重新武装，允许连续做动作
  "motion_gate": {...},       // 静止门控（有 idle 类时自动失效）
  "idle_gate": {...}          // 陀螺仪静止判据：gyro_rms<0.18 连续 2 窗 → 判无动作
}
```

`action` 字段决定「识别到之后干什么」：`{"type":"none"}` 表示只显示不执行（默认全关）。
