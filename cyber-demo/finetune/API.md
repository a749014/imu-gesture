# 微调 API 使用指南（面向前端 / 调用方）

> 入口模块：`finetune.adjust`
> 适用目录：`cyber-demo/`
> 默认数据：新用户 `features_new_user/`，老用户对照 `finetune/features/`

## 0. 先看这里：这是什么接口

- 这是一个**本地 Python API + 命令行工具**，不是 HTTP 服务。
- 浏览器/前端不能直接 `fetch` 它；由后端（或本地进程）调用后，把返回的 JSON 交给前端展示。
- 每次调用只微调**一个模型**的 head，原始权重会先备份到 `weights_backup/`，再用原文件名写回。
- 默认**不改** `models.json`；模型 id 和路径保持不变，推理侧无需改代码。

调用链：

```
models.json（模型 id → adapter）
        │
        ▼
finetune_registry.json（adapter → 微调类）
        │
        ▼
adjust(model_id, ...)  → 训练 head → 校验对照集 → 备份旧权重 → 写新权重
        │
        ▼
返回 JSON（指标、对照、备份路径、报告路径）
```

## 1. 快速开始

### 1.1 Python 调用（最小示例）

```python
from finetune.adjust import adjust

result = adjust("dxz_seqonly", "features_new_user")
print(result["new_user_after"]["macro_f1"])        # 新用户 macro-F1
print(result["control"]["delta"]["macro_f1"])      # 老用户对照变化
print(result["saved"], result["not_updated"])      # 是否落盘、是否因对照被拒
print(result["report_path"])                       # 报告文件路径
```

### 1.2 命令行调用

```bash
conda activate guanganzhiyi
cd cyber-demo

# 只微调一个模型
python -m finetune.adjust --model dxz_seqonly --features features_new_user

# 微调全部模型（某个失败也继续）
python -m finetune.adjust --all --features features_new_user --continue-on-error

# 只验证输入和对照集，不训练、不写任何文件
python -m finetune.adjust --all --features features_new_user --dry-run

# 训练但不写权重（用于预览指标）
python -m finetune.adjust --all --features features_new_user --no-save
```

### 1.3 一次调用做了什么

1. 读 `models.json`，按模型 id（或权重/run 路径）找到 adapter。
2. 读 `finetune_registry.json`，找到对应的微调类。
3. 读 `features_new_user/`（新用户训练/验证数据）和 `finetune/features/`（老用户对照数据）。
4. 冻结 backbone，只训练 head（syf 重拟合 scaler + Ridge）。
5. 每个 epoch 同时评估新用户验证集和老用户对照集；对照集 macro-F1 下降超过 `control_max_drop` 的 epoch 会被拒绝。
6. 如果所有 epoch 都被拒绝：保留原 head，`not_updated=true`，不写权重。
7. 通过时：旧权重移到 `weights_backup/...`，新权重写回原路径原文件名。
8. 写一份 `finetune_reports/<model_id>_<时间>.json` 并返回摘要。

## 2. 输入数据要求

### 2.1 新用户训练/验证目录（默认 `features_new_user/`）

必须包含与 `imu_pipeline/features/` 同格式的 11 个 CSV，一行 = 一个 400 点窗口：

| 文件 | 是否必需 | 说明 |
|---|---|---|
| `seq_lin_acc.csv` | 是 | 三轴线性加速度（g），列名 `lin_acc_x_0000` … |
| `seq_gyro.csv` | 是 | 三轴角速度（deg/s），列名 `gyro_x_0000` … |
| `seq_angle_rel.csv` | 推荐 | 相对姿态角（deg）；缺失时 parity 模式用陀螺积分兜底 |
| `seq_magnitude.csv` | direct 模式推荐 | `lin_acc_mag`、`gyro_mag` |
| `seq_axis_projection.csv` | direct 模式推荐 | `axis_proj` |
| `seq_jerk.csv` | direct 模式推荐 | `jerk_*`、`jerk_mag` |
| `seq_gyro_rate.csv` | direct 模式推荐 | `gyro_rate_*`、`gyro_rate_mag` |
| `seq_masks.csv` | 推荐 | `active_mask_*`、`loss_mask_*`；缺失时全视为有效 |
| `global_scalars.csv` | direct 模式 asdeep 需要 | 窗口级统计量 |
| `global_events.csv` | direct 模式 dxz_random 需要 | 事件特征 |
| `global_stage4.csv` | direct 模式 asdeep 需要 | 4 个阶段特征 |

首列必须是 `MovementId`（1–10）。所有文件行数、`MovementId` 必须一致。
缺列/缺文件时会抛出 `FeatureContractError`，错误信息会提示候选文件和相似列名。

### 2.2 老用户对照目录（默认 `finetune/features/`）

- 格式同上，**只评测、绝不参与训练**。
- 当前仓库里已放好原始数据 30% 抽样（713 窗、10 类）。
- 不传或设为空：`--control-features ""` 可关闭对照检查（不推荐）。

### 2.3 模型注册表（只读，调用方一般不用改）

`models.json` 决定模型 id 和权重路径，例如：

```json
{
  "dxz_seqonly": {
    "name": "dxz_MoE-SeqOnly",
    "adapter": "dxz_adapter:Adapter",
    "path": "dxz/moe_seqonly_best.pth"
  }
}
```

`finetune_registry.json` 把 `adapter` 映射到微调类：

```json
{
  "adapters": {
    "dxz_adapter:Adapter": {
      "finetuner": "finetune.models.dxz_ft:MoEFinetuner",
      "input_mode": "parity",
      "fallback": "direct"
    }
  }
}
```

支持的模型 id：

| model_id | 微调部分 | 备注 |
|---|---|---|
| `asdeep_fusion` | `head`（384→10） | 6 通道 + 213 全局特征 |
| `dxz_seqonly` | `head` | 11 通道 |
| `dxz_random` | `head` | global 分支默认喂零（与部署一致） |
| `dyc_a9` | 4 个 checkpoint 的 `head` | 其中 1 个是 9 类（无“无动作”），另 3 个 10 类 |
| `lqc_tcnlstm` | `head` | 20 通道 + `norm_stats.npz` |
| `syf_minirocket` | `scaler_` + `classifier_` | MiniRocket 核冻结；无 epoch/lr |

## 3. Python API 参考

### 3.1 函数签名

```python
from finetune.adjust import adjust

result = adjust(
    target,                              # 必填：模型 id 或权重/run 路径
    features_dir="features_new_user",    # 新用户特征目录
    *,
    train=None,                          # TrainConfig，默认推荐档
    options=None,                        # FinetuneOptions，模型专用开关
    input_mode="auto",                   # auto / parity / direct
    backup_dir="weights_backup",
    json_policy="none",                  # none / append / replace
    dry_run=False,
    save=True,
    check_parity=False,
    report_dir="finetune_reports",
    control_features="finetune/features",
    control_max_drop=0.02,
)
```

`target` 支持三种写法：

```python
adjust("asdeep_fusion")                                      # 模型 id
adjust("dxz/moe_seqonly_best.pth")                           # 权重文件路径
adjust("dyc/runs/a9-20261130-180852")                        # run 目录路径（dyc 任一 run 即可）
```

### 3.2 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `features_dir` | `"features_new_user"` | 新用户目录；相对路径按当前工作目录解析 |
| `input_mode` | `"auto"` | `parity`：复用推理 adapter 的预处理；`direct`：直接读特征列；`auto` 先 parity，失败自动 direct |
| `backup_dir` | `"weights_backup"` | 旧权重备份根目录 |
| `json_policy` | `"none"` | `none` 不改 JSON；`append` 新增 `<id>_ft` 条目；`replace` 改写原条目 |
| `dry_run` | `False` | 只构建输入并打印摘要，不训练、不写文件 |
| `save` | `True` | `False` 等同 `--no-save`，只训练不落盘 |
| `check_parity` | `False` | 比较 parity 与 direct 张量最大差异（调试用） |
| `control_features` | `"finetune/features"` | 老用户对照目录；设为 `None`/`""` 关闭 |
| `control_max_drop` | `0.02` | 对照集 macro-F1 允许的最大下降（绝对值） |
| `report_dir` | `"finetune_reports"` | 报告输出目录；`None` 不写报告 |

### 3.3 训练超参数（`TrainConfig`）

```python
from finetune.trainer import TrainConfig

train = TrainConfig(
    epochs=10,              # 默认 10
    lr=3e-4,                # 只作用于 head
    weight_decay=1e-4,
    batch_size=32,
    val_ratio=0.2,          # 新用户分层验证比例
    label_smoothing=0.05,
    class_weight="sqrt",    # sqrt / balanced / none
    patience=5,             # 早停耐心
    grad_clip=5.0,
    seed=42,
    device="cpu",           # auto / cuda 可选
    unfreeze_end=False,     # True 时额外解冻 asdeep glob 末层 / dxz router
)
result = adjust("asdeep_fusion", "features_new_user", train=train)
```

### 3.4 模型专用开关（`FinetuneOptions`）

```python
from pathlib import Path
from finetune.options import FinetuneOptions

options = FinetuneOptions(
    features_dir=Path("features_new_user"),
    syf_alpha=300.0,              # syf Ridge 正则
    dxz_random_global="zeros",    # zeros（部署一致）/ real（真实 382 维）
    dyc_angle=6,                  # 6（引擎积分，部署一致）/ 9（seq_angle_rel）
    unfreeze_end=False,
)
result = adjust("syf_minirocket", "features_new_user", options=options)
```

> `adjust` 会用第二个参数覆盖 `options.features_dir`。

### 3.5 返回值

`adjust()` 返回一个可直接 `json.dumps` 的字典（numpy 标量/数组已转换）。

| 字段 | 类型 | 前端用途 |
|---|---|---|
| `model_id` | str | 模型 id |
| `adapter` | str | 推理 adapter |
| `input_mode` | str | 实际使用的输入模式（`parity`/`direct`） |
| `windows` | int | 新用户窗口数 |
| `class_counts` | dict | 每个 `MovementId` 的窗口数（key 是字符串） |
| `new_user_before` | dict | 原始模型在新用户验证集上的指标 |
| `new_user_after` / `metrics` | dict | 微调后新用户验证集指标（同一份数据） |
| `control` | dict | 老用户对照：`before` / `after` / `delta` / `constraint_ok` / `rejected_epochs` |
| `control_before` | dict | 调用开始时原始模型在对照集上的指标 |
| `control_max_drop` | float | 本次使用的对照阈值 |
| `constraint_ok` 相关 | bool | 在 `control.constraint_ok` 里 |
| `not_updated` | bool | `True` = 所有 epoch 被对照约束拒绝，保留原 head |
| `saved` | bool | 是否真的写了权重（`not_updated=True` 或 `save=False` 时为 `False`） |
| `backup` | dict | `backups`（原路径→备份路径）、`old_sha256`、`new_sha256`；未保存时为 `{}` 或 `{"skipped": ...}` |
| `json` | dict | JSON 策略执行结果（默认 `{"policy": "none", ...}`） |
| `best_epoch` | int 或 null | 最佳 epoch；syf 为 `null` |
| `history` | list/dict | 每个 epoch 的训练/验证/对照指标 |
| `split` | dict | `train` / `val` 行号 |
| `per_head_metrics` | dict | dyc：每个 checkpoint 的指标 |
| `ensemble_metrics` | dict 或 null | dyc：4 头集成指标（类别集不同时为 `null`） |
| `report_path` | str | 报告 JSON 的绝对路径；`dry_run`/`report_dir=None` 时为空 |
| `dry_run` | bool | 仅 `dry_run=True` 时出现 |

指标字典（`metrics` / `new_user_before` / `control.before` 等）结构：

```json
{
  "accuracy": 0.9657,
  "macro_f1": 0.9657,
  "per_class_recall": {"0": 0.923, "1": 1.0},
  "support": {"0": 13, "1": 13}
}
```

`per_class_recall` / `support` 的 key 是 0-based 类别索引（对应 `LABELS` 顺序，见 `model_registry.py`）。

### 3.6 异常类型

| 异常 | 触发场景 |
|---|---|
| `KeyError` | 模型 id/路径不在 `models.json`，或 adapter 未在 `finetune_registry.json` 注册 |
| `FeatureContractError` | 特征目录不存在、缺必需文件、缺必需列、行数/`MovementId` 不一致 |
| `InputBuildError` | 模型输入无法重建（如 direct 模式缺某模型需要的列） |
| `ValueError` | `input_mode`/`json_policy` 等参数非法、`TrainConfig` 校验失败 |
| `RuntimeError` | 没有可训练参数（配置错误）或训练过程异常 |

## 4. 返回 JSON 示例

以下是真实运行（`dxz_seqonly`, 10 epoch）的精简示例：

```json
{
  "model_id": "dxz_seqonly",
  "adapter": "dxz_adapter:Adapter",
  "features_dir": "/.../cyber-demo/features_new_user",
  "input_mode": "parity",
  "windows": 156,
  "class_counts": {"1": 16, "2": 15, "3": 16, "4": 15, "5": 16, "6": 15, "7": 16, "8": 15, "9": 16, "10": 16},
  "control_features": "/.../cyber-demo/finetune/features",
  "control_windows": 713,
  "new_user_before": {"accuracy": 0.9355, "macro_f1": 0.9333, "per_class_recall": {}, "support": {}},
  "new_user_after": {"accuracy": 0.9355, "macro_f1": 0.9333, "per_class_recall": {}, "support": {}},
  "metrics": {"accuracy": 0.9355, "macro_f1": 0.9333, "per_class_recall": {}, "support": {}},
  "control": {
    "before": {"accuracy": 0.9269, "macro_f1": 0.9291, "per_class_recall": {}, "support": {}},
    "after": {"accuracy": 0.9299, "macro_f1": 0.9304, "per_class_recall": {}, "support": {}},
    "delta": {"accuracy": 0.0029, "macro_f1": 0.0013},
    "max_drop": 0.02,
    "constraint_ok": true,
    "rejected_epochs": 0
  },
  "control_max_drop": 0.02,
  "not_updated": false,
  "best_epoch": 6,
  "saved": true,
  "backup": {
    "backups": {
      "/.../dxz/moe_seqonly_best.pth": "/.../weights_backup/dxz_seqonly/dxz/moe_seqonly_best_bak.pth"
    },
    "old_sha256": {"...": "..."},
    "new_sha256": {"...": "..."}
  },
  "json": {"policy": "none", "model_id": "dxz_seqonly"},
  "report_path": "/.../finetune_reports/dxz_seqonly_20261214-165612.json"
}
```

### 4.1 两种“没有改权重”的情况

```json
{
  "not_updated": true,
  "saved": false,
  "control": {
    "constraint_ok": false,
    "delta": {"macro_f1": -0.3304},
    "rejected_epochs": 10
  },
  "backup": {"skipped": "control constraint rejected every epoch"}
}
```

```json
{
  "not_updated": false,
  "saved": false,
  "backup": {}
}
```

第一种是**对照集下降过大**（例如 syf 重拟合会伤老用户），系统主动保留原权重；
第二种是调用方传了 `save=False` / `--no-save`。

## 5. 前端展示建议

建议至少展示这 5 组信息：

1. **模型**：`model_id`、`input_mode`、`windows`。
2. **新用户效果**：`new_user_before.macro_f1` → `new_user_after.macro_f1`（以及 accuracy）。
3. **老用户对照**：`control.before.macro_f1` → `control.after.macro_f1`，高亮 `control.delta.macro_f1`。
4. **是否生效**：
   - `saved === true`：显示“已更新权重，旧权重已备份”；
   - `not_updated === true`：显示黄色警告“老用户对照下降超过阈值，已保留原权重”；
   - `saved === false && !not_updated`：显示“仅预览，未写权重”。
5. **回滚入口**：展示 `backup.backups` 中原路径与备份路径；恢复命令见第 7 节。

`history` 字段可直接画曲线：

```json
[
  {"epoch": 1, "train_loss": 0.42, "val_macro_f1": 0.91, "control_macro_f1": 0.93, "control_allowed": true}
]
```

`control_allowed=false` 的 epoch 表示该轮被对照约束拒绝，未参与最佳模型选择。

## 6. 命令行参数速查

```text
--model ID [ID ...]      模型 id 或权重/run 路径（可多个）
--all                    微调 models.json 中全部模型
--features DIR           新用户特征目录（默认 features_new_user）
--epochs N               默认 10
--lr FLOAT               默认 3e-4
--weight-decay FLOAT     默认 1e-4
--batch N                默认 32
--val-ratio FLOAT        默认 0.2
--label-smoothing FLOAT  默认 0.05
--class-weight {sqrt,balanced,none}  默认 sqrt
--patience N             默认 5
--seed N                 默认 42
--device {cpu,cuda,auto} 默认 cpu
--input-mode {auto,parity,direct}    默认 auto
--backup-dir DIR         默认 weights_backup
--json-policy {none,append,replace}  默认 none
--syf-alpha FLOAT        默认 300
--dxz-random-global {zeros,real}     默认 zeros
--dyc-angle {6,9}        默认 6
--unfreeze-end           额外解冻末端块（默认关闭）
--dry-run                只建输入，不训练不写文件
--no-save                训练但不写权重
--check-parity           打印 parity 与 direct 输入差异
--report-dir DIR         默认 finetune_reports
--control-features DIR   默认 finetune/features；传 "" 关闭
--control-max-drop FLOAT 默认 0.02
--continue-on-error      --all 时某个模型失败仍继续
```

## 7. 备份、回滚与 `models.json`

### 7.1 备份位置

旧权重移动到：

```
weights_backup/<model_id>/<原相对路径>/<stem>_bak<.suffix>
```

例如：

```
weights_backup/dxz_seqonly/dxz/moe_seqonly_best_bak.pth
weights_backup/asdeep_fusion/asdeep/imu-gesture/runs/features-20261122-113627/model_bak.pt
weights_backup/dyc_a9/dyc/runs/a9-20261130-180852/model_bak.pt   # 4 个 run 各一份
```

`weights_backup/manifest.json` 记录每次替换的 `original`、`backup`、SHA256、时间、指标。

### 7.2 恢复原权重

```bash
python -m finetune.restore --model dxz_seqonly --dry-run   # 先看会恢复什么
python -m finetune.restore --model dxz_seqonly
python -m finetune.restore --all
```

恢复前会把当前权重另存到 `weights_backup/_restore_previous/`，所以恢复操作本身也可回滚。
如果没有备份（例如从未正式落盘微调），输出里的 `no_backup` 会列出对应权重路径，权重保持原样。

### 7.3 `json_policy`

| 值 | 行为 |
|---|---|
| `none`（默认） | 不写 `models.json`。新权重沿用原路径原名，原条目自动加载新权重 |
| `append` | 保留原条目，新增 `<model_id>_ft` 条目（name 加 ` (FT)`，带 `fine_tuned` 元数据） |
| `replace` | 改写原条目（name 加 ` (FT)`，写 `fine_tuned` 元数据），path 不变 |

## 8. 常见问题

**Q：为什么 `syf_minirocket` 经常 `not_updated=true`？**
A：syf 是把整个 scaler + Ridge 重拟合到新用户数据上，老用户对照集容易大幅下降。约束会拒绝并保留原 head；这是预期保护。想放宽可调大 `control_max_drop`（不建议超过 0.05）。

**Q：`dxz_random` 的 `control.before` 为什么很低？**
A：线上 adapter 对 `dxz_random` 的 global 分支本来传零向量（`degraded_missing_glob`），原始部署状态就是低准确率；微调 head 后新用户和老用户都会明显回升。

**Q：`dyc_a9` 的 `metrics` 是什么聚合？**
A：4 个 head 的 accuracy/macro-F1 算术平均；类别集不同（1 个 9 类 + 3 个 10 类）时 `ensemble_metrics` 为 `null`，逐头指标看 `per_head_metrics`。

**Q：要等多久？**
A：CPU 上 156 窗新用户 + 713 窗对照，6 个模型 10 epoch 约 2 分钟；单个模型通常 10–30 秒。建议在后端异步任务里调用，不要把同步请求直接卡在前端。

**Q：`dry_run` 返回什么？**
A：只包含摘要（`model_id`、`input_mode`、`windows`、`class_counts`、`inputs`、`control_features`、`control_windows`、`control_before`、`dry_run: true`），没有 `metrics`、`backup`、`report_path`。

**Q：特征 CSV 格式变了怎么办？**
A：只改 `feature_contract.json`（文件名/列模式/别名）和必要时 `finetune/source.py`；各模型微调类和前端返回结构不变。可用 `--check-parity` 比较 parity 与 direct 输入。
