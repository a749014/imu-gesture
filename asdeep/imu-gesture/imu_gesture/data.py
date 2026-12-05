from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .orientation import remove_gravity

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
GRAVITY = 9.80665
MIN_SEGMENT_S = 0.25
GAP_S = 0.5

# 顺序很重要：先排除角度/设备列，再认时间、标签、通道
_ROLE_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("ignore", ("angle", "角度", "roll", "pitch", "yaw", "temp", "battery")),
    ("t_wall", ("timestamp", "时间戳", "walltime")),
    ("t", ("programruntime", "runtime", "time", "时间", "运行时间", "程序运行")),
    ("label", ("movementid", "movement", "label", "gesture", "class", "动作", "手势", "标签", "类别")),
    ("subject", ("subject", "user", "person", "被试", "用户", "受试者")),
    ("trial", ("trial", "试验")),
    ("event", ("event", "state", "状态", "事件", "阶段")),
    ("ignore", ("devicename", "device", "macaddress", "mac", "index", "序号")),
]

_AXIS_RE = re.compile(r"([xyz])(?:g|mg|ms2|degs|rads|deg|rad)?$")


def _norm_col(name: str) -> str:
    return re.sub(r"[\s_\-.:：()（）\[\]/°]+", "", str(name).lower())


def _axis_of(n: str) -> str | None:
    m = _AXIS_RE.search(n)
    return m.group(1) if m else None


def classify_column(name: str) -> tuple[str | None, str | None]:
    """返回 (角色, 轴)。角色：t / t_wall / label / subject / trial / event / acc / gyro / ignore。"""
    n = _norm_col(name)
    if not n:
        return None, None
    for role, keys in _ROLE_PATTERNS:
        if any(k in n for k in keys):
            return role, None
    axis = _axis_of(n)
    if "gyro" in n or "gyr" in n or "角速度" in n or "ω" in n or n.startswith("as"):
        return "gyro", axis
    if "acc" in n or "加速度" in n or n.startswith("a"):
        return "acc", axis
    return None, None


def infer_units(columns) -> tuple[str | None, str | None]:
    """从表头单位提示推断单位，如 AccX(g) / GyroX(deg/s)；识别不到时返回 None 用配置值。"""
    accel, gyro = None, None
    for c in columns:
        n = _norm_col(c)
        raw = str(c).lower()
        if "acc" in n or "加速度" in n:
            if "(g)" in raw or n.endswith("g"):
                accel = "g"
            elif "ms2" in n:
                accel = "m_s2"
        if "gyro" in n or "gyr" in n or "角速度" in n:
            if "rad" in n:
                gyro = "rad"
            elif "deg" in n or "dps" in n:
                gyro = "deg"
    return accel, gyro


def detect_columns(columns, overrides: dict[str, str] | None = None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    overrides = overrides or {}
    col_list = list(columns)
    used: set[str] = set()

    for role, col in overrides.items():
        if col in col_list:
            mapping[role] = col
            used.add(col)

    for col in col_list:
        if col in used:
            continue
        role, axis = classify_column(col)
        if role == "acc" and axis and f"a{axis}" not in mapping:
            mapping[f"a{axis}"] = col
        elif role == "gyro" and axis and f"g{axis}" not in mapping:
            mapping[f"g{axis}"] = col
        elif role in ("label", "subject", "trial", "event") and role not in mapping:
            mapping[role] = col
        elif role == "t" and "t" not in mapping:
            mapping["t"] = col
        elif role == "t_wall" and "t" not in mapping and "t_wall" not in mapping:
            mapping["t_wall"] = col

    if not all(k in mapping for k in CHANNELS):
        unused = [c for c in col_list if c not in mapping.values()]
        for key in CHANNELS:
            if key not in mapping and unused:
                mapping[key] = unused.pop(0)

    missing = [k for k in CHANNELS if k not in mapping]
    if missing:
        raise ValueError(
            f"无法从表头识别 {missing}；请在 config 的 columns 里显式指定，例如 "
            '{"ax": "AccX(g)", "gx": "GyroX(deg/s)"}'
        )
    return mapping


@dataclass
class Trial:
    samples: np.ndarray  # (N, 6) float32：acc(m/s²) + gyro(rad/s)
    fs: float
    label: str
    subject: str
    trial_id: str
    source: str
    event: np.ndarray | None = None
    label_id: int = -1
    start_s: float = 0.0
    gravity_applied: bool = False

    def __len__(self) -> int:
        return len(self.samples)


def _read_csv(path: Path) -> pd.DataFrame:
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "gbk", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:  # pragma: no cover
            last_err = exc
    raise ValueError(f"无法解码 {path}: {last_err}")


def _parse_filename(stem: str, cfg: Config) -> tuple[str, str, str]:
    subject = ""
    label = ""
    m = re.search(r"(?:subj(?:ect)?|user|s|p|u)[-_]?(\d+)", stem, flags=re.I)
    if m:
        subject = f"S{int(m.group(1)):02d}"
    trial_id = ""
    m = re.search(r"(?:trial|t)[-_]?(\d+)", stem, flags=re.I)
    trial_id = f"T{int(m.group(1)):03d}" if m else stem

    lowered = stem.lower()
    for g in cfg.gestures:
        for alias in [g.name, g.label, *g.aliases]:
            if alias and alias.lower() in lowered:
                label = g.label
                break
        if label:
            break
    return subject, trial_id, label


def _labels_to_ids(values: np.ndarray, cfg: Config) -> np.ndarray:
    """MovementId 1-9 → 0-8；中文标签按配置匹配；未知为 -1。"""
    ids = np.full(len(values), -1, dtype=np.int64)
    for v in pd.unique(values):
        s = str(v).strip()
        if s == "" or s.lower() in ("nan", "none", "null"):
            continue
        idx = -1
        if re.fullmatch(r"-?\d+(?:\.0+)?", s):
            mid = int(float(s))
            if 1 <= mid <= cfg.n_classes:
                idx = mid - 1
        if idx < 0:
            g = cfg.by_label(s)
            if g is not None:
                idx = cfg.gestures.index(g)
        ids[values == v] = idx
    return ids


def _estimate_fs(t: np.ndarray, fallback: float) -> float:
    """按“无断点区段”的样本数/时长估算采样率，避开 BLE 突发造成的重复时间戳。"""
    if len(t) < 2:
        return fallback
    starts = [0]
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > GAP_S:
            starts.append(i)
    starts.append(len(t))
    num = den = 0.0
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a > 1:
            num += (b - a - 1)
            den += t[b - 1] - t[a]
    if den <= 0:
        return fallback
    fs = num / den
    return fs if 5.0 <= fs <= 2000.0 else fallback


def _standardize(df: pd.DataFrame, cfg: Config):
    mapping = detect_columns(df.columns, cfg.columns)
    accel_unit, gyro_unit = infer_units(df.columns)
    accel_unit = accel_unit or cfg.accel_unit
    gyro_unit = gyro_unit or cfg.gyro_unit

    frame = pd.DataFrame({k: pd.to_numeric(df[mapping[k]], errors="coerce") for k in CHANNELS})
    mask = frame.notna().all(axis=1).to_numpy()
    frame = frame[mask].reset_index(drop=True)
    if frame.empty:
        raise ValueError("没有有效的数值行")

    acc = frame[["ax", "ay", "az"]].to_numpy(np.float64)
    gyro = frame[["gx", "gy", "gz"]].to_numpy(np.float64)
    if accel_unit == "g":
        acc = acc * GRAVITY
    if gyro_unit == "deg":
        gyro = np.deg2rad(gyro)

    n = len(frame)
    if "t" in mapping:
        t = pd.to_numeric(df[mapping["t"]], errors="coerce").to_numpy(np.float64)[mask]
    elif "t_wall" in mapping:
        try:
            wall = pd.to_datetime(df[mapping["t_wall"]], errors="coerce")
            t = (wall - wall.min()).dt.total_seconds().to_numpy(np.float64)[mask]
        except Exception:
            t = np.arange(n, dtype=np.float64)
    else:
        t = np.arange(n, dtype=np.float64)
    if len(t) != n:
        t = np.arange(n, dtype=np.float64)

    labels = None
    if "label" in mapping:
        labels = _labels_to_ids(df[mapping["label"]].astype(str).str.strip().to_numpy()[mask], cfg)

    event = None
    if "event" in mapping:
        event = pd.to_numeric(df[mapping["event"]], errors="coerce").to_numpy(np.float64)[mask]
        event = np.nan_to_num(event, nan=0.0).astype(np.int64)

    arr = np.concatenate([acc, gyro], axis=1).astype(np.float32)
    return arr, t, labels, event, accel_unit, gyro_unit


def _segment(t: np.ndarray, labels: np.ndarray | None, fs: float) -> list[tuple[int, int]]:
    n = len(t)
    cut = np.zeros(n, dtype=bool)
    cut[0] = True
    dt = np.diff(t)
    for i in range(1, n):
        if dt[i - 1] > GAP_S:
            cut[i] = True
        elif labels is not None and labels[i] != labels[i - 1]:
            cut[i] = True
    starts = np.where(cut)[0]
    ends = np.append(starts[1:], n)
    min_len = max(16, int(MIN_SEGMENT_S * fs))
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def _device_name(df: pd.DataFrame) -> str:
    for col in df.columns:
        n = _norm_col(col)
        if "devicename" in n or n == "device":
            v = df[col].dropna()
            if len(v):
                s = str(v.iloc[0])
                m = re.search(r"\(([0-9a-f:]{17})\)", s, flags=re.I)
                return f"DEV-{m.group(1).replace(':', '')[-6:]}" if m else s[:24]
    return ""


def _trials_from_frame(
    df: pd.DataFrame,
    cfg: Config,
    *,
    name: str,
    meta: dict | None,
    gravity: bool | None,
) -> list[Trial]:
    arr, t, labels, event, _accel_unit, _gyro_unit = _standardize(df, cfg)
    fs = _estimate_fs(t, float(cfg.sample_rate))

    subject, trial_id, file_label = _parse_filename(Path(name).stem, cfg)
    if meta:
        subject = str(meta.get("subject_id") or meta.get("subject") or subject)
    if not subject or subject == "S00":
        subject = _device_name(df) or "S00"

    use_gravity = cfg.gravity_compensation if gravity is None else gravity
    # 由 tools/build_feature_csvs.py 生成的窗口 CSV 带 LinearAcc=1 标记：
    # 加速度已经去过重力，再按模长自动判断反而会重复减一次。
    if use_gravity and "LinearAcc" in df.columns:
        try:
            if pd.to_numeric(df["LinearAcc"], errors="coerce").fillna(0).astype(int).eq(1).all():
                use_gravity = False
        except Exception:
            pass
    segs = _segment(t, labels, fs)

    trials: list[Trial] = []
    for k, (s, e) in enumerate(segs):
        seg = arr[s:e].astype(np.float32)
        if use_gravity:
            # 有些导出工具（如本次 real(3).zip）已在线性加速度里扣掉重力：
            # 此时模长中位数接近 0（<0.2g），再去一次重力会把常向量 9.8 注入信号，
            # 让所有类别看起来一样，模型完全学不动。按数据内容自动判断。
            acc_norm = np.linalg.norm(seg[:, :3].astype(np.float64), axis=1)
            seg_gravity = np.median(acc_norm) >= 2.0
        else:
            seg_gravity = False
        if seg_gravity:
            lin = remove_gravity(seg[:, :3].astype(np.float64), seg[:, 3:].astype(np.float64), fs)
            seg = np.concatenate([lin, seg[:, 3:]], axis=1).astype(np.float32)
        seg_event = None if event is None else event[s:e]

        lid, label = -1, file_label
        if labels is not None:
            known = labels[s:e][labels[s:e] >= 0]
            if len(known):
                lid = int(known[0])
                label = cfg.gestures[lid].label

        trials.append(
            Trial(
                samples=seg,
                fs=fs,
                label=label,
                subject=subject,
                trial_id=f"{trial_id}#{k}" if len(segs) > 1 else trial_id,
                source=name,
                event=seg_event,
                label_id=lid,
                start_s=float(t[s]),
                gravity_applied=bool(seg_gravity),
            )
        )
    if not trials:
        raise ValueError(f"{Path(name).name} 没有切出有效动作段（最长片段 < {MIN_SEGMENT_S}s）")
    return trials


def load_trials_from_file(path: Path, cfg: Config, meta: dict | None = None, gravity: bool | None = None) -> list[Trial]:
    df = _read_csv(path)
    return _trials_from_frame(df, cfg, name=str(path), meta=meta, gravity=gravity)


def load_trial(path: Path, cfg: Config, meta: dict | None = None, gravity: bool | None = None) -> Trial:
    """单 trial 便捷入口：取最长的一段。"""
    return max(load_trials_from_file(path, cfg, meta=meta, gravity=gravity), key=len)


def parse_csv_text(text: str, cfg: Config, gravity: bool | None = None) -> Trial:
    df = pd.read_csv(io.StringIO(text))
    return max(_trials_from_frame(df, cfg, name="<upload>", meta=None, gravity=gravity), key=len)


def discover_trials(root: str | Path, cfg: Config, gravity: bool | None = None) -> list[Trial]:
    root = Path(root)
    files = [root] if root.is_file() else sorted(root.rglob("*.csv"))
    trials: list[Trial] = []
    seen_digest: dict[str, str] = {}
    for path in files:
        if path.name.lower().startswith(("manifest", "metadata")):
            continue
        # 同一批数据里常有整份复制出来的“重复被试/重复 trial”，内容哈希相同。
        # 不去重会让留一被试（LOPO）评估出现泄漏，指标虚高。
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in seen_digest:
            print(f"[skip] {path.name}: 内容与 {seen_digest[digest]} 完全重复")
            continue
        seen_digest[digest] = path.name
        meta = None
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except Exception:
                meta = None
        try:
            trials.extend(load_trials_from_file(path, cfg, meta=meta, gravity=gravity))
        except Exception as exc:
            print(f"[skip] {path.name}: {exc}")
    if not trials:
        raise FileNotFoundError(f"{root} 下没有可用的 CSV trial")
    unlabeled = sum(1 for t in trials if t.label_id < 0)
    if unlabeled:
        print(f"[warn] {unlabeled}/{len(trials)} 段没有标签（缺 MovementId），训练时会被跳过")
    return trials


def make_windows(
    trials: list[Trial],
    cfg: Config,
    pure_ratio: float = 0.75,
    min_overlap: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y, groups, subjects = [], [], [], []
    W, S = cfg.window_size, cfg.stride

    for trial in trials:
        if trial.label_id >= 0:
            idx = trial.label_id
        else:
            g = cfg.by_label(trial.label) if trial.label else None
            idx = cfg.gestures.index(g) if g is not None else -1
        if idx < 0:
            continue

        arr = trial.samples
        n = len(arr)
        group = f"{trial.subject}/{trial.trial_id}"

        c_start = c_end = -1
        if trial.event is not None:
            contact = np.where(np.isin(trial.event, (1, 2, 3)))[0]
            if len(contact) == 0:
                # 全段没有接触帧（如静止样本），整段都算有效区域
                c_start, c_end = 0, n - 1
            else:
                c_start, c_end = int(contact[0]), int(contact[-1])

        if n < W:
            # 单击/双击这类动作本身只有 0.3–0.9 s，比窗口短。
            # 直接丢掉会让模型几乎看不到点按类；用 0 补到窗口长度并居中，
            # 与真实设备“点按前后静默”的窗口形态一致。
            left = (W - n) // 2
            padded = np.zeros((W, arr.shape[1]), dtype=arr.dtype)
            padded[left : left + n] = arr
            arr = padded
            if trial.event is not None:
                ev = np.zeros(W, dtype=trial.event.dtype)
                ev[left : left + n] = trial.event
                trial = replace(trial, event=ev)
            if c_start >= 0:
                c_start, c_end = c_start + left, c_end + left
            n = W

        if trial.event is not None:
            span = c_end - c_start + 1

        for start in range(0, n - W + 1, S):
            end = start + W
            if trial.event is not None:
                overlap = min(end, c_end + 1) - max(start, c_start)
                # 要求覆盖动作核心段的 min_overlap；但静止类整段都是"核心段"，
                # 上限按窗口长度算，否则永远无法满足
                if overlap < min_overlap * min(span, W):
                    continue
            X.append(arr[start:end])
            y.append(idx)
            groups.append(group)
            subjects.append(trial.subject)

    if not X:
        raise ValueError("没有切出任何窗口：检查 window_size、标签是否正确")
    return (
        np.stack(X).astype(np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(groups),
        np.asarray(subjects),
    )


def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=(0, 1)).astype(np.float32)
    std = X.std(axis=(0, 1)).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def split_by_subject(subjects, test_ratio=0.2, val_ratio=0.2, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(subjects)))
    rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * test_ratio)))
    n_val = max(1, int(round(len(uniq) * val_ratio)))
    test_s, val_s = set(uniq[:n_test]), set(uniq[n_test : n_test + n_val])
    test_mask = np.isin(subjects, list(test_s))
    val_mask = np.isin(subjects, list(val_s))
    return np.where(~(test_mask | val_mask))[0], np.where(val_mask)[0], np.where(test_mask)[0]


def split_random(y, test_ratio=0.2, val_ratio=0.2, seed=0):
    """按类别分层随机划分窗口（数据里没有被试列时用）。

    每个类别内部先打乱再按比例切，保证 train/val/test 的类别分布一致。
    注意：这是窗口级划分，同一段录制里的窗口会被拆到不同集合，指标偏乐观；
    只有在拿不到被试信息时才用它，报告时必须写明。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    tr, va, te = [], [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te = int(round(n * test_ratio))
        n_va = int(round(n * val_ratio))
        te.extend(idx[:n_te].tolist())
        va.extend(idx[n_te : n_te + n_va].tolist())
        tr.extend(idx[n_te + n_va :].tolist())
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


def kfold_random(y, folds=5, seed=0, test_ratio=0.2, val_ratio=0.2):
    """按类别分层的随机 K 折：每折重新做一次 split_random。"""
    out = []
    for k in range(folds):
        tr, va, te = split_random(y, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed + k)
        out.append((tr, va, te))
    return out


def lopo_folds(subjects):
    return [(np.where(subjects != s)[0], np.where(subjects == s)[0]) for s in sorted(set(subjects))]


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ]
    )


def _resample_curve(x: np.ndarray, n: int) -> np.ndarray:
    """把时间轴线性重采样到 n 点（保持通道顺序）。"""
    pos = np.linspace(0, len(x) - 1, n)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    return (x[i0] * (1 - w) + x[i1] * w).astype(np.float32)


def augment_window(x: np.ndarray, rng: np.random.Generator, noise: float = 0.02) -> np.ndarray:
    if x.shape[-1] == 9:
        return x.copy()  # Complete gestures: preserve angle/IMU consistency.
    out = x.copy()
    out += rng.normal(0.0, noise, size=out.shape).astype(np.float32)
    if rng.random() < 0.7:
        out[:, :3] *= rng.uniform(0.9, 1.1)
        out[:, 3:] *= rng.uniform(0.9, 1.1)
    if rng.random() < 0.5:
        axis = rng.normal(size=3)
        R = rotation_matrix(axis, np.deg2rad(rng.uniform(-12.0, 12.0))).astype(np.float32)
        out[:, :3] = out[:, :3] @ R.T
        out[:, 3:] = out[:, 3:] @ R.T
    if rng.random() < 0.5:
        out = np.roll(out, int(rng.integers(-12, 13)), axis=0)
    if rng.random() < 0.5:
        # 时间伸缩 ±12%：不同人的动作快慢差别很大，这是跨人泛化的关键增强
        pos = np.linspace(0, len(out) - 1, len(out)) / rng.uniform(0.88, 1.12)
        pos = np.clip(pos, 0, len(out) - 1)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, len(out) - 1)
        w = (pos - i0)[:, None].astype(np.float32)
        out = (out[i0] * (1 - w) + out[i1] * w).astype(np.float32)
    if rng.random() < 0.7:
        # 动作占空比增强：训练集里的窗口是把一次动作拉伸铺满整窗（特征表的 win_mode=0），
        # 而实时是固定 2 秒窗，动作往往只占其中 1/4~3/4，其余是静止。
        # 这里随机把动作压缩到 r 倍宽、再零填充到原长度，让模型见过实时那种样子。
        r = float(rng.uniform(0.25, 1.0))
        n = max(16, int(round(len(out) * r)))
        y = _resample_curve(out, n)
        padded = np.zeros_like(out)
        start = int(rng.integers(0, len(out) - n + 1))
        padded[start:start + n] = y
        out = padded
    return out.astype(np.float32)


def activity_align(x: np.ndarray, min_span: int = 20, pad: int = 10,
                   max_ratio: float = 0.75) -> np.ndarray:
    """把窗口里“有动作的那一段”拉伸铺满整窗。

    训练集的特征窗口是把一次动作拉伸铺满 400 点；实时是固定 2 秒窗，动作只占其中
    15%~60%。推理前先按活动段对齐，能直接消掉这个分布差异（比只做增强更可控）。
    窗口内几乎没有动作时原样返回，交给“无动作”类去判。
    """
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    if n < 32:
        return x
    acc = np.linalg.norm(x[:, :3], axis=1)
    gyro = np.linalg.norm(x[:, 3:], axis=1)
    e = acc + 0.05 * gyro          # 角速度量级偏大，压一下权重
    peak = float(e.max())
    if peak < 0.6:                 # 整个窗口基本静止
        return x
    thr = max(0.15 * peak, 0.3)
    idx = np.where(e > thr)[0]
    if len(idx) < 8:
        return x
    s = max(0, int(idx[0]) - pad)
    t = min(n, int(idx[-1]) + 1 + pad)
    span = t - s
    if span >= int(n * max_ratio) or span < min_span:   # 已铺满（不再动它）/ 只是噪声尖峰
        return x
    return _resample_curve(x[s:t], n).astype(np.float32)


def to_tensor_input(x: np.ndarray) -> np.ndarray:
    return np.transpose(x, (1, 0))
