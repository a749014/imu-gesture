"""Strict complete-gesture CSV preprocessing shared by training and prediction."""
import csv
import io
from pathlib import Path

import numpy as np

HEADER = ['ProgramRuntime(s)', 'MovementId', 'AccX(g)', 'AccY(g)', 'AccZ(g)',
          'GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)',
          'AngleX(deg)', 'AngleY(deg)', 'AngleZ(deg)']
CHANNELS = ['ax', 'ay', 'az', 'gx', 'gy', 'gz', 'angle_x', 'angle_y', 'angle_z']
VERSION = 'complete-gesture-relative-angle-v1'


def parse_groups(text, source='<upload>', size=256, strict_labels=True):
    """严格解析十一列整组 CSV。

    参数:
        text: CSV 全文（可带 UTF-8 BOM）。
        source: 写进 trial_id 的来源名，通常是文件名。
        size: 每组重采样后的点数，默认 256。
        strict_labels: 为 True 时要求 MovementId 为 1..9（训练用）；
            为 False 时只要求整数组内标签恒定且是整数，任意取值都接受
            （预测时标签不参与计算，避免用户为了过校验而改数据）。
    返回:
        (X, y, metadata)，X 形状 (组数, size, 9)。
    示例:
        X, y, meta = parse_groups(text, 'test.csv', 256, strict_labels=False)
    """
    lines = iter(enumerate(text.lstrip('\ufeff').splitlines(), 1))
    try:
        _, header = next(lines)
    except StopIteration:
        raise ValueError('Empty CSV')
    if next(csv.reader([header])) != HEADER:
        raise ValueError('CSV header must match the eleven documented columns')
    blocks, current = [], []
    for line_no, line in lines:
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        try:
            row = np.array(next(csv.reader([line])), dtype=np.float64)
            if row.shape != (11,) or not np.isfinite(row).all():
                raise ValueError('expected 11 finite numeric values')
        except ValueError as exc:
            raise ValueError(f'{source}: line {line_no}: {exc}') from exc
        if current and row[0] == 0 and current[-1][0] > 0:
            blocks.append(current)
            current = []
        current.append(row)
    if current:
        blocks.append(current)
    X, y, metadata = [], [], []
    for index, block in enumerate(blocks):
        a = np.stack(block)
        ident = f'{source}#group-{index + 1:05d}'
        t, labels = a[:, 0], a[:, 1]
        if len(a) < 2 or t[0] != 0 or np.any(np.diff(t) < 0) or t[-1] <= 0:
            raise ValueError(f'{ident}: need >=2 rows, start time zero, nondecreasing positive-duration time')
        if not np.all(labels == labels[0]) or labels[0] != int(labels[0]):
            raise ValueError(f'{ident}: MovementId must be constant integer within the group')
        if strict_labels and not 1 <= labels[0] <= 9:
            raise ValueError(f'{ident}: MovementId must be constant integer 1..9')
        values = a[:, 2:].copy()
        values[:, :3] *= 9.80665
        values[:, 3:6] = np.deg2rad(values[:, 3:6])
        angles = np.unwrap(np.deg2rad(values[:, 6:]), axis=0)
        values[:, 6:] = angles - angles[0]
        old, new = np.linspace(0, 1, len(a)), np.linspace(0, 1, size)
        X.append(np.stack([np.interp(new, old, values[:, c]) for c in range(9)], axis=1))
        y.append(int(labels[0]) - 1)
        dt = np.diff(t)
        metadata.append(dict(trial_id=ident, movement_id=int(labels[0]), rows=len(a),
                             duration_s=float(t[-1]), sample_rate_hz=float((len(a)-1)/t[-1]),
                             dt_min=float(dt.min()), dt_median=float(np.median(dt)), dt_max=float(dt.max())))
    if not X:
        raise ValueError('No gesture groups')
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64), metadata


def load_groups(path, size=256):
    path = Path(path)
    return parse_groups(path.read_text(encoding='utf-8-sig'), str(path.resolve()), size)


def split_groups(y, seed=0):
    counts = np.bincount(y, minlength=9)
    if np.any(counts < 3):
        raise ValueError(f'Each class needs >=3 independent groups; counts for MovementId 1..9: {counts.tolist()}')
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for label in range(9):
        ids = rng.permutation(np.flatnonzero(y == label))
        n = max(1, int(round(len(ids)*.2)))
        test.extend(ids[:n]); val.extend(ids[n:2*n]); train.extend(ids[2*n:])
    return tuple(np.asarray(s, dtype=np.int64) for s in (train, val, test))
