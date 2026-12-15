# sliding_window_features.py
"""Sliding-window time-domain features with leakage-safe split and scaling.

Pipeline position: run this last, after spike removal, low-pass filtering,
gravity removal and gyro de-biasing.

Key rules implemented here:
  * windows never cross a blank-line action-group boundary (each group is one
    complete gesture execution, so windows are cut inside a single group),
  * the train/test split is grouped by MovementId (no motion appears twice),
  * normalisation statistics come from the training split only,
  * the sampling rate is estimated per group instead of on concatenated data.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from imu_common import (ACC_COLS, GYRO_COLS, estimate_group_sample_rate,
                        load_groups, print_group_summary)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def extract_window_features(win, prefix):
    """Compute the standard time-domain feature set for a 3-axis window.

    Parameters:
        win: ``(N, 3)`` array holding one window of X/Y/Z samples.
        prefix: Feature name prefix, e.g. 'acc' or 'gyro'.

    Returns:
        Dict of feature name -> float value.

    Example:
        feats = extract_window_features(acc[i:i+30], 'acc')
    """
    f = {}
    for i, ax_name in enumerate(['X', 'Y', 'Z']):
        x = win[:, i]
        f[f'{prefix}_{ax_name}_mean'] = x.mean()
        f[f'{prefix}_{ax_name}_std'] = x.std()
        f[f'{prefix}_{ax_name}_max'] = x.max()
        f[f'{prefix}_{ax_name}_min'] = x.min()
        f[f'{prefix}_{ax_name}_ptp'] = np.ptp(x)
        f[f'{prefix}_{ax_name}_rms'] = np.sqrt(np.mean(x ** 2))
        f[f'{prefix}_{ax_name}_energy'] = np.sum(x ** 2)
        # Zero-crossing rate around the mean value.
        f[f'{prefix}_{ax_name}_zcr'] = np.mean(np.diff(np.sign(x - x.mean())) != 0)
        f[f'{prefix}_{ax_name}_skew'] = stats.skew(x)
        f[f'{prefix}_{ax_name}_kurt'] = stats.kurtosis(x)

    # Whole-window aggregated features across all three axes.
    mag = np.linalg.norm(win, axis=1)
    f[f'{prefix}_mag_mean'] = mag.mean()
    f[f'{prefix}_mag_std'] = mag.std()
    f[f'{prefix}_SMA'] = np.sum(np.abs(win)) / len(win)

    # Inter-axis correlation (3 off-diagonal entries).
    c = np.corrcoef(win.T)
    f[f'{prefix}_corr_XY'] = c[0, 1]
    f[f'{prefix}_corr_XZ'] = c[0, 2]
    f[f'{prefix}_corr_YZ'] = c[1, 2]
    return f


def sliding_window_dataset(groups, win_sec=0.3, overlap=0.5):
    """Cut every action group into overlapping windows and extract features.

    Each blank-line group is one complete gesture execution. Windows are cut
    *inside* a group only, so no window ever mixes two different actions or
    two repetitions of the same action. ``fs`` is estimated per group because
    groups have different durations and BLE delivery rates.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        win_sec: Window length in seconds.
        overlap: Fraction of overlap between consecutive windows.

    Returns:
        ``(X, y)`` feature DataFrame and label Series, plus ``group_ids`` - the
        originating group of each window, so train/test can be split without
        splitting one repetition.

    Example:
        X, y, gid = sliding_window_dataset(load_groups(), 0.3, 0.5)
    """
    rows, labels, origins = [], [], []
    for group_id, mid, recording_id, grp in groups:
        if pd.isna(mid):
            continue
        # Per-group rate: a 0.3 s window at the wrong fs silently changes the
        # effective window length and invalidates every frequency feature.
        fs = estimate_group_sample_rate(grp)
        win_n = max(5, int(win_sec * fs))
        step_n = max(1, int(win_n * (1 - overlap)))

        acc = grp[ACC_COLS].to_numpy(float)
        gyro = grp[GYRO_COLS].to_numpy(float)
        n = len(grp)
        if n < win_n:
            continue
        for s in range(0, n - win_n + 1, step_n):
            feat = {}
            feat.update(extract_window_features(acc[s:s + win_n], 'acc'))
            feat.update(extract_window_features(gyro[s:s + win_n], 'gyro'))
            rows.append(feat)
            labels.append(int(mid))
            origins.append(int(group_id))

    X = pd.DataFrame(rows)
    y = pd.Series(labels, name='MovementId')
    group_ids = pd.Series(origins, name='group_id')
    print(f"共生成 {len(X)} 个窗口样本, 每样本 {X.shape[1]} 维特征")
    print(f"来自 {group_ids.nunique()} 个动作组（组内切窗，不跨组）")
    print(f"类别分布:\n{y.value_counts().sort_index().to_string()}")
    return X, y, group_ids


def check_leakage_safe_split(X, y, test_ratio=0.2, seed=0):
    """Split train/test by MovementId so no motion leaks across the border.

    Parameters:
        X, y: Feature matrix and MovementId labels from the sliding window.
        test_ratio: Fraction of distinct motions reserved for testing.
        seed: RNG seed for reproducibility.

    Returns:
        ``(X_train, X_test, y_train, y_test)``.

    Example:
        Xtr, Xte, ytr, yte = check_leakage_safe_split(X, y)
    """
    rng = np.random.default_rng(seed)
    mids = y.unique()
    rng.shuffle(mids)
    n_test = max(1, int(round(len(mids) * test_ratio)))
    test_mids = set(mids[:n_test])
    test_mask = y.isin(test_mids).to_numpy()
    return X[~test_mask], X[test_mask], y[~test_mask], y[test_mask]


def main():
    """Build features, split safely, normalise on train and save CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId filter; default None uses all data')
    parser.add_argument('--win-sec', type=float, default=0.3)
    parser.add_argument('--overlap', type=float, default=0.5)
    parser.add_argument('--test-ratio', type=float, default=0.2)
    args = parser.parse_args()

    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()
    print(f"动作类别数: {len({mid for _, mid, _, _ in groups})}\n")

    X, y, group_ids = sliding_window_dataset(groups, args.win_sec, args.overlap)
    Xtr, Xte, ytr, yte = check_leakage_safe_split(X, y, args.test_ratio)
    print(f"\n防泄漏划分: 训练 {len(Xtr)} 窗 / 测试 {len(Xte)} 窗")
    print("训练集动作:", sorted(set(ytr)))
    print("测试集动作:", sorted(set(yte)))

    # Normalisation parameters must come from the training split only.
    mu, sigma = Xtr.mean(), Xtr.std() + 1e-12
    Xtr_n = (Xtr - mu) / sigma
    Xte_n = (Xte - mu) / sigma

    tr_out = os.path.join(OUT_DIR, 'features_train.csv')
    te_out = os.path.join(OUT_DIR, 'features_test.csv')
    gid_tr = group_ids.loc[Xtr.index]
    gid_te = group_ids.loc[Xte.index]
    Xtr_n.assign(MovementId=ytr.to_numpy(), group_id=gid_tr.to_numpy()) \
        .to_csv(tr_out, index=False)
    Xte_n.assign(MovementId=yte.to_numpy(), group_id=gid_te.to_numpy()) \
        .to_csv(te_out, index=False)
    print(f"\n特征已保存: {tr_out}\n            {te_out}")
    print("group_id 列可用于按「动作组」而不是按「动作类别」二次划分，"
          "避免同一组的不同窗口同时出现在训练和测试集。")
    print("\n常用特征对比（前 5 个）:")
    print(X.head().iloc[:, :5].to_string())


if __name__ == '__main__':
    main()
