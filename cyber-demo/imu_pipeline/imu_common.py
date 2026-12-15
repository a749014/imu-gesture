# imu_common.py
"""Shared IMU data-loading helpers used by every check/processing script.

The real CSV in this workspace has these columns:
    Timestamp, ProgramRuntime(s), MovementId, DeviceName, MacAddress,
    AccX(g), AccY(g), AccZ(g), GyroX(deg/s), GyroY(deg/s), GyroZ(deg/s),
    AngleX(deg), AngleY(deg), AngleZ(deg)
`Timestamp` is an absolute datetime string, so we prefer `ProgramRuntime(s)`
when it exists and fall back to parsing `Timestamp` otherwise.

GROUP STRUCTURE (critical)
--------------------------
The file is split into blocks by *fully blank lines*, and every block is one
complete gesture execution (one action):

    header
    row row row ...        <- group 1  (one MovementId, e.g. 1)
    <blank line>
    row row row ...        <- group 2  (one MovementId, e.g. 2)
    <blank line>
    ...

Measured facts for ``data_1.csv``:
    * 1473 groups, each containing exactly ONE MovementId (no mixed groups),
    * group length 32..976 rows (median 384),
    * ``ProgramRuntime(s)`` restarts 4 times (5 recordings), and every restart
      lands exactly on a group boundary - a recording never cuts a group.

Therefore a "segment" must be a blank-line group, NOT a contiguous run of the
same MovementId: id 1 appears in 160 different groups spread over the whole
file. Concatenating them (the old behaviour) stitches different gesture
repetitions into one fake signal and corrupts every frequency/statistical
result. All analysis here is done group-by-group and then aggregated.
"""
import csv
import os

import matplotlib
import numpy as np
import pandas as pd

# Canonical column names used throughout the pipeline.
COLS = ['timestamp', 'ProgramRuntime(s)', 'MovementId', 'DeviceName',
        'MacAddress', 'AccX(g)', 'AccY(g)', 'AccZ(g)',
        'GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)',
        'AngleX(deg)', 'AngleY(deg)', 'AngleZ(deg)']

ACC_COLS = ['AccX(g)', 'AccY(g)', 'AccZ(g)']
GYRO_COLS = ['GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)']
ANGLE_COLS = ['AngleX(deg)', 'AngleY(deg)', 'AngleZ(deg)']
ALL_COLS = ACC_COLS + GYRO_COLS + ANGLE_COLS

DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_1.csv')

# Minimum rows for a group to be usable by filtering / frequency analysis.
MIN_GROUP_ROWS = 20


def setup_matplotlib_cjk():
    """Configure matplotlib to fall back to a CJK font for Chinese labels.

    Returns:
        True when a usable CJK font was found, False otherwise.

    Example:
        from imu_common import setup_matplotlib_cjk
        setup_matplotlib_cjk()
    """
    from matplotlib import font_manager

    candidates = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei',
                  'WenQuanYi Micro Hei', 'Source Han Sans SC', 'SimHei',
                  'Microsoft YaHei', 'Droid Sans Fallback']
    available = {f.name for f in font_manager.fontManager.ttflist}
    found = [name for name in candidates if name in available]
    if found:
        matplotlib.rcParams['font.sans-serif'] = found + ['DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    return bool(found)


def _to_seconds(df):
    """Convert the best available time column into a 0-based second axis.

    Parameters:
        df: Raw DataFrame from ``read_csv`` (column names already stripped).

    Returns:
        A float numpy array of elapsed seconds, one value per row.

    Example:
        t = _to_seconds(df); assert t[0] == 0.0
    """
    # ProgramRuntime(s) is monotonic elapsed seconds - the easiest source.
    if 'ProgramRuntime(s)' in df.columns:
        t = pd.to_numeric(df['ProgramRuntime(s)'], errors='coerce').to_numpy(float)
        t = t - t[0]
        return t

    # Fall back to the first column (timestamp / absolute or epoch time).
    raw = df.iloc[:, 0]
    if raw.dtype == object:
        parsed = pd.to_datetime(raw, errors='coerce')
        if parsed.notna().all():
            return (parsed - parsed.iloc[0]).dt.total_seconds().to_numpy(float)
        t = pd.to_numeric(raw, errors='coerce').to_numpy(float)
    else:
        t = raw.to_numpy(float)

    span = np.nanmax(t) - np.nanmin(t)
    if span > 1e10:        # millisecond epoch
        t = (t - t[0]) / 1000.0
    elif span > 1e7:       # second epoch
        t = t - t[0]
    return t - t[0]


def read_raw_groups(path=None):
    """Split the sensor CSV into blank-line separated action groups.

    Uses ``csv.reader`` directly (as ``separate.py`` already does) so the blank
    separator lines survive parsing; ``pandas.read_csv`` would silently drop
    them and merge every action into one table.

    Parameters:
        path: Path to the CSV file. Defaults to ``DEFAULT_PATH``.

    Returns:
        A list of ``(group_id, list_of_rows)`` where ``group_id`` is the
        1-based order of the group inside the file and ``rows`` are the raw
        string cells of that group (header excluded).

    Example:
        groups = read_raw_groups()
        print(len(groups), groups[0][0], len(groups[0][1]))   # 1473 1 656
    """
    path = path or DEFAULT_PATH
    groups = []
    current = []
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.reader(handle)
        header = next(reader)
        width = len(header)
        for row in reader:
            # A separator line is empty, or consists only of empty cells.
            if not any(cell.strip() for cell in row):
                if current:
                    groups.append(current)
                    current = []
                continue
            if len(row) < width:                 # pad truncated trailing commas
                row = row + [''] * (width - len(row))
            current.append(row[:width])
    if current:
        groups.append(current)
    return [(i + 1, rows) for i, rows in enumerate(groups)]


def _groups_to_frame(groups, path=None):
    """Convert raw blank-line groups into one tidy DataFrame.

    Adds the bookkeeping columns used everywhere else in the pipeline:

    * ``group_id``     - blank-line group index inside the file (1..N),
    * ``MovementId``   - action label (numeric),
    * ``recording_id`` - which recording a group came from (1..5); a new
      recording starts wherever ``ProgramRuntime(s)`` jumps backwards,
    * ``t_sec``        - group-local elapsed time starting at 0 for each group.

    Parameters:
        groups: Output of :func:`read_raw_groups`.
        path: Source path, only used for the header/column names.

    Returns:
        DataFrame with all rows of all groups, sorted in file order.

    Example:
        df = _groups_to_frame(read_raw_groups())
        df.groupby('group_id').size().head()
    """
    path = path or DEFAULT_PATH
    header = pd.read_csv(path, nrows=0).columns.str.strip().tolist()

    frames = []
    for group_id, rows in groups:
        frame = pd.DataFrame(rows, columns=header)
        frame['group_id'] = group_id
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=header)

    df = pd.concat(frames, ignore_index=True)

    # Numeric conversion of sensor channels (bad cells become NaN and drop).
    numeric = [c for c in ALL_COLS if c in df.columns]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'MovementId' in df.columns:
        df['MovementId'] = pd.to_numeric(df['MovementId'], errors='coerce')
    df = df.dropna(subset=numeric).reset_index(drop=True)

    # Each group gets its own 0-based clock: groups are independent actions.
    if 'ProgramRuntime(s)' in df.columns:
        raw_t = pd.to_numeric(df['ProgramRuntime(s)'], errors='coerce') \
            .to_numpy(float)
    else:
        # Derived files (acc_linear.csv, gyro_debiased.csv) carry no clock;
        # fall back to the sample index so the column still exists.
        raw_t = np.arange(len(df), dtype=float)
    t = raw_t.copy()
    for _, idx in df.groupby('group_id', sort=True).indices.items():
        first = int(np.min(idx))
        last = int(np.max(idx)) + 1
        t[first:last] = raw_t[first:last] - raw_t[first]
    df['t_sec'] = t

    # A recording starts at the first group and after every runtime reset.
    # Resets always land on a group boundary (verified on data_1.csv), so we
    # label whole groups rather than splitting any group.
    first_t = pd.Series(
        [np.asarray(g.iloc[0].get('ProgramRuntime(s)')
                    if 'ProgramRuntime(s)' in g.columns else 0.0,
                    dtype=float)
         for _, g in df.groupby('group_id', sort=True)],
        index=sorted(df['group_id'].unique()), dtype=float)
    new_recording = (first_t.diff().fillna(0.0) < 0).to_numpy()
    recording_of_group = pd.Series(np.cumsum(new_recording) + 1,
                                   index=first_t.index)
    df['recording_id'] = df['group_id'].map(recording_of_group).astype(int)
    return df


def load_groups(path=None, group=None, min_rows=MIN_GROUP_ROWS):
    """Load the CSV and return the requested action groups as DataFrames.

    Parameters:
        path: Path to the CSV. Defaults to ``data_1.csv`` next to this folder.
        group: ``None`` keeps every group; an ``int``/``str`` keeps only the
            groups whose ``MovementId`` equals it; a sequence of ids keeps all
            of those. A group is never split across actions.
        min_rows: Groups shorter than this are dropped (too short for any
            frequency or statistical analysis).

    Returns:
        List of ``(group_id, MovementId, recording_id, sub_df)`` tuples in file
        order, each ``sub_df`` having a reset index and a group-local
        ``t_sec``.

    Example:
        groups = load_groups(group=1)
        print(len(groups))                      # 160 repetitions of action 1
        gid, mid, rid, g = groups[0]
    """
    raw = read_raw_groups(path)
    df = _groups_to_frame(raw, path)

    if group is not None:
        wanted = {int(group)} if isinstance(group, (int, np.integer)) \
            else {int(g) for g in group}
        df = df[df['MovementId'].isin(wanted)]
    df = df.dropna(subset=['MovementId'])

    out = []
    for group_id, sub in df.groupby('group_id', sort=True):
        if len(sub) < min_rows:
            continue
        sub = sub.reset_index(drop=True)
        out.append((int(group_id),
                    int(sub['MovementId'].iloc[0]),
                    int(sub['recording_id'].iloc[0]),
                    sub))
    return out


def ensure_single_signal(sub):
    """Convert one group into a strictly increasing time base for FFT work.

    Groups arrive over BLE in bursts, so several rows can share a timestamp
    and the stream can stall. ``scipy`` FFT/filter utilities need a monotonic
    axis, so duplicated timestamps get a tiny increasing epsilon and the time
    axis is finally re-based at 0.

    Parameters:
        sub: One group DataFrame produced by :func:`load_groups`.

    Returns:
        Copy of ``sub`` with a strictly increasing ``t_sec`` column.

    Example:
        g = ensure_single_signal(groups[0][3])
    """
    sub = sub.copy()
    t = sub['t_sec'].to_numpy(float)
    # Force strict monotonicity: add 1 microsecond wherever time does not move.
    eps = 1e-6
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + eps
    sub['t_sec'] = t - t[0]
    return sub


def estimate_group_sample_rate(sub, nominal=200.0):
    """Estimate the device rate for a single group.

    Parameters:
        sub: One group DataFrame.
        nominal: Candidate device rate used as the fallback.

    Returns:
        Sampling rate in Hz for that group.

    Example:
        fs = estimate_group_sample_rate(groups[0][3])
    """
    return estimate_sample_rate(sub['t_sec'].to_numpy(), nominal)


def aggregate_groups(groups, value_fn, columns=None):
    """Run a per-group computation and return the per-group rows to aggregate.

    Each group is analysed independently (so a boundary transient of one
    action can never leak into another) and the caller aggregates the result
    across repetitions, e.g. with ``.mean()``.

    Parameters:
        groups: Output of :func:`load_groups`.
        value_fn: ``value_fn(sub_df) -> dict`` or ``-> pandas.Series`` of
            scalar metrics for one group.
        columns: Expected metric names, used to build a stable column order.

    Returns:
        DataFrame indexed by ``group_id`` with ``MovementId`` and
        ``recording_id`` columns followed by the metrics.

    Example:
        stats = aggregate_groups(groups, lambda g: {'mean': g['AccX(g)'].mean()})
        stats.groupby('MovementId')['mean'].mean()
    """
    rows = []
    for group_id, mid, rid, sub in groups:
        values = value_fn(sub)
        if values is None:
            continue
        values = dict(values) if not isinstance(values, dict) else values
        rows.append({'group_id': group_id, 'MovementId': mid,
                     'recording_id': rid, **values})
    if not rows:
        return pd.DataFrame(columns=['group_id', 'MovementId', 'recording_id'])
    out = pd.DataFrame(rows).set_index('group_id')
    if columns:
        keep = ['MovementId', 'recording_id'] + \
               [c for c in columns if c in out.columns]
        out = out[keep]
    return out


def print_group_summary(groups):
    """Print how many repetitions each MovementId has and their lengths.

    Parameters:
        groups: Output of :func:`load_groups`.

    Returns:
        None. Results are printed.

    Example:
        print_group_summary(load_groups())
    """
    if not groups:
        print("没有可用的数据组。")
        return
    ids = sorted({mid for _, mid, _, _ in groups})
    print(f"共 {len(groups)} 个动作组（空行分隔）")
    print(f"{'MovementId':>12}{'组数':>8}{'总行数':>10}{'最短':>8}"
          f"{'中位':>8}{'最长':>8}")
    print("-" * 56)
    for mid in ids:
        lengths = [len(sub) for _, m, _, sub in groups if m == mid]
        print(f"{mid:>12}{len(lengths):>8}{sum(lengths):>10}"
              f"{min(lengths):>8}{int(np.median(lengths)):>8}{max(lengths):>8}")
    total = sum(len(sub) for _, _, _, sub in groups)
    print("-" * 56)
    print(f"{'合计':>12}{len(groups):>8}{total:>10}")


def estimate_sample_rate(t, nominal=200.0):
    """Estimate the device output rate from a BLE-batched timestamp stream.

    This dataset is delivered over Bluetooth and the timestamps are
    ``ProgramRuntime`` values written when a batch arrives. A batch can only
    ever carry ``nominal`` samples per wall-clock second (never more), so the
    maximum number of rows that fall into any 1-second wall-clock bucket is a
    robust lower bound on the true rate. Typical rows-per-second peaks are
    exactly 200 here, which is the WitMotion default.

    Using ``1 / median(dt)`` instead would return a nonsense ~22 kHz, because
    the median interval is a 0.04 ms intra-batch artefact.

    Parameters:
        t: Elapsed-time array in seconds (one run only).
        nominal: Candidate device rate; used as the fallback.

    Returns:
        Estimated sampling rate in Hz.

    Example:
        fs = estimate_sample_rate(df['t_sec'].to_numpy())   # 200.0
    """
    t = np.asarray(t, float)
    if len(t) < 20:
        return float(nominal)

    # Rows per aligned 1-second wall-clock bucket.
    buckets = np.floor(t).astype(np.int64)
    _, counts = np.unique(buckets, return_counts=True)
    if len(counts) < 3:
        return float(nominal)

    # Ignore the first/last partial bucket, which is only partly filled.
    peak = float(np.percentile(counts[1:-1] if len(counts) > 3 else counts, 95))
    if peak <= 0:
        return float(nominal)

    # Snap to the nearest typical device rate when it is close (<= 8%).
    for candidate in (100, 125, 200, 250, 400, 500, 1000):
        if abs(peak - candidate) / candidate < 0.08:
            return float(candidate)
    return round(peak, 1)


def segments(groups):
    """Yield ``(MovementId, sub_df)`` once per blank-line action group.

    Kept as the single iteration entry point for feature extraction. It never
    merges two groups, so an overlapping window can never straddle two
    different gesture executions or two repetitions of the same gesture.

    Parameters:
        groups: Output of :func:`load_groups` (a list of 4-tuples).

    Returns:
        Iterator of ``(movement_id, sub_df)`` with a reset index.

    Example:
        for mid, seg in segments(load_groups()):
            print(mid, len(seg))
    """
    for group_id, mid, recording_id, sub in groups:
        yield mid, sub


def segments_raw(df):
    """Yield ``(MovementId, sub_df)`` per group when only a DataFrame exists.

    Parameters:
        df: DataFrame produced by :func:`_groups_to_frame`, i.e. one that
            still has the ``group_id`` column.

    Returns:
        Iterator of ``(movement_id, sub_df)`` in file order.

    Example:
        for mid, seg in segments_raw(_groups_to_frame(read_raw_groups())):
            print(mid, len(seg))
    """
    if 'group_id' not in df.columns:
        raise ValueError("segments_raw 需要带 group_id 列的 DataFrame；"
                         "请使用 load_groups() 读取数据。")
    for _, sub in df.groupby('group_id', sort=True):
        sub = sub.reset_index(drop=True)
        yield sub['MovementId'].iloc[0], sub
