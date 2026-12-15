#!/usr/bin/env python3
"""BLE 丢包率 / 到达抖动分析器（WitMotion IMU CSV 日志）。

这个脚本回答两个问题：
    1. 这份 CSV 到底丢了多少包（丢包率是多少）？
    2. 丢包是「零散丢包」（每次只掉 1 包）还是「连续丢包」（连着掉 ≥2 包）？

为什么不能直接数时间间隔
------------------------
``Timestamp`` 是手机/电脑在 **BLUETOOTH 批量到达** 的时刻打的时间戳，而不是
传感器采集该样本的时刻。在 ``data_1.csv`` 中：

    * 日志按「批」写入，每批固定 8 个样本（约 95% 的批恰好 8 行），
    * 相邻批的到达间隔呈 30 ms / 60 ms / 90 ms 三峰分布，
    * 但 60 ms 间隔处的信号跳变与「相邻样本」的跳变完全一样。

也就是说：60 ms 只是「这一批晚了一个连接周期才被收到」，数据本身一个都没少。
如果单纯用 ``gap // 30ms`` 去推，会得到 ~26% 的假丢包率。

因此本脚本对每个可疑间隔做 **信号连续性校验**：
若真的有 8 个样本缺失，跨间隙的跳变幅度应当接近「9 步跳变」的分布；
若跳变仍落在「1 步跳变」的分布内，则判定为传输抖动（jitter），不计入丢包。

判定流程
--------
1. 用空行把文件切成动作组（与 ``imu_common.read_raw_groups`` 的约定一致），
   组与组之间的停顿是人为静默，一律不计入丢包。
2. 组内把「同一毫秒的行」合并成一个到达事件（BLE 批），
   再把间隔 < 0.4 个节拍的碎片合并（日志偶尔把一批拆到两个毫秒里）。
3. 估计到达节拍 ``tick``（间隔主峰，约 30 ms）。
4. ``k = round(gap / tick)``，``k >= 2`` 即为「表观丢包事件」，缺 ``k-1`` 包。
5. 对每一类 ``k`` 统计跨间隙跳变 ``J`` 与单步跳变中位数 ``med1`` 的比值，
   并与「缺 m 个样本时的 m 步跳变」参考值比较，给出该类事件的最终判定。
6. 用标称采样率（默认 200 Hz，WitMotion 默认值）与实测速率比对，
   给出与间隔无关的独立丢包率校验。

用法
----
    python packet_loss_analysis.py data_1.csv
    python packet_loss_analysis.py data_1.csv --nominal-rate 100 --no-plot
    python packet_loss_analysis.py data_1.csv --tick 30.14 --out-dir report

输出
----
    * 控制台报告（中文）
    * ``packet_loss_events.csv``  每个可疑间隔一行，含判定结果
    * ``packet_loss_timeline.png`` 间隔直方图 / 跳变校验 / 时间分布（可关）
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# 每批样本数少于这个值的组不参与统计（丢弃解析残片）。
MIN_GROUP_ROWS = 10
# 小于这个比例的「节拍」间隙视为同一批被拆开，需要合并。
FRAG_RATIO = 0.4
# 跨间隙跳变 <= JITTER_LIMIT × 单步跳变中位数 时，单个事件按抖动处理。
JITTER_LIMIT = 4.0
# 连续丢包达到这个包数才算「断流」（约 10 × 30 ms = 300 ms）。
OUTAGE_PACKETS = 10
# 默认参与连续性校验的通道。
JUMP_CHANNELS = ('GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)')


# --------------------------------------------------------------------------
# 读取与分组
# --------------------------------------------------------------------------
def _fallback_groups(path):
    """在没有 ``imu_common`` 时用 csv 模块按空行切组。

    Parameters:
        path: CSV 文件路径。

    Returns:
        ``[(group_id, rows)]``，``rows`` 为去掉表头的字符串行列表。

    Example:
        groups = _fallback_groups('data_1.csv'); len(groups)   # 1473
    """
    groups, current = [], []
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if not any(cell.strip() for cell in row):
                if current:
                    groups.append(current)
                    current = []
                continue
            current.append(row)
    if current:
        groups.append(current)
    return [(i + 1, rows) for i, rows in enumerate(groups)]


def load_groups(path):
    """读取 CSV 并按空行切分成动作组 DataFrame。

    Parameters:
        path: CSV 文件路径。

    Returns:
        ``(groups, header)``：``groups`` 是 ``[(group_id, DataFrame)]``，
        只保留行数 >= ``MIN_GROUP_ROWS`` 的组；``header`` 是列名列表。

    Example:
        groups, header = load_groups('data_1.csv')
        print(len(groups), len(groups[0][1]))
    """
    try:                                    # 复用项目里的解析约定
        from imu_common import read_raw_groups
        raw = read_raw_groups(path)
    except Exception:                       # noqa: BLE001 - 独立运行时的兜底
        raw = _fallback_groups(path)

    header = pd.read_csv(path, nrows=0).columns.str.strip().tolist()
    groups = []
    for group_id, rows in raw:
        if len(rows) < MIN_GROUP_ROWS:
            continue
        width = len(header)
        padded = [row[:width] + [''] * (width - len(row)) for row in rows]
        frame = pd.DataFrame(padded, columns=header)
        for col in JUMP_CHANNELS:
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors='coerce')
        groups.append((group_id, frame))
    return groups, header


def _time_ns(frame):
    """把 ``Timestamp`` 列转换成 int64 纳秒时间轴。

    Parameters:
        frame: 单个动作组的 DataFrame。

    Returns:
        单调不减的 int64 纳秒数组（同一毫秒的多行取值相同）。

    Example:
        ns = _time_ns(groups[0][1]); ns[0]
    """
    parsed = pd.to_datetime(frame['Timestamp'], errors='coerce')
    if parsed.isna().any():
        raise ValueError('Timestamp 列存在无法解析的时间值')
    return parsed.values.astype('datetime64[ns]').astype(np.int64)


def _movement_id(frame):
    """取组内的 MovementId（每组只含一个动作标签）。"""
    if 'MovementId' not in frame.columns:
        return -1
    try:
        return int(float(frame['MovementId'].iloc[0]))
    except (TypeError, ValueError):
        return -1


# --------------------------------------------------------------------------
# 到达事件（BLE 批）
# --------------------------------------------------------------------------
def collapsed_arrivals(ns, frag_ms):
    """把一个组的样本折叠成 BLE 到达事件。

    同一毫秒内的连续行属于同一批；间隔小于 ``frag_ms`` 的相邻批也合并
    （日志偶尔把一批拆到两个毫秒里，这会制造 1~7 个样本的「碎包」）。

    Parameters:
        ns: 该组的 int64 纳秒时间戳数组。
        frag_ms: 碎片合并阈值（毫秒）。

    Returns:
        ``(times, sizes, last_row)``：批起始时间（ns）、每批样本数、
        每批最后一个样本的行号。

    Example:
        times, sizes, last_row = collapsed_arrivals(ns, 12.0)
        int(np.median(sizes))          # 8
    """
    chg = np.r_[True, np.diff(ns) != 0]
    starts = ns[chg]
    sizes = np.bincount(np.cumsum(chg))[1:].astype(int)
    if len(starts) < 2:
        return starts, sizes, np.array([len(ns) - 1])

    join = np.r_[False, np.diff(starts) / 1e6 < frag_ms]
    group = np.cumsum(~join) - 1
    merged_sizes = np.bincount(group, weights=sizes).astype(int)
    merged_times = starts[~join]
    last_row = np.cumsum(merged_sizes) - 1
    return merged_times, merged_sizes, last_row


def estimate_tick(gaps_ms, fallback=30.0):
    """估计相邻批的「到达节拍」（间隔主峰）。

    Parameters:
        gaps_ms: 所有组内的到达间隔（毫秒）。
        fallback: 样本不足时的返回值。

    Returns:
        节拍（毫秒）。

    Example:
        estimate_tick(np.array([30.0, 31.0, 60.0]))   # ≈ 30.5
    """
    gaps = gaps_ms[gaps_ms > 0]
    if len(gaps) < 20:
        return float(fallback)
    base = float(np.median(gaps[gaps <= np.percentile(gaps, 60)]))
    if base <= 0:
        return float(fallback)
    for _ in range(6):
        near = gaps[(gaps > 0.5 * base) & (gaps < 1.6 * base)]
        if len(near) < 5:
            break
        new = float(np.median(near))
        if abs(new - base) < 5e-3:
            break
        base = new
    return base


# --------------------------------------------------------------------------
# 单组统计
# --------------------------------------------------------------------------
@dataclass
class GroupStats:
    """一个动作组的到达结构、跳变分布与多步跳变参考值缓存。"""

    gid: int
    movement: int
    t0_ns: int
    rows: int
    span_s: float
    times_ns: np.ndarray
    sizes: np.ndarray
    last_row: np.ndarray
    gaps_ms: np.ndarray
    jumps: np.ndarray
    med1: float
    q99: float
    q999: float
    _ref_cache: dict = field(default_factory=dict)
    _jump_matrix: np.ndarray = field(default=None, repr=False)
    _sorted_jumps: np.ndarray = field(default=None, repr=False)

    def percentile(self, jump):
        """返回 ``jump`` 在本组单步跳变分布中的百分位。

        判定「跨间隙跳变是否只是普通的一步」时，用组内分布做归一化，
        这样不同动作幅度（静置 / 快速挥动）不会互相干扰。

        Parameters:
            jump: 跨间隙跳变幅度（与 ``jumps`` 同量纲）。

        Returns:
            0~1 的百分位；分布为空时返回 ``nan``。

        Example:
            stats.percentile(3.8)      # 约 0.5 表示就是一个普通步长
        """
        if self._sorted_jumps is None or len(self._sorted_jumps) == 0:
            return float('nan')
        idx = np.searchsorted(self._sorted_jumps, jump, side='right')
        return float(idx) / len(self._sorted_jumps)

    def ref_ratio(self, m):
        """返回 ``m`` 步跳变中位数 / 单步跳变中位数（1 表示与单步同量级）。

        Parameters:
            m: 步数（1 表示相邻样本），必须 >= 1。

        Returns:
            参考比值；样本不足时返回 ``nan``。

        Example:
            stats.ref_ratio(9)        # ≈ 5.6 表示 9 步跳变约为单步的 5.6 倍
        """
        m = int(max(1, m))
        if m == 1:
            return 1.0
        if m in self._ref_cache:
            return self._ref_cache[m]
        if self.med1 <= 0 or self.rows <= m + 2:
            value = np.nan
        else:
            step = np.linalg.norm(self._jump_matrix[m:] -
                                  self._jump_matrix[:-m], axis=1)
            value = float(np.median(step) / self.med1)
        self._ref_cache[m] = value
        return value

    def attach_matrix(self, matrix):
        """绑定传感器矩阵，用于计算多步跳变参考值。"""
        self._jump_matrix = matrix


def build_group_stats(group_id, frame, tick, frag_ms):
    """构建一个组的 ``GroupStats``；样本太少时返回 None。

    Parameters:
        group_id: 组序号。
        frame: 该组 DataFrame（含 Timestamp 与陀螺通道）。
        tick: 到达节拍（毫秒），用于碎片合并阈值与倍数取整。
        frag_ms: 碎片合并阈值（毫秒）。

    Returns:
        ``GroupStats`` 或 ``None``。

    Example:
        stats = build_group_stats(1, frame, 30.1, 12.0)
    """
    ns = _time_ns(frame)
    if len(ns) < MIN_GROUP_ROWS:
        return None
    times, sizes, last_row = collapsed_arrivals(ns, frag_ms)
    if len(times) < 3:
        return None

    cols = [c for c in JUMP_CHANNELS if c in frame.columns]
    if not cols:
        raise ValueError('缺少陀螺通道，无法做连续性校验')
    matrix = frame[cols].to_numpy(float)
    jumps = np.linalg.norm(np.diff(matrix, axis=0), axis=1)
    jumps = np.nan_to_num(jumps)

    span_s = (ns[-1] - ns[0]) / 1e9
    stats = GroupStats(
        gid=int(group_id), movement=_movement_id(frame), t0_ns=int(ns[0]),
        rows=int(len(ns)), span_s=float(span_s), times_ns=times, sizes=sizes,
        last_row=last_row, gaps_ms=np.diff(times) / 1e6, jumps=jumps,
        med1=float(np.median(jumps)) if len(jumps) else 0.0,
        q99=float(np.percentile(jumps, 99)) if len(jumps) else 0.0,
        q999=float(np.percentile(jumps, 99.9)) if len(jumps) else 0.0)
    stats.attach_matrix(matrix)
    stats._sorted_jumps = np.sort(jumps)
    return stats


# --------------------------------------------------------------------------
# 分析主流程
# --------------------------------------------------------------------------
def analyze(path, nominal_rate=200.0, tick_override=None, frag_ratio=FRAG_RATIO):
    """执行完整分析并返回结果字典。

    Parameters:
        path: CSV 路径。
        nominal_rate: 设备标称采样率（Hz），用于独立校验丢包率。
        tick_override: 手动指定到达节拍（毫秒）；None 表示自动估计。
        frag_ratio: 碎片合并阈值相对节拍的比例。

    Returns:
        结果字典，含 ``groups``、``events``(DataFrame)、``tick``、各项比率等。

    Example:
        res = analyze('data_1.csv')
        print(res['verified_loss_rate'])
    """
    groups, _ = load_groups(path)

    # 第一遍：用粗略节拍合并碎片并估计真实节拍。
    rough = tick_override or 30.0
    gaps = []
    for _, frame in groups:
        ns = _time_ns(frame)
        times, _, _ = collapsed_arrivals(ns, frag_ratio * rough)
        if len(times) > 1:
            gaps.append(np.diff(times) / 1e6)
    tick = float(tick_override) if tick_override else estimate_tick(
        np.concatenate(gaps) if gaps else np.array([]))

    # 第二遍：用最终节拍重建。
    stats_list = []
    for group_id, frame in groups:
        stats = build_group_stats(group_id, frame, tick, frag_ratio * tick)
        if stats is not None:
            stats_list.append(stats)

    rows = sum(s.rows for s in stats_list)
    active_s = sum(s.span_s for s in stats_list)
    sizes_all = np.concatenate([s.sizes for s in stats_list]) if stats_list \
        else np.array([1])
    sample_per_packet = int(np.median(sizes_all))

    events = _collect_events(stats_list, tick, sample_per_packet)
    summary = _summarise(stats_list, events, tick, sample_per_packet,
                         rows, active_s, nominal_rate)
    return summary


def _collect_events(stats_list, tick, sample_per_packet):
    """收集所有 ``k >= 2`` 的表观丢包事件。

    Parameters:
        stats_list: 各动作组的 ``GroupStats``。
        tick: 到达节拍（毫秒）。
        sample_per_packet: 每批样本数（中位数）。

    Returns:
        DataFrame，列含时间、组号、间隔、倍数、缺失包数、跨间隙跳变与比值。

    Example:
        events = _collect_events(stats, 30.1, 8)
    """
    records = []
    for stats in stats_list:
        if stats.med1 <= 0:
            continue
        multiples = np.maximum(1, np.round(stats.gaps_ms / tick)).astype(int)
        for i in np.where(multiples >= 2)[0]:
            row = int(stats.last_row[i])
            if row + 1 >= len(stats.jumps):
                continue
            jump = float(stats.jumps[row])
            missing = int(multiples[i] - 1)
            m = missing * sample_per_packet + 1
            records.append({
                'time': np.datetime64(int(stats.times_ns[i + 1]), 'ns'),
                'group_id': stats.gid,
                'MovementId': stats.movement,
                'gap_ms': float(stats.gaps_ms[i]),
                'multiples': int(multiples[i]),
                'missing_packets': missing,
                'jump': jump,
                'jump_ratio': jump / stats.med1,
                'jump_pct': stats.percentile(jump),
                'ref_ratio': stats.ref_ratio(m),
            })
    return pd.DataFrame.from_records(records)


def _summarise(stats_list, events, tick, sample_per_packet, rows, active_s,
               nominal_rate):
    """把事件表聚合成分档结论（抖动 / 疑似 / 真实丢包）。

    Parameters:
        stats_list: 各动作组的 ``GroupStats``。
        events: ``_collect_events`` 的输出。
        tick: 到达节拍（毫秒）。
        sample_per_packet: 每批样本数。
        rows: 总样本行数。
        active_s: 组内累计时长（秒）。
        nominal_rate: 标称采样率（Hz）。

    Returns:
        结果字典。

    Example:
        summary = _summarise(stats, events, 30.1, 8, 576520, 2835.4, 200.0)
    """
    classes = []
    if events.empty:
        events['verdict'] = pd.Series(dtype=object)
        events['note'] = pd.Series(dtype=object)
    else:
        verdict_of, note_of = {}, {}
        for k, part in events.groupby('multiples', sort=True):
            pct = part['jump_pct'].to_numpy(float)
            pct = pct[np.isfinite(pct)]
            median_p = float(np.median(pct)) if len(pct) else float('nan')
            frac95 = float(np.mean(pct > 0.95)) if len(pct) else float('nan')
            med_ratio = float(part['jump_ratio'].median())
            ref = float(np.nanmedian(part['ref_ratio']))

            # 纯抖动时，跨间隙跳变就是普通的一步，其组内百分位近似 U(0,1)：
            # 中位数 ~0.5、超过 95% 分位的比例 ~5%。实际样本若明显偏高，
            # 说明该类间隔里混入了「确实少了样本」的情况。
            if median_p <= 0.65 and frac95 <= 0.15:
                verdict = 'jitter'
                note = '跨间隙跳变就是普通一步（百分位 ~U(0,1)），判为到达抖动'
            elif median_p >= 0.75 or frac95 >= 0.35:
                verdict = 'loss'
                note = '跨间隙跳变明显偏高，判为真实缺样本'
            else:
                verdict = 'suspect'
                note = '跳变分布偏高但不显著，建议人工抽查'

            verdict_of[int(k)] = verdict
            note_of[int(k)] = note
            classes.append({
                'multiples': int(k), 'events': int(len(part)),
                'missing_packets': int(part['missing_packets'].sum()),
                'median_jump_ratio': med_ratio, 'ref_ratio': ref,
                'median_pct': median_p, 'frac_above_p95': frac95,
                'verdict': verdict, 'note': note,
            })

        events['verdict'] = events['multiples'].map(verdict_of).fillna('jitter')
        events['note'] = events['multiples'].map(note_of).fillna('')

    apparent_packets = int(events['missing_packets'].sum()) \
        if not events.empty else 0
    apparent_events = int(len(events))

    loss_events = events[events['verdict'] == 'loss'] if not events.empty \
        else events
    suspect_events = events[events['verdict'] == 'suspect'] \
        if not events.empty else events

    verified_packets = int(loss_events['missing_packets'].sum()) \
        if not loss_events.empty else 0
    suspect_packets = int(suspect_events['missing_packets'].sum()) \
        if not suspect_events.empty else 0

    observed_rate = rows / active_s if active_s > 0 else 0.0
    expected_samples = nominal_rate * active_s + len(stats_list)
    rate_loss = max(0.0, 1.0 - rows / expected_samples) \
        if expected_samples > 0 else 0.0

    # 组间停顿（空行分隔的动作之间的人为静默）：不计入丢包，但报告出来。
    pauses = []
    ordered = sorted(stats_list, key=lambda s: s.t0_ns)
    for prev, nxt in zip(ordered, ordered[1:]):
        pause = (nxt.t0_ns - (prev.t0_ns + prev.span_s * 1e9)) / 1e9
        if pause > 0:
            pauses.append(pause)
    pauses = np.asarray(pauses)

    return {
        'path': None,
        'groups': len(stats_list),
        'rows': int(rows),
        'active_s': float(active_s),
        'pause_count': int(len(pauses)),
        'pause_total_s': float(pauses.sum()),
        'pause_median_s': float(np.median(pauses)) if len(pauses) else 0.0,
        'tick_ms': float(tick),
        'sample_per_packet': int(sample_per_packet),
        'observed_rate': float(observed_rate),
        'nominal_rate': float(nominal_rate),
        'rate_loss': float(rate_loss),
        'gaps_ms': np.concatenate([s.gaps_ms for s in stats_list])
        if stats_list else np.array([]),
        'sizes': np.concatenate([s.sizes for s in stats_list])
        if stats_list else np.array([]),
        'events': events,
        'classes': classes,
        'apparent_events': apparent_events,
        'apparent_packets': apparent_packets,
        'apparent_rate': 0.0,          # 由 report 里按观测包数计算
        'verified_packets': verified_packets,
        'suspect_packets': suspect_packets,
        'stats': stats_list,
    }


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------
def _burst_profile(events, label):
    """统计零散 / 连续丢包分布，返回可打印的文本行列表。

    Parameters:
        events: 事件 DataFrame（需含 ``missing_packets``）。
        label: 小标题，例如「表观」或「校验后」。

    Returns:
        字符串列表。

    Example:
        for line in _burst_profile(events, '表观'): print(line)
    """
    if events.empty:
        return [f'  {label}: 无事件']
    miss = events['missing_packets'].to_numpy()
    isolated = int((miss == 1).sum())
    burst = int((miss >= 2).sum())
    lines = [
        f'  {label}: 事件 {len(miss)} 次，缺失 {int(miss.sum())} 包',
        f'    零散(连续丢 1 包): {isolated} 次 '
        f'({100*isolated/len(miss):.1f}%)',
        f'    连续(连续丢>=2 包): {burst} 次 '
        f'({100*burst/len(miss):.1f}%)，最长连续 {int(miss.max())} 包',
    ]
    for k, v in sorted(pd.Series(miss).value_counts().items()):
        lines.append(f'      连续丢 {k} 包: {v} 次')
    return lines


def print_report(res, path, outage_packets=OUTAGE_PACKETS):
    """把分析结果打印成中文报告。

    Parameters:
        res: ``analyze`` 的返回值。
        path: 输入文件路径（仅用于显示）。
        outage_packets: 连续丢包达到多少包算「断流」。

    Returns:
        None。结果直接打印。

    Example:
        print_report(analyze('data_1.csv'), 'data_1.csv')
    """
    gaps = res['gaps_ms']
    tick = res['tick_ms']
    sizes = res['sizes']
    events = res['events']

    print('=' * 68)
    print('BLE 丢包 / 到达抖动分析')
    print('=' * 68)
    print(f'文件            : {path}')
    print(f'样本行数        : {res["rows"]:,}')
    print(f'分组方式        : 整行空行分段（组间停顿不算丢包）')
    print(f'动作组          : {res["groups"]:,} 段')
    print(f'组内有效时长    : {res["active_s"]:.1f} s')
    print(f'组间停顿        : {res["pause_count"]:,} 段，共 '
          f'{res["pause_total_s"]:.1f} s（中位 {res["pause_median_s"]:.2f} s，'
          f'已剔除）')
    print(f'每批样本数      : 中位 {res["sample_per_packet"]}  '
          f'(每批 8 个的占比 {100*np.mean(sizes == res["sample_per_packet"]):.1f}%)')
    print(f'到达节拍        : {tick:.2f} ms'
          f'（{1e3/tick:.1f} 批/秒）')
    print(f'实测采样率      : {res["observed_rate"]:.1f} Hz   '
          f'标称 {res["nominal_rate"]:.1f} Hz')

    print('-' * 68)
    print('到达间隔分布（组内）')
    edges = [0, 0.6 * tick, 1.5 * tick, 2.5 * tick, 3.5 * tick, 1e9]
    names = [f'<{0.6*tick:.0f} ms(碎片)', f'~{tick:.0f} ms',
             f'~{2*tick:.0f} ms', f'~{3*tick:.0f} ms', f'>{3.5*tick:.0f} ms']
    for i, name in enumerate(names):
        mask = (gaps >= edges[i]) & (gaps < edges[i + 1])
        print(f'  {name:>16}: {int(mask.sum()):>7,}  '
              f'({100*mask.mean():5.2f}%)')

    print('-' * 68)
    print('按间隔外推的「表观丢包」')
    observed_packets = int(sum(len(s.times_ns) for s in res['stats']))
    expected_packets = observed_packets + res['apparent_packets']
    apparent_rate = res['apparent_packets'] / expected_packets \
        if expected_packets else 0.0
    sample_loss = (res['apparent_packets'] * res['sample_per_packet']) / \
        max(1, expected_packets * res['sample_per_packet'])
    print(f'  可疑间隔 : {res["apparent_events"]:,} 次，'
          f'折算缺失 {res["apparent_packets"]:,} 包')
    print(f'  表观丢包率: {100*apparent_rate:.2f}%（包）  '
          f'≈ {100*sample_loss:.2f}%（样本）')
    for line in _burst_profile(events, '表观分布'):
        print(line)

    print('-' * 68)
    print('信号连续性校验（决定这些间隔是真丢包还是抖动）')
    print(f'  判据: 跨间隙跳变 vs 单步跳变中位数；'
          f'参考值 = 若真缺样本时应有 m 步跳变 / 单步跳变')
    if not res['classes']:
        print('  无可校验事件')
    for row in res['classes']:
        print(f'  间隔 ~{row["multiples"]*tick:.0f} ms ({row["multiples"]} 拍): '
              f'{row["events"]:,} 次, 缺 {row["missing_packets"]:,} 包')
        print(f'      跳变比 {row["median_jump_ratio"]:.2f} '
              f'(应有 {row["ref_ratio"]:.2f})；组内百分位中位 '
              f'{row["median_pct"]:.2f}（纯抖动≈0.50）；'
              f'>95% 分位占比 {100*row["frac_above_p95"]:.1f}%'
              f'（纯抖动≈5%）')
        print(f'      => {row["verdict"]}：{row["note"]}')

    print('-' * 68)
    print('结论')
    verified = res['verified_packets']
    suspect = res['suspect_packets']
    total_expected = observed_packets + res['apparent_packets']
    print(f'  按间隔外推的表观丢包: {100*apparent_rate:.2f}%')
    print(f'  经连续性校验的真实丢包: '
          f'{100*verified/max(1,total_expected):.2f}%'
          f'（{verified:,} 包）'
          + (f'，另有 {suspect:,} 包「疑似」需抽查' if suspect else ''))
    print(f'  采样率一致性校验: 实测 {res["observed_rate"]:.1f} Hz / '
          f'标称 {res["nominal_rate"]:.1f} Hz -> '
          f'缺口 {100*res["rate_loss"]:.2f}%')

    if verified == 0:
        print('  => 未发现真实丢样本：60/90 ms 的间隔是 BLE 批量到达抖动，'
              '数据流在样本级连续。')
        print('  => 不存在零散丢包，也不存在连续丢包。')
        if res['rate_loss'] > 0.01:
            print(f'  ！但采样率一致性校验显示缺口 '
                  f'{100*res["rate_loss"]:.2f}%，说明可能存在少量被抖动掩盖的丢包，'
                  f'请核对 --nominal-rate 是否与设备配置一致。')
    else:
        loss_events = events[events['verdict'] == 'loss']
        burst_ratio = float((loss_events['missing_packets'] >= 2).mean())
        kind = '连续丢包为主' if burst_ratio >= 0.5 else '零散丢包为主'
        print(f'  => 判定：{kind}（连续事件占比 {100*burst_ratio:.1f}%）')
        for line in _burst_profile(loss_events, '真实丢包分布'):
            print(line)
        outages = loss_events[loss_events['missing_packets'] >= outage_packets]
        if not outages.empty:
            print(f'  => 其中 {len(outages)} 次断流（连续丢包 >= '
                  f'{outage_packets} 包）')
    print('-' * 68)
    print('说明')
    print('  * 只有该类间隔的整体跳变显著偏高时才判为丢包；一类间隔里若真丢包'
          '占比低于约 10%，'
          '\n    与抖动无法区分（属于方法的分辨率上限），此时看采样率一致性兜底。')
    print('  * 当「丢包」与「晚到」叠加时，间隔只能给出丢包数的上界'
          '（每个事件 ±1 包）。')
    print('=' * 68)


# --------------------------------------------------------------------------
# 输出文件
# --------------------------------------------------------------------------
def save_events(res, out_path):
    """把事件明细写入 CSV。

    Parameters:
        res: ``analyze`` 的返回值。
        out_path: 输出 CSV 路径。

    Returns:
        None。

    Example:
        save_events(res, 'packet_loss_events.csv')
    """
    events = res['events'].copy()
    if events.empty:
        events = pd.DataFrame(columns=[
            'time', 'group_id', 'MovementId', 'gap_ms', 'multiples',
            'missing_packets', 'jump', 'jump_ratio', 'ref_ratio',
            'verdict', 'note'])
    else:
        events['time'] = pd.to_datetime(events['time']).dt.strftime(
            '%Y-%m-%d %H:%M:%S.%f').str[:-3]
        for col in ('gap_ms', 'jump', 'jump_ratio', 'ref_ratio'):
            events[col] = events[col].round(4)
        events = events.sort_values('time')
    events.to_csv(out_path, index=False, encoding='utf-8-sig')


def plot_summary(res, out_png):
    """画三联图：间隔直方图 / 跳变校验散点 / 事件时间分布。

    Parameters:
        res: ``analyze`` 的返回值。
        out_png: 输出图片路径。

    Returns:
        None。

    Example:
        plot_summary(res, 'packet_loss_timeline.png')
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except Exception as exc:            # noqa: BLE001
        print(f'[跳过绘图] {exc}')
        return

    try:
        from imu_common import setup_matplotlib_cjk
        setup_matplotlib_cjk()
    except Exception:                   # noqa: BLE001 - 无中文字体也能出图
        pass

    tick = res['tick_ms']
    gaps = res['gaps_ms']
    events = res['events']

    fig, axes = plt.subplots(3, 1, figsize=(11, 11), constrained_layout=True)

    ax = axes[0]
    ax.hist(gaps, bins=np.arange(0, 6 * tick, max(tick / 6.0, 0.5)),
            color='#4a7ebb')
    ax.set_yscale('log')
    ax.set_xlabel('相邻 BLE 批到达间隔 (ms)')
    ax.set_ylabel('事件数 (log)')
    ax.set_title(f'到达间隔分布：节拍 {tick:.2f} ms，'
                 f'每批中位 {res["sample_per_packet"]} 个样本')
    for k in range(1, 5):
        ax.axvline(k * tick, color='0.6', ls=':', lw=0.9)

    ax = axes[1]
    if not events.empty:
        counts = events['multiples'].value_counts().sort_index()
        keep = [k for k, n in counts.items() if n >= 3]
        sel = events[events['multiples'].isin(keep)]
        if not keep:
            sel = events
        groups = [part['jump_ratio'].to_numpy()
                  for _, part in sel.groupby('multiples', sort=True)]
        labels = [f'~{int(k)*tick:.0f}ms' for k in sorted(
            sel['multiples'].unique())]
        try:                        # matplotlib >= 3.9
            ax.boxplot(groups, tick_labels=labels, showfliers=False)
        except TypeError:           # matplotlib < 3.9
            ax.boxplot(groups, labels=labels, showfliers=False)
        refs = [float(np.nanmedian(part['ref_ratio']))
                for _, part in sel.groupby('multiples', sort=True)]
        xs = np.arange(1, len(refs) + 1)
        ax.plot(xs, refs, 'rv-', label='若真丢样本应有的跳变比')
        ax.axhline(1.0, color='g', ls='--', lw=1, label='单步跳变 (=1)')
        ax.set_yscale('log')
        ax.set_ylim(max(1e-2, np.nanmin(refs) / 20), np.nanmax(refs) * 100)
        ax.set_ylabel('跨间隙跳变 / 单步跳变中位数')
        ax.set_title('连续性校验：实测跳变贴近 1 说明只是晚到，不是丢样本')
        ax.legend(loc='upper center', ncol=2, fontsize=9, framealpha=0.9)
    else:
        ax.text(0.5, 0.5, '无 k>=2 的间隔', ha='center', va='center')
        ax.set_axis_off()

    ax = axes[2]
    if not events.empty:
        t = pd.to_datetime(events['time'])
        colors = {'jitter': '#9e9e9e', 'suspect': '#f0a202',
                  'loss': '#d62728'}
        for verdict, part in events.groupby('verdict'):
            ax.scatter(pd.to_datetime(part['time']), part['missing_packets'],
                       s=4, alpha=0.4, label=verdict,
                       color=colors.get(verdict, 'k'))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax.set_ylabel('单次丢失包数')
        ax.set_title('可疑间隔的时间分布')
        ax.legend(loc='upper right', fontsize=9)
        ax.tick_params(axis='x', labelrotation=0)
    else:
        ax.text(0.5, 0.5, '无可疑间隔', ha='center', va='center')
        ax.set_axis_off()

    fig.suptitle('BLE 丢包 / 抖动分析', fontsize=13)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    """命令行入口：解析参数、分析、打印并输出文件。

    Parameters:
        argv: 命令行参数列表，None 表示使用 ``sys.argv[1:]``。

    Returns:
        进程返回码（0 成功）。

    Example:
        main(['data_1.csv', '--no-plot'])
    """
    parser = argparse.ArgumentParser(
        description='分析 IMU CSV 的丢包率与零散/连续丢包分布')
    parser.add_argument('csv', nargs='?', default='data_1.csv',
                        help='输入 CSV（默认 data_1.csv）')
    parser.add_argument('--nominal-rate', type=float, default=200.0,
                        help='设备标称采样率 Hz（默认 200，WitMotion 默认值）')
    parser.add_argument('--tick', type=float, default=None,
                        help='手动指定到达节拍 ms（默认自动估计）')
    parser.add_argument('--out-dir', default='.',
                        help='输出目录（默认当前目录）')
    parser.add_argument('--no-plot', action='store_true', help='不生成图片')
    args = parser.parse_args(argv)

    if not os.path.exists(args.csv):
        print(f'找不到文件: {args.csv}')
        return 2

    res = analyze(args.csv, nominal_rate=args.nominal_rate,
                  tick_override=args.tick)
    res['path'] = args.csv
    print_report(res, args.csv)

    os.makedirs(args.out_dir, exist_ok=True)
    events_path = os.path.join(args.out_dir, 'packet_loss_events.csv')
    save_events(res, events_path)
    print(f'事件明细已写入: {events_path}')
    if not args.no_plot:
        png_path = os.path.join(args.out_dir, 'packet_loss_timeline.png')
        plot_summary(res, png_path)
        print(f'图表已写入    : {png_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
