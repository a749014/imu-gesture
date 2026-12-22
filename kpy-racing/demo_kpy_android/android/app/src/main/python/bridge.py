"""Python backend for the KPY Android app.

This module implements the five entry points described in
``docs/python_backend_contract.md``: ``info``, ``init``, ``push``, ``take_blob``
and ``reset``.  Raw BLE notifications are decoded here, fed through the causal
finger-contact gate (copied from ``demo_kpy``) and the feature extractor, and
turned into JSON events plus little-endian float32 feature blobs.  ONNX
inference and voting stay on the Dart side.
"""
from __future__ import annotations

import base64
import bisect
import copy
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Optional numpy-based scipy / PyWavelets compatibility layer
# ---------------------------------------------------------------------------


def _install_compat_if_needed() -> str:
    """Register the numpy compatibility modules when real scipy/pywt is absent.

    Returns:
        ``"native"`` when SciPy and PyWavelets import normally, otherwise
        ``"compat"`` after registering the lightweight replacements.

    Example:
        mode = _install_compat_if_needed()
    """
    if os.environ.get("KPY_FORCE_COMPAT") == "1":
        import compat

        compat.install()
        return "compat"
    try:
        import scipy  # noqa: F401
        import scipy.ndimage  # noqa: F401
        import scipy.signal  # noqa: F401
        import scipy.stats  # noqa: F401
        import pywt  # noqa: F401
    except Exception:
        import compat

        compat.install()
        return "compat"
    return "native"


COMPAT_MODE = _install_compat_if_needed()

from gesture_detector import (  # noqa: E402
    DetectorConfig,
    OnlineDetector,
    StreamSample,
)
from live_features import (  # noqa: E402
    DEFAULT_CONFIG,
    extract_window_features,
)
from kpy_features import GLOBAL_FEATURES, SEQUENCE_CHANNELS  # noqa: E402

VERSION = "0.1.0"
FRAME_LEN = 20
MAX_BLOBS = 512
GATE_KEYS = (
    "impact_peak_min_g",
    "impact_width_max_sec",
    "impact_vertical_ratio_min",
    "impact_hf_ratio_min",
    "impact_post_quiet_frac",
    "persist_sec",
    "min_persist_frac",
    "start_score_thr",
    "end_confirm_sec",
    "lift_pre_vertical_var_max",
    "lift_start_speed_max",
    "lift_min_displacement_cm",
    "merge_window_sec",
    "min_gesture_sec",
    "max_gesture_sec",
)
OUTSIDE_VOTE_ETA = 4.0
OUTSIDE_VOTE_STRENGTH_ETA = 2.0
OUTSIDE_VOTE_STRENGTH_REF = 1.0
OUTSIDE_VOTE_MIN_FACTOR = 0.2

_LOCK = threading.RLock()
_ENGINE: "StreamingEngine | None" = None


def _finite(value, default: float = 0.0) -> float:
    """Convert a value to a finite Python float.

    Parameters:
        value: Raw value that may be ``None``, NaN or infinite.
        default: Value returned when conversion fails or is non-finite.

    Returns:
        A finite float.

    Example:
        _finite(float("nan"), 0.0)  # 0.0
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _dumps(payload: dict) -> str:
    """Serialise a JSON payload while rejecting non-finite numbers.

    Parameters:
        payload: JSON-ready dictionary.

    Returns:
        Compact UTF-8 JSON string.

    Example:
        _dumps({"ok": True})
    """
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def outside_vote_factor(outside_ratio, outside_strength=None) -> float:
    """Map out-of-interval motion to a sliding-window vote multiplier.

    Parameters:
        outside_ratio: Share of window motion outside the active interval.
        outside_strength: Normalised intensity of that outside motion.

    Returns:
        Multiplier in ``[0.2, 1.0]``.

    Example:
        outside_vote_factor(0.0, 0.0)  # 1.0
    """
    try:
        ratio = float(outside_ratio or 0.0)
    except (TypeError, ValueError):
        ratio = 0.0
    if not np.isfinite(ratio) or ratio <= 0.0:
        ratio = 0.0
    ratio = min(1.0, ratio)

    try:
        strength = float(outside_strength or 0.0)
    except (TypeError, ValueError):
        strength = 0.0
    if not np.isfinite(strength) or strength <= 0.0:
        strength = 0.0

    if ratio <= 0.0 and strength <= 0.0:
        return 1.0
    penalty = (
        1.0
        + OUTSIDE_VOTE_ETA * ratio
        + OUTSIDE_VOTE_STRENGTH_ETA * strength / OUTSIDE_VOTE_STRENGTH_REF
    )
    return float(max(OUTSIDE_VOTE_MIN_FACTOR, 1.0 / penalty))


def _parse_frame(frame: bytes):
    """Decode one 20-byte ``0x55 0x61`` accelerometer/gyro/angle frame.

    Parameters:
        frame: Complete 20-byte frame beginning with ``0x55 0x61``.

    Returns:
        A 9-element ``[acc_xyz, gyro_xyz, angle_xyz]`` list, or ``None`` when
        the frame is not a ``0x61`` data frame.

    Example:
        _parse_frame(bytes([0x55, 0x61] + [0] * 18))
    """
    if len(frame) < FRAME_LEN or frame[0] != 0x55 or frame[1] != 0x61:
        return None

    def s16(index: int) -> int:
        value = frame[index] | (frame[index + 1] << 8)
        return value - 65536 if value >= 32768 else value

    acc = [round(s16(2 + 2 * k) / 32768.0 * 16.0, 3) for k in range(3)]
    gyro = [round(s16(8 + 2 * k) / 32768.0 * 2000.0, 3) for k in range(3)]
    angle = [round(s16(14 + 2 * k) / 32768.0 * 180.0, 3) for k in range(3)]
    return acc + gyro + angle


class FrameParser:
    """Incremental parser for notifications containing 20-byte IMU frames."""

    def __init__(self) -> None:
        """Create an empty frame buffer.

        Returns:
            None.

        Example:
            parser = FrameParser()
        """
        self.buffer = bytearray()

    def reset(self) -> None:
        """Drop any partial frame left in the buffer.

        Returns:
            None.

        Example:
            parser.reset()
        """
        self.buffer.clear()

    def feed(self, data: bytes) -> list:
        """Append one notification payload and return all decoded samples.

        Parameters:
            data: Raw notification bytes, possibly a fragment or several
                concatenated frames.

        Returns:
            List of 9-element sample lists decoded from complete frames.

        Example:
            samples = parser.feed(raw_notification)
        """
        self.buffer.extend(data)
        samples = []
        while True:
            while self.buffer and self.buffer[0] != 0x55:
                del self.buffer[0]
            if len(self.buffer) < 2:
                break
            if self.buffer[1] not in (0x61, 0x71):
                del self.buffer[0]
                continue
            if len(self.buffer) < FRAME_LEN:
                break
            frame = bytes(self.buffer[:FRAME_LEN])
            del self.buffer[:FRAME_LEN]
            parsed = _parse_frame(frame)
            if parsed is not None:
                samples.append(parsed)
        return samples


class StreamingEngine:
    """Streaming gate, window builder and feature-blob producer."""

    def __init__(self, config: dict | None = None) -> None:
        """Configure the engine from the JSON object sent by Dart ``init``.

        Parameters:
            config: Optional settings dictionary with ``fs``, ``window_sec``,
                ``step_sec``, ``threshold``, ``gate_enabled``,
                ``window_enabled``, ``gate`` and ``active``.

        Returns:
            None.

        Example:
            engine = StreamingEngine({"fs": 200.0, "window_sec": 2.0})
        """
        config = dict(config or {})
        self.sequence_names = list(SEQUENCE_CHANNELS)
        self.global_names = list(GLOBAL_FEATURES)

        self.fs = _finite(config.get("fs"), 200.0) or 200.0
        self.window_sec = _finite(config.get("window_sec"), 2.0) or 2.0
        self.n_out = int(round(self.fs * self.window_sec))
        self.step_sec = _finite(config.get("step_sec"), 0.1) or 0.1
        self.threshold = _finite(config.get("threshold"), 0.55)
        self.gate_enabled = bool(config.get("gate_enabled", True))
        self.window_enabled = bool(config.get("window_enabled", False))
        self.window_norm_enabled = bool(config.get("window_norm", False))
        self.gravity_by = config.get("gravity_by")

        self._feature_cfg = copy.deepcopy(DEFAULT_CONFIG)
        self.active_cfg = dict(DEFAULT_CONFIG["active"])
        active_override = config.get("active")
        if isinstance(active_override, dict):
            for key in self.active_cfg:
                if key in active_override:
                    self.active_cfg[key] = _finite(
                        active_override[key], self.active_cfg[key]
                    )

        defaults = DetectorConfig()
        self.gate_values = {
            key: float(getattr(defaults, key)) for key in GATE_KEYS
        }
        gate_override = config.get("gate")
        if isinstance(gate_override, dict):
            for key in GATE_KEYS:
                if key in gate_override:
                    self.gate_values[key] = _finite(
                        gate_override[key], self.gate_values[key]
                    )

        self._gate_fs = self.fs
        self._lock = threading.RLock()
        self.frame_parser = FrameParser()
        self._blob_seq = 0
        self._blobs: dict[int, bytes] = {}
        self._blob_order: deque = deque()
        self._next_gesture_seq = 0
        self._reset_state()

    # ------------------------------------------------------------ gate setup
    def _make_gate_cfg(self, fs: float) -> DetectorConfig:
        """Build a DetectorConfig at ``fs`` from current gate values.

        Parameters:
            fs: Sampling rate in Hz for the detector.

        Returns:
            Configured :class:`DetectorConfig`.

        Example:
            cfg = engine._make_gate_cfg(200.0)
        """
        return DetectorConfig(
            fs=float(fs),
            vertical_mode="body_z",
            reset_gap_sec=0.5,
            **self.gate_values,
        )

    def _restart_gate(self, message: str, fs: float | None = None) -> None:
        """Rebuild detector state after a rate or parameter change.

        Parameters:
            message: Status message shown in the live page.
            fs: Optional new detector sampling rate.

        Returns:
            None.

        Example:
            engine._restart_gate("rate changed", fs=100.0)
        """
        target_fs = self._gate_fs if fs is None else float(fs)
        self._gate_fs = target_fs
        self.gate_cfg = self._make_gate_cfg(target_fs)
        self.gate_detector = OnlineDetector(self.gate_cfg)
        self.gate_group_id = 0
        self.gate_origin_ms = None
        self.gate_last_ms = None
        self.gate_seen_gestures = 0
        self.gate_jobs: list[dict] = []
        self.gate_state = "waiting_contact"
        self.gate_message = message
        self.next_end_ms = None

    def gate_mode_message(self) -> tuple[str, str]:
        """Describe the current gate/window mode as ``(state, message)``.

        Returns:
            State name and human-readable status message.

        Example:
            engine.gate_mode_message()
        """
        if not self.gate_enabled:
            return "disabled", "起止门控已关闭；按固定步长滑窗识别。"
        if not self.window_enabled:
            return (
                "gate_only",
                "起止门控已开启、截取窗口已关闭；每个完整手势从终止点向起点"
                "回滑 2 s 窗口，由运动段加权多数票决定结果。",
            )
        return "waiting_contact", "等待手指落桌；检测到有效接触后才会启动动作识别。"

    def _reset_state(self) -> None:
        """Clear stream buffers and reset the causal gesture gate.

        Returns:
            None.

        Example:
            engine._reset_state()
        """
        self.times: list[float] = []
        self.acc: list[tuple[float, float, float]] = []
        self.gyro: list[tuple[float, float, float]] = []
        self.ang: list[tuple[float, float, float]] = []
        self.received = 0
        self.windows = 0
        self.last: dict | None = None
        self.arrivals: deque = deque()

        self.gate_cfg = self._make_gate_cfg(self._gate_fs)
        self.gate_detector = OnlineDetector(self.gate_cfg)
        self.gate_group_id = 0
        self.gate_origin_ms: float | None = None
        self.gate_last_ms: float | None = None
        self.gate_seen_gestures = 0
        self.gate_jobs: list[dict] = []
        self.gesture_count = 0
        self.gate_rejected = 0
        self.next_end_ms = None
        self.gate_state, self.gate_message = self.gate_mode_message()

    def reset(self) -> None:
        """Clear all streaming state, pending blobs and partial frame data.

        Returns:
            None.

        Example:
            engine.reset()
        """
        with self._lock:
            self.frame_parser.reset()
            self._blobs.clear()
            self._blob_order.clear()
            self._reset_state()

    def _configure_gate_rate(self, rate: float) -> None:
        """Match the causal detector rate to the sensor's nominal rate.

        Parameters:
            rate: Estimated or reported sample rate in Hz.

        Returns:
            None.

        Example:
            engine._configure_gate_rate(200.0)
        """
        detector_fs = 200.0 if rate >= 150.0 else 100.0
        detector_fs = float(min(500.0, max(20.0, detector_fs)))
        current = self.gate_cfg.fs
        if abs(detector_fs - current) / max(current, 1.0) > 0.05:
            self._restart_gate("采样率已更新，正在重新建立静息基线。", fs=detector_fs)

    def _start_gate_group(self, timestamp_ms: float) -> None:
        """Start a fresh detector group after a stream start or long gap.

        Parameters:
            timestamp_ms: Absolute sample timestamp in milliseconds.

        Returns:
            None.

        Example:
            engine._start_gate_group(0.0)
        """
        self.gate_group_id += 1
        self.gate_detector.start_group(self.gate_group_id, 0)
        self.gate_origin_ms = float(timestamp_ms)
        self.gate_last_ms = None
        self.gate_seen_gestures = len(self.gate_detector.gestures)
        self.gate_jobs = [
            job for job in self.gate_jobs if job.get("group_id") == self.gate_group_id
        ]

    def _collect_gate_jobs(self) -> None:
        """Record newly confirmed gesture starts as inference jobs.

        Returns:
            None.

        Example:
            engine._collect_gate_jobs()
        """
        gestures = self.gate_detector.gestures
        while self.gate_seen_gestures < len(gestures):
            gesture = gestures[self.gate_seen_gestures]
            self.gate_seen_gestures += 1
            if self.gate_origin_ms is None or int(gesture.group) != self.gate_group_id:
                continue
            start_ms = self.gate_origin_ms + float(gesture.start_t) * 1000.0
            self._next_gesture_seq += 1
            self.gate_jobs.append(
                {
                    "id": int(self._next_gesture_seq),
                    "gesture": gesture,
                    "group_id": self.gate_group_id,
                    "start_ms": start_ms,
                    "window_start_ms": start_ms,
                    "window_end_ms": start_ms + self.window_sec * 1000.0,
                }
            )

    @staticmethod
    def _fallback_angles(acc: np.ndarray) -> np.ndarray:
        """Estimate roll/pitch from gravity when angle frames are absent.

        Parameters:
            acc: Three-axis acceleration ``(3,)``.

        Returns:
            Roll, pitch and zero yaw in degrees.

        Example:
            StreamingEngine._fallback_angles(np.array([0.0, 0.0, 1.0]))
        """
        ax, ay, az = np.asarray(acc, dtype=float)
        roll = np.degrees(np.arctan2(ay, az))
        pitch = np.degrees(np.arctan2(-ax, np.sqrt(ay * ay + az * az)))
        return np.array([roll, pitch, 0.0], dtype=float)

    def _feed_gesture_gate(
        self, timestamp_ms: float, row: np.ndarray, rate: float
    ) -> None:
        """Feed one raw IMU sample into the causal start/end detector.

        Parameters:
            timestamp_ms: Absolute sample timestamp in milliseconds.
            row: At least six values ``[ax, ay, az, gx, gy, gz, ...]``.
            rate: Nominal sample rate in Hz.

        Returns:
            None.

        Example:
            engine._feed_gesture_gate(1000.0, np.zeros(9), 200.0)
        """
        self._configure_gate_rate(rate)
        if self.gate_origin_ms is None:
            self._start_gate_group(timestamp_ms)
        elif (
            self.gate_last_ms is not None
            and timestamp_ms - self.gate_last_ms
            > self.gate_cfg.reset_gap_sec * 1000.0
        ):
            old_group = self.gate_group_id
            self.gate_detector.finish_group("gap")
            self._collect_gate_jobs()
            self.gate_jobs = [
                job for job in self.gate_jobs if job.get("group_id") != old_group
            ]
            self._start_gate_group(timestamp_ms)

        assert self.gate_origin_ms is not None
        local_t = max(0.0, (float(timestamp_ms) - self.gate_origin_ms) / 1000.0)
        acc = np.asarray(row[:3], dtype=float)
        gyro = np.asarray(row[3:6], dtype=float)
        angles = (
            np.asarray(row[6:9], dtype=float)
            if len(row) >= 9
            else np.full(3, np.nan, dtype=float)
        )
        if not np.all(np.isfinite(angles)):
            angles = self._fallback_angles(acc)

        sample = StreamSample(
            group=self.gate_group_id,
            t=local_t,
            movement_id=0,
            acc=acc,
            gyro=gyro,
            angles=angles,
        )
        self.gate_detector.process(sample)
        self._collect_gate_jobs()
        self.gate_last_ms = float(timestamp_ms)

        if len(self.gate_detector.rows) > int(self.gate_cfg.fs * 5):
            cutoff = local_t - 3.0
            rows = self.gate_detector.rows
            keep_from = len(rows)
            for index, trace_row in enumerate(rows):
                if (
                    int(trace_row.get("group", -1)) == self.gate_group_id
                    and float(trace_row.get("t", -1.0)) >= cutoff
                ):
                    keep_from = index
                    break
            if keep_from:
                del rows[:keep_from]

        self._refresh_gate_status()

    def _refresh_gate_status(self) -> None:
        """Update the short gate state/message shown by the live page.

        Returns:
            None.

        Example:
            engine._refresh_gate_status()
        """
        if self.gate_detector.wait_release:
            self.gate_state = "wait_release"
            self.gate_message = "动作超时，已取消。请静止片刻再试。"
            return
        if self.gate_detector.pending is not None:
            self.gate_state = "confirming_start"
            self.gate_message = "检测到接触候选，正在确认落桌和持续动作……"
            return
        if self.gate_detector.state == OnlineDetector.ACTIVE:
            self.gate_state = "active"
            self.gate_message = "手势进行中；保持接触完成动作，抬起手指结束。"
            return
        waiting = any(
            job.get("group_id") == self.gate_group_id
            and job["gesture"].end_t is not None
            and job["gesture"].end_reason == "quiet"
            and bool(job["gesture"].valid)
            for job in self.gate_jobs
        )
        if waiting:
            self.gate_state = "settling"
            self.gate_message = (
                "已检测到抬指；正在等待滑窗数据并汇总运动段加权投票……"
                if not self.window_enabled
                else "已检测到抬指，正在确认手势完整性并准备分类……"
            )
        else:
            self.gate_state = "waiting_contact"
            self.gate_message = "等待手指落桌；不规则晃动不会直接触发动作分类。"

    # --------------------------------------------------------- window helpers
    def _slide_plan_ms(self, start_ms: float, end_ms: float) -> list[float]:
        """Plan backward-sliding window starts from gesture end to start.

        Parameters:
            start_ms: Confirmed gesture start in milliseconds.
            end_ms: Confirmed gesture end in milliseconds.

        Returns:
            Increasing list of window start times in milliseconds.

        Example:
            engine._slide_plan_ms(1000.0, 2200.0)
        """
        win_ms = self.window_sec * 1000.0
        step_ms = max(1.0, self.step_sec * 1000.0)
        first = float(end_ms) - win_ms
        last = float(start_ms)
        if last + 1e-6 < first:
            return [last]
        count = int(math.floor((last - first) / step_ms + 1e-6))
        starts = [first + i * step_ms for i in range(count + 1)]
        if last - starts[-1] > 1e-6:
            starts.append(last)
        return starts

    @staticmethod
    def _interp(src, values, grid):
        """Linearly interpolate one channel while tolerating NaN gaps.

        Parameters:
            src: Increasing source times in seconds.
            values: Source values, possibly containing NaN.
            grid: Destination time grid in seconds.

        Returns:
            Interpolated values on ``grid``.

        Example:
            StreamingEngine._interp(np.arange(3.0), np.arange(3.0), [0.0, 2.0])
        """
        values = np.asarray(values, dtype=float)
        good = np.isfinite(values)
        if good.sum() >= 2:
            return np.interp(grid, src[good], values[good])
        if good.any():
            return np.full(grid.shape, values[good][0], dtype=float)
        return np.zeros(grid.shape, dtype=float)

    def _build_window(self, start_ms: float, end_ms: float):
        """Select and resample the samples covering one window.

        Parameters:
            start_ms: Window start on the millisecond timeline.
            end_ms: Window end on the millisecond timeline.

        Returns:
            ``(acc, gyro, ang, sample_count)`` or ``None`` when the buffer does
            not cover enough of the window.

        Example:
            engine._build_window(0.0, 2000.0)
        """
        i0 = bisect.bisect_left(self.times, start_ms - 1e-6)
        i1 = bisect.bisect_right(self.times, end_ms + 1e-6)
        count = i1 - i0
        min_count = max(20, int(0.25 * self.n_out))
        if count < min_count:
            return None
        src = (np.asarray(self.times[i0:i1], float) - float(start_ms)) / 1000.0
        if src[-1] - src[0] < 0.75 * self.window_sec:
            return None
        grid = np.arange(self.n_out, dtype=float) / self.fs

        acc = np.asarray(self.acc[i0:i1], float)
        gyro = np.asarray(self.gyro[i0:i1], float)
        ang = np.asarray(self.ang[i0:i1], float)
        acc_o = np.column_stack(
            [self._interp(src, acc[:, k], grid) for k in range(3)]
        )
        gyro_o = np.column_stack(
            [self._interp(src, gyro[:, k], grid) for k in range(3)]
        )

        angle_cols = []
        for k in range(3):
            vals = ang[:, k]
            good = np.isfinite(vals)
            if good.sum() >= 2:
                unwrapped = np.unwrap(vals[good], period=360.0)
                angle_cols.append(np.interp(grid, src[good], unwrapped))
            elif good.any():
                angle_cols.append(np.full(grid.shape, vals[good][0]))
            else:
                angle_cols.append(np.full(grid.shape, np.nan))
        ang_o = np.column_stack(angle_cols)
        return acc_o, gyro_o, ang_o, count

    def _store_blob(self, data: bytes) -> int:
        """Store one feature blob and evict the oldest entries when full.

        Parameters:
            data: Little-endian float32 feature bytes.

        Returns:
            Monotonically increasing blob id.

        Example:
            blob_id = engine._store_blob(blob_bytes)
        """
        self._blob_seq += 1
        blob_id = self._blob_seq
        self._blobs[blob_id] = data
        self._blob_order.append(blob_id)
        while len(self._blob_order) > MAX_BLOBS:
            old = self._blob_order.popleft()
            self._blobs.pop(old, None)
        return blob_id

    def take_blob(self, blob_id: int) -> bytes:
        """Return the stored float32 feature bytes for ``blob_id``.

        Parameters:
            blob_id: Identifier from a ``window`` event.

        Returns:
            Raw little-endian float32 bytes.

        Raises:
            KeyError: When the blob has already been evicted or never existed.

        Example:
            raw = engine.take_blob(1)
        """
        data = self._blobs.get(int(blob_id))
        if data is None:
            raise KeyError(f"unknown blob_id: {blob_id}")
        return data

    def _ensure_window(self, start_ms: float, end_ms: float):
        """Build and store one feature blob for a window, or return ``None``.

        Parameters:
            start_ms: Window start in milliseconds.
            end_ms: Window end in milliseconds.

        Returns:
            Window metadata dictionary with ``blob_id`` or ``None``.

        Example:
            window = engine._ensure_window(400.0, 2400.0)
        """
        built = self._build_window(start_ms, end_ms)
        if built is None:
            return None
        acc, gyro, ang, sample_count = built
        cfg = copy.deepcopy(self._feature_cfg)
        cfg["active"] = dict(self.active_cfg)
        cfg["window_norm"] = dict(
            cfg.get("window_norm") or {},
            enabled=bool(self.window_norm_enabled),
        )
        sequence, glob, meta = extract_window_features(
            acc,
            gyro,
            ang,
            self.sequence_names,
            self.global_names,
            fs=self.fs,
            cfg=cfg,
            gravity_by=self.gravity_by,
        )
        seq_flat = np.asarray(sequence, dtype=np.float32).ravel(order="C")
        glob_flat = np.asarray(glob, dtype=np.float32).ravel()
        blob = np.ascontiguousarray(
            np.concatenate([seq_flat, glob_flat]), dtype="<f4"
        ).tobytes()
        blob_id = self._store_blob(blob)
        return {
            "start_ms": float(start_ms),
            "samples": int(sample_count),
            "blob_id": int(blob_id),
            "active_ratio": _finite(meta.get("active_ratio"), 0.0),
            "outside_motion_ratio": _finite(
                meta.get("outside_motion_ratio"), 0.0
            ),
            "outside_motion_strength": _finite(
                meta.get("outside_motion_strength"), 0.0
            ),
            "gravity_by": str(meta.get("gravity_by") or "angle"),
        }

    @staticmethod
    def _window_event(gesture_id: int, window: dict) -> dict:
        """Convert one window record into the ``window`` event schema.

        Parameters:
            gesture_id: Correlating gesture identifier.
            window: Window record from :meth:`_ensure_window`.

        Returns:
            JSON-ready ``window`` event.

        Example:
            StreamingEngine._window_event(1, window)
        """
        return {
            "type": "window",
            "gesture_id": int(gesture_id),
            "start_ms": round(float(window["start_ms"]), 3),
            "samples": int(window["samples"]),
            "blob_id": int(window["blob_id"]),
            "active_ratio": round(float(window["active_ratio"]), 6),
            "outside_motion_ratio": round(
                float(window["outside_motion_ratio"]), 6
            ),
            "outside_motion_strength": round(
                float(window["outside_motion_strength"]), 6
            ),
            "gravity_by": window["gravity_by"],
        }

    def _advance_slide_vote(
        self,
        job: dict,
        end_ms: float,
        now_ms: float,
        merge_pending: bool,
    ) -> tuple[str, list | None, list]:
        """Build all ready sliding windows for one confirmed gesture.

        Parameters:
            job: Gate job dictionary.
            end_ms: Confirmed gesture end in milliseconds.
            now_ms: Newest buffered sample time in milliseconds.
            merge_pending: Whether a late candidate may still extend this job.

        Returns:
            ``(status, valid_windows, new_windows)`` where status is
            ``"waiting"``, ``"rejected"`` or ``"done"``.

        Example:
            status, valid, new = engine._advance_slide_vote(job, 1500.0, 3600.0, False)
        """
        win_ms = self.window_sec * 1000.0
        starts = self._slide_plan_ms(float(job["start_ms"]), end_ms)
        job["slide_starts"] = starts
        slides_map = job.setdefault("slides", {})
        new_windows = []

        for start_ms in starts:
            key = round(float(start_ms), 3)
            if key in slides_map:
                continue
            if now_ms + 1e-6 < start_ms + win_ms:
                break
            window = self._ensure_window(start_ms, start_ms + win_ms)
            slides_map[key] = window
            if window is not None:
                new_windows.append(window)

        if merge_pending:
            return "waiting", None, new_windows
        keys = [round(float(s), 3) for s in starts]
        if any(key not in slides_map for key in keys):
            return "waiting", None, new_windows
        valid = [slides_map[key] for key in keys if slides_map[key] is not None]
        if not valid:
            return "rejected", None, new_windows
        return "done", valid, new_windows

    @staticmethod
    def _vote_weights(windows: list) -> list[float]:
        """Compute server-compatible voting weights for valid windows.

        Parameters:
            windows: Valid window records with activity metadata.

        Returns:
            One float weight per window.

        Example:
            weights = StreamingEngine._vote_weights(valid_windows)
        """
        weights = [
            max(0.0, float(window.get("active_ratio") or 0.0))
            * outside_vote_factor(
                window.get("outside_motion_ratio"),
                window.get("outside_motion_strength"),
            )
            for window in windows
        ]
        if float(sum(weights)) <= 1e-9:
            weights = [
                outside_vote_factor(
                    window.get("outside_motion_ratio"),
                    window.get("outside_motion_strength"),
                )
                for window in windows
            ]
        return weights

    @staticmethod
    def _gesture_final_event(
        job: dict,
        gesture_end_ms: float,
        gesture,
        windows: list[dict],
    ) -> dict:
        """Build the ``gesture_final`` event for one completed gesture.

        Parameters:
            job: Gate job dictionary.
            gesture_end_ms: Gesture end in milliseconds on the absolute timeline.
            gesture: Detector :class:`Gesture` record.
            windows: List of ``start_ms`` / ``weight`` / ``blob_id`` entries.

        Returns:
            JSON-ready ``gesture_final`` event.

        Example:
            StreamingEngine._gesture_final_event(job, 1500.0, gesture, entries)
        """
        return {
            "type": "gesture_final",
            "gesture_id": int(job["id"]),
            "start_s": round(float(job["start_ms"]) / 1000.0, 3),
            "end_s": round(float(gesture_end_ms) / 1000.0, 3),
            "duration_s": round(
                max(0.0, float(gesture.end_t) - float(gesture.start_t)), 3
            ),
            "start_score": round(_finite(gesture.start_score, 0.0), 4),
            "end_score": round(_finite(gesture.end_score, 0.0), 4),
            "end_reason": str(gesture.end_reason or "quiet"),
            "windows": windows,
        }

    # ------------------------------------------------------------ inference
    def _predict_ready_gestures(self) -> list[dict]:
        """Advance completed gestures and emit window/final events.

        Returns:
            Newly produced backend events, excluding the status event.

        Example:
            events = engine._predict_ready_gestures()
        """
        if not self.times:
            return []
        now_ms = float(self.times[-1])
        events: list[dict] = []
        keep_jobs: list[dict] = []
        merge_ms = self.gate_cfg.merge_window_sec * 1000.0

        for job in self.gate_jobs:
            gesture = job["gesture"]
            if int(job["group_id"]) != self.gate_group_id:
                continue
            if gesture.end_t is None:
                keep_jobs.append(job)
                continue
            if gesture.end_reason == "quiet" and not gesture.valid:
                deadline = gesture.end_t + self.gate_cfg.merge_window_sec
                pending = self.gate_detector.pending
                if now_ms <= self.gate_origin_ms + 1000.0 * deadline or (
                    pending is not None and pending["t"] <= deadline
                ):
                    keep_jobs.append(job)
                    continue
            if gesture.end_reason != "quiet" or not bool(gesture.valid):
                self.gate_rejected += 1
                continue

            pending = self.gate_detector.pending
            merge_pending = (
                pending is not None
                and float(pending.get("t", math.inf)) - float(gesture.end_t)
                <= self.gate_cfg.merge_window_sec
            )
            gesture_end_ms = self.gate_origin_ms + float(gesture.end_t) * 1000.0

            if self.window_enabled:
                window_start_ms = float(job["window_start_ms"])
                window_end_ms = float(job["window_end_ms"])
                ready_ms = max(window_end_ms, gesture_end_ms + merge_ms)
                if merge_pending or now_ms + 1e-6 < ready_ms:
                    keep_jobs.append(job)
                    continue
                window = self._ensure_window(window_start_ms, window_end_ms)
                if window is None:
                    self.gate_rejected += 1
                    events.append(
                        {
                            "type": "gesture_rejected",
                            "gesture_id": int(job["id"]),
                            "reason": "no_window",
                        }
                    )
                    continue
                events.append(self._window_event(job["id"], window))
                final_windows = [
                    {
                        "start_ms": round(float(window_start_ms), 3),
                        "weight": 1.0,
                        "blob_id": int(window["blob_id"]),
                    }
                ]
                events.append(
                    self._gesture_final_event(
                        job, gesture_end_ms, gesture, final_windows
                    )
                )
                self.gesture_count += 1
                self.windows += 1
            else:
                status, valid, new_windows = self._advance_slide_vote(
                    job, gesture_end_ms, now_ms, merge_pending
                )
                for window in new_windows:
                    events.append(self._window_event(job["id"], window))
                if status == "waiting":
                    keep_jobs.append(job)
                    continue
                if status == "rejected" or not valid:
                    self.gate_rejected += 1
                    events.append(
                        {
                            "type": "gesture_rejected",
                            "gesture_id": int(job["id"]),
                            "reason": "no_window",
                        }
                    )
                    continue
                weights = self._vote_weights(valid)
                final_windows = [
                    {
                        "start_ms": round(float(window["start_ms"]), 3),
                        "weight": round(float(weight), 6),
                        "blob_id": int(window["blob_id"]),
                    }
                    for window, weight in zip(valid, weights)
                ]
                events.append(
                    self._gesture_final_event(
                        job, gesture_end_ms, gesture, final_windows
                    )
                )
                self.gesture_count += 1
                self.windows += len(valid)

        self.gate_jobs = keep_jobs
        self._refresh_gate_status()
        return events

    def _predict_sliding(self) -> list[dict]:
        """Emit fixed-stride windows when the causal gate is disabled.

        Returns:
            Newly produced backend events, excluding the status event.

        Example:
            events = engine._predict_sliding()
        """
        if not self.times:
            return []
        win_ms = self.window_sec * 1000.0
        step_ms = self.step_sec * 1000.0
        if self.next_end_ms is None:
            self.next_end_ms = self.times[0] + win_ms

        events: list[dict] = []
        attempts = 0
        while (
            self.times
            and self.next_end_ms is not None
            and self.times[-1] >= self.next_end_ms
            and attempts < 4
        ):
            start_ms = self.next_end_ms - win_ms
            window = self._ensure_window(start_ms, self.next_end_ms)
            if window is None:
                self.next_end_ms += step_ms
                attempts += 1
                continue
            self._next_gesture_seq += 1
            gesture_id = int(self._next_gesture_seq)
            events.append(self._window_event(gesture_id, window))
            events.append(
                {
                    "type": "gesture_final",
                    "gesture_id": gesture_id,
                    "start_s": round(float(start_ms) / 1000.0, 3),
                    "end_s": round(float(self.next_end_ms) / 1000.0, 3),
                    "duration_s": round(float(self.window_sec), 3),
                    "start_score": None,
                    "end_score": None,
                    "end_reason": "disabled",
                    "windows": [
                        {
                            "start_ms": round(float(start_ms), 3),
                            "weight": 1.0,
                            "blob_id": int(window["blob_id"]),
                        }
                    ],
                }
            )
            self.gesture_count += 1
            self.windows += 1
            self.next_end_ms += step_ms
            attempts += 1

        if (
            self.times
            and self.next_end_ms is not None
            and self.times[-1] - self.next_end_ms > 6.0 * step_ms
        ):
            self.next_end_ms = self.times[-1] - win_ms + step_ms
        return events

    def _measured_rate(self):
        """Estimate the pushed sample rate from recent wall-clock arrivals.

        Returns:
            Sample rate in Hz, or ``None`` when the measurement span is too
            short.

        Example:
            engine._measured_rate()
        """
        if len(self.arrivals) < 2:
            return None
        t0, n0 = self.arrivals[0]
        t1, n1 = self.arrivals[-1]
        if t1 - t0 <= 0.25:
            return None
        return float((n1 - n0) / (t1 - t0))

    def _status_event(self) -> dict:
        """Build the current ``status`` event.

        Returns:
            JSON-ready status event.

        Example:
            StreamingEngine._status_event()
        """
        rate = self._measured_rate()
        return {
            "type": "status",
            "received": int(self.received),
            "buffered": int(len(self.times)),
            "measured_rate": (
                round(float(rate), 2) if rate is not None else None
            ),
            "gate_state": str(self.gate_state),
            "gate_message": str(self.gate_message),
            "gesture_count": int(self.gesture_count),
            "gate_rejected": int(self.gate_rejected),
        }

    def push(self, samples, times=None, device_rate=None) -> list[dict]:
        """Append one batch of decoded samples and return new events.

        Parameters:
            samples: ``N x 9`` array of ``[ax, ay, az, gx, gy, gz, roll, pitch,
                yaw]`` in g / deg/s / deg.
            times: Optional millisecond timeline of length ``N``.
            device_rate: Nominal sensor output rate in Hz.

        Returns:
            List of JSON-ready events ending with one ``status`` event.

        Example:
            events = engine.push(samples, times, device_rate=200)
        """
        arr = np.asarray(samples, dtype=float)
        if arr.size == 0:
            return [self._status_event()]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError("samples must be an N x 9 array (at least 6 columns).")
        if len(arr) > 5000:
            raise ValueError("too many samples in one push (limit 5000).")
        n = len(arr)
        rate = self.fs
        if device_rate is not None:
            value = _finite(device_rate, 0.0)
            if value > 1.0:
                rate = float(min(500.0, max(20.0, value)))
        if times is None:
            fallback_times = True
            timeline = np.zeros(n, dtype=float)
        else:
            fallback_times = False
            timeline = np.asarray(times, dtype=float).ravel()
            if len(timeline) != n:
                raise ValueError("times length must match samples count.")

        with self._lock:
            if fallback_times:
                last = self.times[-1] if self.times else -1000.0 / rate
                timeline = last + (np.arange(1, n + 1) * 1000.0 / rate)
            last_time = self.times[-1] if self.times else None
            fallback = last_time if last_time is not None else 0.0

            for row, t_raw in zip(arr, timeline):
                if not np.isfinite(row[:6]).all():
                    continue
                t = float(t_raw)
                if not np.isfinite(t):
                    t = fallback + 1000.0 / rate
                if last_time is not None and t <= last_time:
                    t = last_time + 1000.0 / rate
                if len(row) >= 9 and np.isfinite(row[6:9]).all():
                    angle = (float(row[6]), float(row[7]), float(row[8]))
                else:
                    angle = (np.nan, np.nan, np.nan)
                self.times.append(t)
                self.acc.append((float(row[0]), float(row[1]), float(row[2])))
                self.gyro.append((float(row[3]), float(row[4]), float(row[5])))
                self.ang.append(angle)
                self.received += 1
                if self.gate_enabled:
                    self._feed_gesture_gate(t, row, rate)
                last_time = t
                fallback = t

            now = time.monotonic()
            self.arrivals.append((now, self.received))
            while self.arrivals and now - self.arrivals[0][0] > 3.0:
                self.arrivals.popleft()

            if self.times:
                keep_sec = self.window_sec + 3.0
                if self.gate_enabled and not self.window_enabled:
                    keep_sec = max(
                        keep_sec,
                        self.window_sec
                        + self.gate_values["max_gesture_sec"]
                        + 0.5,
                    )
                keep_from = self.times[-1] - keep_sec * 1000.0
                drop = bisect.bisect_left(self.times, keep_from)
                if drop > 0:
                    del self.times[:drop]
                    del self.acc[:drop]
                    del self.gyro[:drop]
                    del self.ang[:drop]

            if self.gate_enabled:
                events = self._predict_ready_gestures()
            else:
                events = self._predict_sliding()
            events.append(self._status_event())
            return events


def _ensure_engine() -> StreamingEngine:
    """Return the active engine, creating one with defaults if necessary.

    Returns:
        The module-level :class:`StreamingEngine` instance.

    Example:
        engine = _ensure_engine()
    """
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            _ENGINE = StreamingEngine({})
        return _ENGINE


def info() -> str:
    """Return backend version and environment information as JSON.

    Returns:
        JSON string with Python/numpy versions and compatibility mode.

    Example:
        info()  # '{"ok":true,"python":"3.11.9",...}'
    """
    try:
        import numpy as _np

        numpy_version = _np.__version__
    except Exception:
        numpy_version = "unknown"
    engine = _ensure_engine()
    payload = {
        "ok": True,
        "version": VERSION,
        "python": sys.version.split()[0],
        "numpy": numpy_version,
        "compat": COMPAT_MODE,
        "backend": "bridge",
        "sequence_channels": len(engine.sequence_names),
        "global_features": len(engine.global_names),
    }
    return _dumps(payload)


def init(config_json: str) -> str:
    """Initialise or reconfigure the streaming engine.

    Parameters:
        config_json: JSON settings from Dart ``AppConfig.toBackendJson``.

    Returns:
        JSON string ``{"ok": true, ...}``.

    Example:
        init('{"fs": 200.0, "window_sec": 2.0}')
    """
    global _ENGINE
    config = json.loads(config_json or "{}")
    with _LOCK:
        _ENGINE = StreamingEngine(config)
    return _dumps(
        {
            "ok": True,
            "fs": float(_ENGINE.fs),
            "window_sec": float(_ENGINE.window_sec),
            "step_sec": float(_ENGINE.step_sec),
            "threshold": float(_ENGINE.threshold),
            "gate_enabled": bool(_ENGINE.gate_enabled),
            "window_enabled": bool(_ENGINE.window_enabled),
        }
    )


def push(payload_json: str) -> str:
    """Decode one batch of BLE notifications and run gate/window extraction.

    Parameters:
        payload_json: JSON with ``data_b64``, ``sizes``, ``arrivals_ms`` and
            ``rate_hz`` as defined in the backend contract.

    Returns:
        JSON string ``{"ok": true, "events": [...]}``.

    Example:
        push('{"data_b64":"", "sizes":[], "arrivals_ms":[], "rate_hz":200}')
    """
    engine = _ensure_engine()
    payload = json.loads(payload_json or "{}")
    encoded = payload.get("data_b64") or ""
    raw = base64.b64decode(encoded) if encoded else b""
    sizes = list(payload.get("sizes") or [])
    arrivals = list(payload.get("arrivals_ms") or [])
    rate_hz = _finite(payload.get("rate_hz"), engine.fs) or engine.fs
    if not sizes and raw:
        sizes = [len(raw)]

    samples = []
    times = []
    offset = 0
    last_arrival = 0.0
    for index, size in enumerate(sizes):
        size = int(size)
        chunk = raw[offset : offset + size]
        offset += size
        arrival = (
            float(arrivals[index]) if index < len(arrivals) else last_arrival
        )
        if not math.isfinite(arrival):
            arrival = last_arrival
        last_arrival = arrival
        for parsed in engine.frame_parser.feed(chunk):
            samples.append(parsed)
            times.append(arrival)

    with _LOCK:
        events = engine.push(samples, times, device_rate=rate_hz)
    return _dumps({"ok": True, "events": events})


def take_blob(blob_id: int) -> bytes:
    """Return the float32 feature blob for a ``window`` event.

    Parameters:
        blob_id: Identifier attached to the window event.

    Returns:
        Little-endian float32 bytes (9182 floats / 36,728 bytes).

    Example:
        take_blob(1)
    """
    return _ensure_engine().take_blob(int(blob_id))


def reset() -> str:
    """Clear all backend buffers and pending blobs.

    Returns:
        JSON string ``{"ok": true}``.

    Example:
        reset()
    """
    global _ENGINE
    with _LOCK:
        if _ENGINE is not None:
            _ENGINE.reset()
    return _dumps({"ok": True})
