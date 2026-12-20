#!/usr/bin/env python3
"""Causal finger-down / finger-up feature detection library.

Protocol
--------
A gesture starts when the finger lands on the table, the user draws the
gesture while the finger stays in contact, and the gesture ends when the
finger is lifted.  The detector therefore looks for two *events*:

* ``start``: a table-contact transient followed by sustained drawing activity.
* ``end``: the last drawing activity before the finger is lifted.

The detector is causal: every decision at time ``t`` only uses samples with
timestamp ``<= t``.  A short confirmation window is allowed (default 0.20 s for
a start and 0.30 s of quiet for an end), which is the only latency.

Why this is not a plain energy detector
---------------------------------------
A hand that stops suddenly in mid-air also produces a large acceleration/jerk
spike.  To reject that case the start gate requires:

1. the primary ``lin_acc_mag`` envelope, or the supplementary ``gyro_mag``
   envelope, to exceed an adaptive threshold;
2. a ``lin_acc_z + jerk`` contact cue, *or* a clearly strong envelope;
3. post-impact activity persistence (default 0.20 s) above a minimum fraction;
4. the causal ``active_mask`` (threshold + 0.05 s closing) to be true.

The cues are combined with the following high-to-low weights::

    lin_acc_mag   1.00   primary envelope
    gyro_mag      0.80   pure-rotation supplement
    vertical/jerk 0.65   table-contact signature
    persistence   0.50   rejects in-air stop
    active_mask   0.35   state gate

Transient gates (enabled by default, individually configurable)
---------------------------------------------------------------
A hard brake in mid-air can still satisfy the scores above, so two extra
feature gates run before an event is emitted.  They are computed on a
*pre-low-pass* copy of the signal, because the 15 Hz gesture filter would
smear a rigid impact into a wide bump and destroy both its width and its
high-frequency content.

START gate: impact vs in-air stop (``DetectorConfig.start_features``)

    peak         |a_lin| peak >= 1.5 g
    width        pulse width at half maximum <= 40 ms
    vertical     signed world-vertical share of the peak >= 0.55
                 (rejects horizontal and upward in-air stops)
    hf           energy above 30 Hz around the peak >= 10 %
    ring         world-vertical sign reversals after the peak (rebound)
    post_quiet   mean |a_lin| 50-150 ms after the peak <= 60 % of the peak
    saturation   raw accelerometer clipping; only active when
                 ``acc_full_scale_g`` is configured (e.g. 2.0 for +-2 g)

STOP gate: lift vs in-air reversal (``DetectorConfig.stop_features``)

    pre_vertical_quiet   var(a_vert) in the 0.3 s before the lift <= 3 g^2
    no_recent_descent    vertical speed over the last 0.8 s > -0.25 g*s
    zero_start_velocity  |v_vert| at the lift instant <= 0.08 g*s
    post_displacement    vertical displacement after the lift >= 0.3 cm
    no_new_impact        no fresh table impact within 0.35 s of the lift
                         (a re-landing keeps the gesture open)

Every feature is a hard requirement; disable any of them by naming the
subset you trust, or disable the whole gate with an empty tuple::

    DetectorConfig(start_features=("peak", "width", "vertical"))
    DetectorConfig(stop_features=())        # previous quiet-only STOP

The defaults are calibrated at 200 Hz on the raw ``test_1.csv``; recalibrate
with the ``--impact-*`` / ``--lift-*`` options of the driver scripts.

Usage as a library
------------------
Both the offline script (``detect_online.py``) and the BLE real-time script
(``detect_realtime.py``) import this module; nothing here touches files,
sockets or the terminal::

    from gesture_detector import DetectorConfig, OnlineDetector, StreamSample

    cfg = DetectorConfig(fs=200.0)
    det = OnlineDetector(cfg)
    det.start_group(group=1, movement_id=1)
    det.process(StreamSample(1, 0.0, 1, acc, gyro, angles))   # per sample
    det.finish_group("group_end")

    for gesture in det.gestures:
        print(gesture.start_t, gesture.end_t)

Notes
-----
* ``acc`` still contains gravity unless ``DetectorConfig.already_cleaned`` is
  set, in which case it is treated as linear acceleration already.
* ``sample.t`` is group-local time in seconds; time is taken from the sample
  index (``n / fs``) for offline files and from arrival time for streaming.
* ``det.rows`` keeps one trace row per processed sample.  Streaming callers
  may trim old rows (all decisions look back at most a few seconds).
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

__all__ = [
    "CUE_WEIGHTS",
    "ACC_COLS",
    "GYRO_COLS",
    "ANGLE_COLS",
    "START_FEATURE_NAMES",
    "STOP_FEATURE_NAMES",
    "parse_feature_list",
    "DetectorConfig",
    "rpy_to_rotation",
    "CausalMedian",
    "CausalLowpass",
    "CausalHighpass",
    "RunningBaseline",
    "CausalActiveMask",
    "OnlinePreprocessor",
    "TransientAnalyzer",
    "StreamSample",
    "Gesture",
    "OnlineDetector",
]

# Official names of the configurable impact / lift feature gates.  A gate is
# only applied when its name is listed in ``DetectorConfig.start_features``
# (impact -> START) or ``DetectorConfig.stop_features`` (lift -> STOP).
START_FEATURE_NAMES = (
    "peak",          # |a_lin| peak must be large
    "width",         # pulse width at half maximum must be narrow
    "vertical",      # signed world-vertical share of the peak
    "hf",            # high-frequency energy share (broadband impact)
    "ring",          # post-impact sign reversals (bounce/ringing)
    "post_quiet",    # transient decays after the impact
    "saturation",    # accel clipping (only when acc_full_scale_g is set)
)

STOP_FEATURE_NAMES = (
    "pre_vertical_quiet",   # vertical activity near zero before the lift
    "no_recent_descent",    # no significant downward velocity before the lift
    "zero_start_velocity",  # vertical velocity ~0 at the lift instant
    "post_displacement",    # hand keeps rising after the lift
    "no_new_impact",        # no table impact right after the lift
)


def parse_feature_list(text: str, valid: Sequence[str]) -> Tuple[str, ...]:
    """Parse a comma-separated feature list, keeping the canonical order.

    Parameters:
        text: Raw option value, e.g. ``"peak, width"``.
        valid: Accepted feature names.

    Returns:
        The selected names in ``valid`` order.  An empty string, ``none`` or
        ``off`` returns an empty tuple, which disables that gate.

    Raises:
        SystemExit: When an unknown feature name is requested.

    Example:
        parse_feature_list("peak, hf", START_FEATURE_NAMES)   # ("peak", "hf")
    """
    cleaned = text.strip().lower()
    if cleaned in ("", "none", "off"):
        return ()
    wanted = {part.strip() for part in cleaned.split(",") if part.strip()}
    unknown = wanted - set(valid)
    if unknown:
        raise SystemExit(
            f"unknown feature(s): {sorted(unknown)}; valid: {list(valid)}"
        )
    return tuple(name for name in valid if name in wanted)

# Cue weights, deliberately ordered from high to low as requested.
CUE_WEIGHTS: "OrderedDict[str, float]" = OrderedDict(
    [
        ("lin_acc_mag", 1.00),
        ("gyro_mag", 0.80),
        ("vertical_jerk", 0.65),
        ("persistence", 0.50),
        ("active_mask", 0.35),
    ]
)

ACC_COLS = ["AccX(g)", "AccY(g)", "AccZ(g)"]
GYRO_COLS = ["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]
ANGLE_COLS = ["AngleX(deg)", "AngleY(deg)", "AngleZ(deg)"]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class DetectorConfig:
    """All tunable detection parameters in one place.

    Parameters:
        fs: Nominal sampling rate in Hz.  The source BLE timestamps are packet
            arrival times, so the sample index is used as the time base.
        lowpass_hz: Causal Butterworth low-pass cutoff applied after the median
            filter.  The upstream pipeline also low-passes at 15 Hz.
        median_width: Causal median-filter width in samples (3 rejects single
            sample spikes without flattening gesture peaks).
        env_tau_sec: Time constant of the exponential envelopes.
        jerk_tau_sec: Time constant of the jerk smoother.
        close_sec: Closing/hold length of the active mask.  The causal
            implementation extends an active run by this amount, which bridges
            holes shorter than ``close_sec`` without looking into the future.
        persist_sec: Post-impact window used to confirm a start.
        min_persist_frac: Minimum active fraction inside ``persist_sec``.
        min_late_frac: Minimum active fraction in the second half of
            ``persist_sec`` for a start without a strong contact spike.
        min_tail_frac: Minimum active fraction in the final ``tail_sec`` of
            ``persist_sec``; a decaying impulse tail fails this check.
        start_score_thr: Minimum weighted score for a confirmed start.
        candidate_score_thr: Pre-confirmation trigger score.
        end_confirm_sec: Quiet duration that closes a gesture.
        merge_window_sec: If activity resumes within this window after a
            provisional end, the burst is merged into the same gesture.  This
            is what keeps a late finger-lift inside the gesture interval.
        min_gesture_sec: Gestures shorter than this are treated as false starts.
        max_gesture_sec: Hard cap on one gesture; prevents a stuck ACTIVE state.
        refractory_sec: No new start immediately after an end.
        min_idle_sec: Minimum idle time before a start candidate is accepted.
        a_floor: Absolute |lin_acc| threshold floor in g.
        w_floor: Absolute |gyro| threshold floor in deg/s.
        j_floor: Absolute jerk floor in g/s.
        z_floor: Absolute vertical-acceleration floor in g.
        baseline_k: Robust multiplier on the quiet baseline MAD.
        baseline_window_sec: Length of the quiet baseline window.
        baseline_min_samples: Minimum samples before the baseline is trusted.
    """

    fs: float = 200.0
    lowpass_hz: float = 15.0
    median_width: int = 3
    env_tau_sec: float = 0.030
    jerk_tau_sec: float = 0.020

    close_sec: float = 0.050
    persist_sec: float = 0.200
    min_persist_frac: float = 0.35
    min_late_frac: float = 0.30
    min_tail_frac: float = 0.50
    tail_sec: float = 0.060
    start_score_thr: float = 0.35
    candidate_score_thr: float = 0.10
    end_confirm_sec: float = 0.300
    merge_window_sec: float = 1.100
    min_gesture_sec: float = 0.120
    max_gesture_sec: float = 2.200
    refractory_sec: float = 0.150
    min_idle_sec: float = 0.100

    a_floor: float = 0.100
    w_floor: float = 25.0
    j_floor: float = 15.0
    z_floor: float = 0.150
    baseline_k: float = 3.0
    baseline_window_sec: float = 1.000
    baseline_min_samples: int = 12

    # Bias estimation: only samples that look quiet may update the gyro bias.
    bias_window_sec: float = 1.000

    # Input handling.
    reset_gap_sec: float = 0.500
    already_cleaned: bool = False
    vertical_mode: str = "body_z"  # "body_z" or "world_z"

    # -- Impact vs in-air stop (START gate) -------------------------------
    # Only the listed feature names are evaluated; all are on by default.
    # Set to an empty tuple (or pass ``--start-features none``) to fall back
    # to the previous score-only start rule.
    start_features: Tuple[str, ...] = START_FEATURE_NAMES
    impact_pre_sec: float = 0.300   # search window before the candidate
    impact_post_sec: float = 0.200  # search window after the candidate
    impact_peak_min_g: float = 1.5  # |a_lin| peak floor for a real impact
    impact_width_max_sec: float = 0.040  # max pulse width at half maximum
    impact_vertical_ratio_min: float = 0.55  # signed a_vert / peak
    impact_hf_cutoff_hz: float = 30.0   # high-pass cutoff for the hf feature
    impact_hf_ratio_min: float = 0.10   # hf RMS / total RMS around the peak
    impact_hf_window_sec: float = 0.020  # half-width of the hf RMS window
    impact_ring_min: float = 0.0     # min sign reversals after the peak;
                                    # 0 keeps the feature non-restrictive,
                                    # raise to 1-2 when rebound is visible
    impact_ring_window_sec: float = 0.120
    impact_ring_frac: float = 0.10  # ignore reversals below this share of peak
    impact_post_quiet_delay_sec: float = 0.050
    impact_post_quiet_sec: float = 0.100
    impact_post_quiet_frac: float = 0.60  # mean |a| after / peak
    acc_full_scale_g: float = 0.0   # e.g. 2.0 for +-2 g; 0 disables clipping
    impact_median_width: int = 1    # 1 keeps the raw (sharp) impact shape
    impact_lowpass_hz: float = 0.0  # optional anti-noise low-pass, 0 = off

    # -- Lift vs in-air reversal (STOP gate) ------------------------------
    stop_features: Tuple[str, ...] = STOP_FEATURE_NAMES
    lift_pre_sec: float = 0.300     # vertical-activity window before the lift
    lift_pre_gap_sec: float = 0.050  # leave the last 50 ms out of that window
    lift_pre_vertical_var_max: float = 3.0   # var(a_vert) in g^2
    lift_descent_lookback_sec: float = 0.800
    lift_descent_speed_max: float = 0.250    # g*s of downward velocity
    lift_start_speed_max: float = 0.080      # |v_vert| at the lift instant
    lift_min_displacement_cm: float = 0.3    # rise after the lift
    lift_post_impact_sec: float = 0.350      # look for a re-landing impact
    vertical_speed_tau_sec: float = 0.500    # leaky vertical integration

    # Snippet export.
    start_pre_sec: float = 0.300
    start_post_sec: float = 0.500
    end_pre_sec: float = 0.500
    end_post_sec: float = 0.300


# ---------------------------------------------------------------------------
# Small signal-processing helpers
# ---------------------------------------------------------------------------
def rpy_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Build a ZYX intrinsic rotation matrix from roll/pitch/yaw in degrees.

    Parameters:
        roll: Rotation around the body x axis, in degrees.
        pitch: Rotation around the body y axis, in degrees.
        yaw: Rotation around the body z axis, in degrees.

    Returns:
        A ``(3, 3)`` matrix mapping body vectors to the navigation frame.

    Example:
        R = rpy_to_rotation(0.0, 0.0, 90.0)
        np.round(R @ np.array([1.0, 0.0, 0.0]), 3)   # [0, 1, 0]
    """
    r, p, y = np.radians([roll, pitch, yaw])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


class CausalMedian:
    """Causal vector median filter using a short trailing window.

    Parameters:
        width: Number of samples in the trailing median window.  Must be odd.

    Example:
        f = CausalMedian(3)
        [f(np.array([v])) for v in [0.0, 10.0, 0.0]]   # last output is 0
    """

    def __init__(self, width: int) -> None:
        if width < 1:
            raise ValueError("width must be >= 1")
        self.buffer: Deque[np.ndarray] = deque(maxlen=width)

    def __call__(self, value: np.ndarray) -> np.ndarray:
        """Filter one sample.

        Parameters:
            value: One ``(C,)`` vector.

        Returns:
            The element-wise median of the current trailing window.

        Example:
            f = CausalMedian(3); f(np.zeros(3)).shape   # (3,)
        """
        self.buffer.append(np.asarray(value, dtype=float))
        return np.median(np.vstack(self.buffer), axis=0)


class CausalLowpass:
    """Stateful causal Butterworth low-pass filter for vector channels.

    Parameters:
        fs: Sampling rate in Hz.
        cutoff_hz: Cutoff frequency in Hz.
        order: Butterworth order.

    Example:
        f = CausalLowpass(200.0, 15.0)
        f(np.ones(3)).shape     # (3,)
    """

    def __init__(self, fs: float, cutoff_hz: float, order: int = 4) -> None:
        nyquist = 0.5 * fs
        cutoff = min(max(cutoff_hz / nyquist, 1e-4), 0.99)
        self.sos = signal.butter(order, cutoff, btype="low", output="sos")
        self.states: Optional[List[np.ndarray]] = None

    def __call__(self, value: np.ndarray) -> np.ndarray:
        """Filter one sample without using any future sample.

        Parameters:
            value: One ``(C,)`` vector.

        Returns:
            The filtered ``(C,)`` vector.

        Example:
            f = CausalLowpass(200.0, 15.0)
            f(np.array([0.0, 1.0, 2.0]))
        """
        value = np.asarray(value, dtype=float)
        if self.states is None:
            self.states = [signal.sosfilt_zi(self.sos) * value[i]
                           for i in range(len(value))]
        out = np.empty_like(value)
        for i in range(len(value)):
            filtered, self.states[i] = signal.sosfilt(
                self.sos, np.array([value[i]]), zi=self.states[i]
            )
            out[i] = filtered[0]
        return out


class CausalHighpass:
    """Stateful causal Butterworth high-pass filter for one scalar channel.

    Used to isolate the broadband energy of a rigid table impact: the event is
    a few milliseconds wide, so most of its energy sits above the gesture
    band, while a smoothed muscle brake has almost none up there.

    Parameters:
        fs: Sampling rate in Hz.
        cutoff_hz: Cutoff frequency in Hz.
        order: Butterworth order.

    Example:
        f = CausalHighpass(200.0, 30.0)
        f(0.0), f(1.0)
    """

    def __init__(self, fs: float, cutoff_hz: float, order: int = 2) -> None:
        nyquist = 0.5 * fs
        cutoff = min(max(cutoff_hz / nyquist, 1e-4), 0.99)
        self.sos = signal.butter(order, cutoff, btype="high", output="sos")
        self.state: Optional[np.ndarray] = None

    def __call__(self, value: float) -> float:
        """Filter one sample without using any future sample.

        Parameters:
            value: Scalar sample.

        Returns:
            The high-passed value.

        Example:
            f = CausalHighpass(200.0, 30.0); f(0.5)
        """
        x = np.array([float(value)])
        if self.state is None:
            self.state = signal.sosfilt_zi(self.sos) * x[0]
        out, self.state = signal.sosfilt(self.sos, x, zi=self.state)
        return float(out[0])


class RunningBaseline:
    """Robust quiet-baseline tracker for one scalar feature.

    Parameters:
        window_sec: Trailing window length in seconds.
        fs: Sampling rate in Hz.
        min_samples: Minimum number of quiet samples before the estimate is
            considered valid.

    Example:
        b = RunningBaseline(1.0, 200.0)
        b.update(0.01, quiet=True); b.stats()
    """

    def __init__(self, window_sec: float, fs: float, min_samples: int) -> None:
        self.buffer: Deque[float] = deque(maxlen=max(int(window_sec * fs),
                                                    min_samples))
        self.min_samples = min_samples

    def update(self, value: float, quiet: bool) -> None:
        """Add one sample when it belongs to the quiet background.

        Parameters:
            value: Feature value.
            quiet: True when the sample may update the baseline.

        Returns:
            None.

        Example:
            b = RunningBaseline(1.0, 200.0); b.update(0.02, True)
        """
        if quiet and math.isfinite(value):
            self.buffer.append(float(value))

    def stats(self) -> Tuple[Optional[float], Optional[float]]:
        """Return the robust median and MAD-scaled spread.

        Parameters:
            None.

        Returns:
            ``(median, scale)`` or ``(None, None)`` when too few samples exist.

        Example:
            b = RunningBaseline(1.0, 200.0); b.stats()   # (None, None)
        """
        if len(self.buffer) < self.min_samples:
            return None, None
        values = np.fromiter(self.buffer, dtype=float)
        median = float(np.median(values))
        scale = float(1.4826 * np.median(np.abs(values - median)))
        return median, max(scale, 1e-9)


class CausalActiveMask:
    """Causal approximation of threshold + 0.05 s morphological closing.

    A true closing needs future samples.  Online, an active run is held for
    ``close_sec`` after its last raw active sample, which bridges holes shorter
    than ``close_sec`` when the next burst arrives.  The reported end time is
    therefore taken from the raw mask, not from this held mask.

    Parameters:
        close_sec: Hold/bridge length in seconds.
        fs: Sampling rate in Hz.

    Example:
        mask = CausalActiveMask(0.05, 200.0)
        mask.update(0.0, True); mask.update(0.02, False)   # still True
    """

    def __init__(self, close_sec: float, fs: float) -> None:
        self.close_sec = close_sec
        self.fs = fs
        self.last_raw_active_t = -math.inf

    def reset(self) -> None:
        """Clear the held state at a group boundary.

        Parameters:
            None.

        Returns:
            None.

        Example:
            CausalActiveMask(0.05, 200.0).reset()
        """
        self.last_raw_active_t = -math.inf

    def update(self, t: float, raw_active: bool) -> bool:
        """Return the held active-mask value at time ``t``.

        Parameters:
            t: Current group-local time in seconds.
            raw_active: Threshold result at this sample.

        Returns:
            True when the sample is active or within ``close_sec`` of the last
            raw active sample.

        Example:
            m = CausalActiveMask(0.05, 200.0)
            m.update(0.0, True), m.update(0.04, False)   # (True, True)
        """
        if raw_active:
            self.last_raw_active_t = t
        return bool(raw_active or (t - self.last_raw_active_t <= self.close_sec))


class OnlinePreprocessor:
    """Streaming median filter, gravity removal and low-pass filtering.

    Parameters:
        cfg: Detector configuration.

    Example:
        pre = OnlinePreprocessor(DetectorConfig())
        a_lin, gyro = pre.process(acc, gyro, angles)
    """

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.acc_median = CausalMedian(cfg.median_width)
        self.gyro_median = CausalMedian(cfg.median_width)
        self.acc_lowpass = CausalLowpass(cfg.fs, cfg.lowpass_hz)
        self.gyro_lowpass = CausalLowpass(cfg.fs, cfg.lowpass_hz)
        self.bias_buffer: Deque[np.ndarray] = deque(
            maxlen=max(int(cfg.bias_window_sec * cfg.fs), 8)
        )

    def process(
        self,
        acc: np.ndarray,
        gyro: np.ndarray,
        angles: np.ndarray,
        clean_gyro: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert one raw sample to linear acceleration and corrected gyro.

        Parameters:
            acc: Raw accelerometer ``(3,)`` in g.
            gyro: Raw gyroscope ``(3,)`` in deg/s.
            angles: Roll/pitch/yaw ``(3,)`` in degrees.
            clean_gyro: When True, subtract the current quiet gyro bias.

        Returns:
            ``(a_lin, gyro_corrected)``, both ``(3,)`` arrays.

        Example:
            a, w = OnlinePreprocessor(DetectorConfig()).process(
                np.array([0., 0., 1.]), np.zeros(3), np.zeros(3))
        """
        acc_f = self.acc_lowpass(self.acc_median(acc))
        gyro_f = self.gyro_lowpass(self.gyro_median(gyro))

        if self.cfg.already_cleaned:
            a_lin = acc_f
        else:
            rotation = rpy_to_rotation(*angles)
            gravity_body = rotation.T @ np.array([0.0, 0.0, 1.0])
            a_lin = acc_f - gravity_body

        if self.cfg.vertical_mode == "world_z":
            rotation = rpy_to_rotation(*angles)
            vertical = float((rotation @ a_lin)[2])
        else:
            vertical = float(a_lin[2])
        a_lin = np.array([a_lin[0], a_lin[1], vertical])

        if clean_gyro and self.bias_buffer:
            bias = np.median(np.vstack(self.bias_buffer), axis=0)
            gyro_f = gyro_f - bias
        return a_lin, gyro_f

    def update_gyro_bias(self, gyro: np.ndarray, quiet: bool) -> None:
        """Update the quiet gyro-bias buffer.

        Parameters:
            gyro: Raw gyroscope sample in deg/s.
            quiet: True when the sample is considered quiet.

        Returns:
            None.

        Example:
            pre = OnlinePreprocessor(DetectorConfig())
            pre.update_gyro_bias(np.zeros(3), quiet=True)
        """
        if quiet and np.all(np.isfinite(gyro)):
            self.bias_buffer.append(np.asarray(gyro, dtype=float))


# ---------------------------------------------------------------------------
# Transient (impact / lift) feature analysis
# ---------------------------------------------------------------------------
class TransientAnalyzer:
    """Causal ring buffer of *fast* transient features.

    The gesture pipeline low-passes at ~15 Hz, which flattens a table impact
    into a wide bump.  This analyzer therefore keeps its own pre-low-pass view
    of the signal (median width 1 by default) and buffers, per sample:

    * ``a_mag``   - |linear acceleration| in g
    * ``a_vert``  - signed world-vertical acceleration in g
    * ``gyro``    - |gyro| in deg/s
    * ``hf``      - high-passed ``a_mag`` (broadband impact energy)
    * ``sat``     - 1 when the raw accelerometer is clipping
    * ``v_vert``  - leaky-integrated vertical velocity (g*s)
    * ``disp``    - cumulative leaky-integrated vertical displacement (g*s^2)

    Parameters:
        cfg: Detector configuration.

    Example:
        an = TransientAnalyzer(DetectorConfig())
        an.push(0.0, acc, angles, 12.0)
        an.impact_features(-0.1, 0.1)
    """

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.dt = 1.0 / max(cfg.fs, 1e-9)
        self.median = CausalMedian(max(int(cfg.impact_median_width), 1))
        self.lowpass = (
            CausalLowpass(cfg.fs, cfg.impact_lowpass_hz)
            if cfg.impact_lowpass_hz > 0
            else None
        )
        self.highpass = (
            CausalHighpass(cfg.fs, cfg.impact_hf_cutoff_hz)
            if cfg.fs >= 4.0 * cfg.impact_hf_cutoff_hz
            else None
        )
        history = (
            cfg.lift_descent_lookback_sec
            + cfg.impact_post_sec
            + cfg.lift_post_impact_sec
            + cfg.end_confirm_sec
            + 0.5
        )
        self.rows: Deque[Dict[str, float]] = deque(
            maxlen=max(int(history * cfg.fs), 16)
        )
        self.v_vert = 0.0
        self.disp_vert = 0.0

    def reset(self) -> None:
        """Rebuild the filters and clear the buffer at a group boundary.

        Parameters:
            None.

        Returns:
            None.

        Example:
            TransientAnalyzer(DetectorConfig()).reset()
        """
        cfg = self.cfg
        self.median = CausalMedian(max(int(cfg.impact_median_width), 1))
        self.lowpass = (
            CausalLowpass(cfg.fs, cfg.impact_lowpass_hz)
            if cfg.impact_lowpass_hz > 0
            else None
        )
        self.highpass = (
            CausalHighpass(cfg.fs, cfg.impact_hf_cutoff_hz)
            if cfg.fs >= 4.0 * cfg.impact_hf_cutoff_hz
            else None
        )
        self.rows.clear()
        self.v_vert = 0.0
        self.disp_vert = 0.0

    def push(
        self,
        t: float,
        acc: np.ndarray,
        angles: np.ndarray,
        gyro_mag: float,
    ) -> None:
        """Append one raw sample and update the integrated vertical state.

        Parameters:
            t: Group-local time in seconds.
            acc: Raw accelerometer ``(3,)`` in g (gravity included unless
                ``cfg.already_cleaned``).
            angles: Roll/pitch/yaw ``(3,)`` in degrees.
            gyro_mag: |gyro| in deg/s for this sample.

        Returns:
            None.

        Example:
            an.push(0.25, np.array([0., 0., 1.]), np.zeros(3), 5.0)
        """
        cfg = self.cfg
        acc_f = self.median(np.asarray(acc, dtype=float))
        if self.lowpass is not None:
            acc_f = self.lowpass(acc_f)

        rotation = rpy_to_rotation(*angles)
        a_lin = acc_f if cfg.already_cleaned else acc_f - rotation.T @ np.array(
            [0.0, 0.0, 1.0]
        )
        a_mag = float(np.linalg.norm(a_lin))
        a_vert = float((rotation @ a_lin)[2])
        hf = self.highpass(a_mag) if self.highpass is not None else 0.0

        sat = 0.0
        if cfg.acc_full_scale_g > 0.0:
            if float(np.max(np.abs(np.asarray(acc, dtype=float)))) >= 0.98 * cfg.acc_full_scale_g:
                sat = 1.0

        decay = math.exp(-self.dt / max(cfg.vertical_speed_tau_sec, 1e-9))
        self.v_vert = (self.v_vert + a_vert * self.dt) * decay
        self.disp_vert += self.v_vert * self.dt

        self.rows.append(
            {
                "t": float(t),
                "a_mag": a_mag,
                "a_vert": a_vert,
                "gyro": float(gyro_mag),
                "hf": float(hf),
                "sat": sat,
                "v_vert": self.v_vert,
                "disp": self.disp_vert,
            }
        )

    def rows_in(self, t0: float, t1: float) -> List[Dict[str, float]]:
        """Return buffered rows inside ``[t0, t1]``.

        Parameters:
            t0: Window start in seconds.
            t1: Window end in seconds.

        Returns:
            List of feature rows in time order.

        Example:
            analyzer.rows_in(0.4, 0.6)
        """
        return [row for row in self.rows if t0 <= row["t"] <= t1]

    def row_at(self, t: float) -> Optional[Dict[str, float]]:
        """Return the buffered row closest to ``t`` (within two samples).

        Parameters:
            t: Query time in seconds.

        Returns:
            The nearest row, or ``None`` when the buffer has no close sample.

        Example:
            analyzer.row_at(0.5)
        """
        best: Optional[Dict[str, float]] = None
        best_dt = math.inf
        for row in self.rows:
            distance = abs(row["t"] - t)
            if distance < best_dt:
                best, best_dt = row, distance
        return best if best is not None and best_dt <= 2.0 * self.dt else None

    def impact_features(self, t0: float, t1: float) -> Dict[str, float]:
        """Compute transient-shape features inside ``[t0, t1]``.

        The peak sample inside the window is treated as the impact instant.
        All widths are measured on the fast signal, so a rigid-table impact
        keeps its sharp edge.

        Parameters:
            t0: Window start in seconds.
            t1: Window end in seconds.

        Returns:
            A dict with ``peak``, ``peak_t``, ``width`` (FWHM seconds),
            ``vertical`` (signed a_vert / peak), ``hf_ratio``, ``ring``,
            ``post_ratio`` and ``sat_frac``.  Empty when fewer than three
            samples are available.

        Example:
            feats = analyzer.impact_features(0.35, 0.65)
            feats["peak"], feats["width"]
        """
        rows = self.rows_in(t0, t1)
        if len(rows) < 3:
            return {}

        cfg = self.cfg
        t = np.array([row["t"] for row in rows], dtype=float)
        a = np.array([row["a_mag"] for row in rows], dtype=float)
        z = np.array([row["a_vert"] for row in rows], dtype=float)
        hf = np.array([row["hf"] for row in rows], dtype=float)
        sat = np.array([row["sat"] for row in rows], dtype=float)

        peak_idx = int(np.argmax(a))
        peak = float(a[peak_idx])
        peak_t = float(t[peak_idx])
        if peak <= 0.0:
            return {"peak": peak, "peak_t": peak_t}

        # Pulse width at half maximum, measured around the peak.
        half = 0.5 * peak
        before = np.where(a[: peak_idx + 1] <= half)[0]
        after = np.where(a[peak_idx:] <= half)[0]
        if len(before) and len(after):
            width = float(t[peak_idx + after[0]] - t[before[-1]])
        else:
            width = math.inf

        vertical = float(z[peak_idx] / peak)

        if self.highpass is not None:
            seg = np.abs(t - peak_t) <= cfg.impact_hf_window_sec
            total_rms = float(np.sqrt(np.mean(a[seg] ** 2))) if seg.any() else 0.0
            hf_rms = float(np.sqrt(np.mean(hf[seg] ** 2))) if seg.any() else 0.0
            hf_ratio = hf_rms / (total_rms + 1e-9)
        else:
            hf_ratio = math.nan

        ring_rows = [
            i for i in range(len(rows))
            if peak_t - 2.0 * self.dt <= t[i] <= peak_t + cfg.impact_ring_window_sec
        ]
        ring = 0
        if len(ring_rows) > 2:
            # Vertical rebound signature: a rebound flips the sign of a_vert
            # once or twice, an in-air brake stays single-sided.
            values = z[ring_rows]
            threshold = cfg.impact_ring_frac * peak
            signs = np.sign(values[np.abs(values) > threshold])
            if len(signs) > 1:
                ring = int(np.count_nonzero(signs[1:] != signs[:-1]))

        quiet_lo = peak_t + cfg.impact_post_quiet_delay_sec
        quiet_hi = quiet_lo + cfg.impact_post_quiet_sec
        quiet = (t >= quiet_lo) & (t <= quiet_hi)
        post_ratio = float(np.mean(a[quiet]) / peak) if quiet.any() else math.nan

        return {
            "peak": peak,
            "peak_t": peak_t,
            "width": width,
            "vertical": vertical,
            "hf_ratio": hf_ratio,
            "ring": float(ring),
            "post_ratio": post_ratio,
            "sat_frac": float(np.mean(sat)),
        }


# ---------------------------------------------------------------------------
# Streaming input
# ---------------------------------------------------------------------------
@dataclass
class StreamSample:
    """One parsed sensor row with group-local time and raw channels.

    Attributes:
        group: 1-based group index produced by separators or time gaps.
        t: Group-local time in seconds (sample index / ``fs``).
        movement_id: Source ``MovementId``, used only for reporting.
        acc: Raw accelerometer vector in g.
        gyro: Raw gyroscope vector in deg/s.
        angles: Roll/pitch/yaw vector in degrees.

    Example:
        StreamSample(1, 0.0, 1, np.zeros(3), np.zeros(3), np.zeros(3))
    """

    group: int
    t: float
    movement_id: int
    acc: np.ndarray
    gyro: np.ndarray
    angles: np.ndarray


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
@dataclass
class Gesture:
    """One detected start-to-end interval and its evidence.

    Attributes:
        group: Group index.
        movement_id: Source label, reporting only.
        start_t: Start event time in seconds.
        end_t: End event time in seconds, or None while open.
        start_score: Weighted start score.
        end_score: Weighted end score.
        start_components: Per-cue start evidence.
        end_components: Per-cue end evidence.
        end_reason: ``quiet``, ``group_end`` or ``timeout``.
        reactivations: Number of late bursts merged into this gesture.
        valid: False when the interval is shorter than ``min_gesture_sec``.

    Example:
        g = Gesture(1, 1, 0.4, 1.2)
    """

    group: int
    movement_id: int
    start_t: float
    end_t: Optional[float] = None
    start_score: float = 0.0
    end_score: float = 0.0
    start_components: Dict[str, float] = field(default_factory=dict)
    end_components: Dict[str, float] = field(default_factory=dict)
    end_reason: str = ""
    reactivations: int = 0
    valid: bool = True


class OnlineDetector:
    """Causal start/end state machine driven by the five requested cues.

    Parameters:
        cfg: Detector configuration.

    Example:
        detector = OnlineDetector(DetectorConfig())
        detector.process(StreamSample(...))
        detector.finish_group("eof")
    """

    IDLE = "IDLE"
    ACTIVE = "ACTIVE"

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.state = self.IDLE
        self.current_group: Optional[int] = None
        self.current_movement_id = 0
        self.preprocessor: Optional[OnlinePreprocessor] = None
        self.active_mask = CausalActiveMask(cfg.close_sec, cfg.fs)
        self.group_time = 0.0

        # Envelope state.  Jerk must be derived from the raw sample
        # difference, not from the already smoothed envelope, otherwise a
        # table impact is flattened into a tiny value.
        self.previous_a_mag: Optional[float] = None
        self.previous_a_z: Optional[float] = None
        self.a_env = 0.0
        self.w_env = 0.0
        self.az_env = 0.0
        self.jerk_env = 0.0
        self.jerk_z_env = 0.0

        # Quiet baselines.
        self.base_a = RunningBaseline(cfg.baseline_window_sec, cfg.fs,
                                      cfg.baseline_min_samples)
        self.base_w = RunningBaseline(cfg.baseline_window_sec, cfg.fs,
                                      cfg.baseline_min_samples)
        self.base_j = RunningBaseline(cfg.baseline_window_sec, cfg.fs,
                                      cfg.baseline_min_samples)
        self.base_z = RunningBaseline(cfg.baseline_window_sec, cfg.fs,
                                      cfg.baseline_min_samples)

        # Current thresholds, updated per sample.
        self.thr_a = cfg.a_floor
        self.thr_w = cfg.w_floor
        self.thr_j = cfg.j_floor
        self.thr_z = cfg.z_floor

        # Fast transient view used by the impact (START) and lift (STOP)
        # gates.  It keeps its own pre-low-pass signal.
        self.analyzer = TransientAnalyzer(cfg)
        self.rejected_impacts = 0
        self.rejected_lifts = 0
        self.last_impact_features: Dict[str, float] = {}
        self.last_lift_checks: Dict[str, bool] = {}

        # Event state.
        self.pending: Optional[Dict[str, float]] = None
        self.wait_release = False
        self.candidate_cooldown_until = -math.inf
        self.refractory_until = -math.inf
        self.start_t = math.nan
        self.start_score = 0.0
        self.start_components: Dict[str, float] = {}
        self.last_raw_active_t = -math.inf
        self.last_active_t = -math.inf
        self.last_gesture: Optional[Gesture] = None

        # Outputs.
        self.gestures: List[Gesture] = []
        self.rows: List[Dict[str, float]] = []
        self.group_meta: List[Dict[str, float]] = []

    # -- lifecycle ---------------------------------------------------------
    def start_group(self, group: int, movement_id: int) -> None:
        """Reset every causal state at the beginning of a group.

        Parameters:
            group: Group index.
            movement_id: Source label for reporting.

        Returns:
            None.

        Example:
            detector.start_group(1, 1)
        """
        self.current_group = group
        self.current_movement_id = movement_id
        self.preprocessor = OnlinePreprocessor(self.cfg)
        self.active_mask.reset()
        self.group_time = 0.0

        self.previous_a_mag = None
        self.previous_a_z = None
        self.a_env = 0.0
        self.w_env = 0.0
        self.az_env = 0.0
        self.jerk_env = 0.0
        self.jerk_z_env = 0.0

        self.base_a = RunningBaseline(self.cfg.baseline_window_sec,
                                      self.cfg.fs, self.cfg.baseline_min_samples)
        self.base_w = RunningBaseline(self.cfg.baseline_window_sec,
                                      self.cfg.fs, self.cfg.baseline_min_samples)
        self.base_j = RunningBaseline(self.cfg.baseline_window_sec,
                                      self.cfg.fs, self.cfg.baseline_min_samples)
        self.base_z = RunningBaseline(self.cfg.baseline_window_sec,
                                      self.cfg.fs, self.cfg.baseline_min_samples)

        self.thr_a = self.cfg.a_floor
        self.thr_w = self.cfg.w_floor
        self.thr_j = self.cfg.j_floor
        self.thr_z = self.cfg.z_floor

        self.analyzer.reset()
        self.last_impact_features = {}
        self.last_lift_checks = {}

        self.state = self.IDLE
        self.pending = None
        self.wait_release = False
        self.candidate_cooldown_until = -math.inf
        self.refractory_until = -math.inf
        self.start_t = math.nan
        self.start_score = 0.0
        self.start_components = {}
        self.last_raw_active_t = -math.inf
        self.last_active_t = -math.inf
        self.last_gesture = None

    def finish_group(self, reason: str = "group_end") -> None:
        """Finalize the current group and close any open gesture.

        Parameters:
            reason: End reason written into the gesture record.

        Returns:
            None.

        Example:
            detector.finish_group("separator")
        """
        if self.current_group is None:
            return
        if self.pending is not None:
            self._evaluate_pending(self.group_time, force=True)
        for gesture in self.gestures:
            if gesture.group == self.current_group and gesture.end_t is None:
                self.last_gesture = gesture
                self._finalize_end(self.last_raw_active_t, self.group_time, reason)
        self.state = self.IDLE
        self.group_meta.append(
            {
                "group": float(self.current_group),
                "MovementId": float(self.current_movement_id),
                "duration_s": float(self.group_time),
                "n_samples": float(
                    sum(1 for row in self.rows
                        if int(row.get("group", -1)) == self.current_group)
                ),
            }
        )
        self.current_group = None
        self.pending = None
        self.state = self.IDLE

    # -- per-sample processing --------------------------------------------
    def process(self, sample: StreamSample) -> None:
        """Run one sample through preprocessing, cues and the state machine.

        Parameters:
            sample: One :class:`StreamSample`.

        Returns:
            None.

        Example:
            detector.process(StreamSample(1, 0.0, 1, acc, gyro, ang))
        """
        if self.current_group is None:
            self.start_group(sample.group, sample.movement_id)
        elif sample.group != self.current_group:
            self.finish_group("group_end")
            self.start_group(sample.group, sample.movement_id)

        self.group_time = sample.t
        assert self.preprocessor is not None

        # The gyro bias may only be learned from samples that look quiet.
        quiet_for_bias = (
            self.state == self.IDLE
            and self.a_env < self.thr_a
            and self.w_env < self.thr_w
        )
        self.preprocessor.update_gyro_bias(sample.gyro, quiet_for_bias)

        a_lin, gyro = self.preprocessor.process(
            sample.acc, sample.gyro, sample.angles
        )
        a_mag = float(np.linalg.norm(a_lin))
        w_mag = float(np.linalg.norm(gyro))
        a_z = float(a_lin[2])

        # Fast (pre-low-pass) view for the impact / lift gates.
        self.analyzer.push(sample.t, sample.acc, sample.angles, w_mag)

        alpha = 1.0 - math.exp(-1.0 / max(self.cfg.fs * self.cfg.env_tau_sec, 1e-9))
        j_alpha = 1.0 - math.exp(
            -1.0 / max(self.cfg.fs * self.cfg.jerk_tau_sec, 1e-9)
        )
        if self.previous_a_mag is None:
            self.a_env = a_mag
            self.w_env = w_mag
            self.az_env = a_z
            self.jerk_env = 0.0
            self.jerk_z_env = 0.0
        else:
            jerk = abs(a_mag - self.previous_a_mag) * self.cfg.fs
            jerk_z = abs(a_z - self.previous_a_z) * self.cfg.fs
            self.a_env += alpha * (a_mag - self.a_env)
            self.w_env += alpha * (w_mag - self.w_env)
            self.az_env += alpha * (a_z - self.az_env)
            self.jerk_env += j_alpha * (jerk - self.jerk_env)
            self.jerk_z_env += j_alpha * (jerk_z - self.jerk_z_env)
        self.previous_a_mag = a_mag
        self.previous_a_z = a_z

        # Robust thresholds: floor plus quiet-noise margin.
        med_a, sc_a = self.base_a.stats()
        med_w, sc_w = self.base_w.stats()
        med_j, sc_j = self.base_j.stats()
        med_z, sc_z = self.base_z.stats()
        self.thr_a = max(self.cfg.a_floor,
                         (med_a or 0.0) + self.cfg.baseline_k * (sc_a or 0.0))
        self.thr_w = max(self.cfg.w_floor,
                         (med_w or 0.0) + self.cfg.baseline_k * (sc_w or 0.0))
        self.thr_j = max(self.cfg.j_floor,
                         (med_j or 0.0) + self.cfg.baseline_k * (sc_j or 0.0))
        self.thr_z = max(self.cfg.z_floor,
                         (med_z or 0.0) + self.cfg.baseline_k * (sc_z or 0.0))

        raw_active = (self.a_env > self.thr_a) or (self.w_env > self.thr_w)
        active = self.active_mask.update(sample.t, raw_active)

        # Quiet baseline only learns from samples outside activity.
        quiet = (not raw_active) and self.state == self.IDLE
        self.base_a.update(self.a_env, quiet)
        self.base_w.update(self.w_env, quiet)
        self.base_j.update(self.jerk_env, quiet)
        self.base_z.update(abs(self.az_env), quiet)

        # Normalized cues.  Each cue is clipped to [0, 1] so a huge impact
        # cannot dominate the weighted sum.
        am_norm = min(1.0, max(0.0, self.a_env / self.thr_a - 1.0))
        w_norm = min(1.0, max(0.0, self.w_env / self.thr_w - 1.0))
        contact = self._contact_score()
        base_score = (
            CUE_WEIGHTS["lin_acc_mag"] * am_norm
            + CUE_WEIGHTS["gyro_mag"] * w_norm
            + CUE_WEIGHTS["vertical_jerk"] * contact
        ) / (
            CUE_WEIGHTS["lin_acc_mag"]
            + CUE_WEIGHTS["gyro_mag"]
            + CUE_WEIGHTS["vertical_jerk"]
        )

        row = {
            "group": float(sample.group),
            "MovementId": float(sample.movement_id),
            "t": float(sample.t),
            "a_mag_raw": a_mag,
            "a_mag_env": self.a_env,
            "lin_acc_x": float(a_lin[0]),
            "lin_acc_y": float(a_lin[1]),
            "lin_acc_z": a_z,
            "gyro_mag_raw": w_mag,
            "gyro_mag_env": self.w_env,
            "gyro_x": float(gyro[0]),
            "gyro_y": float(gyro[1]),
            "gyro_z": float(gyro[2]),
            "az_env": self.az_env,
            "jerk_env": self.jerk_env,
            "jerk_z_env": self.jerk_z_env,
            "thr_a": self.thr_a,
            "thr_w": self.thr_w,
            "thr_j": self.thr_j,
            "thr_z": self.thr_z,
            "am_norm": am_norm,
            "w_norm": w_norm,
            "contact": contact,
            "base_score": base_score,
            "active_raw": float(raw_active),
            "active_mask": float(active),
            "state": 1.0 if self.state == self.ACTIVE else 0.0,
            "start_score": 0.0,
            "end_score": 0.0,
        }

        self._update_state(sample.t, raw_active, active, base_score,
                           am_norm, w_norm, contact)
        row["start_score"] = self.start_score if self.state == self.ACTIVE else 0.0
        self.rows.append(row)

    # -- cue helpers -------------------------------------------------------
    def _contact_score(self) -> float:
        """Return the vertical-contact cue in ``[0, 1]``.

        The cue needs both a positive vertical acceleration excursion and a
        jerk excursion.  A pure horizontal in-air stop has a large jerk but no
        positive vertical contact spike, so its contact score stays low.

        Parameters:
            None.

        Returns:
            Product of the clipped vertical and jerk evidence.

        Example:
            detector._contact_score()
        """
        z_evidence = min(1.0, max(0.0, self.az_env / self.thr_z - 1.0))
        j_evidence = min(
            1.0,
            max(0.0, max(self.jerk_env, self.jerk_z_env) / self.thr_j - 1.0),
        )
        return z_evidence * j_evidence

    def _release_score(self, t0: float, t1: float) -> float:
        """Return lift/release evidence in ``[0, 1]`` over a recent window.

        Parameters:
            t0: Window start in seconds.
            t1: Window end in seconds.

        Returns:
            Maximum product of absolute vertical and jerk evidence.

        Example:
            detector._release_score(end_t - 0.15, end_t + 0.10)
        """
        best = 0.0
        for row in self.rows:
            if not (t0 <= row["t"] <= t1):
                continue
            z_evidence = min(1.0, max(0.0, abs(row["az_env"]) / row["thr_z"] - 1.0))
            j_evidence = min(
                1.0,
                max(0.0, max(row["jerk_env"], row["jerk_z_env"]) / row["thr_j"] - 1.0),
            )
            best = max(best, z_evidence * j_evidence)
        return best

    def _window_rows(self, t0: float, t1: float) -> List[Dict[str, float]]:
        """Return trace rows inside ``[t0, t1]``.

        Parameters:
            t0: Window start in seconds.
            t1: Window end in seconds.

        Returns:
            List of row dictionaries in time order.

        Example:
            detector._window_rows(0.0, 0.2)
        """
        return [row for row in self.rows
                if row["group"] == self.current_group and t0 <= row["t"] <= t1]

    def _first_raw_active(self, t0: float, t1: float) -> float:
        """Find the first raw-active time inside a window.

        Parameters:
            t0: Window start in seconds.
            t1: Window end in seconds.

        Returns:
            The first time where ``active_raw`` is 1, or ``t1`` when none.

        Example:
            detector._first_raw_active(0.0, 0.2)
        """
        for row in self._window_rows(t0, t1):
            if row["active_raw"] > 0.5:
                return row["t"]
        return t1

    # -- transient gates (impact / lift) -----------------------------------
    def _impact_checks(
        self, t0: float, t1: float
    ) -> Tuple[bool, Dict[str, float]]:
        """Evaluate the configured impact features inside ``[t0, t1]``.

        Every enabled feature is a hard requirement.  When the buffer holds
        too few samples the gate is skipped (returns ``True`` with empty
        features) so a group boundary cannot silently swallow a gesture.

        Parameters:
            t0: Window start in seconds.
            t1: Window end in seconds.

        Returns:
            ``(passed, features)`` where ``features`` is the dict returned by
            :meth:`TransientAnalyzer.impact_features`.

        Example:
            detector._impact_checks(0.35, 0.65)
        """
        cfg = self.cfg
        feats = self.analyzer.impact_features(t0, t1)
        if not feats:
            return True, feats

        enabled = set(cfg.start_features)
        checks: Dict[str, bool] = {}
        if "peak" in enabled:
            checks["peak"] = feats.get("peak", 0.0) >= cfg.impact_peak_min_g
        if "width" in enabled:
            checks["width"] = feats.get("width", math.inf) <= cfg.impact_width_max_sec
        if "vertical" in enabled:
            checks["vertical"] = (
                feats.get("vertical", 0.0) >= cfg.impact_vertical_ratio_min
            )
        if "hf" in enabled and not math.isnan(feats.get("hf_ratio", math.nan)):
            checks["hf"] = feats.get("hf_ratio", 0.0) >= cfg.impact_hf_ratio_min
        if "ring" in enabled:
            checks["ring"] = feats.get("ring", 0.0) >= cfg.impact_ring_min
        if "post_quiet" in enabled and not math.isnan(
            feats.get("post_ratio", math.nan)
        ):
            checks["post_quiet"] = (
                feats.get("post_ratio", 1.0) <= cfg.impact_post_quiet_frac
            )
        if "saturation" in enabled and cfg.acc_full_scale_g > 0.0:
            checks["saturation"] = feats.get("sat_frac", 0.0) > 0.0
        return all(checks.values()), feats

    def _lift_gate(self, end_t: float, now: float) -> bool:
        """Evaluate the configured lift features for a quiet-confirmed end.

        Parameters:
            end_t: Time of the last raw-active sample (the lift instant).
            now: Current time in seconds.

        Returns:
            True when every enabled STOP feature passes.

        Example:
            detector._lift_gate(1.20, 1.50)
        """
        cfg = self.cfg
        enabled = set(cfg.stop_features)
        if not enabled:
            return True

        checks: Dict[str, bool] = {}

        if "pre_vertical_quiet" in enabled:
            pre = self.analyzer.rows_in(
                end_t - cfg.lift_pre_sec, end_t - cfg.lift_pre_gap_sec
            )
            if len(pre) >= 3:
                z = np.array([row["a_vert"] for row in pre], dtype=float)
                checks["pre_vertical_quiet"] = (
                    float(np.var(z)) <= cfg.lift_pre_vertical_var_max
                )

        if "no_recent_descent" in enabled:
            window = self.analyzer.rows_in(
                end_t - cfg.lift_descent_lookback_sec, end_t
            )
            if window:
                lowest = min(row["v_vert"] for row in window)
                checks["no_recent_descent"] = (
                    lowest >= -cfg.lift_descent_speed_max
                )

        if "zero_start_velocity" in enabled:
            row = self.analyzer.row_at(end_t)
            if row is not None:
                checks["zero_start_velocity"] = (
                    abs(row["v_vert"]) <= cfg.lift_start_speed_max
                )

        if "post_displacement" in enabled:
            start_row = self.analyzer.row_at(end_t)
            now_row = self.analyzer.row_at(now)
            if start_row is not None and now_row is not None:
                # Double integration is drift-prone and the sign of the world
                # vertical depends on the sensor frame, so the check uses the
                # *magnitude* of the rise after the lift.  1 g*s^2 = 981 cm.
                lift_cm = abs(now_row["disp"] - start_row["disp"]) * 981.0
                checks["post_displacement"] = lift_cm >= cfg.lift_min_displacement_cm

        if "no_new_impact" in enabled:
            impact_ok, feats = self._impact_checks(
                end_t, min(now, end_t + cfg.lift_post_impact_sec)
            )
            checks["no_new_impact"] = not (feats and impact_ok)

        self.last_lift_checks = checks
        return all(checks.values())

    # -- state machine -----------------------------------------------------
    def _update_state(
        self,
        t: float,
        raw_active: bool,
        active: bool,
        base_score: float,
        am_norm: float,
        w_norm: float,
        contact: float,
    ) -> None:
        """Advance the IDLE/ACTIVE state machine by one sample.

        Parameters:
            t: Current time in seconds.
            raw_active: Threshold-only activity.
            active: Causally closed activity mask.
            base_score: Weighted score without persistence.
            am_norm: Normalized acceleration cue.
            w_norm: Normalized gyro cue.
            contact: Vertical/jerk contact cue.

        Returns:
            None.

        Example:
            detector._update_state(0.5, True, True, 0.4, 0.5, 0.2, 0.1)
        """
        if self.wait_release:
            if raw_active:
                self.last_raw_active_t = t
            if t - self.last_raw_active_t >= max(0.35, self.cfg.end_confirm_sec):
                self.wait_release = False
                self.last_gesture = None
            return
        if self.pending is not None:
            self._evaluate_pending(t)

        if self.state == self.IDLE:
            if (active and self.pending is None
                    and t >= self.candidate_cooldown_until
                    and t >= self.refractory_until
                    and base_score >= self.cfg.candidate_score_thr):
                self.pending = {
                    "t": t,
                    "base_score": base_score,
                    "am_norm": am_norm,
                    "w_norm": w_norm,
                    "contact": contact,
                }
            return

        # Time out even if the user never lifts. A timed out segment cannot fire.
        if t - self.start_t >= self.cfg.max_gesture_sec:
            if raw_active:
                self.last_raw_active_t = t
            self._finalize_end(self.last_raw_active_t, t, "timeout")
            self.wait_release = True
            return
        if raw_active:
            self.last_raw_active_t = t
            self.last_active_t = t
        elif t - self.last_raw_active_t >= self.cfg.end_confirm_sec:
            reason = "quiet"
            if not self._lift_gate(self.last_raw_active_t, t):
                self.rejected_lifts += 1
                return
            self._finalize_end(self.last_raw_active_t, t, reason)

    def _evaluate_pending(self, t: float, force: bool = False) -> None:
        """Confirm or reject the pending start candidate.

        Parameters:
            t: Current time in seconds.
            force: Evaluate even when the persistence window is incomplete.

        Returns:
            None.

        Example:
            detector._evaluate_pending(0.7)
        """
        if self.pending is None:
            return
        elapsed = t - self.pending["t"]
        if elapsed < self.cfg.persist_sec and not force:
            return

        t1 = min(t, self.pending["t"] + self.cfg.persist_sec)
        if self.pending.get("follow_through"):
            if not force and elapsed < self.cfg.persist_sec + 0.25:
                return
            t1 = t
        rows = self._window_rows(self.pending["t"], t1)
        if not rows:
            self.pending = None
            return
        # Persistence uses a softer mask than the drawing activity gate: a
        # finger can land and then move only slightly, which still proves that
        # the impact produced a contact state rather than an in-air stop.
        soft_active = [
            (row["a_mag_env"] > 0.5 * row["thr_a"])
            or (row["gyro_mag_env"] > 0.5 * row["thr_w"])
            for row in rows
        ]
        persist_frac = float(np.mean(soft_active))
        late_t = self.pending["t"] + 0.5 * self.cfg.persist_sec
        # The late gate uses the raw threshold mask.  An exponential-envelope
        # tail from a short in-air pulse must not masquerade as sustained
        # drawing activity.
        late_active = [
            row["active_raw"] > 0.5
            for row in rows
            if row["t"] >= late_t
        ]
        late_frac = float(np.mean(late_active)) if late_active else 0.0
        tail_start = t1 - min(self.cfg.tail_sec, 0.5 * self.cfg.persist_sec)
        tail_active = [
            row["active_raw"] > 0.5
            for row in rows
            if row["t"] >= tail_start
        ]
        tail_frac = float(np.mean(tail_active)) if tail_active else 0.0
        max_am = max(row["am_norm"] for row in rows)
        max_w = max(row["w_norm"] for row in rows)
        max_contact = max(row["contact"] for row in rows)
        min_az = min(row["az_env"] for row in rows)
        strong = (max_contact > 0.02 or max_am > 0.25 or max_w > 0.50)

        score = (
            CUE_WEIGHTS["lin_acc_mag"] * max_am
            + CUE_WEIGHTS["gyro_mag"] * max_w
            + CUE_WEIGHTS["vertical_jerk"] * max_contact
            + CUE_WEIGHTS["persistence"] * persist_frac
            + CUE_WEIGHTS["active_mask"] * persist_frac
        ) / sum(CUE_WEIGHTS.values())

        # A clean, strong table impact is itself sufficient evidence: the
        # finger may stay still after landing (static gesture), so requiring a
        # long active tail would reject a valid start.  A small minimum of
        # persistence is still kept so an in-air stop followed by a motionless
        # hand cannot pass on the impact spike alone.
        two_sided_contact = min_az <= -0.30 * rows[0]["thr_z"]
        contact_ok = (
            max_contact >= 0.50
            and max_am >= 0.30
            and persist_frac >= 0.20
            and two_sided_contact
        )
        needed_score = self.cfg.start_score_thr * (0.80 if contact_ok else 1.00)
        sustained = (
            persist_frac >= self.cfg.min_persist_frac
            and late_frac >= self.cfg.min_late_frac
            and tail_frac >= self.cfg.min_tail_frac
        )

        # A score-passing candidate is only a real start when the transient
        # looks like a rigid table impact instead of a muscle-decellerated
        # in-air stop.  The configured features decide which checks run.
        impact_ok = True
        impact_feats: Dict[str, float] = {}
        if self.cfg.start_features:
            w0 = max(0.0, self.pending["t"] - self.cfg.impact_pre_sec)
            w1 = min(t, self.pending["t"] + self.cfg.impact_post_sec)
            impact_ok, impact_feats = self._impact_checks(w0, w1)
            self.last_impact_features = impact_feats
            # An impact at the edge may lack its falling half or post-contact
            # motion. Re-evaluate once, using the same physical thresholds.
            peak_t = impact_feats.get("peak_t", -math.inf)
            if (not force and not self.pending.get("aligned")
                    and peak_t > self.pending["t"] + 0.5 * self.cfg.persist_sec
                    and impact_feats.get("peak", 0) >= self.cfg.impact_peak_min_g
                    and impact_feats.get("vertical", 0) >= self.cfg.impact_vertical_ratio_min
                    and (not impact_ok or not (sustained or contact_ok) or score < needed_score)):
                self.pending["t"] = peak_t - 0.02
                self.pending["aligned"] = True
                return

        confirmed = (
            strong and score >= needed_score
            and (sustained or contact_ok)
        )
        # A brief pause after landing can precede the stroke. Never
        # accept an impact alone: require actual motion in the extended tail.
        if (not confirmed and not force and impact_ok and strong
                and not self.pending.get("follow_through")
                and impact_feats.get("peak", 0.) >= 1.5 * self.cfg.impact_peak_min_g
                and impact_feats.get("vertical", 0.) >= .8
                and abs(impact_feats.get("peak_t", -math.inf) - self.pending["t"]) <= .10):
            self.pending["follow_through"] = True
            return
        continuation = False
        if confirmed and not impact_ok:
            # A burst that resumes the just-finished gesture is the same
            # contact, not a new landing: the finger never left the table, so
            # no fresh impact can be required.
            recent = self.last_gesture is not None
            if recent and self.last_gesture.group == self.current_group:
                if self.last_gesture.end_t is None:
                    continuation = True
                else:
                    continuation = (
                        self.pending["t"] - self.last_gesture.end_t
                        <= self.cfg.merge_window_sec
                    )
            if not continuation:
                confirmed = False

        if confirmed:
            candidate_t = self.pending["t"]
            # The first contact sample is a better start timestamp than the
            # first acceleration rise (the hand approaches the table before
            # the finger actually lands).
            contact_rows = [row for row in rows if row["contact"] > 0.10]
            if contact_rows:
                start_t = float(contact_rows[0]["t"])
            else:
                start_t = self._first_raw_active(
                    max(0.0, candidate_t - self.cfg.close_sec), candidate_t
                )
            components = {
                "lin_acc_mag": max_am,
                "gyro_mag": max_w,
                "vertical_jerk": max_contact,
                "persistence": persist_frac,
                "late_persistence": late_frac,
                "tail_persistence": tail_frac,
                "active_mask": persist_frac,
            }
            if impact_feats:
                components.update(
                    {
                        "impact_peak": impact_feats.get("peak", 0.0),
                        "impact_width": impact_feats.get("width", math.inf),
                        "impact_vertical": impact_feats.get("vertical", 0.0),
                        "impact_hf": impact_feats.get("hf_ratio", 0.0),
                        "impact_ring": impact_feats.get("ring", 0.0),
                        "impact_post": impact_feats.get("post_ratio", 0.0),
                        "impact_sat": impact_feats.get("sat_frac", 0.0),
                    }
                )
            # A late burst may reopen a just-closed gesture, or continue a
            # gesture that is still open.  Both cases must merge instead of
            # creating a second, overlapping gesture.
            reopen_ok = (
                self.last_gesture is not None
                and self.last_gesture.group == self.current_group
                and start_t - self.last_gesture.start_t <= self.cfg.max_gesture_sec
                and (self.last_gesture.end_t is None
                     or start_t - self.last_gesture.end_t <= self.cfg.merge_window_sec)
            )
            if reopen_ok:
                self._reopen_last_gesture(start_t)
            else:
                if (self.last_gesture is not None
                        and self.last_gesture.group == self.current_group
                        and self.last_gesture.end_t is None):
                    self._finalize_end(self.last_raw_active_t, t, "new_gesture")
                gesture = Gesture(
                    group=self.current_group,
                    movement_id=self.current_movement_id,
                    start_t=start_t,
                    start_score=score,
                    start_components=components,
                    valid=(t1 - start_t) >= self.cfg.min_gesture_sec,
                )
                self.gestures.append(gesture)
                self.last_gesture = gesture
            self.state = self.ACTIVE
            self.start_t = start_t
            self.start_score = score
            self.start_components = components
            self.last_raw_active_t = max(self.last_raw_active_t, start_t)
            self.last_active_t = max(self.last_active_t, start_t)
            self.refractory_until = -math.inf
        else:
            # A rejected candidate must cool down, otherwise a noisy spike
            # retriggers on every sample of the same burst.
            if not impact_ok:
                self.rejected_impacts += 1
            self.candidate_cooldown_until = t + max(0.15, self.cfg.persist_sec)
        self.pending = None

    def _reopen_last_gesture(self, t: float) -> None:
        """Merge a late burst into the most recent gesture.

        Parameters:
            t: Current time in seconds.

        Returns:
            None.

        Example:
            detector._reopen_last_gesture(1.8)
        """
        gesture = self.last_gesture
        if gesture is None:
            return
        gesture.end_t = None
        gesture.end_reason = ""
        gesture.end_score = 0.0
        gesture.reactivations += 1
        self.state = self.ACTIVE
        self.start_t = gesture.start_t
        self.start_score = gesture.start_score
        self.start_components = gesture.start_components
        self.last_raw_active_t = max(self.last_raw_active_t, t)
        self.last_active_t = max(self.last_active_t, t)

    def _finalize_end(self, end_t: float, confirmed_t: float, reason: str) -> None:
        """Close the current gesture and record end evidence.

        Parameters:
            end_t: Time of the last raw-active sample.
            confirmed_t: Time when the end decision was made.
            reason: ``quiet``, ``timeout`` or ``group_end``.

        Returns:
            None.

        Example:
            detector._finalize_end(1.2, 1.5, "quiet")
        """
        gesture = self.last_gesture
        if gesture is None:
            self.state = self.IDLE
            return
        if not math.isfinite(end_t) or end_t <= gesture.start_t:
            end_t = gesture.start_t + max(self.cfg.min_gesture_sec, 1e-3)

        quiet = min(1.0, max(0.0, (confirmed_t - end_t)
                              / max(self.cfg.end_confirm_sec, 1e-9)))
        release = self._release_score(max(0.0, end_t - 0.15), end_t + 0.10)
        decay = 1.0 - min(1.0, self.a_env / max(self.thr_a, 1e-9))
        end_score = 0.6 * quiet + 0.25 * release + 0.15 * decay

        gesture.end_t = float(end_t)
        gesture.end_score = float(end_score)
        gesture.end_reason = reason
        gesture.end_components = {
            "quiet": quiet,
            "release": release,
            "decay": decay,
        }
        gesture.valid = (gesture.end_t - gesture.start_t) >= self.cfg.min_gesture_sec
        self.state = self.IDLE
        self.refractory_until = confirmed_t + self.cfg.refractory_sec
        self.pending = None

    # -- reporting ---------------------------------------------------------
    def run(self, stream: Iterable[Optional[StreamSample]]) -> None:
        """Consume a whole stream and finalize every group.

        Parameters:
            stream: Iterable of samples with ``None`` group-flush markers.

        Returns:
            None.

        Example:
            detector.run(iter([sample, None]))
        """
        for item in stream:
            if item is None:
                self.finish_group("group_end")
            else:
                self.process(item)
        self.finish_group("group_end")
