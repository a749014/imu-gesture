"""Numpy-only replacements for the SciPy and PyWavelets calls used by the app.

Chaquopy does not ship SciPy or PyWavelets for Python 3.11 on Android.  This
module provides the small subset that ``gesture_detector.py`` and
``live_features.py`` import (``scipy.signal``, ``scipy.ndimage``,
``scipy.stats`` and ``pywt``) and registers it in ``sys.modules`` before those
two modules are imported.  Every public function mirrors the signature and
behaviour of the corresponding SciPy / PyWavelets function for the inputs used
by the backend.
"""
from __future__ import annotations

import math
import sys
import types

import numpy as np

# ---------------------------------------------------------------------------
# scipy.signal
# ---------------------------------------------------------------------------


def lfilter_zi(b, a) -> np.ndarray:
    """Compute the transposed-direct-form-II steady-state initial state.

    Parameters:
        b: Numerator coefficients.
        a: Denominator coefficients.

    Returns:
        State vector of length ``max(len(a), len(b)) - 1``.

    Example:
        lfilter_zi([1.0, 0.5], [1.0, -0.2])
    """
    b = np.atleast_1d(np.asarray(b, dtype=float))
    a = np.atleast_1d(np.asarray(a, dtype=float))
    while a.shape[0] > 1 and a[0] == 0.0:
        a = a[1:]
    if a.size < 1:
        raise ValueError("There must be at least one nonzero `a` coefficient.")
    if a[0] != 1.0:
        b = b / a[0]
        a = a / a[0]
    n = max(a.shape[0], b.shape[0])
    if a.shape[0] < n:
        a = np.concatenate((a, np.zeros(n - a.shape[0])))
    if b.shape[0] < n:
        b = np.concatenate((b, np.zeros(n - b.shape[0])))
    if n <= 1:
        return np.zeros(0, dtype=float)
    companion = np.zeros((n - 1, n - 1), dtype=float)
    companion[0, :] = -a[1:]
    for index in range(1, n - 1):
        companion[index, index - 1] = 1.0
    system = np.eye(n - 1) - companion.T
    rhs = b[1:] - a[1:] * b[0]
    return np.linalg.solve(system, rhs)


def sosfilt_zi(sos) -> np.ndarray:
    """Compute initial states for cascaded second-order sections.

    Parameters:
        sos: Array of shape ``(n_sections, 6)``.

    Returns:
        Array of shape ``(n_sections, 2)``.

    Example:
        sosfilt_zi(np.array([[1.0, 0.0, 0.0, 1.0, -0.5, 0.0]]))
    """
    sos = np.asarray(sos, dtype=float)
    n_sections = sos.shape[0]
    zi = np.empty((n_sections, 2), dtype=float)
    scale = 1.0
    for section in range(n_sections):
        b = sos[section, :3]
        a = sos[section, 3:]
        zi[section] = scale * lfilter_zi(b, a)
        scale *= float(np.sum(b) / np.sum(a))
    return zi


def sosfilt(sos, x, zi=None):
    """Filter ``x`` through cascaded second-order sections.

    Parameters:
        sos: Array of shape ``(n_sections, 6)``.
        x: One-dimensional input signal.
        zi: Optional initial states of shape ``(n_sections, 2)``.

    Returns:
        Filtered ``y`` or ``(y, zf)`` when ``zi`` is provided.

    Example:
        y = sosfilt(sos, np.arange(10.0))
    """
    sos = np.asarray(sos, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("sosfilt compat only supports 1-D signals")
    n_sections = sos.shape[0]
    if zi is None:
        states = np.zeros((n_sections, 2), dtype=float)
    else:
        states = np.array(zi, dtype=float, copy=True).reshape(n_sections, 2)
    y = np.empty_like(x, dtype=float)
    for index in range(x.size):
        value = x[index]
        for section in range(n_sections):
            b0, b1, b2, a0, a1, a2 = sos[section]
            if a0 != 1.0:
                b0, b1, b2, a1, a2 = (
                    b0 / a0,
                    b1 / a0,
                    b2 / a0,
                    a1 / a0,
                    a2 / a0,
                )
            state0 = states[section, 0]
            state1 = states[section, 1]
            out = b0 * value + state0
            states[section, 0] = b1 * value - a1 * out + state1
            states[section, 1] = b2 * value - a2 * out
            value = out
        y[index] = value
    if zi is None:
        return y
    return y, states


def _odd_ext(x: np.ndarray, edge: int) -> np.ndarray:
    """Apply SciPy's odd extension at both ends of a 1-D signal.

    Parameters:
        x: Input signal.
        edge: Number of samples to append on each side.

    Returns:
        Extended signal of length ``len(x) + 2 * edge``.

    Example:
        _odd_ext(np.array([1.0, 2.0, 3.0]), 2)
    """
    if edge < 1:
        return x
    if edge > x.shape[0] - 1:
        raise ValueError("extension length too large")
    left = 2.0 * x[0] - x[edge:0:-1]
    right = 2.0 * x[-1] - x[-2 : -(edge + 2) : -1]
    return np.concatenate((left, x, right))


def sosfiltfilt(sos, x, padtype="odd", padlen=None):
    """Forward-backward zero-phase filtering with second-order sections.

    Parameters:
        sos: Array of shape ``(n_sections, 6)``.
        x: One-dimensional input signal.
        padtype: Extension type; the backend uses ``"odd"``.
        padlen: Optional pad length; defaults to SciPy's ``3 * ntaps``.

    Returns:
        Filtered signal with the same length as ``x``.

    Example:
        y = sosfiltfilt(sos, np.arange(100.0))
    """
    sos = np.asarray(sos, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("sosfiltfilt compat only supports 1-D signals")
    n_sections = sos.shape[0]
    ntaps = 2 * n_sections + 1
    ntaps -= min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    edge = ntaps * 3 if padlen is None else int(padlen)
    if x.shape[0] <= edge:
        raise ValueError("input length must be greater than padlen")
    if edge > 0:
        if padtype == "odd":
            ext = _odd_ext(x, edge)
        elif padtype == "constant":
            ext = np.concatenate((np.full(edge, x[0]), x, np.full(edge, x[-1])))
        elif padtype == "even":
            ext = np.concatenate((x[edge - 1 :: -1], x, x[-2 : -(edge + 2) : -1]))
        else:
            ext = np.concatenate((x, x[::-1]))[: x.shape[0] + 2 * edge]
    else:
        ext = x
    zi = sosfilt_zi(sos)
    y, _ = sosfilt(sos, ext, zi=zi * ext[0])
    y_back, _ = sosfilt(sos, y[::-1], zi=zi * y[-1])
    y = y_back[::-1]
    if edge > 0:
        y = y[edge:-edge]
    return y


def _butter_zpk(order: int, wn: float, btype: str):
    """Build digital Butterworth zeros/poles/gain for the compatibility layer.

    Parameters:
        order: Filter order.
        wn: Normalised cutoff in ``(0, 1)``.
        btype: ``"low"`` or ``"high"``.

    Returns:
        ``(zeros, poles, gain)`` after the bilinear transform.

    Example:
        _butter_zpk(4, 0.15, "low")
    """
    m = np.arange(-order + 1, order, 2, dtype=float)
    z = np.array([], dtype=complex)
    p = -np.exp(1j * np.pi * m / (2 * order))
    k = 1.0
    fs_proto = 2.0
    warped = 2.0 * fs_proto * math.tan(math.pi * wn / fs_proto)
    if btype in ("low", "lowpass"):
        degree = order
        z = warped * z
        p = warped * p
        k = k * warped**degree
    elif btype in ("high", "highpass"):
        degree = len(p) - len(z)
        z_hp = warped / z if z.size else np.array([], dtype=complex)
        p_hp = warped / p
        z_hp = np.concatenate((z_hp, np.zeros(degree, dtype=complex)))
        k_hp = k * float(np.real(np.prod(-z) / np.prod(-p)))
        z, p, k = z_hp, p_hp, k_hp
    else:
        raise ValueError(f"unsupported btype: {btype}")
    fs2 = 2.0 * fs_proto
    z_z = (fs2 + z) / (fs2 - z)
    p_z = (fs2 + p) / (fs2 - p)
    rel_degree = len(p) - len(z)
    if rel_degree > 0:
        z_z = np.concatenate((z_z, -np.ones(rel_degree, dtype=complex)))
    k_z = k * float(np.real(np.prod(fs2 - z) / np.prod(fs2 - p)))
    return z_z, p_z, k_z


def _pair_groups(points):
    """Group conjugate and real points into sections of at most two.

    Parameters:
        points: Complex or real zero/pole locations.

    Returns:
        List of tuples, each containing one or two points.

    Example:
        _pair_groups(np.array([-1.0, 1j, -1j]))
    """
    points = list(np.asarray(points, dtype=complex))
    used = [False] * len(points)
    groups = []
    singles = []
    for i, value in enumerate(points):
        if used[i]:
            continue
        used[i] = True
        if abs(value.imag) > 1e-12:
            partner = None
            for j in range(i + 1, len(points)):
                if not used[j] and abs(points[j] - np.conj(value)) < 1e-8:
                    partner = j
                    break
            if partner is not None:
                used[partner] = True
                groups.append((value, points[partner]))
            else:
                groups.append((value, np.conj(value)))
        else:
            singles.append(value.real)
    for i in range(0, len(singles), 2):
        if i + 1 < len(singles):
            groups.append((singles[i], singles[i + 1]))
        else:
            groups.append((singles[i],))
    return groups


def _zpk2sos(z, p, k):
    """Convert zeros, poles and gain to second-order sections.

    Parameters:
        z: Zero locations.
        p: Pole locations.
        k: Overall gain.

    Returns:
        Array of shape ``(n_sections, 6)``.

    Example:
        _zpk2sos(np.array([-1.0, -1.0]), np.array([0.5j, -0.5j]), 0.1)
    """
    zero_groups = _pair_groups(z)
    pole_groups = _pair_groups(p)
    n_sections = max(len(zero_groups), len(pole_groups), 1)
    while len(zero_groups) < n_sections:
        zero_groups.append(())
    while len(pole_groups) < n_sections:
        pole_groups.append(())
    sections = []
    for index in range(n_sections):
        b = np.array([1.0], dtype=complex)
        for value in zero_groups[index]:
            b = np.convolve(b, np.array([1.0, -complex(value)]))
        a = np.array([1.0], dtype=complex)
        for value in pole_groups[index]:
            a = np.convolve(a, np.array([1.0, -complex(value)]))
        b = np.asarray(np.real_if_close(b), dtype=float)
        a = np.asarray(np.real_if_close(a), dtype=float)
        b = np.pad(b, (0, max(0, 3 - b.size)))[:3]
        a = np.pad(a, (0, max(0, 3 - a.size)))[:3]
        if index == 0:
            b = b * float(k)
        sections.append([b[0], b[1], b[2], a[0], a[1], a[2]])
    soc = np.asarray(sections, dtype=float)
    # Normalise each section so a0 == 1.
    soc[:, 3:] = soc[:, 3:] / soc[:, 3:4]
    return soc


def butter(order, wn, btype="low", analog=False, output="sos", fs=None):
    """Design a Butterworth filter using only numpy.

    Parameters:
        order: Filter order.
        wn: Normalised cutoff frequency, or cutoff in Hz when ``fs`` is set.
        btype: ``"low"`` or ``"high"``.
        analog: Unsupported; kept for signature compatibility.
        output: Only ``"sos"`` is supported.
        fs: Optional sampling rate in Hz.

    Returns:
        Second-order section matrix.

    Example:
        sos = butter(4, 0.15, btype="low", output="sos")
    """
    if analog:
        raise NotImplementedError("analog Butterworth design is not supported")
    if output != "sos":
        raise NotImplementedError("only output='sos' is supported")
    wn = float(wn)
    if fs is not None:
        wn = wn / (float(fs) / 2.0)
    if not (0.0 < wn < 1.0):
        raise ValueError("digital filter critical frequencies must be 0 < Wn < 1")
    z, p, k = _butter_zpk(int(order), wn, btype)
    return _zpk2sos(z, p, k)


def _local_maxima_1d(x: np.ndarray) -> np.ndarray:
    """Find interior local maxima, collapsing plateaus to a midpoint.

    Parameters:
        x: One-dimensional signal.

    Returns:
        Integer array of peak indices.

    Example:
        _local_maxima_1d(np.array([0.0, 1.0, 0.0]))
    """
    n = x.size
    peaks = []
    index = 1
    while index < n - 1:
        if x[index] > x[index - 1]:
            end = index
            while end + 1 < n and x[end + 1] == x[index]:
                end += 1
            if end < n - 1 and x[end] > x[end + 1]:
                peaks.append((index + end) // 2)
            index = end + 1
        else:
            index += 1
    return np.asarray(peaks, dtype=np.intp)


def _select_by_peak_distance(peaks, priority, distance):
    """Keep the highest peaks that are at least ``distance`` apart.

    Parameters:
        peaks: Peak indices.
        priority: Priority value (usually height) for each peak.
        distance: Minimum allowed index separation.

    Returns:
        Boolean keep mask with the same shape as ``peaks``.

    Example:
        _select_by_peak_distance(np.array([1, 4]), np.array([2.0, 1.0]), 5)
    """
    n = len(peaks)
    if n == 0:
        return np.zeros(0, dtype=bool)
    # Match SciPy: sort ascending by priority (default quicksort) and walk
    # backwards so higher peaks are kept first; ties follow the same order.
    order = np.argsort(np.asarray(priority, dtype=float))[::-1]
    keep = np.zeros(n, dtype=bool)
    kept = []
    for idx in order:
        position = int(peaks[idx])
        if any(abs(position - other) < distance for other in kept):
            continue
        keep[idx] = True
        kept.append(position)
    return keep


def _peak_prominences(x, peaks):
    """Compute prominence and base indices for each peak.

    Parameters:
        x: One-dimensional signal.
        peaks: Peak indices.

    Returns:
        ``(prominences, left_bases, right_bases)`` arrays.

    Example:
        _peak_prominences(np.array([0., 1., 0.]), np.array([1]))
    """
    prominences = np.empty(len(peaks), dtype=float)
    left_bases = np.empty(len(peaks), dtype=np.intp)
    right_bases = np.empty(len(peaks), dtype=np.intp)
    n = x.size
    for k, peak in enumerate(peaks):
        peak = int(peak)
        peak_value = x[peak]
        left_min = peak_value
        left_base = peak
        i = peak - 1
        while i >= 0 and x[i] <= peak_value:
            if x[i] < left_min:
                left_min = x[i]
                left_base = i
            i -= 1
        right_min = peak_value
        right_base = peak
        i = peak + 1
        while i < n and x[i] <= peak_value:
            if x[i] < right_min:
                right_min = x[i]
                right_base = i
            i += 1
        prominences[k] = peak_value - max(left_min, right_min)
        left_bases[k] = left_base
        right_bases[k] = right_base
    return prominences, left_bases, right_bases


def _peak_widths(x, peaks, rel_height, prominences, left_bases, right_bases):
    """Compute peak widths at ``rel_height`` times prominence.

    Parameters:
        x: One-dimensional signal.
        peaks: Peak indices.
        rel_height: Relative height in ``0..1``.
        prominences: Prominence of each peak.
        left_bases: Left base index of each peak.
        right_bases: Right base index of each peak.

    Returns:
        ``(widths, width_heights, left_ips, right_ips)``.

    Example:
        _peak_widths(np.array([0., 2., 1., 2., 0.]), np.array([1]),
                     0.5, np.array([2.0]), np.array([0]), np.array([4]))
    """
    widths = np.empty(len(peaks), dtype=float)
    width_heights = np.empty(len(peaks), dtype=float)
    left_ips = np.empty(len(peaks), dtype=float)
    right_ips = np.empty(len(peaks), dtype=float)
    for k, peak in enumerate(peaks):
        peak = int(peak)
        height = x[peak] - prominences[k] * rel_height
        width_heights[k] = height
        left_ip = float(left_bases[k])
        for j in range(peak - 1, int(left_bases[k]) - 1, -1):
            if x[j] <= height:
                denom = x[j + 1] - x[j]
                left_ip = j + (height - x[j]) / denom if denom != 0 else float(j)
                break
        right_ip = float(right_bases[k])
        for j in range(peak + 1, int(right_bases[k]) + 1):
            if x[j] <= height:
                denom = x[j - 1] - x[j]
                right_ip = j - (height - x[j]) / denom if denom != 0 else float(j)
                break
        left_ips[k] = left_ip
        right_ips[k] = right_ip
        widths[k] = right_ip - left_ip
    return widths, width_heights, left_ips, right_ips


def _unpack_bounds(value, data):
    """Split a SciPy-style scalar or ``(min, max)`` condition into bounds.

    Parameters:
        value: Scalar, 2-tuple, or ``None``.
        data: Signal values used to resolve ``None`` bounds.

    Returns:
        ``(lower, upper)`` with ``-inf`` / ``+inf`` for open bounds.

    Example:
        _unpack_bounds(0.5, np.zeros(3))
    """
    if isinstance(value, tuple):
        lower, upper = value
    else:
        lower, upper = value, None
    if lower is None:
        lower = -np.inf
    if upper is None:
        upper = np.inf
    return float(lower), float(upper)


def find_peaks(
    x,
    height=None,
    threshold=None,
    distance=None,
    prominence=None,
    width=None,
    wlen=None,
    rel_height=0.5,
    plateau_size=None,
):
    """Find local maxima with optional prominence, distance and width filters.

    Parameters:
        x: One-dimensional signal.
        height: Optional height bounds (unused by the backend).
        threshold: Optional threshold bounds (unused by the backend).
        distance: Optional minimum distance between peaks.
        prominence: Optional prominence bounds.
        width: Optional width bounds; ``0`` keeps all positive widths.
        wlen: Ignored; full-signal prominence is used.
        rel_height: Relative height for width calculation.
        plateau_size: Ignored.

    Returns:
        ``(peaks, properties)`` with ``prominences`` and ``widths`` keys.

    Example:
        peaks, props = find_peaks(signal, prominence=0.1, distance=5, width=0)
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if distance is not None and distance < 1:
        raise ValueError("`distance` must be greater or equal to 1")
    peaks = _local_maxima_1d(x)
    properties = {}
    if height is not None:
        lows, highs = _unpack_bounds(height, x)
        keep = (x[peaks] >= lows) & (x[peaks] <= highs)
        peaks = peaks[keep]
    if distance is not None:
        keep = _select_by_peak_distance(peaks, x[peaks], distance)
        peaks = peaks[keep]
    if prominence is not None or width is not None:
        prom, left_bases, right_bases = _peak_prominences(x, peaks)
        properties["prominences"] = prom
        properties["left_bases"] = left_bases
        properties["right_bases"] = right_bases
    if prominence is not None:
        lows, highs = _unpack_bounds(prominence, x)
        keep = (properties["prominences"] >= lows) & (
            properties["prominences"] <= highs
        )
        peaks = peaks[keep]
        properties = {key: value[keep] for key, value in properties.items()}
    if width is not None:
        widths, heights, left_ips, right_ips = _peak_widths(
            x,
            peaks,
            rel_height,
            properties["prominences"],
            properties["left_bases"],
            properties["right_bases"],
        )
        properties.update(
            {
                "widths": widths,
                "width_heights": heights,
                "left_ips": left_ips,
                "right_ips": right_ips,
            }
        )
        lows, highs = _unpack_bounds(width, x)
        keep = (widths >= lows) & (widths <= highs)
        peaks = peaks[keep]
        properties = {key: value[keep] for key, value in properties.items()}
    return peaks, properties


# ---------------------------------------------------------------------------
# scipy.ndimage
# ---------------------------------------------------------------------------


def _shifted_morph(values, structure, mode):
    """Apply a one-dimensional binary morphological filter.

    Parameters:
        values: Boolean input array.
        structure: One-dimensional boolean structuring element.
        mode: ``"dilation"`` or ``"erosion"``.

    Returns:
        Boolean output array.

    Example:
        _shifted_morph(np.array([0, 1, 0], dtype=bool),
                       np.ones(3, dtype=bool), "dilation")
    """
    values = np.asarray(values, dtype=bool).ravel()
    structure = np.asarray(structure, dtype=bool).ravel()
    n = values.size
    k = structure.size
    # SciPy centred the structuring element at (k - 1) // 2 for dilation and
    # at k // 2 for erosion; the two differ by one for even-sized elements.
    if mode == "dilation":
        left = (k - 1) // 2
        out = np.zeros(n, dtype=bool)
        for offset in range(-left, k - left):
            if not structure[offset + left]:
                continue
            shifted = np.zeros(n, dtype=bool)
            if offset >= 0:
                if offset < n:
                    shifted[: n - offset] = values[offset:]
            else:
                shifted[-offset:] = values[: n + offset]
            out |= shifted
        return out
    left = k // 2
    out = np.ones(n, dtype=bool)
    for offset in range(-left, k - left):
        if not structure[offset + left]:
            continue
        shifted = np.zeros(n, dtype=bool)
        if offset >= 0:
            if offset < n:
                shifted[: n - offset] = values[offset:]
        else:
            shifted[-offset:] = values[: n + offset]
        out &= shifted
    return out


def binary_closing(input, structure=None, iterations=1, output=None, origin=0,
                   mask=None, border_value=0, brute_force=False, **kwargs):
    """Binary closing (dilation followed by erosion) for one-dimensional data.

    Parameters:
        input: Boolean input array.
        structure: One-dimensional boolean structuring element.
        iterations: Number of repeats; only 1 is used by the backend.
        output: Ignored.
        origin: Ignored (centre alignment matches SciPy).
        mask: Ignored.
        border_value: Value outside the array; SciPy uses 0 in the backend.
        brute_force: Ignored.

    Returns:
        Boolean array with the closed mask.

    Example:
        binary_closing(np.array([0, 1, 0], dtype=bool), np.ones(3, dtype=bool),
                       border_value=0)
    """
    values = np.asarray(input, dtype=bool)
    if structure is None:
        structure = np.ones(3, dtype=bool)
    structure = np.asarray(structure, dtype=bool)
    result = values
    for _ in range(max(1, int(iterations))):
        # Match SciPy's binary_dilation followed by binary_erosion.
        dilated = _shifted_morph(result, structure, "dilation")
        result = _shifted_morph(dilated, structure, "erosion")
    return result


def uniform_filter1d(input, size, axis=-1, output=None, mode="reflect", cval=0.0,
                     origin=0):
    """One-dimensional moving-average filter with edge padding.

    Parameters:
        input: Input array.
        size: Window length.
        axis: Axis along which to filter; only 1-D is used.
        output: Ignored.
        mode: Only ``"nearest"`` is used by the backend; other modes fall back
            to edge padding as well.
        cval: Fill value for ``constant`` mode.
        origin: Window origin offset.

    Returns:
        Filtered float array with the same shape as ``input``.

    Example:
        uniform_filter1d(np.arange(5.0), size=3, mode="nearest")
    """
    values = np.asarray(input, dtype=float)
    if values.ndim != 1:
        raise ValueError("uniform_filter1d compat only supports 1-D arrays")
    size = int(size)
    if size < 1:
        raise ValueError("size must be positive")
    left = size // 2 + int(origin)
    right = size - left - 1
    if mode == "constant":
        padded = np.pad(values, (left, right), mode="constant", constant_values=cval)
    else:
        padded = np.pad(values, (left, right), mode="edge")
    kernel = np.ones(size, dtype=float) / float(size)
    return np.convolve(padded, kernel, mode="valid")


# ---------------------------------------------------------------------------
# scipy.stats
# ---------------------------------------------------------------------------


def skew(a, axis=0, bias=True, nan_policy="propagate"):
    """Compute the third central moment divided by the cubed standard deviation.

    Parameters:
        a: Input values.
        axis: Ignored (one-dimensional input is used).
        bias: Whether to use the biased population moment.
        nan_policy: Kept for signature compatibility.

    Returns:
        Skewness as a float; NaN when variance is zero.

    Example:
        skew(np.array([1.0, 2.0, 3.0, 10.0]))
    """
    values = np.asarray(a, dtype=float).ravel()
    n = values.size
    if n == 0:
        return float("nan")
    mean = values.mean()
    diff = values - mean
    m2 = np.mean(diff**2)
    m3 = np.mean(diff**3)
    if m2 == 0.0:
        return float("nan")
    result = m3 / m2**1.5
    if not bias:
        if n < 3:
            return float("nan")
        result *= math.sqrt(n * (n - 1)) / (n - 2)
    return float(result)


def kurtosis(a, axis=0, fisher=True, bias=True, nan_policy="propagate"):
    """Compute the fourth central moment divided by squared variance.

    Parameters:
        a: Input values.
        axis: Ignored (one-dimensional input is used).
        fisher: Subtract 3 when True (SciPy default).
        bias: Whether to use the biased population moment.
        nan_policy: Kept for signature compatibility.

    Returns:
        Kurtosis as a float; NaN when variance is zero.

    Example:
        kurtosis(np.array([1.0, 2.0, 3.0, 10.0]))
    """
    values = np.asarray(a, dtype=float).ravel()
    n = values.size
    if n == 0:
        return float("nan")
    mean = values.mean()
    diff = values - mean
    m2 = np.mean(diff**2)
    m4 = np.mean(diff**4)
    if m2 == 0.0:
        return float("nan")
    result = m4 / m2**2
    if not bias:
        if n < 4:
            return float("nan")
        result = ((n + 1) * result - 3 * (n - 1)) * (n - 1) / ((n - 2) * (n - 3))
    if fisher:
        result -= 3.0
    return float(result)


# ---------------------------------------------------------------------------
# pywt subset (db4, symmetric mode)
# ---------------------------------------------------------------------------

_DB4_DEC_LO = np.array(
    [
        -0.010597401785069032,
        0.0328830116668852,
        0.030841381835560764,
        -0.18703481171909309,
        -0.027983769416859854,
        0.6308807679298589,
        0.7148465705529157,
        0.2303778133088965,
    ],
    dtype=float,
)
_DB4_DEC_HI = np.array(
    [
        -0.2303778133088965,
        0.7148465705529157,
        -0.6308807679298589,
        -0.027983769416859854,
        0.18703481171909309,
        0.030841381835560764,
        -0.0328830116668852,
        -0.010597401785069032,
    ],
    dtype=float,
)
_DB4_REC_LO = np.array(
    [
        0.2303778133088965,
        0.7148465705529157,
        0.6308807679298589,
        -0.027983769416859854,
        -0.18703481171909309,
        0.030841381835560764,
        0.0328830116668852,
        -0.010597401785069032,
    ],
    dtype=float,
)
_DB4_REC_HI = np.array(
    [
        -0.010597401785069032,
        -0.0328830116668852,
        0.030841381835560764,
        0.18703481171909309,
        -0.027983769416859854,
        -0.6308807679298589,
        0.7148465705529157,
        -0.2303778133088965,
    ],
    dtype=float,
)


class Wavelet:
    """Minimal db4 wavelet descriptor compatible with PyWavelets' interface."""

    def __init__(self, name="db4"):
        """Create a wavelet descriptor for the db4 family.

        Parameters:
            name: Wavelet name; only ``"db4"`` is supported.

        Returns:
            None.

        Example:
            w = Wavelet("db4")
        """
        if name not in ("db4", "db4_"):
            if name == "db4_":
                name = "db4"
            else:
                raise ValueError(
                    f"compat pywt only provides the db4 wavelet (got {name!r})"
                )
        self.name = "db4"
        self.dec_len = 8
        self.dec_lo = _DB4_DEC_LO
        self.dec_hi = _DB4_DEC_HI
        self.rec_lo = _DB4_REC_LO
        self.rec_hi = _DB4_REC_HI


def _as_wavelet(wavelet) -> Wavelet:
    """Return a Wavelet object from a name or existing descriptor.

    Parameters:
        wavelet: Name string or Wavelet-like object.

    Returns:
        Wavelet descriptor.

    Example:
        _as_wavelet("db4")
    """
    if isinstance(wavelet, Wavelet):
        return wavelet
    if hasattr(wavelet, "dec_len"):
        return wavelet
    return Wavelet(str(wavelet))


def dwt_max_level(data_len, filter_len) -> int:
    """Return the maximum useful decomposition level.

    Parameters:
        data_len: Number of samples.
        filter_len: Filter length or Wavelet object.

    Returns:
        Non-negative integer level.

    Example:
        dwt_max_level(400, 8)  # 5
    """
    if isinstance(filter_len, Wavelet):
        filter_len = filter_len.dec_len
    elif hasattr(filter_len, "dec_len"):
        filter_len = filter_len.dec_len
    filter_len = int(filter_len)
    if data_len < 1 or filter_len < 2:
        return 0
    return max(0, int(math.floor(math.log2(float(data_len) / (filter_len - 1)))))


def _sym_index(indices: np.ndarray, n: int) -> np.ndarray:
    """Map arbitrary indices through half-sample symmetric extension.

    Parameters:
        indices: Integer indices, possibly negative or >= ``n``.
        n: Signal length.

    Returns:
        Valid indices in ``0..n-1``.

    Example:
        _sym_index(np.array([-1, 0, 3]), 3)
    """
    period = 2 * n
    mapped = np.mod(indices, period)
    return np.where(mapped >= n, period - 1 - mapped, mapped)


def _dwt_1d(data: np.ndarray, wavelet) -> tuple[np.ndarray, np.ndarray]:
    """Single-level one-dimensional DWT with symmetric extension.

    Parameters:
        data: Input signal.
        wavelet: Wavelet name or descriptor.

    Returns:
        ``(cA, cD)`` coefficient arrays.

    Example:
        cA, cD = _dwt_1d(np.arange(16.0), "db4")
    """
    wave = _as_wavelet(wavelet)
    data = np.asarray(data, dtype=float).ravel()
    n = data.size
    if n < 1:
        raise ValueError("input data must not be empty")
    out_len = (n + wave.dec_len - 1) // 2
    k = np.arange(out_len, dtype=np.int64)
    c_a = np.zeros(out_len, dtype=float)
    c_d = np.zeros(out_len, dtype=float)
    for m in range(wave.dec_len):
        indices = _sym_index(2 * k + 1 - m, n)
        values = data[indices]
        c_a += wave.dec_lo[m] * values
        c_d += wave.dec_hi[m] * values
    return c_a, c_d


def _idwt_1d(c_a, c_d, wavelet) -> np.ndarray:
    """Single-level inverse DWT matching PyWavelets' symmetric output length.

    Parameters:
        c_a: Approximation coefficients.
        c_d: Detail coefficients.
        wavelet: Wavelet name or descriptor.

    Returns:
        Reconstructed real signal array.

    Example:
        _idwt_1d(cA, cD, "db4")
    """
    wave = _as_wavelet(wavelet)
    c_a = np.asarray(c_a, dtype=float).ravel()
    c_d = np.zeros_like(c_a) if c_d is None else np.asarray(c_d, dtype=float).ravel()
    m = c_a.size
    length = wave.dec_len
    out_len = 2 * m - length + 2
    if out_len <= 0:
        raise ValueError("coefficient arrays too short for this wavelet")
    out = np.zeros(out_len, dtype=float)
    for k in range(m):
        for j in range(length):
            index = 2 * k + j - (length - 2)
            if 0 <= index < out_len:
                out[index] += (
                    c_a[k] * wave.rec_lo[j] + c_d[k] * wave.rec_hi[j]
                )
    return out


def wavedec(data, wavelet, mode="symmetric", level=None, axis=-1):
    """Multilevel one-dimensional DWT returning ``[cAn, cDn, ..., cD1]``.

    Parameters:
        data: Input signal.
        wavelet: Wavelet name or descriptor.
        mode: Only symmetric mode is implemented.
        level: Decomposition level; defaults to the maximum useful level.
        axis: Ignored (one-dimensional input is used).

    Returns:
        List of coefficient arrays.

    Example:
        coeffs = wavedec(np.arange(400.0), "db4", level=4)
    """
    wave = _as_wavelet(wavelet)
    values = np.asarray(data, dtype=float).ravel()
    if level is None:
        level = dwt_max_level(values.size, wave.dec_len)
    level = int(level)
    if level < 0:
        raise ValueError("level must be non-negative")
    details = []
    approx = values
    for _ in range(level):
        approx, detail = _dwt_1d(approx, wave)
        details.append(detail)
    return [approx] + details[::-1]


def waverec(coeffs, wavelet, mode="symmetric", axis=-1):
    """Multilevel one-dimensional inverse DWT.

    Parameters:
        coeffs: ``[cAn, cDn, ..., cD1]`` coefficient arrays.
        wavelet: Wavelet name or descriptor.
        mode: Only symmetric mode is implemented.
        axis: Ignored (one-dimensional input is used).

    Returns:
        Reconstructed signal array.

    Example:
        x = waverec(wavedec(signal, "db4", level=4), "db4")
    """
    wave = _as_wavelet(wavelet)
    if len(coeffs) == 1:
        return np.asarray(coeffs[0], dtype=float)
    approx = np.asarray(coeffs[0], dtype=float).ravel()
    for detail in coeffs[1:]:
        detail_arr = np.asarray(detail, dtype=float).ravel()
        if approx.size == detail_arr.size + 1:
            approx = approx[: detail_arr.size]
        elif approx.size != detail_arr.size:
            raise ValueError("coefficient shape mismatch")
        approx = _idwt_1d(approx, detail_arr, wave)
    return approx


def threshold(data, value, mode="soft", substitute=0):
    """Threshold wavelet coefficients using soft or hard thresholding.

    Parameters:
        data: Input coefficients.
        value: Threshold magnitude.
        mode: ``"soft"`` or ``"hard"``.
        substitute: Replacement value for hard thresholding.

    Returns:
        Thresholded array.

    Example:
        threshold(np.array([-2.0, 0.5, 2.0]), 1.0, mode="soft")
    """
    values = np.asarray(data, dtype=float)
    value = float(value)
    if mode == "soft":
        magnitude = np.abs(values)
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.where(magnitude > value, (magnitude - value) / magnitude, 0.0)
        return np.where(value == 0.0, values, scaled * values)
    if mode == "hard":
        return np.where(np.abs(values) >= value, values, substitute)
    raise ValueError(f"unsupported threshold mode: {mode}")


class WaveletPacket:
    """Minimal wavelet-packet tree used by ``live_features.wavelet_features``."""

    def __init__(self, data, wavelet, mode="symmetric", maxlevel=None):
        """Build a full wavelet-packet tree up to ``maxlevel``.

        Parameters:
            data: Input signal.
            wavelet: Wavelet name or descriptor.
            mode: Only symmetric mode is implemented.
            maxlevel: Maximum decomposition depth.

        Returns:
            None.

        Example:
            wp = WaveletPacket(np.arange(400.0), "db4", maxlevel=3)
        """
        self.wavelet = _as_wavelet(wavelet)
        if maxlevel is None:
            maxlevel = dwt_max_level(np.asarray(data).size, self.wavelet.dec_len)
        self.maxlevel = int(maxlevel)
        root = types.SimpleNamespace(data=np.asarray(data, dtype=float).ravel(), path="")
        self._levels = [[root]]
        for _depth in range(self.maxlevel):
            previous = self._levels[-1]
            current = []
            for node in previous:
                approx, detail = _dwt_1d(node.data, self.wavelet)
                current.append(
                    types.SimpleNamespace(data=approx, path=node.path + "a")
                )
                current.append(
                    types.SimpleNamespace(data=detail, path=node.path + "d")
                )
            self._levels.append(current)

    def get_level(self, level, order="natural"):
        """Return nodes at one decomposition level.

        Parameters:
            level: Depth in the packet tree.
            order: ``"natural"`` or ``"freq"`` (Gray-code frequency order).

        Returns:
            List of node objects with a ``data`` array.

        Example:
            nodes = wp.get_level(3, order="freq")
        """
        nodes = self._levels[int(level)]
        if order == "natural":
            return nodes
        count = len(nodes)
        order_indices = [index ^ (index >> 1) for index in range(count)]
        return [nodes[index] for index in order_indices]


# ---------------------------------------------------------------------------
# Module registration
# ---------------------------------------------------------------------------


def install() -> None:
    """Register the compatibility modules in ``sys.modules``.

    Returns:
        None.

    Example:
        import compat; compat.install()
    """
    scipy_module = types.ModuleType("scipy")
    signal_module = types.ModuleType("scipy.signal")
    ndimage_module = types.ModuleType("scipy.ndimage")
    stats_module = types.ModuleType("scipy.stats")
    pywt_module = types.ModuleType("pywt")

    signal_module.butter = butter
    signal_module.sosfilt = sosfilt
    signal_module.sosfiltfilt = sosfiltfilt
    signal_module.sosfilt_zi = sosfilt_zi
    signal_module.find_peaks = find_peaks
    signal_module.lfilter_zi = lfilter_zi

    ndimage_module.binary_closing = binary_closing
    ndimage_module.uniform_filter1d = uniform_filter1d

    stats_module.skew = skew
    stats_module.kurtosis = kurtosis

    pywt_module.Wavelet = Wavelet
    pywt_module.dwt_max_level = dwt_max_level
    pywt_module.wavedec = wavedec
    pywt_module.waverec = waverec
    pywt_module.threshold = threshold
    pywt_module.WaveletPacket = WaveletPacket

    scipy_module.signal = signal_module
    scipy_module.ndimage = ndimage_module
    scipy_module.stats = stats_module
    scipy_module.__path__ = []
    pywt_module.__path__ = []

    sys.modules["scipy"] = scipy_module
    sys.modules["scipy.signal"] = signal_module
    sys.modules["scipy.ndimage"] = ndimage_module
    sys.modules["scipy.stats"] = stats_module
    sys.modules["pywt"] = pywt_module
