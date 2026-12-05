from __future__ import annotations

import argparse
import bisect
import json
import mimetypes
import os
import tempfile
import threading
import time
import traceback
import webbrowser
import zipfile
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODEL_PATH = ROOT / "models" / "best_resnet1d_imu.pth"
METRICS_PATH = ROOT / "metrics" / "metrics_summary.json"

import sys
sys.path.insert(0, str(ROOT / "model"))
from imu_model import load_checkpoint, load_feature_bundle, normalize_inputs  # noqa: E402
from live_features import extract_window_features  # noqa: E402
from ble_bridge import BLE_SDK_AVAILABLE, BLE_SDK_ERROR, BleBridge  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not MODEL_PATH.exists():
    raise SystemExit(f"模型权重不存在：{MODEL_PATH}")

MODEL, CHECKPOINT = load_checkpoint(str(MODEL_PATH), device=DEVICE)
CLASSES = [int(x) for x in CHECKPOINT["classes"]]
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}


def json_bytes(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def predict_bundle(zip_path: Path, filename: str) -> dict:
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("上传文件不是有效的 ZIP 压缩包。")
    sequence, global_features, labels, sequence_names, global_names = load_feature_bundle(
        zip_path, require_labels=False
    )

    if sequence_names != CHECKPOINT["sequence_channels"]:
        raise ValueError("序列特征列与训练模型不一致。请上传训练时同结构的 features 特征包。")
    if global_names != CHECKPOINT["global_features"]:
        raise ValueError("全局特征列与训练模型不一致。请上传训练时同结构的 features 特征包。")
    if sequence.shape[1:] != (int(CHECKPOINT["in_channels"]), 400):
        raise ValueError(f"序列输入形状不正确：{sequence.shape[1:]}，期望 (22, 400)。")
    if global_features.shape[1] != int(CHECKPOINT["global_dim"]):
        raise ValueError(f"全局特征维度不正确：{global_features.shape[1]}，期望 382。")
    if len(sequence) == 0:
        raise ValueError("特征包中没有可识别的数据行。")

    stats = (
        np.asarray(CHECKPOINT["seq_mean"], dtype=np.float32).reshape(1, -1, 1),
        np.asarray(CHECKPOINT["seq_std"], dtype=np.float32).reshape(1, -1, 1),
        np.asarray(CHECKPOINT["global_mean"], dtype=np.float32).reshape(1, -1),
        np.asarray(CHECKPOINT["global_std"], dtype=np.float32).reshape(1, -1),
    )

    all_probs = []
    batch_size = 64
    with torch.inference_mode():
        for start in range(0, len(sequence), batch_size):
            end = min(start + batch_size, len(sequence))
            seq_norm, global_norm = normalize_inputs(
                sequence[start:end], global_features[start:end], stats
            )
            logits = MODEL(
                torch.from_numpy(seq_norm).to(DEVICE),
                torch.from_numpy(global_norm).to(DEVICE),
            )
            all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    class_ids = np.asarray(CLASSES, dtype=np.int64)
    top_order = np.argsort(-probs, axis=1)
    pred_ids = class_ids[top_order[:, 0]]
    confidence = probs[np.arange(len(probs)), top_order[:, 0]]
    label_present = bool(np.any(labels >= 0))
    valid_labels = labels >= 0
    label_match_rate = (
        float(np.mean(pred_ids[valid_labels] == labels[valid_labels]))
        if label_present and np.any(valid_labels) else None
    )

    results = []
    for i in range(len(probs)):
        top3 = [
            {
                "movement_id": int(class_ids[j]),
                "probability": round(float(probs[i, j]), 6),
            }
            for j in top_order[i, :3]
        ]
        row = {
            "row_index": int(i),
            "predicted_MovementId": int(pred_ids[i]),
            "confidence": round(float(confidence[i]), 6),
            "top3": top3,
        }
        if labels[i] >= 0:
            row["true_MovementId"] = int(labels[i])
            row["correct"] = bool(labels[i] == pred_ids[i])
        results.append(row)

    class_counts = {
        str(c): int(np.sum(pred_ids == c))
        for c in CLASSES
    }
    return {
        "ok": True,
        "file_name": filename,
        "n": int(len(sequence)),
        "has_labels": label_present,
        "label_match_rate": label_match_rate,
        "average_confidence": round(float(np.mean(confidence)), 6),
        "classes": CLASSES,
        "class_counts": class_counts,
        "device": DEVICE,
        "results": results,
    }


class LiveInferenceEngine:
    """Streaming 2 s @ 200 Hz window inference for Bluetooth IMU samples.

    The browser pushes batches of ``[ax, ay, az, gx, gy, gz, roll, pitch, yaw]``
    samples (g, deg/s, deg) together with a monotonically increasing millisecond
    timeline. The engine keeps a short ring buffer, resamples every 2 s window
    onto a strict 200 Hz grid (400 points), builds the exact 22 + 382 model
    input with :mod:`live_features`, and slides forward by ``step_sec``.

    A single shared engine is used because the demo has one sensor and one
    browser tab. All state mutation is protected by an ``RLock``.
    """

    def __init__(
        self,
        model,
        checkpoint,
        device="cpu",
        fs=200.0,
        window_sec=2.0,
        step_sec=0.5,
        threshold=0.55,
    ):
        """Create the engine and freeze the checkpoint metadata it depends on.

        Parameters:
            model: Loaded ``ResNet1D`` in eval mode.
            checkpoint: Checkpoint dict with class list, feature names and
                normalisation statistics.
            device: Torch device string.
            fs: Uniform sampling rate in Hz (model training rate).
            window_sec: Window length in seconds (2 s = 400 points).
            step_sec: Default hop between consecutive windows.
            threshold: Confidence below which the demo reports no gesture.

        Example:
            engine = LiveInferenceEngine(model, ckpt, "cpu")
        """
        self.model = model
        self.device = device
        self.fs = float(fs)
        self.window_sec = float(window_sec)
        self.n_out = int(round(self.fs * self.window_sec))
        self.sequence_names = list(checkpoint["sequence_channels"])
        self.global_names = list(checkpoint["global_features"])
        self.classes = [int(x) for x in checkpoint["classes"]]
        self._stats = (
            np.asarray(checkpoint["seq_mean"], np.float32).reshape(1, -1, 1),
            np.asarray(checkpoint["seq_std"], np.float32).reshape(1, -1, 1),
            np.asarray(checkpoint["global_mean"], np.float32).reshape(1, -1),
            np.asarray(checkpoint["global_std"], np.float32).reshape(1, -1),
        )
        self.step_sec = float(step_sec)
        self.threshold = float(threshold)
        self.gravity_by = None
        self._lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self._reset_state()

    def _reset_state(self) -> None:
        """Drop every buffered sample and every scheduled window position."""
        self.times: list[float] = []
        self.acc: list[tuple[float, float, float]] = []
        self.gyro: list[tuple[float, float, float]] = []
        self.ang: list[tuple[float, float, float]] = []
        self.next_end_ms: float | None = None
        self.received = 0
        self.windows = 0
        self.last: dict | None = None
        self.arrivals: deque[tuple[float, int]] = deque()
        self.session: str | None = None

    def reset(self, step_sec=None, threshold=None, session=None) -> dict:
        """Clear the stream buffer and optionally apply new UI settings.

        Parameters:
            step_sec: New hop in seconds, or None to keep the current value.
            threshold: New no-gesture confidence threshold, or None.
            session: New browser session id stored for mismatch detection.

        Returns:
            Fresh status dictionary.

        Example:
            engine.reset(step_sec=0.25)
        """
        with self._lock:
            self._apply_settings(step_sec, threshold, None)
            self._reset_state()
            self.session = session
            return self.status()

    def configure(self, step_sec=None, threshold=None, gravity_by=None) -> dict:
        """Update live configuration without clearing buffered samples.

        Parameters:
            step_sec: Hop between windows in seconds (0.05..2.0).
            threshold: Confidence threshold in 0..1.
            gravity_by: ``'auto'``, ``'angle'`` or ``'lowpass'``.

        Returns:
            Updated status dictionary.

        Example:
            engine.configure(step_sec=0.5, threshold=0.6)
        """
        with self._lock:
            self._apply_settings(step_sec, threshold, gravity_by)
            return self.status()

    def _apply_settings(self, step_sec, threshold, gravity_by) -> None:
        """Validate and store settings shared by reset/configure.

        Parameters:
            step_sec: Hop length in seconds or None.
            threshold: Confidence threshold or None.
            gravity_by: Gravity-removal mode or None.

        Returns:
            None.

        Example:
            engine._apply_settings(0.5, None, "auto")
        """
        if step_sec is not None:
            value = float(step_sec)
            if not np.isfinite(value) or value <= 0:
                raise ValueError("step_sec 必须是正数。")
            self.step_sec = float(min(2.0, max(0.05, value)))
        if threshold is not None:
            value = float(threshold)
            if not np.isfinite(value):
                raise ValueError("threshold 必须是 0~1 之间的数字。")
            self.threshold = float(min(1.0, max(0.0, value)))
        if gravity_by is not None:
            mode = str(gravity_by).lower()
            if mode == "auto":
                self.gravity_by = None
            elif mode in ("angle", "lowpass"):
                self.gravity_by = mode
            else:
                raise ValueError("gravity_by 只能是 auto / angle / lowpass。")

    def _measured_rate(self) -> float | None:
        """Estimate the true pushed sample rate from wall-clock arrivals.

        Returns:
            Samples per second over the last few seconds, or None while the
            measurement window is still too short.

        Example:
            rate = engine._measured_rate()
        """
        if len(self.arrivals) < 2:
            return None
        t0, n0 = self.arrivals[0]
        t1, n1 = self.arrivals[-1]
        if t1 - t0 <= 0.25:
            return None
        return float((n1 - n0) / (t1 - t0))

    @staticmethod
    def _interp(src, values, grid):
        """Linearly interpolate one channel and tolerate all-NaN input.

        Parameters:
            src: Increasing source times in seconds.
            values: Source values, possibly containing NaN.
            grid: Destination time grid in seconds.

        Returns:
            ``len(grid)`` interpolated values.

        Example:
            LiveInferenceEngine._interp(np.arange(3.0), np.arange(3.0), [0.0, 2.0])
        """
        values = np.asarray(values, float)
        good = np.isfinite(values)
        if good.sum() >= 2:
            return np.interp(grid, src[good], values[good])
        if good.any():
            return np.full(grid.shape, values[good][0], dtype=float)
        return np.zeros(grid.shape, dtype=float)

    def _build_window(self, start_ms, end_ms):
        """Select and resample the samples inside one window.

        Parameters:
            start_ms: Window start on the synthetic millisecond timeline.
            end_ms: Window end (exclusive upper bound tolerance).

        Returns:
            ``(acc, gyro, ang, sample_count)`` with ``(400, 3)`` arrays, or
            None when the buffer does not cover enough of the window.

        Example:
            win = engine._build_window(0.0, 2000.0)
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

    def _predict_window(self, acc, gyro, ang, start_ms, end_ms, sample_count, model_id="kpy") -> dict:
        """Build features and run the ResNet-1D on one resampled window.

        Parameters:
            acc: ``(400, 3)`` acceleration in g.
            gyro: ``(400, 3)`` angular velocity in deg/s.
            ang: ``(400, 3)`` attitude angles in degrees.
            start_ms: Window start time.
            end_ms: Window end time.
            sample_count: Number of raw samples that covered the window.

        Returns:
            Detection dictionary ready for JSON serialisation.

        Example:
            det = engine._predict_window(acc, gyro, ang, 0.0, 2000.0, 390)
        """
        t0 = time.perf_counter()
        sequence, glob, meta = extract_window_features(
            acc,
            gyro,
            ang,
            self.sequence_names,
            self.global_names,
            fs=self.fs,
            gravity_by=self.gravity_by,
        )
        if model_id == "kpy":
            seq_norm, glob_norm = normalize_inputs(
                sequence[None], glob[None], self._stats
            )
            with self._infer_lock:
                with torch.inference_mode():
                    logits = self.model(
                        torch.from_numpy(seq_norm).to(self.device),
                        torch.from_numpy(glob_norm).to(self.device),
                    )
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            classes = self.classes
        else:
            if meta['gravity_by'] == 'angle':
                linear = remove_gravity(acc, ang, 1.0)
            else:
                linear = acc - lowpass_gravity_estimate(acc, self.fs)
            inputs = np.column_stack((linear * 9.80665, np.deg2rad(gyro))).astype(np.float32)
            probs = other_models.load(model_id)(inputs)
            classes = range(1, 11)
        order = np.argsort(-probs)[:3]
        best = int(order[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        det = {
            "model_id": model_id,
            "predicted_MovementId": int(classes[best]),
            "confidence": round(float(probs[best]), 6),
            "top3": [
                {
                    "movement_id": int(classes[int(i)]),
                    "probability": round(float(probs[int(i)]), 6),
                }
                for i in order
            ],
            "is_gesture": bool(float(probs[best]) >= self.threshold),
            "threshold": self.threshold,
            "window_start_ms": round(float(start_ms), 3),
            "window_end_ms": round(float(end_ms), 3),
            "window_start_s": round(float(start_ms) / 1000.0, 3),
            "window_end_s": round(float(end_ms) / 1000.0, 3),
            "samples_in_window": int(sample_count),
            "latency_ms": round(float(latency_ms), 2),
        }
        det.update(meta)
        return det

    def push(self, samples, times=None, device_rate=None, session=None, model_id="kpy") -> dict:
        """Append a Bluetooth batch and emit every window that became ready.

        Parameters:
            samples: ``(N, 9)`` list of ``[ax, ay, az, gx, gy, gz, r, p, y]``.
            times: Optional ``(N,)`` millisecond timeline. When omitted, a
                200 Hz (or ``device_rate``) timeline is synthesised.
            device_rate: Nominal sensor output rate used for fallback times.
            session: Browser session id; a different id clears the buffer.

        Returns:
            JSON-ready response with the newly computed detections.

        Example:
            engine.push([[0, 0, 1, 0, 0, 0, 0, 0, 0]], [1000])
        """
        arr = np.asarray(samples, dtype=float)
        if arr.size == 0:
            return self._push_response([], session)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError("samples 必须是 N×9 的数组（前 6 列加速度/角速度）。")
        if len(arr) > 5000:
            raise ValueError("单次推送样本过多（上限 5000）。")
        n = len(arr)
        rate = self.fs
        if device_rate is not None:
            try:
                value = float(device_rate)
                if np.isfinite(value) and value > 1:
                    rate = float(min(500.0, max(20.0, value)))
            except (TypeError, ValueError):
                pass
        if times is None:
            fallback_times = True
            timeline = np.zeros(n, dtype=float)
        else:
            fallback_times = False
            timeline = np.asarray(times, dtype=float).ravel()
            if len(timeline) != n:
                raise ValueError("times 长度必须与 samples 行数一致。")

        with self._lock:
            if fallback_times:
                last = self.times[-1] if self.times else -1000.0 / rate
                timeline = last + (np.arange(1, n + 1) * 1000.0 / rate)
            if session and self.session and session != self.session:
                self._reset_state()
            if session:
                self.session = session
            win_ms = self.window_sec * 1000.0
            step_ms = self.step_sec * 1000.0
            last_time = self.times[-1] if self.times else None
            fallback = last_time if last_time is not None else 0.0

            for row, t_raw in zip(arr, timeline):
                if not np.isfinite(row[:6]).all():
                    continue
                t = float(t_raw)
                if not np.isfinite(t):
                    t = fallback + 1000.0 / rate
                if last_time is not None and t <= last_time:
                    t = last_time + 1000.0 / self.fs
                if len(row) >= 9 and np.isfinite(row[6:9]).all():
                    angle = (float(row[6]), float(row[7]), float(row[8]))
                else:
                    angle = (np.nan, np.nan, np.nan)
                self.times.append(t)
                self.acc.append((float(row[0]), float(row[1]), float(row[2])))
                self.gyro.append((float(row[3]), float(row[4]), float(row[5])))
                self.ang.append(angle)
                self.received += 1
                last_time = t
                fallback = t

            now = time.time()
            self.arrivals.append((now, self.received))
            while self.arrivals and now - self.arrivals[0][0] > 3.0:
                self.arrivals.popleft()

            if self.times:
                keep_from = self.times[-1] - (self.window_sec + 3.0) * 1000.0
                drop = bisect.bisect_left(self.times, keep_from)
                if drop > 0:
                    del self.times[:drop]
                    del self.acc[:drop]
                    del self.gyro[:drop]
                    del self.ang[:drop]
                if self.next_end_ms is None:
                    self.next_end_ms = self.times[0] + win_ms

            detections = []
            attempts = 0
            while (
                self.times
                and self.next_end_ms is not None
                and self.times[-1] >= self.next_end_ms
                and attempts < 4
            ):
                start_ms = self.next_end_ms - win_ms
                window = self._build_window(start_ms, self.next_end_ms)
                if window is None:
                    self.next_end_ms += step_ms
                    attempts += 1
                    continue
                det = self._predict_window(
                    window[0], window[1], window[2], start_ms, self.next_end_ms, window[3], model_id
                )
                detections.append(det)
                self.windows += 1
                self.last = det
                self.next_end_ms += step_ms
                attempts += 1

            if (
                self.times
                and self.next_end_ms is not None
                and self.times[-1] - self.next_end_ms > 6.0 * step_ms
            ):
                # The inference thread fell behind: jump to the live edge
                # instead of replaying a long backlog of stale windows.
                self.next_end_ms = self.times[-1] - win_ms + step_ms

            return self._push_response(detections, session)

    def _push_response(self, detections, session) -> dict:
        """Assemble the common push response payload.

        Parameters:
            detections: Newly computed window detections.
            session: Session id echoed back to the browser.

        Returns:
            JSON-ready dict.

        Example:
            engine._push_response([], "abc")
        """
        buffered_seconds = (
            (self.times[-1] - self.times[0]) / 1000.0 if len(self.times) >= 2 else 0.0
        )
        next_in = None
        if self.next_end_ms is not None and self.times:
            next_in = max(0.0, self.next_end_ms - self.times[-1])
        rate = self._measured_rate()
        return {
            "ok": True,
            "session": session,
            "received": self.received,
            "buffered": len(self.times),
            "buffered_seconds": round(float(buffered_seconds), 3),
            "windows": self.windows,
            "detections": detections,
            "last": self.last,
            "measured_rate": round(float(rate), 2) if rate is not None else None,
            "next_window_in_ms": next_in,
            "config": {
                "fs": self.fs,
                "window_sec": self.window_sec,
                "window_samples": self.n_out,
                "step_sec": self.step_sec,
                "threshold": self.threshold,
                "gravity_by": self.gravity_by or "auto",
            },
        }

    def predict_arrays(self, acc, gyro, ang, model_id="kpy") -> dict:
        """Run one externally supplied window without touching the buffer.

        Parameters:
            acc: ``(400, 3)`` or ``(3, 400)`` acceleration in g.
            gyro: Same shape, angular velocity in deg/s.
            ang: Same shape, attitude angles in degrees (or NaN).

        Returns:
            Detection dictionary.

        Example:
            engine.predict_arrays(acc, gyro, ang)
        """
        def _arr(values):
            a = np.asarray(values, dtype=float)
            if a.shape == (3, self.n_out):
                a = a.T
            if a.shape != (self.n_out, 3):
                raise ValueError(
                    f"window arrays must be ({self.n_out}, 3); got {a.shape}"
                )
            return a

        return self._predict_window(
            _arr(acc), _arr(gyro), _arr(ang), 0.0, self.window_sec * 1000.0, self.n_out, model_id
        )

    def status(self) -> dict:
        """Return the current streaming state for the UI/diagnostics.

        Returns:
            JSON-ready status dict.

        Example:
            engine.status()["windows"]
        """
        with self._lock:
            buffered_seconds = (
                (self.times[-1] - self.times[0]) / 1000.0
                if len(self.times) >= 2
                else 0.0
            )
            next_in = None
            if self.next_end_ms is not None and self.times:
                next_in = max(0.0, self.next_end_ms - self.times[-1])
            rate = self._measured_rate()
            return {
                "ok": True,
                "fs": self.fs,
                "window_sec": self.window_sec,
                "window_samples": self.n_out,
                "step_sec": self.step_sec,
                "threshold": self.threshold,
                "gravity_by": self.gravity_by or "auto",
                "received": self.received,
                "buffered": len(self.times),
                "buffered_seconds": round(float(buffered_seconds), 3),
                "windows": self.windows,
                "measured_rate": round(float(rate), 2) if rate is not None else None,
                "next_window_in_ms": next_in,
                "last": self.last,
            }


LIVE = LiveInferenceEngine(MODEL, CHECKPOINT, DEVICE)
# Server-side BLE fallback: used when the browser has no Web Bluetooth. It owns
# the BWT901BLE5.0_python_sdk session and pushes samples into LIVE directly.
BRIDGE = BleBridge(LIVE)


sys.path.append(str(Path(__file__).resolve().parents[2] / "cyber-demo"))
from model_registry import registry as other_models
from live_features import remove_gravity, lowpass_gravity_estimate

class Handler(BaseHTTPRequestHandler):
    server_version = "ResNet1D-IMU-Demo/1.0"

    def log_message(self, fmt: str, *args) -> None:
        """Print request logs except the high-rate live push endpoint."""
        if "/api/live/push" in (fmt % args):
            return
        print("[http]", fmt % args)

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_static(self, request_path: str) -> None:
        rel = "index.html" if request_path in ("", "/") else unquote(request_path).lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not target.is_relative_to(WEB_DIR.resolve()) or not target.is_file():
            self.send_error(404, "Not Found")
            return
        data = target.read_bytes()
        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix.lower() == ".zip":
            content_type = "application/zip"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def read_json_body(self, max_bytes: int = 8 * 1024 * 1024) -> dict:
        """Read and decode a JSON request body.

        Parameters:
            max_bytes: Maximum accepted body size.

        Returns:
            Decoded dict (empty dict for an empty body).

        Example:
            payload = self.read_json_body()
        """
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > max_bytes:
            raise ValueError("请求体过大。")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8") or "{}")
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象。")
        return data

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path == "/api/models":
            return self.send_json({"models": {"kpy": "KPY · ResNet-1D", **{key: spec["name"] for key, spec in other_models.config["models"].items()}}})
        if path == "/api/health":
            return self.send_json({
                "ok": True,
                "model_loaded": MODEL is not None,
                "device": DEVICE,
                "model": "ResNet-1D",
                "ble_sdk_available": BLE_SDK_AVAILABLE,
                "ble_sdk_error": BLE_SDK_ERROR,
                "live": LIVE.status(),
            })
        if path == "/api/ble/status":
            return self.send_json(BRIDGE.status())
        if path == "/api/ble/poll":
            query = parse_qs(urlparse(self.path).query)
            session = (query.get("session") or [None])[0]
            try:
                cursor = int(float((query.get("cursor") or ["0"])[0]))
            except ValueError:
                cursor = 0
            try:
                since_t = float((query.get("since_t") or ["0"])[0])
            except ValueError:
                since_t = 0.0
            return self.send_json(BRIDGE.poll(session, cursor, since_t))
        if path in ("/api/live/config", "/api/live/status"):
            payload = LIVE.status()
            payload["classes"] = CLASSES
            return self.send_json(payload)
        if path == "/api/model_info":
            return self.send_json({
                "ok": True,
                "model": "ResNet-1D + Global Feature MLP",
                "device": DEVICE,
                "classes": CLASSES,
                "sequence_channels": int(CHECKPOINT["in_channels"]),
                "time_steps": 400,
                "global_features": int(CHECKPOINT["global_dim"]),
                "sample_rate": LIVE.fs,
                "window_sec": LIVE.window_sec,
                "step_sec": LIVE.step_sec,
                "threshold": LIVE.threshold,
                "best_epoch": CHECKPOINT.get("best_epoch"),
                "metrics": {
                    "test_accuracy": METRICS.get("test_accuracy"),
                    "test_macro_f1": METRICS.get("test_macro_f1"),
                    "validation_accuracy": METRICS.get("validation_accuracy"),
                    "data_samples": METRICS.get("data_samples"),
                    "train_samples": METRICS.get("train_samples"),
                    "validation_samples": METRICS.get("validation_samples"),
                    "test_samples": METRICS.get("test_samples"),
                    "subject_disjoint_test": METRICS.get("subject_disjoint_test"),
                },
            })
        if path.startswith("/api/"):
            return self.send_json({"ok": False, "error": "未知 API 接口。"}, 404)
        return self.send_static(path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/predict_features":
            return self._handle_predict_features()
        if path == "/api/live/push":
            return self._handle_live_push()
        if path == "/api/live/reset":
            return self._handle_live_reset()
        if path == "/api/live/config":
            return self._handle_live_config()
        if path == "/api/live/predict_window":
            return self._handle_live_window()
        if path == "/api/ble/connect":
            return self._handle_ble_connect()
        if path == "/api/ble/disconnect":
            return self.send_json(BRIDGE.stop())
        if path == "/api/ble/command":
            return self._handle_ble_command()
        if path == "/api/ble/pause":
            return self._handle_ble_pause()
        if path == "/api/ble/scan":
            return self._handle_ble_scan()
        return self.send_json({"ok": False, "error": "未知 API 接口。"}, 404)

    def _handle_ble_connect(self) -> None:
        """Start a server-side BLE session through the bundled Python SDK."""
        try:
            payload = self.read_json_body()
            result = BRIDGE.start(
                address=payload.get("address") or None,
                name_keyword=payload.get("name_keyword") or "WT",
                model_id=payload.get("model_id") or "kpy",
                session=payload.get("session"),
                step_sec=payload.get("step_sec"),
                threshold=payload.get("threshold"),
                gravity_by=payload.get("gravity_by"),
                scan_timeout=payload.get("scan_timeout"),
                connect_timeout=payload.get("connect_timeout"),
            )
            return self.send_json(result, 200 if result.get("ok") else 409)
        except Exception as exc:
            traceback.print_exc()
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_ble_command(self) -> None:
        """Send a rate/save command through the SDK write characteristic."""
        try:
            payload = self.read_json_body()
            action = str(payload.get("action") or "")
            if not action:
                raise ValueError("缺少 action 参数。")
            result = BRIDGE.command(action, payload.get("value"))
            return self.send_json(result, 200 if result.get("ok") else 400)
        except Exception as exc:
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_ble_pause(self) -> None:
        """Pause or resume feeding server-side samples into the engine."""
        try:
            payload = self.read_json_body()
            return self.send_json(BRIDGE.set_paused(bool(payload.get("paused"))))
        except Exception as exc:
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_ble_scan(self) -> None:
        """List nearby BLE advertisements for the manual connect UI."""
        try:
            payload = self.read_json_body()
            return self.send_json(BRIDGE.scan(payload.get("timeout", 8.0)))
        except Exception as exc:
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_live_push(self) -> None:
        """Append one Bluetooth batch and return any newly finished windows."""
        try:
            payload = self.read_json_body()
            result = LIVE.push(
                payload.get("samples") or [],
                payload.get("times"),
                payload.get("device_rate"),
                payload.get("session"),
                payload.get("model_id", "kpy"),
            )
            return self.send_json(result)
        except Exception as exc:
            traceback.print_exc()
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_live_reset(self) -> None:
        """Clear the streaming buffer and apply optional new settings."""
        try:
            payload = self.read_json_body()
            result = LIVE.reset(
                payload.get("step_sec"),
                payload.get("threshold"),
                payload.get("session"),
            )
            result["classes"] = CLASSES
            return self.send_json(result)
        except Exception as exc:
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_live_config(self) -> None:
        """Update step / threshold / gravity mode without clearing data."""
        try:
            payload = self.read_json_body()
            result = LIVE.configure(
                payload.get("step_sec"),
                payload.get("threshold"),
                payload.get("gravity_by"),
            )
            return self.send_json(result)
        except Exception as exc:
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_live_window(self) -> None:
        """Predict one offline window supplied as JSON arrays."""
        try:
            payload = self.read_json_body()
            acc = payload.get("acc") or payload.get("acceleration")
            gyro = payload.get("gyro") or payload.get("angular_velocity")
            ang = payload.get("angle") or payload.get("angles")
            if acc is None or gyro is None or ang is None:
                raise ValueError("需要 acc / gyro / angle 三个 N×3 数组。")
            return self.send_json({"ok": True, "detection": LIVE.predict_arrays(acc, gyro, ang, payload.get("model_id", "kpy"))})
        except Exception as exc:
            traceback.print_exc()
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_predict_features(self) -> None:
        """Read a feature ZIP from the body and run batch inference."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return self.send_json({"ok": False, "error": "没有收到上传文件。"}, 400)
        if length > 150 * 1024 * 1024:
            return self.send_json({"ok": False, "error": "文件超过 150 MB 限制。"}, 413)

        raw = self.rfile.read(length)
        filename = unquote(self.headers.get("X-Filename", "uploaded_features.zip"))
        if not filename.lower().endswith(".zip"):
            return self.send_json({"ok": False, "error": "请上传 .zip 格式的特征包。"}, 400)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="imu_features_", suffix=".zip", delete=False) as tmp:
                tmp.write(raw)
                tmp_path = Path(tmp.name)
            result = predict_bundle(tmp_path, Path(filename).name)
            return self.send_json(result)
        except Exception as exc:
            traceback.print_exc()
            return self.send_json({"ok": False, "error": str(exc)}, 400)
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="启动新版 ResNet-1D IMU 手势识别 Demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--step-sec",
        type=float,
        default=0.5,
        help="实时识别窗口平移时长（秒），默认 0.5；窗口固定 2 秒。",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="低于该置信度时界面显示“无明显手势”，默认 0.55。",
    )
    parser.add_argument(
        "--gravity-by",
        choices=["auto", "angle", "lowpass"],
        default="auto",
        help="去重力方式：auto 优先使用设备姿态角，缺失时低通估计。",
    )
    args = parser.parse_args()
    LIVE.configure(args.step_sec, args.threshold, args.gravity_by)

    httpd = None
    last_error = None
    for candidate_port in range(args.port, args.port + 11):
        try:
            httpd = ThreadingHTTPServer((args.host, candidate_port), Handler)
            break
        except OSError as exc:
            last_error = exc
    if httpd is None:
        raise SystemExit(
            f"无法绑定端口 {args.port}–{args.port + 10}。"
            f"请关闭占用端口的程序后重试。原始错误：{last_error}"
        )
    httpd.daemon_threads = True
    actual_port = httpd.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print("=" * 62)
    print("ResNet-1D IMU 手势识别 Demo 已启动")
    print(f"模型：{MODEL_PATH.name} | 设备：{DEVICE}")
    print(
        f"实时识别：窗口 {LIVE.window_sec:.1f}s / {LIVE.n_out} 点 @ {LIVE.fs:.0f}Hz"
        f" | 步长 {LIVE.step_sec:.2f}s | 阈值 {LIVE.threshold:.2f}"
    )
    print(f"离线识别：{url}/")
    print(f"蓝牙实时：{url}/live.html")
    print("停止服务：在此窗口按 Ctrl + C")
    print("=" * 62)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    print(
        f"服务端蓝牙（BWT901BLE5.0 SDK）：{'可用' if BLE_SDK_AVAILABLE else '不可用 - ' + str(BLE_SDK_ERROR)}"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo 服务已停止。")
    finally:
        try:
            BRIDGE.stop()
        except Exception:
            pass
        httpd.server_close()


if __name__ == "__main__":
    main()
