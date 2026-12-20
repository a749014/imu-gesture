from __future__ import annotations

import argparse
import bisect
import copy
import json
import math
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
sys.path.insert(0, str(ROOT / "online_detection"))
from imu_model import load_checkpoint, load_feature_bundle, normalize_inputs  # noqa: E402
from live_features import (  # noqa: E402
    DEFAULT_CONFIG,
    extract_window_features,
    zscore_window_columns,
)
from compile_utils import (  # noqa: E402
    CompileManager,
    assign_slot,
    clear_cache,
    find_module_slots,
    is_compiled,
)
from ble_bridge import BLE_SDK_AVAILABLE, BLE_SDK_ERROR, BleBridge  # noqa: E402
from gesture_detector import DetectorConfig, OnlineDetector, StreamSample  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not MODEL_PATH.exists():
    raise SystemExit(f"模型权重不存在：{MODEL_PATH}")

MODEL, CHECKPOINT = load_checkpoint(str(MODEL_PATH), device=DEVICE)
CLASSES = [int(x) for x in CHECKPOINT["classes"]]
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
# Background torch.compile manager (created in main(); None while disabled).
COMPILE: CompileManager | None = None


def json_bytes(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Activity-mask thresholds (the "start/end detection" knobs of live_features)
# ---------------------------------------------------------------------------
ACTIVE_CFG_PATH = ROOT / "config" / "active_thresholds.json"
ACTIVE_DEFAULT_PATH = ROOT / "config" / "active_thresholds.default.json"

# Inclusive numeric limits accepted from the browser. ``min_samples`` is an
# integer count; every other key is a float with the same unit as live_features.
ACTIVE_BOUNDS = {
    "acc_thr_g": (0.001, 1.0),
    "gyro_thr_dps": (0.1, 500.0),
    "rel_frac": (0.01, 1.0),
    "close_sec": (0.0, 0.5),
    "min_samples": (1, 400),
}


def sanitize_active(values) -> dict:
    """Validate one activity-threshold mapping and clamp it to safe limits.

    Parameters:
        values: Mapping that must contain every key of ``ACTIVE_BOUNDS``.

    Returns:
        New dict with numeric values inside the allowed range; ``min_samples``
        is rounded to an int.

    Example:
        sanitize_active({"acc_thr_g": 0.02, "gyro_thr_dps": 3.0,
                         "rel_frac": 0.15, "close_sec": 0.05,
                         "min_samples": 8})
    """
    if not isinstance(values, dict):
        raise ValueError("active 必须是 JSON 对象。")
    clean = {}
    for key, (lo, hi) in ACTIVE_BOUNDS.items():
        if key not in values:
            raise ValueError(f"active 缺少字段：{key}")
        try:
            value = float(values[key])
        except (TypeError, ValueError):
            raise ValueError(f"active.{key} 必须是数字。") from None
        if not np.isfinite(value):
            raise ValueError(f"active.{key} 必须是有限数字。")
        if not (lo <= value <= hi):
            raise ValueError(f"active.{key} 必须在 {lo}–{hi} 之间。")
        clean[key] = int(round(value)) if key == "min_samples" else float(value)
    return clean


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON through a temporary file so a crash cannot truncate it.

    Parameters:
        path: Destination file; parent directories are created on demand.
        payload: JSON-serialisable dict.

    Returns:
        None.

    Example:
        _write_json_atomic(ACTIVE_CFG_PATH, {"active": {...}})
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_active_json(path: Path) -> dict | None:
    """Read and validate one threshold file, tolerating a missing file.

    Parameters:
        path: JSON file holding either ``{"active": {...}}`` or the bare dict.

    Returns:
        Sanitised threshold dict, or None when the file is absent or invalid.

    Example:
        _read_active_json(ACTIVE_CFG_PATH)
    """
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        block = raw.get("active") if isinstance(raw, dict) and "active" in raw else raw
        if isinstance(block, dict):
            # Files written by older versions may still carry the retired
            # ``pre_sec``/``post_sec`` padding keys; unknown keys are dropped
            # here instead of discarding the whole file.
            known = {k: v for k, v in block.items() if k in ACTIVE_BOUNDS}
            block = {**DEFAULT_CONFIG["active"], **known}
        return sanitize_active(block)
    except Exception as exc:  # a broken file must not kill the demo
        print(f"[active] 忽略无法解析的阈值文件 {path}: {exc}")
        return None


ACTIVE_DEFAULTS = sanitize_active(DEFAULT_CONFIG["active"])


def ensure_active_default_backup() -> dict:
    """Return the pristine initial thresholds, creating/upgrading the backup.

    An existing backup is kept as-is once it contains every current key. Files
    written by older versions are upgraded in place: known values survive and
    newly introduced keys take their default. The backup is otherwise never
    overwritten, so "restore initial" keeps working after permanent saves.

    Returns:
        The threshold dict stored in ``active_thresholds.default.json``.

    Example:
        ensure_active_default_backup()["acc_thr_g"]
    """
    merged = dict(ACTIVE_DEFAULTS)
    if ACTIVE_DEFAULT_PATH.exists():
        try:
            raw = json.loads(ACTIVE_DEFAULT_PATH.read_text(encoding="utf-8-sig"))
            block = raw.get("active") if isinstance(raw, dict) and "active" in raw else raw
            if isinstance(block, dict):
                if set(ACTIVE_BOUNDS).issubset(block):
                    return sanitize_active(block)
                merged.update({k: v for k, v in block.items() if k in ACTIVE_BOUNDS})
        except Exception as exc:
            print(f"[active] 重建无法解析的初始值备份 {ACTIVE_DEFAULT_PATH}: {exc}")
    merged = sanitize_active(merged)
    _write_json_atomic(
        ACTIVE_DEFAULT_PATH,
        {"note": "初始阈值备份；页面“恢复初始值”读取此文件，请勿随意删除。", "active": merged},
    )
    return merged


ACTIVE_DEFAULTS = ensure_active_default_backup()
STARTUP_ACTIVE = _read_active_json(ACTIVE_CFG_PATH) or dict(ACTIVE_DEFAULTS)


def load_saved_active() -> dict | None:
    """Return the thresholds last saved permanently, or None.

    Returns:
        Sanitised dict from ``active_thresholds.json``, or None when absent.

    Example:
        load_saved_active()
    """
    return _read_active_json(ACTIVE_CFG_PATH)


def save_active(values) -> dict:
    """Persist thresholds so they survive a server restart.

    Parameters:
        values: Threshold mapping, validated by :func:`sanitize_active`.

    Returns:
        The cleaned dict that was written.

    Example:
        save_active({"acc_thr_g": 0.03, ...})
    """
    clean = sanitize_active(values)
    _write_json_atomic(
        ACTIVE_CFG_PATH,
        {"active": clean, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
    )
    return clean


def active_payload() -> dict:
    """Describe effective, initial and persisted thresholds for the UI.

    Returns:
        JSON-ready dict with the live values, the backup values, the last
        permanently saved values and the relative file paths.

    Example:
        active_payload()["active"]
    """
    saved = load_saved_active()
    return {
        "active": dict(LIVE.active_cfg),
        "active_defaults": ensure_active_default_backup(),
        "active_saved": saved,
        "active_persisted": saved is not None,
        "active_path": str(ACTIVE_CFG_PATH.relative_to(ROOT)),
        "active_default_path": str(ACTIVE_DEFAULT_PATH.relative_to(ROOT)),
    }


# ---------------------------------------------------------------------------
# Start/end gate thresholds (DetectorConfig, the online_detection stage)
# ---------------------------------------------------------------------------
GATE_CFG_PATH = ROOT / "config" / "gate_thresholds.json"
GATE_DEFAULT_PATH = ROOT / "config" / "gate_thresholds.default.json"

# Only the parameters that a user can sensibly tune are exposed. ``fs`` and the
# feature-name tuples stay under engine control because they are structural.
GATE_BOUNDS = {
    # START: table-contact impact + persistence
    "impact_peak_min_g": (0.1, 10.0),
    "impact_width_max_sec": (0.005, 0.2),
    "impact_vertical_ratio_min": (0.0, 1.0),
    "impact_hf_ratio_min": (0.0, 1.0),
    "impact_post_quiet_frac": (0.0, 1.0),
    "persist_sec": (0.05, 1.0),
    "min_persist_frac": (0.0, 1.0),
    "start_score_thr": (0.0, 1.0),
    # STOP: lift confirmation + merge window
    "end_confirm_sec": (0.05, 1.5),
    "lift_pre_vertical_var_max": (0.0, 50.0),
    "lift_start_speed_max": (0.0, 1.0),
    "lift_min_displacement_cm": (0.0, 5.0),
    "merge_window_sec": (0.0, 3.0),
    # Gesture length guards
    "min_gesture_sec": (0.02, 1.0),
    "max_gesture_sec": (0.5, 5.0),
}

_GATE_DEFAULTS_OBJ = DetectorConfig()
GATE_DEFAULTS = {
    key: float(getattr(_GATE_DEFAULTS_OBJ, key)) for key in GATE_BOUNDS
}


def sanitize_gate(values) -> dict:
    """Validate one start/end gate parameter mapping.

    Parameters:
        values: Mapping that must contain every key of ``GATE_BOUNDS``.

    Returns:
        New dict with finite floats inside the allowed range.

    Raises:
        ValueError: When a key is missing, non-numeric or out of range, or when
            ``min_gesture_sec`` is not smaller than ``max_gesture_sec``.

    Example:
        sanitize_gate({"impact_peak_min_g": 1.5, ...})
    """
    if not isinstance(values, dict):
        raise ValueError("gate 必须是 JSON 对象。")
    clean = {}
    for key, (lo, hi) in GATE_BOUNDS.items():
        if key not in values:
            raise ValueError(f"gate 缺少字段：{key}")
        try:
            value = float(values[key])
        except (TypeError, ValueError):
            raise ValueError(f"gate.{key} 必须是数字。") from None
        if not np.isfinite(value):
            raise ValueError(f"gate.{key} 必须是有限数字。")
        if not (lo <= value <= hi):
            raise ValueError(f"gate.{key} 必须在 {lo}–{hi} 之间。")
        clean[key] = value
    if clean["min_gesture_sec"] >= clean["max_gesture_sec"]:
        raise ValueError("gate.min_gesture_sec 必须小于 gate.max_gesture_sec。")
    return clean


def _as_bool(value, name: str) -> bool:
    """Coerce a JSON value into a boolean or raise a clear error.

    Parameters:
        value: ``True``/``False``, 0/1, or a common on/off string.
        name: Field name used in the error message.

    Returns:
        The boolean value.

    Raises:
        ValueError: When the value is not a recognised boolean.

    Example:
        _as_bool("off", "gate_enabled")   # False
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "on", "yes"):
            return True
        if text in ("0", "false", "off", "no"):
            return False
    raise ValueError(f"{name} 必须是布尔值。")


def _read_gate_json(path: Path) -> dict | None:
    """Read and validate one gate-threshold file, tolerating bad input.

    Parameters:
        path: JSON file holding ``{"gate": {...}, "enabled": bool,
            "window_enabled": bool}`` (older files may omit the switches).

    Returns:
        Dict with ``gate``, ``enabled`` and ``window_enabled``, or None when
        the file is absent or invalid.

    Example:
        _read_gate_json(GATE_CFG_PATH)
    """
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        block = raw.get("gate") if isinstance(raw, dict) and "gate" in raw else raw
        if isinstance(block, dict):
            known = {k: v for k, v in block.items() if k in GATE_BOUNDS}
            block = {**GATE_DEFAULTS, **known}
        enabled = raw.get("enabled", True) if isinstance(raw, dict) else True
        window_enabled = (
            raw.get("window_enabled", True) if isinstance(raw, dict) else True
        )
        return {
            "gate": sanitize_gate(block),
            "enabled": _as_bool(enabled, "gate_enabled"),
            "window_enabled": _as_bool(window_enabled, "window_enabled"),
        }
    except Exception as exc:  # a broken file must not kill the demo
        print(f"[gate] 忽略无法解析的门控文件 {path}: {exc}")
        return None


def ensure_gate_default_backup() -> dict:
    """Return the pristine gate defaults, creating/upgrading the backup.

    Returns:
        The gate dict stored in ``gate_thresholds.default.json``.

    Example:
        ensure_gate_default_backup()["impact_peak_min_g"]
    """
    merged = dict(GATE_DEFAULTS)
    if GATE_DEFAULT_PATH.exists():
        try:
            raw = json.loads(GATE_DEFAULT_PATH.read_text(encoding="utf-8-sig"))
            block = raw.get("gate") if isinstance(raw, dict) and "gate" in raw else raw
            if isinstance(block, dict):
                if set(GATE_BOUNDS).issubset(block):
                    return sanitize_gate(block)
                merged.update({k: v for k, v in block.items() if k in GATE_BOUNDS})
        except Exception as exc:
            print(f"[gate] 重建无法解析的初始值备份 {GATE_DEFAULT_PATH}: {exc}")
    merged = sanitize_gate(merged)
    _write_json_atomic(
        GATE_DEFAULT_PATH,
        {
            "note": "起止门控初始阈值备份；页面“恢复初始值”读取此文件。",
            "gate": merged,
            "enabled": True,
            "window_enabled": True,
        },
    )
    return merged


GATE_DEFAULTS = ensure_gate_default_backup()
_STARTUP_GATE_CFG = _read_gate_json(GATE_CFG_PATH)
STARTUP_GATE = (
    dict(_STARTUP_GATE_CFG["gate"])
    if _STARTUP_GATE_CFG is not None
    else dict(GATE_DEFAULTS)
)
STARTUP_GATE_ENABLED = (
    bool(_STARTUP_GATE_CFG["enabled"])
    if _STARTUP_GATE_CFG is not None
    else True
)
STARTUP_WINDOW_ENABLED = (
    bool(_STARTUP_GATE_CFG["window_enabled"])
    if _STARTUP_GATE_CFG is not None
    else True
)


def load_saved_gate() -> dict | None:
    """Return the gate thresholds and switches last saved permanently.

    Returns:
        Dict with ``gate``, ``enabled`` and ``window_enabled``, or None.

    Example:
        load_saved_gate()
    """
    return _read_gate_json(GATE_CFG_PATH)


def save_gate(values, enabled=True, window_enabled=True) -> dict:
    """Persist gate thresholds and mode switches across restarts.

    Parameters:
        values: Gate mapping validated by :func:`sanitize_gate`.
        enabled: Whether the causal start/end gate is enabled.
        window_enabled: True to classify one gesture-anchored window; False
            selects the sliding windows + motion-weighted vote mode.

    Returns:
        The cleaned gate dict that was written.

    Example:
        save_gate({"impact_peak_min_g": 1.8, ...}, True, False)
    """
    clean = sanitize_gate(values)
    _write_json_atomic(
        GATE_CFG_PATH,
        {
            "gate": clean,
            "enabled": bool(enabled),
            "window_enabled": bool(window_enabled),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    return clean


def gate_payload() -> dict:
    """Describe effective, initial and persisted gate settings for the UI.

    Returns:
        JSON-ready dict mirroring :func:`active_payload`, including the
        ``gate_enabled`` / ``window_enabled`` switches.

    Example:
        gate_payload()["gate"]
    """
    saved = load_saved_gate()
    return {
        "gate": dict(LIVE.gate_values),
        "gate_enabled": bool(LIVE.gate_enabled),
        "window_enabled": bool(LIVE.window_enabled),
        "gate_defaults": ensure_gate_default_backup(),
        "gate_saved": saved["gate"] if saved is not None else None,
        "gate_saved_enabled": saved["enabled"] if saved is not None else None,
        "gate_saved_window_enabled": (
            saved["window_enabled"] if saved is not None else None
        ),
        "gate_persisted": saved is not None,
        "gate_path": str(GATE_CFG_PATH.relative_to(ROOT)),
        "gate_default_path": str(GATE_DEFAULT_PATH.relative_to(ROOT)),
    }


# ---------------------------------------------------------------------------
# Browser-side motion gate thresholds (applied by web/motion.js)
# ---------------------------------------------------------------------------
# The gate itself runs in the browser, so these values never touch the model
# pipeline: the server only stores, validates and serves them like the other
# two threshold groups.
MOTION_CFG_PATH = ROOT / "config" / "motion_thresholds.json"
MOTION_DEFAULT_PATH = ROOT / "config" / "motion_thresholds.default.json"

# Inclusive numeric limits; all four values are milliseconds.
MOTION_BOUNDS = {
    "quiet_ms": (100.0, 2000.0),
    "max_move_ms": (500.0, 15000.0),
    "start_high_ms": (5.0, 200.0),
    "min_lead_ms": (0.0, 1000.0),
}

MOTION_DEFAULTS = {
    "quiet_ms": 350.0,
    "max_move_ms": 5000.0,
    "start_high_ms": 20.0,
    "min_lead_ms": 100.0,
}


def sanitize_motion(values) -> dict:
    """Validate one motion-gate threshold mapping.

    Parameters:
        values: Mapping that must contain every key of ``MOTION_BOUNDS``.

    Returns:
        New dict with finite floats inside the allowed range (milliseconds).

    Raises:
        ValueError: When a key is missing, non-numeric or out of range.

    Example:
        sanitize_motion({"quiet_ms": 350, "max_move_ms": 5000,
                         "start_high_ms": 20, "min_lead_ms": 100})
    """
    if not isinstance(values, dict):
        raise ValueError("motion 必须是 JSON 对象。")
    clean = {}
    for key, (lo, hi) in MOTION_BOUNDS.items():
        if key not in values:
            raise ValueError(f"motion 缺少字段：{key}")
        try:
            value = float(values[key])
        except (TypeError, ValueError):
            raise ValueError(f"motion.{key} 必须是数字。") from None
        if not np.isfinite(value):
            raise ValueError(f"motion.{key} 必须是有限数字。")
        if not (lo <= value <= hi):
            raise ValueError(f"motion.{key} 必须在 {lo}–{hi} 之间。")
        clean[key] = float(value)
    return clean


def _read_motion_json(path: Path) -> dict | None:
    """Read and validate one motion-threshold file, tolerating bad input.

    Parameters:
        path: JSON file holding either ``{"motion": {...}}`` or the bare dict.

    Returns:
        Sanitised threshold dict, or None when the file is absent or invalid.

    Example:
        _read_motion_json(MOTION_CFG_PATH)
    """
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        block = raw.get("motion") if isinstance(raw, dict) and "motion" in raw else raw
        if isinstance(block, dict):
            # Older files may lack newer keys; fill them from the defaults
            # instead of discarding the whole file.
            known = {k: v for k, v in block.items() if k in MOTION_BOUNDS}
            block = {**MOTION_DEFAULTS, **known}
        return sanitize_motion(block)
    except Exception as exc:  # a broken file must not kill the demo
        print(f"[motion] 忽略无法解析的动作门控文件 {path}: {exc}")
        return None


def ensure_motion_default_backup() -> dict:
    """Return the pristine motion-gate defaults, creating/upgrading the backup.

    Returns:
        The threshold dict stored in ``motion_thresholds.default.json``.

    Example:
        ensure_motion_default_backup()["min_lead_ms"]
    """
    merged = dict(MOTION_DEFAULTS)
    if MOTION_DEFAULT_PATH.exists():
        try:
            raw = json.loads(MOTION_DEFAULT_PATH.read_text(encoding="utf-8-sig"))
            block = raw.get("motion") if isinstance(raw, dict) and "motion" in raw else raw
            if isinstance(block, dict):
                if set(MOTION_BOUNDS).issubset(block):
                    return sanitize_motion(block)
                merged.update({k: v for k, v in block.items() if k in MOTION_BOUNDS})
        except Exception as exc:
            print(f"[motion] 重建无法解析的初始值备份 {MOTION_DEFAULT_PATH}: {exc}")
    merged = sanitize_motion(merged)
    _write_json_atomic(
        MOTION_DEFAULT_PATH,
        {
            "note": "动作门控初始阈值备份；页面“恢复初始值”读取此文件，请勿随意删除。",
            "motion": merged,
        },
    )
    return merged


MOTION_DEFAULTS = ensure_motion_default_backup()
MOTION_CFG = _read_motion_json(MOTION_CFG_PATH) or dict(MOTION_DEFAULTS)


def load_saved_motion() -> dict | None:
    """Return the motion-gate thresholds last saved permanently, or None.

    Returns:
        Sanitised dict from ``motion_thresholds.json``, or None when absent.

    Example:
        load_saved_motion()
    """
    return _read_motion_json(MOTION_CFG_PATH)


def save_motion(values) -> dict:
    """Persist motion-gate thresholds so they survive a restart.

    Parameters:
        values: Threshold mapping validated by :func:`sanitize_motion`.

    Returns:
        The cleaned dict that was written.

    Example:
        save_motion({"quiet_ms": 350, ...})
    """
    clean = sanitize_motion(values)
    _write_json_atomic(
        MOTION_CFG_PATH,
        {"motion": clean, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
    )
    return clean


def motion_cfg() -> dict:
    """Return a snapshot of the motion-gate thresholds currently in effect.

    Returns:
        New dict so callers cannot mutate the shared state.

    Example:
        motion_cfg()["quiet_ms"]
    """
    return dict(MOTION_CFG)


def set_motion_cfg(values) -> dict:
    """Replace the in-process motion-gate thresholds.

    Parameters:
        values: Threshold mapping validated by :func:`sanitize_motion`.

    Returns:
        The cleaned dict now in effect.

    Example:
        set_motion_cfg({"quiet_ms": 400, "max_move_ms": 5000,
                        "start_high_ms": 20, "min_lead_ms": 150})
    """
    global MOTION_CFG
    MOTION_CFG = sanitize_motion(values)
    return dict(MOTION_CFG)


def motion_payload() -> dict:
    """Describe effective, initial and persisted motion-gate thresholds.

    Returns:
        JSON-ready dict mirroring :func:`active_payload`.

    Example:
        motion_payload()["motion"]
    """
    saved = load_saved_motion()
    return {
        "motion": motion_cfg(),
        "motion_defaults": ensure_motion_default_backup(),
        "motion_saved": saved,
        "motion_persisted": saved is not None,
        "motion_path": str(MOTION_CFG_PATH.relative_to(ROOT)),
        "motion_default_path": str(MOTION_DEFAULT_PATH.relative_to(ROOT)),
    }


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


# ---------------------------------------------------------------------------
# Sliding-window vote weighting
# ---------------------------------------------------------------------------
# A 2 s window may hold unrelated movement before its start marker or after its
# end marker. ``extract_window_features`` reports two things about that region:
#
#   * ``outside_motion_ratio``    - share of the window motion that happens
#                                   outside the valid activity interval;
#   * ``outside_motion_strength`` - normalised intensity (mean |a| / 95th pct
#                                   + mean |w| / 95th pct) of that outside
#                                   motion, i.e. how violent it is.
#
# Both penalise the window's vote, so a window whose biggest and most intense
# movement lies outside the start/end markers (accidental bumps, table lift,
# fidgeting) cannot outvote a window dominated by the actual gesture:
#
#     penalty = 1 + eta * outside_ratio            (contamination share)
#             + eta_s * outside_strength / ref     (outside intensity)
#     factor  = 1 / penalty, clipped to [min, 1]
#
# ``eta`` / ``eta_s`` control how fast the weight decays and ``min`` keeps a
# strongly contaminated window from being silenced completely.
OUTSIDE_VOTE_ETA = 4.0
OUTSIDE_VOTE_STRENGTH_ETA = 2.0
OUTSIDE_VOTE_STRENGTH_REF = 1.0
OUTSIDE_VOTE_MIN_FACTOR = 0.2


def outside_vote_factor(outside_ratio, outside_strength=None) -> float:
    """Map out-of-interval motion share and intensity to a vote multiplier.

    Two independent signals from the same window are fused into one decay:
    how much of the motion falls outside the start/end markers
    (``outside_ratio``) and how strong that outside motion is
    (``outside_strength``, already normalised by ``extract_window_features``).
    Either signal alone already lowers the weight; both together lower it the
    most. The resulting multiplier is never below
    ``OUTSIDE_VOTE_MIN_FACTOR`` so a slightly contaminated window still
    contributes.

    Parameters:
        outside_ratio: Share of the window motion that happens outside the
            valid activity interval, in ``0..1``; ``None`` or a non-numeric
            value means "unknown" and contributes no share penalty.
        outside_strength: Normalised intensity of the out-of-interval motion
            (acceleration ratio + angular-velocity ratio, ~``0..2`` for real
            data). ``None`` / non-finite values are treated as zero.

    Returns:
        Multiplier in ``[OUTSIDE_VOTE_MIN_FACTOR, 1.0]``. 1.0 means no outside
        motion was detected, i.e. no penalty.

    Example:
        outside_vote_factor(0.0, 0.0)    # 1.0  (clean window)
        outside_vote_factor(0.5, 0.0)    # 0.333... (half the motion outside)
        outside_vote_factor(0.0, 1.0)    # 0.333... (all motion outside, intense)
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
    factor = 1.0 / penalty
    return float(max(OUTSIDE_VOTE_MIN_FACTOR, factor))


class LiveInferenceEngine:
    """Streaming 2 s @ 200 Hz window inference for Bluetooth IMU samples.

    The browser pushes batches of ``[ax, ay, az, gx, gy, gz, roll, pitch, yaw]``
    samples (g, deg/s, deg) together with a monotonically increasing millisecond
    timeline. A causal finger-contact detector gates the stream: only a
    complete table-contact -> drawing -> finger-up cycle builds one 2 s /
    400-point window, which then goes through the unchanged ResNet feature and
    inference path.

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
        step_sec=0.1,
        threshold=0.55,
        active_cfg=None,
        gate_cfg=None,
        gate_enabled=True,
        window_enabled=True,
        window_norm_enabled=False,
    ):
        """Create the engine and freeze the checkpoint metadata it depends on.

        Parameters:
            model: Loaded ``ResNet1D`` in eval mode.
            checkpoint: Checkpoint dict with class list, feature names and
                normalisation statistics.
            device: Torch device string.
            fs: Uniform sampling rate in Hz (model training rate).
            window_sec: Window length in seconds (2 s = 400 points).
            step_sec: Hop between consecutive windows in the sliding-vote
                mode (0.1 s); the gate-off sliding mode reuses it.
            threshold: Confidence below which the demo reports no gesture.
            active_cfg: Activity-mask thresholds used to find the start/end of
                motion inside each window; defaults to the live_features values.
            gate_cfg: Start/end gate parameters (``GATE_BOUNDS`` subset of
                ``DetectorConfig``); defaults to the detector defaults.
            gate_enabled: Run the causal finger-contact gate. When disabled the
                engine falls back to fixed-stride sliding-window inference.
            window_enabled: Build and classify the gesture window after the
                gate confirms a lift. Only meaningful while ``gate_enabled``.
            window_norm_enabled: Apply a per-window per-channel z-score to the
                gravity-removed 6-axis window before every model call.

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
        # Base feature config for one window; the mutable copy of ``active`` is
        # merged in at prediction time so the UI can swap thresholds live.
        self._feature_cfg = copy.deepcopy(DEFAULT_CONFIG)
        self.active_cfg = dict(active_cfg or DEFAULT_CONFIG["active"])
        # Tunable subset of DetectorConfig; kept separately so a sample-rate
        # switch can rebuild the detector without losing user settings.
        self.gate_values = dict(gate_cfg or GATE_DEFAULTS)
        self._gate_fs = self.fs
        self.gate_enabled = bool(gate_enabled)
        self.window_enabled = bool(window_enabled)
        self.window_norm_enabled = bool(window_norm_enabled)
        self.next_end_ms: float | None = None
        self._lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self._reset_state()

    def _make_gate_cfg(self, fs: float) -> DetectorConfig:
        """Build a DetectorConfig at ``fs`` from the current gate values.

        Parameters:
            fs: Sampling rate in Hz the detector will run at.

        Returns:
            A fresh ``DetectorConfig`` with the user-tunable fields applied.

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
        """Rebuild the detector state after a gate-parameter or rate change.

        Parameters:
            message: Status text shown in the live UI.
            fs: Detector sampling rate; None keeps the model rate.

        Returns:
            None.

        Example:
            engine._restart_gate("门控参数已更新。")
        """
        target_fs = self._gate_fs if fs is None else float(fs)
        self._gate_fs = target_fs
        self.gate_cfg = self._make_gate_cfg(target_fs)
        self.gate_detector = OnlineDetector(self.gate_cfg)
        self.gate_group_id = 0
        self.gate_origin_ms = None
        self.gate_last_ms = None
        self.gate_seen_gestures = 0
        self._gate_end_seen: dict[int, float | None] = {}
        self.gate_jobs.clear()
        self.gate_state = "waiting_contact"
        self.gate_message = message
        self.next_end_ms = None

    def gate_mode_message(self) -> tuple[str, str]:
        """Describe the current gate/window mode for the live diagnostics.

        Returns:
            ``(state, message)`` pair suitable for the status payload.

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
        """Drop stream buffers and reset the causal finger-contact gate."""
        self.times: list[float] = []
        self.acc: list[tuple[float, float, float]] = []
        self.gyro: list[tuple[float, float, float]] = []
        self.ang: list[tuple[float, float, float]] = []
        self.received = 0
        self.windows = 0
        self.last: dict | None = None
        self.arrivals: deque[tuple[float, int]] = deque()
        self.session: str | None = None

        # The detector runs on the raw IMU stream. A classifier window is
        # emitted only after a confirmed table-contact -> drawing -> finger-up
        # cycle; ordinary motion never reaches the ResNet.
        self.gate_cfg = self._make_gate_cfg(self._gate_fs)
        self.gate_detector = OnlineDetector(self.gate_cfg)
        self.gate_group_id = 0
        self.gate_origin_ms: float | None = None
        self.gate_last_ms: float | None = None
        self.gate_seen_gestures = 0
        self._gate_end_seen: dict[int, float | None] = {}
        self.gate_jobs: list[dict] = []
        self.gesture_count = 0
        self.gate_rejected = 0
        self.next_end_ms = None
        self.gate_state, self.gate_message = self.gate_mode_message()

    def _configure_gate_rate(self, rate: float) -> None:
        """Match the causal detector's derivative/filter rate to the sensor."""
        # This demo currently exposes 100 Hz and 200 Hz sensor output modes.
        # Snap noisy arrival-rate estimates to those nominal rates.
        detector_fs = 200.0 if rate >= 150.0 else 100.0
        detector_fs = float(min(500.0, max(20.0, detector_fs)))
        if abs(detector_fs - self.gate_cfg.fs) / max(self.gate_cfg.fs, 1.0) > 0.05:
            self._restart_gate(
                "采样率已更新，正在重新建立静息基线。", fs=detector_fs
            )

    def _start_gate_group(self, timestamp_ms: float) -> None:
        """Start a fresh detector group after a new stream or a long data gap."""
        self.gate_group_id += 1
        self.gate_detector.start_group(self.gate_group_id, 0)
        self.gate_origin_ms = float(timestamp_ms)
        self.gate_last_ms = None
        self.gate_seen_gestures = len(self.gate_detector.gestures)
        self.gate_jobs = [
            job for job in self.gate_jobs
            if job.get("group_id") == self.gate_group_id
        ]

    def _collect_gate_jobs(self) -> None:
        """Remember newly confirmed starts; the detector owns their live state.

        Also prints every confirmed start and end to the terminal, because the
        HTTP request log is quiet for the high-rate BLE endpoints.
        """
        gestures = self.gate_detector.gestures
        while self.gate_seen_gestures < len(gestures):
            gesture = gestures[self.gate_seen_gestures]
            self.gate_seen_gestures += 1
            if (
                self.gate_origin_ms is None
                or int(gesture.group) != self.gate_group_id
            ):
                continue
            start_ms = self.gate_origin_ms + float(gesture.start_t) * 1000.0
            self.gate_jobs.append({
                "gesture": gesture,
                "group_id": self.gate_group_id,
                "start_ms": start_ms,
                "window_start_ms": start_ms,
                "window_end_ms": start_ms + self.window_sec * 1000.0,
            })
            print(
                f"[gate] start group={int(gesture.group)}"
                f" t={float(gesture.start_t):.3f}s"
                f" abs={start_ms / 1000.0:.3f}s"
                f" score={float(gesture.start_score):.2f}",
                flush=True,
            )

        # ``end_t`` is set when the lift is confirmed and cleared again if a
        # late burst reopens the same gesture, so report every new value.
        for job in self.gate_jobs:
            gesture = job["gesture"]
            end_t = None if gesture.end_t is None else float(gesture.end_t)
            key = id(gesture)
            previous = self._gate_end_seen.get(key, "unset")
            if end_t is not None and end_t != previous:
                abs_ms = float(self.gate_origin_ms) + end_t * 1000.0
                print(
                    f"[gate] end group={int(gesture.group)}"
                    f" t={end_t:.3f}s"
                    f" abs={abs_ms / 1000.0:.3f}s"
                    f" duration={end_t - float(gesture.start_t):.3f}s"
                    f" reason={gesture.end_reason or 'quiet'}"
                    f" score={float(gesture.end_score):.2f}"
                    f" valid={bool(gesture.valid)}"
                    f" react={int(gesture.reactivations)}",
                    flush=True,
                )
            self._gate_end_seen[key] = end_t

    @staticmethod
    def _fallback_angles(acc: np.ndarray) -> np.ndarray:
        """Estimate roll/pitch from gravity when the sensor omits angle frames."""
        ax, ay, az = np.asarray(acc, dtype=float)
        roll = np.degrees(np.arctan2(ay, az))
        pitch = np.degrees(np.arctan2(-ax, np.sqrt(ay * ay + az * az)))
        return np.array([roll, pitch, 0.0], dtype=float)

    def _feed_gesture_gate(self, timestamp_ms: float, row: np.ndarray, rate: float) -> None:
        """Feed one raw IMU sample into the causal start/end detector."""
        self._configure_gate_rate(rate)
        if self.gate_origin_ms is None:
            self._start_gate_group(timestamp_ms)
        elif (
            self.gate_last_ms is not None
            and timestamp_ms - self.gate_last_ms > self.gate_cfg.reset_gap_sec * 1000.0
        ):
            old_group = self.gate_group_id
            self.gate_detector.finish_group("gap")
            self._collect_gate_jobs()
            # A stream gap is not proof that the finger was lifted. Discard
            # unfinished jobs from that group rather than inventing an END.
            self.gate_jobs = [
                job for job in self.gate_jobs
                if job.get("group_id") != old_group
            ]
            self._start_gate_group(timestamp_ms)

        assert self.gate_origin_ms is not None
        local_t = max(0.0, (float(timestamp_ms) - self.gate_origin_ms) / 1000.0)
        acc = np.asarray(row[:3], dtype=float)
        gyro = np.asarray(row[3:6], dtype=float)
        angles = (
            np.asarray(row[6:9], dtype=float)
            if len(row) >= 9 else np.full(3, np.nan, dtype=float)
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

        # The detector's decisions only look back a few seconds. Keep a short
        # trace just like detect_realtime.py so long sessions stay memory-flat.
        if len(self.gate_detector.rows) > int(self.gate_cfg.fs * 5):
            cutoff = local_t - 3.0
            rows = self.gate_detector.rows
            keep_from = len(rows)
            for i, trace_row in enumerate(rows):
                if (
                    int(trace_row.get("group", -1)) == self.gate_group_id
                    and float(trace_row.get("t", -1.0)) >= cutoff
                ):
                    keep_from = i
                    break
            if keep_from:
                del rows[:keep_from]

        self._refresh_gate_status()

    def _refresh_gate_status(self) -> None:
        """Expose a concise state for the live UI."""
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

    def _slide_plan_ms(self, start_ms: float, end_ms: float) -> list[float]:
        """Plan the sliding-window starts used by the vote mode.

        The window tail is anchored at the detected gesture end and slides
        backwards: the first window is ``[end - window_sec, end]``, every next
        one moves ``step_sec`` earlier, and the last one starts exactly at the
        detected gesture start (``[start, start + window_sec]``). A gesture
        longer than the window has no room to slide and falls back to that
        single gesture-anchored window.

        Parameters:
            start_ms: Confirmed gesture start on the millisecond timeline.
            end_ms: Confirmed gesture end on the millisecond timeline.

        Returns:
            Increasing list of window start times in milliseconds.

        Example:
            engine._slide_plan_ms(1000.0, 2200.0)  # [200, 300, ..., 1000]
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
            # Guarantee a final window whose head touches the gesture start.
            starts.append(last)
        return starts

    def _advance_slide_vote(
        self, job: dict, end_ms: float, now_ms: float, merge_pending: bool, model_id: str
    ) -> tuple[str, dict | None]:
        """Classify the sliding windows of one confirmed gesture.

        Windows are planned by :meth:`_slide_plan_ms`; each one is classified
        as soon as its full window of samples is buffered, so long gestures do
        not trigger one large inference burst at the end. The final vote is
        emitted only after the merge window has closed and every planned
        window has been classified.

        Parameters:
            job: Gate job dict created by :meth:`_collect_gate_jobs`.
            end_ms: Confirmed gesture end on the millisecond timeline.
            now_ms: Newest buffered sample time in milliseconds.
            merge_pending: True while a new contact candidate inside the merge
                window may still extend this gesture.
            model_id: Model registry id, e.g. ``"kpy"``.

        Returns:
            ``("waiting", None)`` when more data or the merge decision is
            needed, ``("rejected", None)`` when no window could be built, or
            ``("done", detection)`` with the voted result.

        Example:
            status, det = engine._advance_slide_vote(job, 1500.0, 3600.0,
                                                     False, "kpy")
        """
        win_ms = self.window_sec * 1000.0
        starts = self._slide_plan_ms(float(job["start_ms"]), end_ms)
        job["slide_starts"] = starts
        # Slides are keyed by start time so a merge that moves the gesture end
        # can shift the whole plan without invalidating earlier inferences.
        slides_map: dict = job.setdefault("slides", {})

        # Classify every planned window whose data is fully buffered. Window
        # ends increase with the start, so the first unfinished one stops the
        # loop; a None entry marks a window that could not be built.
        for start_ms in starts:
            key = round(float(start_ms), 3)
            if key in slides_map:
                continue
            if now_ms + 1e-6 < start_ms + win_ms:
                break
            window = self._build_window(start_ms, start_ms + win_ms)
            if window is None:
                slides_map[key] = None
                continue
            det = self._predict_window(
                window[0], window[1], window[2],
                start_ms, start_ms + win_ms, window[3], model_id,
                with_probs=True,
            )
            slides_map[key] = det
            # Per-window votes are printed together with the final tally by
            # ``_log_gesture_block`` so every gesture prints one block.

        if merge_pending:
            return "waiting", None
        keys = [round(float(s), 3) for s in starts]
        if any(key not in slides_map for key in keys):
            return "waiting", None
        valid = [slides_map[key] for key in keys if slides_map[key] is not None]
        if not valid:
            return "rejected", None
        return "done", self._vote_slides(job, end_ms, valid)

    def _vote_slides(self, job: dict, end_ms: float, slides: list[dict]) -> dict:
        """Fuse sliding-window predictions with a motion-weighted vote.

        Every sliding window casts one vote for its top-1 class. The vote
        weight is ``active_ratio`` multiplied by the out-of-interval penalty
        :func:`outside_vote_factor`, i.e. the share of the window covered by
        the detected motion, reduced when unrelated movement before the start
        marker or after the end marker is strong. Windows that mostly hold
        quiet data or unrelated movement therefore cannot outvote windows that
        hold the actual gesture. The out-of-interval penalty weighs both the
        share of outside motion and its intensity (acceleration / angular
        velocity), see :func:`outside_vote_factor`. Ties are broken by the
        summed weighted probability, and the reported confidence is the
        weighted mean probability of the winning class.

        Parameters:
            job: Gate job dict holding the confirmed gesture.
            end_ms: Confirmed gesture end on the millisecond timeline.
            slides: Non-empty list of per-window detection dictionaries that
                were produced with ``with_probs=True``.

        Returns:
            Detection dictionary describing the whole gesture.

        Example:
            det = engine._vote_slides(job, 1500.0, job["slides"])
        """
        gesture = job["gesture"]
        base = max(slides, key=lambda d: float(d["confidence"]))
        classes = [int(c) for c in (base.get("window_classes") or self.classes)]
        n_cls = len(classes)
        weights = np.asarray(
            [
                max(0.0, float(d.get("active_ratio") or 0.0))
                * outside_vote_factor(
                    d.get("outside_motion_ratio"),
                    d.get("outside_motion_strength"),
                )
                for d in slides
            ],
            dtype=float,
        )
        if float(weights.sum()) <= 1e-9:
            # No activity-mask information: keep the out-of-interval penalty
            # and give every remaining window one equal vote.
            weights = np.asarray(
                [
                    outside_vote_factor(
                        d.get("outside_motion_ratio"),
                        d.get("outside_motion_strength"),
                    )
                    for d in slides
                ],
                dtype=float,
            )
        votes = np.zeros(n_cls, dtype=float)
        counts = np.zeros(n_cls, dtype=int)
        prob_sum = np.zeros(n_cls, dtype=float)
        used_weight = 0.0
        for det, weight in zip(slides, weights):
            probs = np.asarray(det.get("window_probs") or [], dtype=float)
            if probs.shape != (n_cls,):
                continue
            used_weight += float(weight)
            top = int(np.argmax(probs))
            votes[top] += float(weight)
            counts[top] += 1
            prob_sum += float(weight) * probs
        if used_weight <= 1e-9:
            # No usable probability vector: one equal vote per top-1 class.
            used_weight = float(len(slides))
            for det in slides:
                top = classes.index(int(det["predicted_MovementId"]))
                votes[top] += 1.0
                counts[top] += 1
        best = max(
            range(n_cls), key=lambda i: (float(votes[i]), float(prob_sum[i]))
        )
        order = sorted(
            range(n_cls),
            key=lambda i: (float(votes[i]), float(prob_sum[i])),
            reverse=True,
        )
        if prob_sum.any():
            top3 = [
                {
                    "movement_id": int(classes[int(i)]),
                    "probability": round(float(prob_sum[int(i)] / used_weight), 6),
                }
                for i in order[:3]
            ]
            confidence = float(prob_sum[best] / used_weight)
        else:
            top3 = list(base.get("top3") or [])
            confidence = float(base["confidence"])
        win_ms = self.window_sec * 1000.0
        starts = self._slide_plan_ms(float(job["start_ms"]), end_ms)
        union_start = float(starts[0])
        union_end = float(starts[-1] + win_ms)
        samples = max(
            0,
            bisect.bisect_right(self.times, union_end)
            - bisect.bisect_left(self.times, union_start),
        )
        det = {
            key: value
            for key, value in base.items()
            if key not in ("window_probs", "window_classes")
        }
        det.update({
            "predicted_MovementId": int(classes[best]),
            "confidence": round(confidence, 6),
            "top3": top3,
            "is_gesture": bool(confidence >= self.threshold),
            "threshold": self.threshold,
            "window_mode": "slide_vote",
            "window_start_ms": round(union_start, 3),
            "window_end_ms": round(union_end, 3),
            "window_start_s": round(union_start / 1000.0, 3),
            "window_end_s": round(union_end / 1000.0, 3),
            "samples_in_window": int(samples),
            "latency_ms": round(
                float(sum(float(d.get("latency_ms") or 0.0) for d in slides)), 2
            ),
            "slide_count": len(slides),
            "slide_step_s": round(float(self.step_sec), 3),
            "slide_votes": {
                str(classes[int(i)]): round(float(votes[int(i)]), 4)
                for i in range(n_cls)
                if votes[int(i)] > 0
            },
            "slide_vote_counts": {
                str(classes[int(i)]): int(counts[int(i)])
                for i in range(n_cls)
                if counts[int(i)] > 0
            },
            "slide_vote_share": (
                round(float(votes[best] / used_weight), 4) if used_weight else 0.0
            ),
            "slide_windows": [
                {
                    "window_start_s": d["window_start_s"],
                    "window_end_s": d["window_end_s"],
                    "predicted_MovementId": d["predicted_MovementId"],
                    "confidence": d["confidence"],
                    "active_ratio": d.get("active_ratio"),
                    "outside_motion_ratio": d.get("outside_motion_ratio"),
                    "outside_motion_strength": d.get("outside_motion_strength"),
                    "vote_weight": round(float(weight), 4),
                }
                for d, weight in zip(slides, weights)
            ],
            "gesture_start_s": round(float(job["start_ms"]) / 1000.0, 3),
            "gesture_end_s": round(float(end_ms) / 1000.0, 3),
            "gesture_duration_s": round(
                max(0.0, float(gesture.end_t) - float(gesture.start_t)), 3
            ),
        })
        return det

    def _log_gesture_block(
        self,
        index: int,
        job: dict,
        det: dict,
        gesture_end_ms: float,
        gesture_raw: int,
    ) -> None:
        """Print one consolidated block for a finished gesture.

        The block lists every sliding window's own vote and the final motion
        weighted vote, so the terminal shows the full reasoning of one gesture
        instead of continuous per-request HTTP logs. When window extraction is
        on (``window_mode == "gesture"``) the gesture was classified by a
        single window, which is reported as the only vote.

        Parameters:
            index: 1-based gesture counter shown after ``#``.
            job: Gate job dict that produced this gesture.
            det: Detection dictionary for the whole gesture.
            gesture_end_ms: Confirmed gesture end in milliseconds.
            gesture_raw: Raw sample count covered by the gesture interval.

        Returns:
            None.

        Example:
            engine._log_gesture_block(3, job, det, 48210.0, 512)
        """
        start_s = float(job["start_ms"]) / 1000.0
        end_s = float(gesture_end_ms) / 1000.0
        mode = det.get("window_mode", "gesture")
        windows = det.get("slide_windows") or [
            {
                "window_start_s": det.get("window_start_s"),
                "window_end_s": det.get("window_end_s"),
                "predicted_MovementId": det.get("predicted_MovementId"),
                "confidence": det.get("confidence"),
                "active_ratio": det.get("active_ratio"),
            }
        ]
        lines = [
            f"[vote] #{index} mode={mode}"
            f" gesture={start_s:.2f}-{end_s:.2f}s"
            f" duration={max(0.0, end_s - start_s):.3f}s"
            f" raw_samples={int(gesture_raw)}"
            f" windows={len(windows)}"
        ]
        for slot, win in enumerate(windows, start=1):
            w_start = win.get("window_start_s")
            w_end = win.get("window_end_s")
            span = (
                f"{float(w_start):.2f}-{float(w_end):.2f}s"
                if w_start is not None and w_end is not None
                else "n/a"
            )
            weight = float(win.get("active_ratio") or 0.0)
            outside = float(win.get("outside_motion_ratio") or 0.0)
            outside_strength = float(win.get("outside_motion_strength") or 0.0)
            vote_weight = win.get("vote_weight")
            if vote_weight is None:
                # Single-window mode has no vote; show the effective weight
                # that the vote mode would have used.
                vote_weight = weight * outside_vote_factor(outside, outside_strength)
            lines.append(
                f"  vote {slot}/{len(windows)}"
                f" window={span}"
                f" id={int(win.get('predicted_MovementId', -1))}"
                f" conf={float(win.get('confidence') or 0.0):.3f}"
                f" act={weight:.2f}"
                f" out={outside:.2f}"
                f" outS={outside_strength:.2f}"
                f" w={float(vote_weight):.2f}"
            )
        if mode == "slide_vote":
            votes_text = " ".join(
                f"{key}:{float(value):.2f}"
                for key, value in sorted(
                    det.get("slide_votes", {}).items(),
                    key=lambda kv: -float(kv[1]),
                )
            )
            lines.append(
                f"  final id={int(det['predicted_MovementId'])}"
                f" conf={float(det['confidence']):.3f}"
                f" vote_share={float(det.get('slide_vote_share', 0.0)):.2f}"
                f" is_gesture={bool(det['is_gesture'])}"
                f" votes=[{votes_text}]"
                f" window_raw_samples={int(det.get('samples_in_window', 0))}"
            )
        else:
            lines.append(
                f"  final id={int(det['predicted_MovementId'])}"
                f" conf={float(det['confidence']):.3f}"
                f" is_gesture={bool(det['is_gesture'])}"
                f" window_raw_samples={int(det.get('samples_in_window', 0))}"
            )
        print("\n".join(lines), flush=True)

    def _predict_ready_gestures(self, model_id: str) -> list[dict]:
        """Classify completed, lift-confirmed gestures and emit one result each.

        With window extraction on, one gesture-anchored 2 s window is
        classified. With it off, 2 s windows slide backwards over the gesture
        (the last window ends at the detected end, every next one moves
        ``step_sec`` earlier until the window start reaches the detected
        gesture start) and the gesture result is a motion-weighted majority
        vote of the per-window predictions.

        Parameters:
            model_id: Model registry id, e.g. ``"kpy"``.

        Returns:
            Newly completed detection dictionaries.

        Example:
            dets = engine._predict_ready_gestures("kpy")
        """
        if not self.times:
            return []
        now_ms = float(self.times[-1])
        detections: list[dict] = []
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
                # Detector can reopen the very same object. Keep the job until
                # the merge window (including an in-flight candidate) expires.
                deadline = gesture.end_t + self.gate_cfg.merge_window_sec
                pending = self.gate_detector.pending
                if (now_ms <= self.gate_origin_ms + 1000 * deadline or
                        (pending is not None and pending["t"] <= deadline)):
                    keep_jobs.append(job)
                    continue
            if gesture.end_reason != "quiet" or not bool(gesture.valid):
                self.gate_rejected += 1
                continue

            # If a new candidate has appeared inside the merge window, let
            # the detector confirm/reject it before classifying the old interval.
            pending = self.gate_detector.pending
            merge_pending = (
                pending is not None
                and float(pending.get("t", math.inf)) - float(gesture.end_t)
                <= self.gate_cfg.merge_window_sec
            )
            gesture_end_ms = self.gate_origin_ms + float(gesture.end_t) * 1000.0

            if self.window_enabled:
                # 截取窗口开启：从动作起点开始、包含起止标记的单个窗口。
                window_start_ms = float(job["window_start_ms"])
                window_end_ms = float(job["window_end_ms"])
                ready_ms = max(window_end_ms, gesture_end_ms + merge_ms)
                if merge_pending or now_ms + 1e-6 < ready_ms:
                    keep_jobs.append(job)
                    continue
                window = self._build_window(window_start_ms, window_end_ms)
                if window is None:
                    self.gate_rejected += 1
                    continue
                det = self._predict_window(
                    window[0], window[1], window[2],
                    window_start_ms,
                    window_end_ms,
                    window[3],
                    model_id,
                )
                det["window_mode"] = "gesture"
            else:
                # 截取窗口关闭：多个 2 s 滑窗 + 运动段加权多数票。
                status, det = self._advance_slide_vote(
                    job, gesture_end_ms, now_ms, merge_pending, model_id
                )
                if status == "waiting":
                    keep_jobs.append(job)
                    continue
                if status == "rejected" or det is None:
                    self.gate_rejected += 1
                    continue

            # The default LQC profile requires more evidence for vertical
            # slides than for rotations. User overrides still take precedence.
            if model_id == "lqc_tcnlstm" and abs(self.threshold - .55) < 1e-8:
                if det["predicted_MovementId"] in (3, 4, 5):
                    det["threshold"] = .50
                    det["is_gesture"] = det["confidence"] >= .50
            self.gesture_count += 1
            gesture_raw = max(
                0,
                bisect.bisect_right(self.times, gesture_end_ms)
                - bisect.bisect_left(self.times, float(job["start_ms"])),
            )
            det.update({
                "gate_passed": True,
                "gesture_index": self.gesture_count,
                "gesture_start_s": round(float(job["start_ms"]) / 1000.0, 3),
                "gesture_end_s": round(float(gesture_end_ms) / 1000.0, 3),
                "gesture_duration_s": round(
                    max(0.0, float(gesture.end_t) - float(gesture.start_t)), 3
                ),
                "gesture_raw_samples": int(gesture_raw),
                "gesture_reactivations": int(gesture.reactivations),
                "start_score": round(float(gesture.start_score), 4),
                "end_score": round(float(gesture.end_score), 4),
                "gate_end_reason": gesture.end_reason,
            })
            self._log_gesture_block(
                self.gesture_count, job, det, gesture_end_ms, gesture_raw
            )
            detections.append(det)
            self.windows += 1
            self.last = det

        self.gate_jobs = keep_jobs
        self._refresh_gate_status()
        return detections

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

    def configure(
        self, step_sec=None, threshold=None, gravity_by=None, window_norm=None
    ) -> dict:
        """Update live configuration without clearing buffered samples.

        Parameters:
            step_sec: Hop between windows in seconds (0.05..2.0).
            threshold: Confidence threshold in 0..1.
            gravity_by: ``'auto'``, ``'angle'`` or ``'lowpass'``.
            window_norm: True/False to toggle the per-window z-score (default off).

        Returns:
            Updated status dictionary.

        Example:
            engine.configure(step_sec=0.1, threshold=0.6)
        """
        with self._lock:
            self._apply_settings(step_sec, threshold, gravity_by, window_norm)
            return self.status()

    def set_active_cfg(self, values) -> dict:
        """Replace the activity-mask thresholds used by the next window.

        Parameters:
            values: Mapping with the five ``live_features`` active keys; the
                caller is expected to have validated it first.

        Returns:
            Copy of the thresholds now in effect.

        Example:
            engine.set_active_cfg({"acc_thr_g": 0.03, "gyro_thr_dps": 4.0,
                                   "rel_frac": 0.2, "close_sec": 0.05,
                                   "min_samples": 8})
        """
        with self._lock:
            self.active_cfg = {
                key: values[key] for key in DEFAULT_CONFIG["active"]
            }
            return dict(self.active_cfg)

    def set_gate_config(
        self,
        values=None,
        gate_enabled=None,
        window_enabled=None,
    ) -> dict:
        """Update gate thresholds and/or the gate/window switches.

        Parameters:
            values: Full ``GATE_BOUNDS`` mapping, or None to keep the current
                thresholds.
            gate_enabled: Enable/disable the causal start/end gate.
            window_enabled: Enable/disable classification-window extraction;
                when disabled the gesture is classified by sliding windows and
                a motion-weighted majority vote. Only meaningful while the gate
                is enabled.

        Returns:
            Dict with ``gate``, ``gate_enabled`` and ``window_enabled``.

        Example:
            engine.set_gate_config(gate_enabled=False)
        """
        with self._lock:
            if values is not None:
                self.gate_values = {key: values[key] for key in GATE_BOUNDS}
            if gate_enabled is not None:
                self.gate_enabled = bool(gate_enabled)
            if window_enabled is not None:
                self.window_enabled = bool(window_enabled)
            self._restart_gate("门控配置已更新，正在重新建立静息基线。")
            self.gate_state, self.gate_message = self.gate_mode_message()
            return {
                "gate": dict(self.gate_values),
                "gate_enabled": self.gate_enabled,
                "window_enabled": self.window_enabled,
            }

    def _apply_settings(self, step_sec, threshold, gravity_by, window_norm=None) -> None:
        """Validate and store settings shared by reset/configure.

        Parameters:
            step_sec: Hop length in seconds or None.
            threshold: Confidence threshold or None.
            gravity_by: Gravity-removal mode or None.
            window_norm: Per-window z-score toggle or None.

        Returns:
            None.

        Example:
            engine._apply_settings(0.1, None, "auto")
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
        if window_norm is not None:
            self.window_norm_enabled = bool(window_norm)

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

    def _predict_window(
        self, acc, gyro, ang, start_ms, end_ms, sample_count,
        model_id="kpy", with_probs=False,
    ) -> dict:
        """Build features and run the ResNet-1D on one resampled window.

        Parameters:
            acc: ``(400, 3)`` acceleration in g.
            gyro: ``(400, 3)`` angular velocity in deg/s.
            ang: ``(400, 3)`` attitude angles in degrees.
            start_ms: Window start time.
            end_ms: Window end time.
            sample_count: Number of raw samples that covered the window.
            model_id: Model registry id, e.g. ``"kpy"``.
            with_probs: Attach the full class-probability vector and class
                list, used by the sliding-window vote.

        Returns:
            Detection dictionary ready for JSON serialisation.

        Example:
            det = engine._predict_window(acc, gyro, ang, 0.0, 2000.0, 390)
        """
        t0 = time.perf_counter()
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
            if self.window_norm_enabled:
                inputs = zscore_window_columns(inputs).astype(np.float32)
            adapter = other_models.load(model_id)
            if model_id == "dxz_random":
                probs = adapter(inputs, global_values=dict(zip(self.global_names, glob)))
            else:
                probs = adapter(inputs)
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
        if with_probs:
            # Consumed by ``_vote_slides``; never emitted to the browser.
            det["window_probs"] = [float(p) for p in probs]
            det["window_classes"] = [int(c) for c in classes]
        return det

    def push(self, samples, times=None, device_rate=None, session=None, model_id="kpy", bridge_generation=None) -> dict:
        """Append a Bluetooth batch and emit only completed, lift-confirmed gestures.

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
            if bridge_generation is not None and bridge_generation[0]._generation != bridge_generation[1]:
                return {"ok": True, "stale": True, "detections": []}
            if fallback_times:
                last = self.times[-1] if self.times else -1000.0 / rate
                timeline = last + (np.arange(1, n + 1) * 1000.0 / rate)
            if session and self.session and session != self.session:
                return {"ok": True, "stale": True, "detections": []}
            if session:
                self.session = session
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

            now = time.time()
            self.arrivals.append((now, self.received))
            while self.arrivals and now - self.arrivals[0][0] > 3.0:
                self.arrivals.popleft()

            if self.times:
                keep_sec = self.window_sec + 3.0
                if self.gate_enabled and not self.window_enabled:
                    # Vote mode classifies several windows spanning the whole
                    # gesture, so keep the gesture span plus margin buffered.
                    keep_sec = max(
                        keep_sec,
                        self.window_sec + self.gate_values["max_gesture_sec"] + 0.5,
                    )
                keep_from = self.times[-1] - keep_sec * 1000.0
                drop = bisect.bisect_left(self.times, keep_from)
                if drop > 0:
                    del self.times[:drop]
                    del self.acc[:drop]
                    del self.gyro[:drop]
                    del self.ang[:drop]

            if self.gate_enabled:
                # The causal finger-contact detector is the only trigger for
                # classification. With window extraction disabled it still
                # tracks starts/ends but emits nothing.
                detections = self._predict_ready_gestures(model_id)
            else:
                detections = self._predict_sliding(model_id)
            return self._push_response(detections, session)

    def _predict_sliding(self, model_id: str) -> list[dict]:
        """Classify fixed-stride 2 s windows when the contact gate is off.

        Parameters:
            model_id: Model registry id, e.g. ``"kpy"``.

        Returns:
            New detections produced by the windows that became ready.

        Example:
            engine._predict_sliding("kpy")
        """
        if not self.times:
            return []
        win_ms = self.window_sec * 1000.0
        step_ms = self.step_sec * 1000.0
        if self.next_end_ms is None:
            self.next_end_ms = self.times[0] + win_ms

        detections: list[dict] = []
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
                window[0], window[1], window[2], start_ms, self.next_end_ms,
                window[3], model_id,
            )
            det.update({
                "gate_passed": False,
                "gate_end_reason": "disabled",
                "sliding_window": True,
                "gesture_index": self.windows + 1,
            })
            print(
                f"[window] #{self.windows + 1} mode=sliding"
                f" window={start_ms / 1000.0:.2f}-{self.next_end_ms / 1000.0:.2f}s"
                f" raw_samples={int(window[3])}"
                f" vote id={int(det['predicted_MovementId'])}"
                f" conf={float(det['confidence']):.3f}"
                f" is_gesture={bool(det.get('is_gesture', False))}",
                flush=True,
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
            # The inference thread fell behind: jump to the live edge.
            self.next_end_ms = self.times[-1] - win_ms + step_ms
        return detections

    def _next_in_ms(self) -> float | None:
        """Estimate how long until the next window can be classified.

        Returns:
            Milliseconds until the next ready window, or None when no window is
            pending (gate-only mode or empty buffer).

        Example:
            engine._next_in_ms()
        """
        if not self.times:
            return None
        if not self.gate_enabled:
            if self.next_end_ms is None:
                return None
            return max(0.0, self.next_end_ms - self.times[-1])
        win_ms = self.window_sec * 1000.0
        merge_ms = self.gate_cfg.merge_window_sec * 1000.0
        ready_times = []
        pending = self.gate_detector.pending
        for job in self.gate_jobs:
            gesture = job["gesture"]
            if gesture.end_t is None or gesture.end_reason != "quiet":
                continue
            if (
                pending is not None
                and float(pending.get("t", math.inf)) - float(gesture.end_t)
                <= self.gate_cfg.merge_window_sec
            ):
                continue
            end_ms = self.gate_origin_ms + float(gesture.end_t) * 1000.0
            if self.window_enabled:
                ready_times.append(
                    max(float(job["window_end_ms"]), end_ms + merge_ms)
                )
                continue
            starts = self._slide_plan_ms(float(job["start_ms"]), end_ms)
            slides_map = job.get("slides", {})
            next_ready = None
            for start_ms in starts:
                if round(float(start_ms), 3) not in slides_map:
                    next_ready = float(start_ms) + win_ms
                    break
            if next_ready is None:
                next_ready = max(starts[-1] + win_ms, end_ms + merge_ms)
            ready_times.append(next_ready)
        if not ready_times:
            return None
        return max(0.0, min(ready_times) - self.times[-1])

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
        next_in = self._next_in_ms()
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
            "gesture_count": self.gesture_count,
            "gate_enabled": self.gate_enabled,
            "window_enabled": self.window_enabled,
            "gate_state": self.gate_state,
            "gate_message": self.gate_message,
            "gate_rejected": self.gate_rejected,
            "rejected_impacts": int(self.gate_detector.rejected_impacts),
            "rejected_lifts": int(self.gate_detector.rejected_lifts),
            "pending_gestures": len(self.gate_jobs),
            "measured_rate": round(float(rate), 2) if rate is not None else None,
            "next_window_in_ms": next_in,
            "config": {
                "fs": self.fs,
                "window_sec": self.window_sec,
                "window_samples": self.n_out,
                "step_sec": self.step_sec,
                "threshold": self.threshold,
                "gravity_by": self.gravity_by or "auto",
                "window_norm": bool(self.window_norm_enabled),
            },
            "window_norm": bool(self.window_norm_enabled),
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
            next_in = self._next_in_ms()
            rate = self._measured_rate()
            return {
                "ok": True,
                "fs": self.fs,
                "window_sec": self.window_sec,
                "window_samples": self.n_out,
                "step_sec": self.step_sec,
                "threshold": self.threshold,
                "gravity_by": self.gravity_by or "auto",
                "window_norm": bool(self.window_norm_enabled),
                "received": self.received,
                "buffered": len(self.times),
                "buffered_seconds": round(float(buffered_seconds), 3),
                "windows": self.windows,
                "gesture_count": self.gesture_count,
                "gate_enabled": self.gate_enabled,
                "window_enabled": self.window_enabled,
                "gate_state": self.gate_state,
                "gate_message": self.gate_message,
                "gate_rejected": self.gate_rejected,
                "rejected_impacts": int(self.gate_detector.rejected_impacts),
                "rejected_lifts": int(self.gate_detector.rejected_lifts),
                "pending_gestures": len(self.gate_jobs),
                "measured_rate": round(float(rate), 2) if rate is not None else None,
                "next_window_in_ms": next_in,
                "last": self.last,
            }


LIVE = LiveInferenceEngine(
    MODEL,
    CHECKPOINT,
    DEVICE,
    active_cfg=STARTUP_ACTIVE,
    gate_cfg=STARTUP_GATE,
    gate_enabled=STARTUP_GATE_ENABLED,
    window_enabled=STARTUP_WINDOW_ENABLED,
)
# Server-side BLE fallback: used when the browser has no Web Bluetooth. It owns
# the BWT901BLE5.0_python_sdk session and pushes samples into LIVE directly.
BRIDGE = BleBridge(LIVE)


sys.path.append(str(Path(__file__).resolve().parents[2] / "cyber-demo"))
from model_registry import registry as other_models
from live_features import remove_gravity, lowpass_gravity_estimate


def _kpy_warmup(module) -> None:
    """Run one dummy forward so torch.compile finishes compiling kpy.

    Parameters:
        module: Weights-only forward (sequence ``(1, 22, 400)`` +
            global features ``(1, 382)``).

    Returns:
        None.

    Example:
        _kpy_warmup(compiled_kpy)
    """
    in_ch = int(CHECKPOINT["in_channels"])
    g_dim = int(CHECKPOINT["global_dim"])
    with torch.inference_mode():
        module(
            torch.zeros(1, in_ch, 400, device=DEVICE),
            torch.zeros(1, g_dim, device=DEVICE),
        )


def _install_kpy_compiled(compiled) -> None:
    """Swap the compiled kpy model into the server and live engine.

    Parameters:
        compiled: Returned ``OptimizedModule`` from ``torch.compile``.

    Returns:
        None.

    Example:
        _install_kpy_compiled(compiled_kpy)
    """
    global MODEL
    with LIVE._infer_lock:
        MODEL = compiled
        LIVE.model = compiled


def _compile_specs_for(model_id: str, adapter) -> list:
    """Return ``(module, warmup)`` pairs for one registry adapter.

    Parameters:
        model_id: Key in ``cyber-demo/models.json``.
        adapter: Loaded adapter object from ``other_models.get_adapter``.

    Returns:
        List of ``(torch.nn.Module, warmup_callable)``; empty for non-torch
        adapters (``syf_minirocket``) or unknown ids.

    Example:
        specs = _compile_specs_for("lqc_tcnlstm", adapter)
    """
    specs: list = []
    seen: set[int] = set()

    def add(module, warmup) -> None:
        if not isinstance(module, torch.nn.Module) or is_compiled(module):
            return
        if id(module) in seen:
            return
        seen.add(id(module))
        specs.append((module, warmup))

    if model_id == "asdeep_fusion":
        engine = getattr(adapter, "engine", None)
        if engine is None:
            return specs
        if getattr(engine, "_fusion", False):
            n_glob = int(np.asarray(engine.global_mean).size)

            def warm_fusion(module, _n=n_glob):
                with torch.inference_mode():
                    module(torch.zeros(1, 6, 400), torch.zeros(1, _n))
            add(getattr(engine, "model", None), warm_fusion)
        else:
            def warm_plain(module):
                with torch.inference_mode():
                    module(torch.zeros(1, 6, 400))
            add(getattr(engine, "model", None), warm_plain)
    elif model_id in ("dxz_seqonly", "dxz_random"):
        clf = getattr(adapter, "model", None)
        if clf is None:
            return specs
        channels = len(clf.seq_channels)
        seq_len = int(clf.seq_len)
        g_dim = int(np.asarray(clf.glob_mean).size) if bool(clf.use_global) else 0

        def warm_dxz(module, _c=channels, _t=seq_len, _g=g_dim):
            with torch.inference_mode():
                g = torch.zeros(1, _g) if _g else None
                module(torch.zeros(1, _c, _t), g)
        add(getattr(clf, "model", None), warm_dxz)
    elif model_id == "dyc_a9":
        engine = getattr(adapter, "engine", None)
        if engine is None:
            return specs
        window = int(getattr(engine, "window", 400))
        for head in getattr(engine, "_heads", []):
            in_ch = int(head.get("in_ch", 6))

            def warm_dyc(module, _c=in_ch, _t=window):
                with torch.inference_mode():
                    module(torch.zeros(1, _c, _t))
            add(head.get("model"), warm_dyc)
    elif model_id in ("lqc_tcnlstm", "lqc_tcnlstm_aug"):
        module = getattr(adapter, "_model", None)
        if module is None:
            return specs
        channels = int(np.asarray(adapter._mean).size)

        def warm_lqc(mod, _c=channels):
            with torch.inference_mode():
                mod(
                    torch.zeros(1, _c, 400),
                    # ``valid`` is a per-time-step mask (batch, 400), NOT
                    # (batch, channels): masked_pool_mask max-pools it by 8 to
                    # match the LSTM's 50 pooled steps.
                    torch.ones(1, 400, dtype=torch.bool),
                    torch.zeros(1, 0),
                )
        add(module, warm_lqc)
    elif model_id.startswith("kpy_"):
        module = getattr(adapter, "_model", None)
        if module is None:
            return specs
        channels = len(getattr(adapter, "_sequence_names", []))
        # G2 checkpoints keep a 1-wide placeholder global input; G5 uses 199.
        g_dim = int(getattr(adapter, "_global_dim", 0))

        def warm_kpy(mod, _c=channels, _g=g_dim):
            with torch.inference_mode():
                mod(torch.zeros(1, _c, 400), torch.zeros(1, _g))
        add(module, warm_kpy)
    return specs


def _bootstrap_compilation(manager: CompileManager) -> None:
    """Submit kpy and every selectable registry model for background compile.

    Parameters:
        manager: The server-wide ``CompileManager``.

    Returns:
        None. Progress is printed and recorded in ``manager.status()``.

    Example:
        _bootstrap_compilation(COMPILE)
    """
    manager.submit("kpy", MODEL, _install_kpy_compiled, _kpy_warmup)
    manager.wait("kpy")

    config = getattr(other_models, "config", {})
    raw_models = config.get("models", {}) if isinstance(config, dict) else {}
    if not isinstance(raw_models, dict):
        return
    for model_id in list(raw_models.keys()):
        try:
            adapter = other_models.get_adapter(model_id)
        except Exception as exc:  # noqa: BLE001 - one bad model must not stop others
            manager.set_state(model_id, "skipped", detail=f"load failed: {exc}")
            print(f"[compile] {model_id} 加载失败，跳过编译：{exc}", flush=True)
            continue
        try:
            specs = _compile_specs_for(model_id, adapter)
        except Exception as exc:  # noqa: BLE001
            manager.set_state(model_id, "skipped", detail=f"spec failed: {exc}")
            print(f"[compile] {model_id} 无法构造编译输入，跳过：{exc}", flush=True)
            continue
        if not specs:
            manager.set_state(model_id, "skipped", detail="non-torch or unsupported")
            print(f"[compile] {model_id} 无 torch 模型，跳过编译。", flush=True)
            continue
        slots = find_module_slots(adapter)
        refs_by_id = {id(module): refs for module, refs in slots}
        for index, (module, warmup) in enumerate(specs):
            refs = list(refs_by_id.get(id(module), []))

            def _swap(compiled, _refs=refs):
                with other_models.lock:
                    for owner, key in _refs:
                        assign_slot(owner, key, compiled)
            name = model_id if len(specs) == 1 else f"{model_id}#{index}"
            manager.submit(name, module, _swap, warmup)
            # Compile one module at a time so background compilation cannot
            # saturate the CPU while live inference is running.
            manager.wait(name)


def _start_compilation(enabled: bool) -> None:
    """Create the global compile manager and start background compilation.

    Parameters:
        enabled: False keeps every model in the uncompiled form.

    Returns:
        None.

    Example:
        _start_compilation(not args.no_compile)
    """
    global COMPILE
    COMPILE = CompileManager(enabled=enabled)
    if not COMPILE.enabled:
        return
    threading.Thread(
        target=_bootstrap_compilation,
        args=(COMPILE,),
        daemon=True,
        name="compile-bootstrap",
    ).start()


def _compile_payload() -> dict:
    """Return the compile status payload for HTTP endpoints.

    Returns:
        ``COMPILE.status()`` or a disabled placeholder.

    Example:
        payload = _compile_payload()
    """
    if COMPILE is None:
        return {
            "enabled": False,
            "models": {},
            "cache": {"cache_dir": "", "cleared": False},
        }
    return COMPILE.status()


class Handler(BaseHTTPRequestHandler):
    server_version = "ResNet1D-IMU-Demo/1.0"

    def log_message(self, fmt: str, *args) -> None:
        """Print request logs except the high-rate live push/poll endpoints."""
        message = fmt % args
        if "/api/live/push" in message or "/api/ble/poll" in message:
            return
        print("[http]", message)

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json_bytes(payload)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The tab was closed before the reply could be written. This is the
            # normal path for the sendBeacon() disconnect on page unload, so a
            # traceback here would be pure noise.
            self.close_connection = True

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
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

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
            config = getattr(other_models, "config", {})
            if not isinstance(config, dict):
                config = {}
            raw_models = next(
                (
                    config[key]
                    for key in ("models", "model_list", "available_models")
                    if key in config
                ),
                config,
            )
            models = {"kpy": "kpy_ResNet-1D"}
            if isinstance(raw_models, dict):
                entries = raw_models.items()
            elif isinstance(raw_models, list):
                entries = ((None, item) for item in raw_models)
            else:
                entries = ()
            for key, spec in entries:
                if isinstance(spec, dict):
                    model_id = next(
                        (spec[field] for field in ("id", "model_id", "key") if spec.get(field)),
                        key,
                    )
                    name = next(
                        (
                            spec[field]
                            for field in ("name", "label", "display_name", "model_name", "title")
                            if spec.get(field)
                        ),
                        model_id,
                    )
                elif isinstance(spec, str):
                    model_id, name = key, spec
                else:
                    model_id, name = key, key
                if model_id:
                    models[str(model_id)] = str(name or model_id)
            return self.send_json({"models": models})
        if path == "/api/health":
            return self.send_json({
                "ok": True,
                "model_loaded": MODEL is not None,
                "device": DEVICE,
                "model": "ResNet-1D",
                "ble_sdk_available": BLE_SDK_AVAILABLE,
                "ble_sdk_error": BLE_SDK_ERROR,
                "live": LIVE.status(),
                "compile": _compile_payload(),
            })
        if path == "/api/compile/status":
            return self.send_json({"ok": True, "compile": _compile_payload()})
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
            payload.update(active_payload())
            payload.update(gate_payload())
            payload.update(motion_payload())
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
        if path == "/api/compile/cache":
            return self._handle_compile_cache()
        if path == "/api/ble/connect":
            return self._handle_ble_connect()
        if path == "/api/ble/model":
            return self._handle_ble_model()
        if path == "/api/ble/disconnect":
            return self.send_json(BRIDGE.stop())
        if path == "/api/ble/command":
            return self._handle_ble_command()
        if path == "/api/ble/pause":
            return self._handle_ble_pause()
        if path == "/api/ble/scan":
            return self._handle_ble_scan()
        return self.send_json({"ok": False, "error": "未知 API 接口。"}, 404)

    def _handle_compile_cache(self) -> None:
        """Clear the torch.compile disk cache (body: ``{"action": "clear"}``)."""
        try:
            payload = self.read_json_body()
            action = str(payload.get("action") or "clear").lower()
            if action != "clear":
                raise ValueError("只支持 action=clear。")
            result = COMPILE.clear_cache() if COMPILE is not None else clear_cache()
            result["ok"] = True
            result["note"] = (
                "磁盘缓存已清空；当前进程已加载的模型不受影响，"
                "下次启动或重新编译时将重新编译。"
            )
            return self.send_json(result)
        except Exception as exc:
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_ble_connect(self) -> None:
        """Start a server-side BLE session through the bundled Python SDK."""
        try:
            payload = self.read_json_body()
            result = BRIDGE.start(
                device_rate=payload.get("device_rate", 100),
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

    def _handle_ble_model(self) -> None:
        """Switch the classifier of a running BLE session without reconnecting."""
        try:
            payload = self.read_json_body()
            result = BRIDGE.set_model(
                payload.get("model_id") or "kpy",
                step_sec=payload.get("step_sec"),
                threshold=payload.get("threshold"),
                gravity_by=payload.get("gravity_by"),
            )
            return self.send_json(result, 200 if result.get("ok") else 409)
        except Exception as exc:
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
            result.update(active_payload())
            result.update(gate_payload())
            result.update(motion_payload())
            return self.send_json(result)
        except Exception as exc:
            return self.send_json({"ok": False, "error": str(exc)}, 400)

    def _handle_live_config(self) -> None:
        """Update live settings and optionally the activity thresholds.

        Body fields:
            step_sec, threshold, gravity_by: existing display settings.
            active: full activity-threshold dict, applied immediately.
            active_reset: true restores ``active_thresholds.default.json``.
            gate: full start/end gate dict, applied immediately (the detector
                is rebuilt, so an in-progress gesture is discarded).
            gate_reset: true restores ``gate_thresholds.default.json`` and
                turns both switches back on.
            gate_enabled / window_enabled: mode switches, applied immediately;
                with the gate on, ``window_enabled=false`` selects the sliding
                windows + motion-weighted vote mode.
            motion: full browser motion-gate dict (milliseconds), stored as-is
                so web/motion.js can read it back on the next page load.
            motion_reset: true restores ``motion_thresholds.default.json``.
            window_norm: true/false toggles the per-window z-score.
            persist: true also writes the matching file under ``config/`` so the
                values survive a restart; otherwise the change is temporary.
        """
        try:
            payload = self.read_json_body()
            window_norm = (
                _as_bool(payload.get("window_norm"), "window_norm")
                if "window_norm" in payload else None
            )
            result = LIVE.configure(
                payload.get("step_sec"),
                payload.get("threshold"),
                payload.get("gravity_by"),
                window_norm,
            )
            result["classes"] = CLASSES
            result.update(active_payload())
            if "active" in payload or payload.get("active_reset"):
                if payload.get("active_reset"):
                    values = ensure_active_default_backup()
                else:
                    values = sanitize_active(payload.get("active"))
                if payload.get("persist"):
                    values = save_active(values)
                LIVE.set_active_cfg(values)
                result["persisted"] = bool(payload.get("persist"))
            if any(
                key in payload
                for key in ("gate", "gate_reset", "gate_enabled", "window_enabled")
            ):
                if payload.get("gate_reset"):
                    gate_values = ensure_gate_default_backup()
                    gate_enabled = True
                    window_enabled = True
                else:
                    gate_values = (
                        sanitize_gate(payload.get("gate"))
                        if "gate" in payload
                        else dict(LIVE.gate_values)
                    )
                    gate_enabled = _as_bool(
                        payload.get("gate_enabled", LIVE.gate_enabled),
                        "gate_enabled",
                    )
                    window_enabled = _as_bool(
                        payload.get("window_enabled", LIVE.window_enabled),
                        "window_enabled",
                    )
                if payload.get("persist"):
                    gate_values = save_gate(
                        gate_values, gate_enabled, window_enabled
                    )
                LIVE.set_gate_config(gate_values, gate_enabled, window_enabled)
                result.update(LIVE.status())
                result["classes"] = CLASSES
                result["gate_persisted"] = bool(payload.get("persist"))
            if "motion" in payload or payload.get("motion_reset"):
                if payload.get("motion_reset"):
                    values = ensure_motion_default_backup()
                else:
                    values = sanitize_motion(payload.get("motion"))
                if payload.get("persist"):
                    values = save_motion(values)
                set_motion_cfg(values)
                result["motion_persisted"] = bool(payload.get("persist"))
            result.update(active_payload())
            result.update(gate_payload())
            result.update(motion_payload())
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


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Threaded server that ignores clients vanishing in the middle of a reply.

    Closing a live tab fires ``navigator.sendBeacon('/api/ble/disconnect')`` and
    the socket is often already gone when the JSON reply is written. Without
    this override socketserver would print a BrokenPipeError traceback for a
    completely expected event.
    """

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        """Skip the traceback for connection-reset style errors only.

        Parameters:
            request: Socket of the failed request (unused).
            client_address: ``(host, port)`` of the peer.

        Returns:
            None.

        Example:
            server.handle_error(sock, ("127.0.0.1", 50000))
        """
        exc = sys.exc_info()[1]
        if isinstance(
            exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
        ):
            # A closed tab is the normal disconnect path; stay silent so the
            # terminal only shows window votes and final results.
            return
        super().handle_error(request, client_address)


def main() -> None:
    parser = argparse.ArgumentParser(description="启动新版 ResNet-1D IMU 手势识别 Demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--step-sec",
        type=float,
        default=0.1,
        help="门控滑窗投票的滑窗间隔（秒），默认 0.1；窗口固定 2 秒。",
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
    parser.add_argument(
        "--window-norm",
        action="store_true",
        help="启动时开启逐窗口逐通道 z-score 归一化（默认关闭，页面可随时勾选）。",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="关闭 torch.compile，全部模型使用未编译版本。",
    )
    parser.add_argument(
        "--clear-compile-cache",
        action="store_true",
        help="清空 torch.compile 磁盘缓存后退出；下次启动将重新编译。",
    )
    args = parser.parse_args()
    if args.clear_compile_cache:
        result = clear_cache(quiet=True)
        print(result["message"])
        return
    LIVE.configure(
        args.step_sec, args.threshold, args.gravity_by,
        bool(args.window_norm),
    )
    _start_compilation(not args.no_compile)

    httpd = None
    last_error = None
    for candidate_port in range(args.port, args.port + 11):
        try:
            httpd = QuietThreadingHTTPServer((args.host, candidate_port), Handler)
            break
        except OSError as exc:
            last_error = exc
    if httpd is None:
        raise SystemExit(
            f"无法绑定端口 {args.port}–{args.port + 10}。"
            f"请关闭占用端口的程序后重试。原始错误：{last_error}"
        )
    actual_port = httpd.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print("=" * 62)
    print("夜间赛车场 · 实时默认 LQC · 离线 KPY")
    print(f"离线模型：{MODEL_PATH.name} | 设备：{DEVICE}")
    print(
        f"实时识别：窗口 {LIVE.window_sec:.1f}s / {LIVE.n_out} 点 @ {LIVE.fs:.0f}Hz"
        f" | 滑窗间隔 {LIVE.step_sec:.2f}s"
        f" | 阈值 {LIVE.threshold:.2f}"
    )
    print(f"离线识别：{url}/")
    print(f"蓝牙实时：{url}/live.html")
    print("停止服务：在此窗口按 Ctrl + C")
    print("=" * 62)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url + "/live.html")).start()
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
