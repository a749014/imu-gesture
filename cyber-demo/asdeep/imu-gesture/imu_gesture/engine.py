from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import Config, load_config
from .feature_extract import extract_global_features
from .model import build_fusion_model, build_model
from .orientation import GravityRemover, remove_gravity


@dataclass
class Detection:
    gesture_id: int
    label: str
    prob: float
    t: float
    probs: np.ndarray

    def to_dict(self) -> dict:
        return {
            "gesture_id": self.gesture_id,
            "label": self.label,
            "prob": float(self.prob),
            "t": float(self.t),
        }


class RecognitionEngine:
    """流式识别：去重力 → 滑窗 → 归一化 → 模型 → EMA 平滑 → 去抖/冷却。"""

    def __init__(
        self,
        run_dir: str | Path,
        config_path: str | Path | None = None,
        device: str = "cpu",
        gravity: bool | None = None,
    ):
        run_dir = Path(run_dir)
        ckpt = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
        if ckpt.get("in_ch", 6) != 6:
            raise ValueError("Complete-gesture model: use python -m imu_gesture.predict_groups with segmented CSV")
        n_classes = len(ckpt["config"]["gestures"])
        self._fusion = ckpt.get("arch", "imunet") == "fusion"
        if self._fusion:
            self.model = build_fusion_model(
                n_classes,
                in_ch=ckpt.get("in_ch", 6),
                n_global=int(ckpt["n_global"]),
            ).to(device)
            self.global_columns = list(ckpt["global_columns"])
            self.global_mean = np.asarray(ckpt["global_mean"], dtype=np.float32)
            self.global_std = np.asarray(ckpt["global_std"], dtype=np.float32)
            self.global_clip_lo = np.asarray(ckpt["global_clip_lo"], dtype=np.float32)
            self.global_clip_hi = np.asarray(ckpt["global_clip_hi"], dtype=np.float32)
        else:
            self.model = build_model(n_classes).to(device)
            self.global_columns = []
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.device = torch.device(device)

        self.cfg = Config.from_dict(ckpt["config"])
        if config_path is not None:
            live_cfg = load_config(config_path)
            self.cfg.inference = live_cfg.inference
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["std"], dtype=np.float32)

        # 模型自带“无动作”拒绝类时，不再用运动门控短路：让静止窗口也进入模型，
        # 由模型自己输出“无动作”，页面上才能看到“静止/无动作”的状态。
        self._has_idle = any(g.is_idle for g in self.cfg.gestures)
        self.fs = float(self.cfg.sample_rate)
        self.window = int(self.cfg.window_size)
        self.stride = int(self.cfg.stride)
        self.gravity = self.cfg.gravity_compensation if gravity is None else gravity
        self._gravity_cfg = self.gravity

        # push() 的输入约定固定为 m/s² + rad/s，与 checkpoint 的训练单位无关。
        self._gr = GravityRemover(self.fs, accel_unit="m_s2") if self.gravity else None
        self._buf: deque[np.ndarray] = deque(maxlen=self.window)
        self._angle_buf: deque[np.ndarray | None] = deque(maxlen=self.window)
        self._since_infer = 0
        self._n = 0

        # 自适应重力开关：不同导出工具有的给含重力的加速度（模长≈9.8），
        # 有的直接给线性加速度（模长≈0）。用开头 100 个样本的模长中位数判断，
        # 避免在已经去过重力的数据上再去一次重力（那会把 9.8 常向量灌进信号）。
        self._grav_decided = False
        self._pending: list[np.ndarray] = []
        self.gravity_auto = True

        self.probs_ema: np.ndarray | None = None
        self.last_probs: np.ndarray | None = None
        self._stable = 0
        self._last_arg = -1
        self._last_fire_t = -1e9
        self._armed = True
        # 灵敏度基准：页面上滑动“灵敏度”时按倍数缩放置信度阈值
        self._base_conf = float(self.cfg.inference.confidence)

    def set_sensitivity(self, sens: float) -> None:
        """sens > 1 更灵敏（阈值更低），< 1 更保守。范围限制在 0.15–0.9。"""
        try:
            sens = float(sens)
        except (TypeError, ValueError):
            sens = 1.0
        sens = min(max(sens, 0.5), 2.0)
        self.cfg.inference.confidence = float(min(max(self._base_conf / sens, 0.15), 0.9))

    def enable_gravity_filter(self) -> None:
        """退回“自己做去重力”的模式（网页突然拿不到设备角度时兜底）。"""
        self.gravity = True
        self._grav_decided = False
        self._gr = GravityRemover(self.fs, accel_unit="m_s2")

    # ------------------------------------------------------------------ #
    @property
    def time(self) -> float:
        return self._n / self.fs

    def reset(self) -> None:
        self.gravity = self._gravity_cfg
        self._gr = GravityRemover(self.fs, accel_unit="m_s2") if self.gravity else None
        if self._gr is not None:
            self._gr.reset()
        self._buf.clear()
        self._angle_buf.clear()
        self._since_infer = 0
        self._n = 0
        self._grav_decided = False
        self._pending = []
        self.probs_ema = None
        self.last_probs = None
        self._stable = 0
        self._last_arg = -1
        self._last_fire_t = -1e9
        self._armed = True
        self._idle_streak = 0

    def _prepare(self, window_raw: np.ndarray) -> torch.Tensor:
        x = (window_raw.astype(np.float32) - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(x.T)).float().unsqueeze(0)

    def _prepare_fusion(
        self,
        window_raw: np.ndarray,
        angles_deg: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a live window into fusion-model inputs.

        Live samples arrive as acceleration in ``m/s²`` and gyro in ``rad/s``.
        The fusion checkpoint was trained on ``g`` / ``deg/s`` and relative
        angles in ``deg``.  When the caller provides device angles, they are
        unwrapped and made relative to the first sample; otherwise the gyro is
        integrated over the window as a fallback.

        Parameters:
            window_raw: ``(T, 6)`` live window: acc m/s² + gyro rad/s.
            angles_deg: Optional ``(T, 3)`` device roll/pitch/yaw in degrees.

        Returns:
            ``(x_seq, x_glob)`` tensors with a batch dimension.

        Example:
            x_seq, x_glob = engine._prepare_fusion(window, angles)
        """
        acc_g = window_raw[:, :3].astype(np.float32) / 9.80665
        gyro_dps = window_raw[:, 3:].astype(np.float32) * (180.0 / np.pi)
        if angles_deg is not None and len(angles_deg) == len(window_raw):
            ang = np.asarray(angles_deg, dtype=np.float32)
            ang = np.rad2deg(np.unwrap(np.deg2rad(ang), axis=0)).astype(np.float32)
            ang_rel = ang - ang[0]
        else:
            dt = 1.0 / self.fs
            ang_rel = np.cumsum(gyro_dps * dt, axis=0).astype(np.float32)
            ang_rel -= ang_rel[0]
        valid = np.ones(len(window_raw), dtype=bool)

        seq = np.concatenate([acc_g, gyro_dps], axis=1)
        mean = np.asarray(self.mean, dtype=np.float32).reshape(-1)
        std = np.asarray(self.std, dtype=np.float32).reshape(-1)
        seq = (seq - mean) / std

        feats = extract_global_features(acc_g, gyro_dps, ang_rel, valid, self.fs)
        missing = [column for column in self.global_columns if column not in feats]
        if missing:
            raise RuntimeError(f"feature extractor missing columns: {missing[:5]}")
        glob = np.asarray(
            [feats[column] for column in self.global_columns], dtype=np.float32
        )
        glob = np.nan_to_num(glob, nan=0.0, posinf=0.0, neginf=0.0)
        glob = np.clip(glob, self.global_clip_lo, self.global_clip_hi)
        glob = (glob - self.global_mean) / self.global_std
        return (
            torch.from_numpy(np.ascontiguousarray(seq.T)).float().unsqueeze(0),
            torch.from_numpy(np.ascontiguousarray(glob)).float().unsqueeze(0),
        )

    @torch.no_grad()
    def _predict(
        self,
        window_processed: np.ndarray,
        angles_deg: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._fusion:
            x_seq, x_glob = self._prepare_fusion(window_processed, angles_deg)
            logits = self.model(x_seq.to(self.device), x_glob.to(self.device))
        else:
            logits = self.model(self._prepare(window_processed).to(self.device))
        return torch.softmax(logits, dim=1).cpu().numpy()[0]

    def classify(
        self,
        window_raw: np.ndarray,
        angles_deg: np.ndarray | None = None,
    ) -> np.ndarray:
        """对单窗口（原始 6 轴）做一次无状态分类，返回 softmax 概率。"""
        window_raw = np.asarray(window_raw, dtype=np.float32)
        if self.gravity:
            lin = remove_gravity(
                window_raw[:, :3].astype(np.float64),
                window_raw[:, 3:].astype(np.float64),
                self.fs,
            )
            window_raw = np.concatenate([lin, window_raw[:, 3:]], axis=1)
        return self._predict(window_raw, angles_deg)


    def push(
        self,
        raw: np.ndarray,
        gravity_removed: bool = False,
        angles_deg: np.ndarray | None = None,
    ) -> list[Detection]:
        """送入一段原始样本 (k,6)：三轴加速度 m/s² + 三轴角速度 rad/s。

        gravity_removed=True 表示调用方（如网页用设备自带角度）已经把重力减掉，
        这时不再做任何去重力处理。``angles_deg`` 可选，为同一批样本的设备
        roll/pitch/yaw（度），用于融合模型的相对角度特征；长度不匹配时退回
        陀螺仪积分。
        """
        raw = np.asarray(raw, dtype=np.float64).reshape(-1, 6)
        if len(raw) == 0:
            return []
        angles = None
        if angles_deg is not None:
            angles = np.asarray(angles_deg, dtype=np.float32).reshape(-1, 3)
            if len(angles) != len(raw):
                angles = None
        if gravity_removed:
            self.gravity = False
            self._gr = None
            self._grav_decided = True

        inf = self.cfg.inference
        fired: list[Detection] = []

        if not self._grav_decided:
            self._pending.append(raw)
            pend = np.concatenate(self._pending, axis=0)
            if len(pend) < 100:
                return []
            med = float(np.median(np.linalg.norm(pend[:, :3], axis=1)))
            # push() 固定接收 m/s² + rad/s；模长≈9.8 说明含重力。
            thresh = 2.0
            # 双向自适应：模长≈9.8 说明数据含重力（蓝牙设备原始输出就是这样），
            # 必须减重力；模长≈0 说明导出工具已经去过重力，不能再减一次（否则灌进 9.8 常向量）。
            want = med >= thresh
            if want != self.gravity or (want and self._gr is None):
                self.gravity = want
                self._gr = GravityRemover(self.fs, accel_unit="m_s2") if want else None
            self._grav_decided = True
            raw = pend
            self._pending = []

        for i, row in enumerate(raw):
            acc, gyro = row[:3], row[3:]
            lin = self._gr.update(acc, gyro) if self._gr is not None else acc
            self._buf.append(np.concatenate([lin, gyro]).astype(np.float32))
            self._angle_buf.append(None if angles is None else angles[i])
            self._n += 1
            self._since_infer += 1

            if len(self._buf) < self.window or (self._n > self.window and self._since_infer < self.stride):
                continue
            self._since_infer = 0

            window = np.stack(self._buf)
            mg = inf.motion_gate or {}
            if mg.get("enabled", True) and not self._has_idle:
                # accel_std 单位 m/s²（0.15 ≈ 0.015g），gyro_std 单位 deg/s
                if (float(window[:, :3].std()) < float(mg.get("accel_std", 0.15))
                        and float(window[:, 3:].std()) < float(mg.get("gyro_std", 2.0))):
                    continue
            # 悬停/静止判据：陀螺仪不受重力影响，静止时几乎为零（实测静止 RMS≈0.015，
            # 最轻的手势也有 0.19+ rad/s）。残差再大的加速度噪声也不会让陀螺仪变“吵”，
            # 所以用它兜底最可靠：连续 hold_windows 个窗口都很安静 → 直接判「无动作」。
            ig = inf.idle_gate or {}
            if ig.get("enabled", True) and self._has_idle:
                w_gyro = float(np.sqrt(np.mean(window[:, 3:] ** 2)))
                w_acc = float(np.sqrt(np.mean(window[:, :3] ** 2)))
                if w_gyro < float(ig.get("gyro_rms", 0.18)) and w_acc < float(ig.get("acc_rms", 9.0)):
                    self._idle_streak += 1
                else:
                    self._idle_streak = 0
                if self._idle_streak >= max(1, int(ig.get("hold_windows", 2))):
                    idle_idx = next(i for i, g in enumerate(self.cfg.gestures) if g.is_idle)
                    probs = np.zeros(len(self.cfg.gestures), dtype=np.float32)
                    probs[idle_idx] = 1.0
                    self.last_probs = probs
                    self.probs_ema = (probs if self.probs_ema is None
                                      else inf.ema_alpha * probs + (1 - inf.ema_alpha) * self.probs_ema)
                    self._armed = True          # 允许下一次手势触发
                    self._stable = 0
                    self._last_arg = idle_idx
                    continue

            window_angles = None
            if self._fusion and all(angle is not None for angle in self._angle_buf):
                window_angles = np.stack(self._angle_buf)
            probs = self._predict(window, window_angles)
            self.last_probs = probs
            if self.probs_ema is None:
                self.probs_ema = probs.copy()
            else:
                self.probs_ema = inf.ema_alpha * probs + (1 - inf.ema_alpha) * self.probs_ema

            arg = int(self.probs_ema.argmax())
            conf = float(self.probs_ema[arg])
            is_idle_now = self._has_idle and self.cfg.gestures[arg].is_idle
            if conf < inf.rearm_threshold or is_idle_now:
                # 置信度回落到低位、或模型判定为“无动作”，才允许下一次触发，
                # 避免同一个手势在滑窗里滞留时重复执行
                self._armed = True
            if conf >= inf.confidence:
                self._stable = self._stable + 1 if arg == self._last_arg else 1
                self._last_arg = arg
            else:
                self._stable = 0

            if (
                self._armed
                and self._stable >= inf.stable_windows
                and self.time - self._last_fire_t >= inf.cooldown_s
                and conf >= inf.confidence
            ):
                self._stable = 0
                if self.cfg.gestures[arg].is_idle:
                    # 拒绝类：算一次“看见静止”，但不触发指令；并且保持待触发状态，
                    # 这样“手势 → 静止 → 手势”可以连续触发
                    self._armed = True
                    continue
                self._last_fire_t = self.time
                self._armed = False
                fired.append(
                    Detection(
                        gesture_id=arg,
                        label=self.cfg.gestures[arg].label,
                        prob=conf,
                        t=self.time,
                        probs=self.probs_ema.copy(),
                    )
                )
        return fired

    def topk(self, k: int = 3) -> list[tuple[str, float]]:
        if self.last_probs is None:
            return []
        idx = np.argsort(self.last_probs)[::-1][:k]
        return [(self.cfg.gestures[int(i)].label, float(self.last_probs[i])) for i in idx]
