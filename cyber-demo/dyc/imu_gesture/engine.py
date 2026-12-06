from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import Config, load_config
from .model import build_model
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
        runs = [Path(r) for r in (run_dir if isinstance(run_dir, (list, tuple)) else [run_dir])]
        ckpts = [torch.load(r / "model.pt", map_location=device, weights_only=False) for r in runs]
        self.device = torch.device(device)
        self._heads = []
        primary = max(ckpts, key=lambda c: len(c["config"]["gestures"]))
        names_ref = [g.label for g in Config.from_dict(primary["config"]).gestures]
        self.name_index = {n: i for i, n in enumerate(names_ref)}
        for r, ck in zip(runs, ckpts):
            in_ch = int(ck.get("in_ch", 6))
            if in_ch not in (6, 9):
                raise ValueError(f"{r.name}: 只支持 6 或 9 通道模型（实际 {in_ch}）")
            n_cls = len(ck["config"]["gestures"])
            m = build_model(n_cls, in_ch=in_ch).to(device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            names = [g.label for g in Config.from_dict(ck["config"]).gestures]
            mp = np.array([self.name_index[n] for n in names], int)
            self._heads.append({
                "run": r.name,
                "model": m,
                "in_ch": in_ch,
                "map": mp,
                "mean": np.asarray(ck["mean"], np.float32),
                "std": np.asarray(ck["std"], np.float32),
                "pwin": str(ck.get("extra", {}).get("preprocessing", "")).startswith("per-window-zscore"),
                "nn": 6 if ck.get("extra", {}).get("norm") == "angle-fixed" else None,
            })
        self.model = self._heads[0]["model"]
        self.mean = self._heads[0]["mean"]
        self.std = self._heads[0]["std"]
        self.pwin_norm = self._heads[0]["pwin"]
        self.in_ch = self._heads[0]["in_ch"]

        self.cfg = Config.from_dict(primary["config"])
        if config_path is not None:
            live_cfg = load_config(config_path)
            self.cfg.inference = live_cfg.inference
        # 逐窗标准化（scale-invariant）模型：推理前对每个窗口逐通道 z-score，
        # 与 tools/train_scale_invariant.py 的训练预处理保持一致。

        # 模型自带“无动作”拒绝类时，不再用运动门控短路：让静止窗口也进入模型，
        # 由模型自己输出“无动作”，页面上才能看到“静止/无动作”的状态。
        self._has_idle = any(g.is_idle for g in self.cfg.gestures)
        self.fs = float(self.cfg.sample_rate)
        self.window = int(self.cfg.window_size)
        self.stride = int(self.cfg.stride)
        self.gravity = self.cfg.gravity_compensation if gravity is None else gravity
        self._gravity_cfg = self.gravity

        self._gr = GravityRemover(self.fs, accel_unit=self.cfg.accel_unit) if self.gravity else None
        self._buf: deque[np.ndarray] = deque(maxlen=self.window)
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
        self._gr = GravityRemover(self.fs, accel_unit=self.cfg.accel_unit)

    # ------------------------------------------------------------------ #
    @property
    def time(self) -> float:
        return self._n / self.fs

    def reset(self) -> None:
        self.gravity = self._gravity_cfg
        self._gr = GravityRemover(self.fs, accel_unit=self.cfg.accel_unit) if self.gravity else None
        if self._gr is not None:
            self._gr.reset()
        self._buf.clear()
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

    def _angle_rel(self, window_raw: np.ndarray) -> np.ndarray:
        """相对窗口首帧的旋转轨迹（度）。有设备角度就用角度差分，否则积分陀螺。"""
        if window_raw.shape[1] >= 9:
            ang = np.degrees(np.unwrap(np.radians(window_raw[:, 6:9].astype(np.float64)),
                                       axis=0, period=2 * np.pi))
        else:
            g = window_raw[:, 3:6].astype(np.float64)
            dt = 1.0 / self.fs
            ang = np.degrees(np.cumsum(g * dt, axis=0))
        return (ang - ang[0]).astype(np.float32)

    def _featurize(self, window_raw: np.ndarray) -> dict:
        base6 = window_raw[:, :6].astype(np.float32)
        return {"6": base6, "9": np.hstack([base6, self._angle_rel(window_raw)])}

    def _prepare(self, window_raw: np.ndarray, head: dict) -> torch.Tensor:
        x = self._featurize(window_raw)[str(head["in_ch"])].copy()
        if head["pwin"]:
            nn = head["nn"] or x.shape[1]
            a = x[:, :nn]
            m = a.mean(axis=0, keepdims=True)
            s = a.std(axis=0, keepdims=True)
            s[s < 1e-3] = 1.0
            x[:, :nn] = (a - m) / s
            if nn < x.shape[1]:
                x[:, nn:] = x[:, nn:] / 30.0
        x = (x - head["mean"]) / head["std"]
        return torch.from_numpy(np.ascontiguousarray(x.T)).float().unsqueeze(0)

    @torch.no_grad()
    def _predict(self, window_processed: np.ndarray) -> np.ndarray:
        probs = np.zeros(len(self.cfg.gestures), dtype=np.float32)
        for h in self._heads:
            logits = h["model"](self._prepare(window_processed, h).to(self.device))
            p = torch.softmax(logits, dim=1).cpu().numpy()[0]
            probs[h["map"]] += p
        return probs / len(self._heads)

    def classify(self, window_raw: np.ndarray) -> np.ndarray:
        """对单窗口（原始 6 轴，或 9 轴=6 轴+角度）做一次无状态分类，返回 softmax 概率。"""
        window_raw = np.asarray(window_raw, dtype=np.float32)
        if self.gravity:
            lin = remove_gravity(
                window_raw[:, :3].astype(np.float64),
                window_raw[:, 3:6].astype(np.float64),
                self.fs,
            )
            window_raw = np.hstack([lin, window_raw[:, 3:]]) if window_raw.shape[1] > 6 else \
                np.concatenate([lin, window_raw[:, 3:]], axis=1)
        return self._predict(window_raw)


    def push(self, raw: np.ndarray, gravity_removed: bool = False) -> list[Detection]:
        """送入一段原始样本 (k,6)：三轴加速度 m/s² + 三轴角速度 rad/s。

        gravity_removed=True 表示调用方（如网页用设备自带角度）已经把重力减掉，
        这时不再做任何去重力处理。
        """
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] not in (6, 9):
            raise ValueError("push 只接受 (k,6) 或 (k,9)[6 轴 + 角度]")
        if len(raw) == 0:
            return []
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
            thresh = 2.0 if self.cfg.accel_unit == "m_s2" else 0.2
            # 双向自适应：模长≈9.8(或≈1g) 说明数据含重力（蓝牙设备原始输出就是这样），
            # 必须减重力；模长≈0 说明导出工具已经去过重力，不能再减一次（否则灌进 9.8 常向量）。
            want = med >= thresh
            if want != self.gravity or (want and self._gr is None):
                self.gravity = want
                self._gr = GravityRemover(self.fs, accel_unit=self.cfg.accel_unit) if want else None
            self._grav_decided = True
            raw = pend
            self._pending = []

        for row in raw:
            acc, gyro = row[:3], row[3:6]
            lin = self._gr.update(acc, gyro) if self._gr is not None else acc
            row6 = np.concatenate([lin, gyro]).astype(np.float32)
            row_out = row6 if row.shape[0] == 6 else np.concatenate([row6, row[6:9]]).astype(np.float32)
            self._buf.append(row_out)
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
            if ig.get("enabled", True):
                w_gyro = float(np.sqrt(np.mean(window[:, 3:6] ** 2)))
                w_acc = float(np.sqrt(np.mean(window[:, :3] ** 2)))
                if w_gyro < float(ig.get("gyro_rms", 0.18)) and w_acc < float(ig.get("acc_rms", 9.0)):
                    self._idle_streak += 1
                else:
                    self._idle_streak = 0
                if self._idle_streak >= max(1, int(ig.get("hold_windows", 2))):
                    self._armed = True          # 允许下一次手势触发
                    self._stable = 0
                    if self._has_idle:
                        idle_idx = next(i for i, g in enumerate(self.cfg.gestures) if g.is_idle)
                        probs = np.zeros(len(self.cfg.gestures), dtype=np.float32)
                        probs[idle_idx] = 1.0
                        self.last_probs = probs
                        self.probs_ema = (probs if self.probs_ema is None
                                          else inf.ema_alpha * probs + (1 - inf.ema_alpha) * self.probs_ema)
                    # 9 类模型没有「无动作」输出：静止窗口直接跳过，不参与分类、不触发
                    self._last_arg = -1
                    continue
                    self._stable = 0
                    self._last_arg = idle_idx
                    continue

            probs = self._predict(window)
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

