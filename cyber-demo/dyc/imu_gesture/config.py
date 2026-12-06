from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Gesture:
    id: int
    name: str
    label: str
    desc: str = ""
    aliases: list[str] = field(default_factory=list)
    action: dict[str, Any] = field(default_factory=dict)
    is_idle: bool = False


@dataclass
class InferenceCfg:
    confidence: float = 0.5
    stable_windows: int = 2
    cooldown_s: float = 0.8
    ema_alpha: float = 0.4
    rearm_threshold: float = 0.25
    # 静止门控：窗口内加速度/角速度起伏都极小时直接跳过，杜绝"静止被误判成手势"
    motion_gate: dict[str, Any] = field(
        default_factory=lambda: {"enabled": True, "accel_std": 0.15, "gyro_std": 2.0}
    )
    # “悬停/静止”判据：角速度几乎为零（陀螺仪不受重力影响，是最干净的判据）。
    # 连续 hold_windows 个窗口都满足就直接判为「无动作」，不交给模型，
    # 避免减重力残差把静止误判成手势。acc_rms 默认给得很宽，基本不参与判断。
    idle_gate: dict[str, Any] = field(
        default_factory=lambda: {"enabled": True, "gyro_rms": 0.18, "acc_rms": 9.0, "hold_windows": 2}
    )


@dataclass
class Config:
    sample_rate: int = 200
    window_size: int = 256
    stride: int = 40
    accel_unit: str = "m_s2"
    gyro_unit: str = "deg"
    gravity_compensation: bool = True
    columns: dict[str, str] = field(default_factory=dict)
    inference: InferenceCfg = field(default_factory=InferenceCfg)
    gestures: list[Gesture] = field(default_factory=list)
    path: Path | None = None

    @property
    def n_classes(self) -> int:
        return len(self.gestures)

    @property
    def window_seconds(self) -> float:
        return self.window_size / self.sample_rate

    def labels(self) -> list[str]:
        return [g.label for g in self.gestures]

    def names(self) -> list[str]:
        return [g.name for g in self.gestures]

    def by_name(self, name: str) -> Gesture | None:
        key = name.strip().lower()
        for g in self.gestures:
            if g.name.lower() == key or key in [a.lower() for a in g.aliases]:
                return g
        return None

    def by_label(self, label: str) -> Gesture | None:
        key = label.strip()
        for g in self.gestures:
            if g.label == key or g.name == key:
                return g
            if key.lower() in [a.lower() for a in g.aliases]:
                return g
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "window_size": self.window_size,
            "stride": self.stride,
            "accel_unit": self.accel_unit,
            "gyro_unit": self.gyro_unit,
            "gravity_compensation": self.gravity_compensation,
            "columns": self.columns,
            "inference": vars(self.inference),
            "gestures": [vars(g) for g in self.gestures],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        return cls(
            sample_rate=int(raw.get("sample_rate", 200)),
            window_size=int(raw.get("window_size", 256)),
            stride=int(raw.get("stride", 40)),
            accel_unit=raw.get("accel_unit", "m_s2"),
            gyro_unit=raw.get("gyro_unit", "deg"),
            gravity_compensation=bool(raw.get("gravity_compensation", True)),
            columns=dict(raw.get("columns", {}) or {}),
            inference=InferenceCfg(**{k: v for k, v in (raw.get("inference") or {}).items()
                                      if k in InferenceCfg.__dataclass_fields__}),
            gestures=[
                Gesture(
                    id=int(g.get("id", i)),
                    name=g["name"],
                    label=g.get("label", g["name"]),
                    desc=g.get("desc", ""),
                    aliases=list(g.get("aliases", [])),
                    action=dict(g.get("action", {})),
                    is_idle=bool(g.get("is_idle", False)),
                )
                for i, g in enumerate(raw["gestures"])
            ],
        )


def load_config(path: str | Path) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = Config.from_dict(raw)
    cfg.path = Path(path)
    if not cfg.gestures:
        raise ValueError(f"{path} 中没有定义核心 gestures 列表")
    return cfg

