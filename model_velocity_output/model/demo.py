"""Local BLE demo for real-time VelocityNet trajectory reconstruction."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
RUN_DIR = Path(os.environ.get("TRAJ_RUN_DIR", ROOT / "work" / "runs" / "traj_s42_long"))
HTML_FILE = ROOT / "web_demo.html"
def _resolve_bluetooth_root() -> Path:
    """Locate the ``bluetooth_loss_test`` project that provides ``app``.

    The directory can be given explicitly via ``WT901_BLUETOOTH_ROOT`` (or
    ``WT901_BLUETOOTH_ROOT`` pointing at the repo that contains ``app/``).
    Otherwise, search upwards from this file for a sibling folder named
    ``bluetooth_loss_test``.

    Returns:
        Path to the directory containing the ``app`` package.

    Example:
        root = _resolve_bluetooth_root()  # .../bluetooth_loss_test
    """
    env_root = os.environ.get("WT901_BLUETOOTH_ROOT")
    if env_root:
        return Path(env_root)
    for parent in ROOT.parents:
        candidate = parent / "bluetooth_loss_test"
        if (candidate / "app").is_dir():
            return candidate
    return ROOT.parent.parent / "bluetooth_loss_test"


BLUETOOTH_ROOT = _resolve_bluetooth_root()

for _path in (BLUETOOTH_ROOT, BLUETOOTH_ROOT / "BWT901BLE5.0_python_sdk"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app.events import EventBus  # noqa: E402
from app.models import LinkState, LinkStatus, OUTPUT_RATE_CODES, SensorSample  # noqa: E402
from app.sdk_loader import ensure_sdk_paths  # noqa: E402
from app.transports.ble import BleTransport  # noqa: E402
from ble_config import BleReliabilityConfig  # noqa: E402
from net import VelocityNet  # noqa: E402

ensure_sdk_paths()

G = 9.80665
SUPPORTED_RATES = sorted(OUTPUT_RATE_CODES)
HISTORY_FRAMES = 512
INFERENCE_BATCH_FRAMES = 8
STATIONARY_ACCEL_THRESHOLD = 0.15
MOVING_ACCEL_THRESHOLD = 0.25
STATIONARY_SPEED_THRESHOLD = 0.025
MOVING_SPEED_THRESHOLD = 0.04
STATIONARY_DWELL_SECONDS = 0.075


def load_model(run_dir: Path, device: torch.device):
    """Load a trained VelocityNet and its normalization values.

    Args:
        run_dir: Run directory containing ``config.json`` and ``model.pt``.
        device: Torch device used for inference.

    Returns:
        Tuple of the evaluation model, channel mean/std, and velocity scale.

    Example:
        model, mean, std, scale = load_model(RUN_DIR, torch.device("cpu"))
    """
    import json

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(run_dir / "model.pt", map_location=device,
                            weights_only=False)
    model = VelocityNet(n_channels=6, hidden=config["hidden"],
                        dropout=config["dropout"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    scaler = checkpoint["scaler"]
    mean = np.asarray(scaler["x_mean"], dtype=np.float32)
    std = np.asarray(scaler["x_std"], dtype=np.float32)
    velocity_scale = float(scaler["vel_std"])
    return model, mean, std, velocity_scale


def sensor_to_model_input(values: dict[str, float]) -> np.ndarray:
    """Convert WitMotion frame values to the model's six SI input channels.

    Args:
        values: One 0x61 frame with acceleration (g), gyro (deg/s), and angles.

    Returns:
        Float32 ``[linear_acc_xyz (m/s^2), gyro_xyz (rad/s)]``.

    Example:
        frame = sensor_to_model_input({"AccX": 0, "AccY": 0, "AccZ": 1,
                                       "AsX": 0, "AsY": 0, "AsZ": 0,
                                       "AngX": 0, "AngY": 0})
    """
    roll = math.radians(float(values["AngX"]))
    pitch = math.radians(float(values["AngY"]))
    acc = np.asarray([values["AccX"], values["AccY"], values["AccZ"]],
                     dtype=np.float32) * G
    gravity = G * np.asarray([
        -math.sin(pitch),
        math.sin(roll) * math.cos(pitch),
        math.cos(roll) * math.cos(pitch),
    ], dtype=np.float32)
    gyro = np.radians(np.asarray([values["AsX"], values["AsY"], values["AsZ"]],
                                 dtype=np.float32))
    return np.concatenate((acc - gravity, gyro)).astype(np.float32)


class ConnectRequest(BaseModel):
    """Validated BLE connection settings submitted by the page."""

    address: str = Field(min_length=1, max_length=128)
    rate_hz: int = Field(default=200, ge=1, le=200)
    name_keyword: str = Field(default="WT", max_length=64)


class DemoManager:
    """Own the BLE transport, model state, trajectory and browser clients."""

    def __init__(self) -> None:
        """Initialize model state and empty live-session buffers.

        Returns:
            None.

        Example:
            manager = DemoManager()
        """
        if not (RUN_DIR / "model.pt").exists():
            raise FileNotFoundError(f"Model checkpoint not found: {RUN_DIR / 'model.pt'}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.x_mean, self.x_std, self.velocity_scale = load_model(
            RUN_DIR, self.device)
        self.bus = EventBus()
        self.transport: BleTransport | None = None
        self.rate_hz = 200
        self.link_state = "disconnected"
        self.link_detail = ""
        self.sample_index = -1
        self.last_emitted_index = -1
        self.history: deque[tuple[int, np.ndarray]] = deque(maxlen=HISTORY_FRAMES)
        self.position = np.zeros(2, dtype=np.float64)
        self.points: list[list[float]] = [[0.0, 0.0]]
        self.is_stationary = False
        self.stationary_candidate_frames = 0
        self.incoming: asyncio.Queue[SensorSample] = asyncio.Queue(maxsize=2048)
        self.clients: set[asyncio.Queue[dict[str, Any]]] = set()
        self.consumer_task: asyncio.Task | None = None
        self.connect_task: asyncio.Task | None = None
        self.bus.subscribe(SensorSample, self._on_sample)
        self.bus.subscribe(LinkStatus, self._on_status)

    def _on_sample(self, sample: SensorSample) -> None:
        """Queue BLE samples without blocking the BLE event loop.

        Args:
            sample: Unified sensor event published by the transport.

        Returns:
            None.

        Example:
            manager._on_sample(sample)
        """
        if sample.frame_type != "acc_gyro_angle":
            return
        if self.incoming.full():
            try:
                self.incoming.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.incoming.put_nowait(sample)

    def _on_status(self, event: LinkStatus) -> None:
        """Mirror transport state for API and WebSocket clients.

        Args:
            event: Link lifecycle event emitted by the BLE transport.

        Returns:
            None.

        Example:
            manager._on_status(status_event)
        """
        self.link_state = event.state.value
        self.link_detail = event.detail
        self._broadcast({"type": "status", **self.status()})

    def status(self) -> dict[str, Any]:
        """Return a JSON-ready snapshot of the demo state.

        Args:
            None.

        Returns:
            Current connection, rate, device, and trajectory counters.

        Example:
            current = manager.status()
        """
        transport = self.transport
        return {
            "state": self.link_state,
            "detail": self.link_detail,
            "rate_hz": self.rate_hz,
            "connected": bool(transport and transport.is_connected),
            "frames": self.sample_index + 1,
            "points": len(self.points),
            "device_name": getattr(getattr(transport, "_device", None), "name", None),
            "compute": str(self.device),
            "motion_state": "stationary" if self.is_stationary else "moving",
        }

    async def connect(self, request: ConnectRequest) -> None:
        """Start a BLE connection and apply the requested sensor output rate.

        Args:
            request: Selected address, sensor rate, and name filter.

        Returns:
            None; connection progress is sent through the status endpoint.

        Example:
            await manager.connect(ConnectRequest(address="AA:BB:CC:DD:EE:FF"))
        """
        if self.transport is not None:
            raise RuntimeError("A BLE session is already running")
        self.bus.bind_loop(asyncio.get_running_loop())
        ble_config = BleReliabilityConfig(
            scan_timeout=20,
            scan_retries=3,
            connect_timeout=25,
            register_polling=False,
            data_watchdog_timeout=8,
        )
        transport = BleTransport(
            bus=self.bus,
            target_mac=request.address.strip(),
            name_keyword=request.name_keyword.strip() or "WT",
            scan_timeout=ble_config.scan_timeout,
            scan_retries=ble_config.scan_retries,
            config=ble_config,
        )
        self.transport = transport
        self.rate_hz = request.rate_hz
        self.link_state = "connecting"
        self.link_detail = "正在连接所选 BLE 设备"
        self.consumer_task = asyncio.create_task(self._consume_samples())
        await transport.start()
        self.connect_task = asyncio.create_task(self._apply_rate_when_ready(request.rate_hz))

    async def _apply_rate_when_ready(self, rate_hz: int) -> None:
        """Wait for the link and write its requested output-rate register.

        Args:
            rate_hz: Supported output rate in hertz.

        Returns:
            None; updates link state if the sensor rejects the command.

        Example:
            asyncio.create_task(manager._apply_rate_when_ready(200))
        """
        while True:
            transport = self.transport
            if transport is None:
                return
            if transport.is_connected:
                try:
                    await transport.set_output_rate(rate_hz)
                    self.link_detail = f"输出速率已设为 {rate_hz} Hz"
                except Exception as exc:
                    self.link_detail = f"连接成功，但设置采样率失败: {exc}"
                self._broadcast({"type": "status", **self.status()})
                return
            if self.link_state == LinkState.ERROR.value:
                return
            await asyncio.sleep(0.1)

    async def disconnect(self) -> None:
        """Stop the active BLE transport and its sample consumer.

        Args:
            None.

        Returns:
            None.

        Example:
            await manager.disconnect()
        """
        transport, self.transport = self.transport, None
        if transport is not None:
            await transport.stop()
        for task in (self.connect_task, self.consumer_task):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(task for task in (self.connect_task, self.consumer_task)
                               if task is not None), return_exceptions=True)
        self.connect_task = None
        self.consumer_task = None
        self.link_state = "disconnected"
        self.link_detail = "已断开"
        self._broadcast({"type": "status", **self.status()})

    async def set_rate(self, rate_hz: int) -> None:
        """Change the connected sensor's output rate.

        Args:
            rate_hz: One of the rates supported by the sensor register.

        Returns:
            None; raises when disconnected or the register write fails.

        Example:
            await manager.set_rate(100)
        """
        if rate_hz not in OUTPUT_RATE_CODES:
            raise ValueError(f"Unsupported rate: {rate_hz}")
        if self.transport is None or not self.transport.is_connected:
            raise RuntimeError("请先连接 BLE 设备")
        await self.transport.set_output_rate(rate_hz)
        self.rate_hz = rate_hz
        self.link_detail = f"输出速率已设为 {rate_hz} Hz"
        self._broadcast({"type": "status", **self.status()})

    def clear_trajectory(self) -> None:
        """Reset the integrated path while preserving the BLE connection.

        Args:
            None.

        Returns:
            None; the next predicted frame starts from the origin.

        Example:
            manager.clear_trajectory()
        """
        self.position[:] = 0
        self.points = [[0.0, 0.0]]
        self.last_emitted_index = self.sample_index
        self._broadcast({"type": "clear", "points": self.points})

    def _filter_stationary_velocity(self, acceleration: np.ndarray,
                                    velocity: np.ndarray) -> np.ndarray:
        """Suppress model velocity when acceleration and speed jointly indicate rest.

        Args:
            acceleration: De-gravitated XYZ acceleration in meters per second squared.
            velocity: Predicted planar velocity in meters per second.

        Returns:
            Filtered planar velocity; returns zeros while stationary or in its low-speed deadband.

        Example:
            filtered = manager._filter_stationary_velocity(acc_xyz, predicted_v)
        """
        acceleration_norm = float(np.linalg.norm(acceleration))
        speed = float(np.linalg.norm(velocity))
        low_acceleration = acceleration_norm < STATIONARY_ACCEL_THRESHOLD
        low_speed = speed < STATIONARY_SPEED_THRESHOLD

        if self.is_stationary:
            if (acceleration_norm >= MOVING_ACCEL_THRESHOLD
                    or speed >= MOVING_SPEED_THRESHOLD):
                self.is_stationary = False
                self.stationary_candidate_frames = 0
            else:
                return np.zeros_like(velocity)

        if low_acceleration and low_speed:
            self.stationary_candidate_frames += 1
            required_frames = max(1, math.ceil(self.rate_hz * STATIONARY_DWELL_SECONDS))
            if self.stationary_candidate_frames >= required_frames:
                self.is_stationary = True
            return np.zeros_like(velocity)

        self.stationary_candidate_frames = 0
        return velocity

    def _predict(self, normalized: np.ndarray) -> np.ndarray:
        """Run VelocityNet over normalized channel-first IMU history.

        Args:
            normalized: Float32 input with shape ``(time, 6)``.

        Returns:
            Per-frame velocity in meters per second.

        Example:
            velocities = manager._predict(np.zeros((32, 6), dtype=np.float32))
        """
        tensor = torch.from_numpy(normalized.T.copy())[None].to(self.device)
        with torch.inference_mode():
            return self.model(tensor)[0].cpu().numpy() * self.velocity_scale

    async def _consume_samples(self) -> None:
        """Normalize incoming frames, infer in short batches, and integrate velocity.

        Args:
            None.

        Returns:
            None; sends newly reconstructed points to connected browsers.

        Example:
            manager.consumer_task = asyncio.create_task(manager._consume_samples())
        """
        while True:
            sample = await self.incoming.get()
            values = sample.values
            self.sample_index += 1
            self.history.append((self.sample_index, sensor_to_model_input(values)))
            if len(self.history) < 13 or (self.sample_index + 1) % INFERENCE_BATCH_FRAMES:
                continue

            rows = list(self.history)
            normalized = (np.stack([item[1] for item in rows]) - self.x_mean) / self.x_std
            velocity = await asyncio.to_thread(self._predict, normalized)

            oldest_index = rows[0][0]
            newest_center = self.sample_index - 6
            first_center = max(self.last_emitted_index + 1, oldest_index + 6)
            if first_center > newest_center:
                continue
            dt = 1.0 / self.rate_hz
            additions = []
            for frame_index in range(first_center, newest_center + 1):
                output_index = frame_index - oldest_index
                filtered_velocity = self._filter_stationary_velocity(
                    rows[output_index][1][:3], velocity[output_index])
                self.position += filtered_velocity * dt
                point = [float(self.position[0]), float(self.position[1])]
                self.points.append(point)
                additions.append(point)
            # 推送最新速度（取最后一帧）
            latest_v = velocity[newest_center - oldest_index]
            vnorm = float(np.linalg.norm(latest_v))
            self._broadcast({
                "type": "velocity",
                "velocity": [float(latest_v[0]), float(latest_v[1])],
                "speed": vnorm,
                "frames": self.sample_index + 1
            })
            self.last_emitted_index = newest_center
            if len(self.points) > 12000:
                self.points = self.points[-12000:]
            self._broadcast({"type": "points", "points": additions,
                             "frames": self.sample_index + 1,
                             "rate_hz": self.rate_hz,
                             "motion_state": "stationary" if self.is_stationary else "moving"})

    def _broadcast(self, message: dict[str, Any]) -> None:
        """Fan one JSON-ready message out without blocking sensor callbacks.

        Args:
            message: Payload sent to every currently connected browser.

        Returns:
            None.

        Example:
            manager._broadcast({"type": "status", "state": "connected"})
        """
        for queue in tuple(self.clients):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                pass


manager = DemoManager()
app = FastAPI(title="VelocityNet IMU 轨迹重现 Demo")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """Serve the interactive trajectory page.

    Args:
        None.

    Returns:
        HTML page loaded from ``web_demo.html``.

    Example:
        GET /
    """
    return HTMLResponse(HTML_FILE.read_text(encoding="utf-8"))


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    """Expose supported output rates and the loaded model device.

    Args:
        None.

    Returns:
        Configuration payload for the page.

    Example:
        GET /api/config
    """
    return {"rates": SUPPORTED_RATES, "default_rate_hz": 200,
            "run_dir": RUN_DIR.name, "compute": str(manager.device)}


@app.get("/api/devices")
async def scan_devices(name_keyword: str = "WT") -> list[dict[str, str]]:
    """Scan for nearby BLE sensors matching a device-name substring.

    Args:
        name_keyword: Case-insensitive device filter; defaults to ``WT``.

    Returns:
        Discovered address/name pairs.

    Example:
        GET /api/devices?name_keyword=WT
    """
    try:
        devices = await BleTransport.scan_devices(timeout=6, name_keyword=name_keyword)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"BLE 扫描失败: {exc}") from exc
    return [{"address": device.address, "name": device.name or "未命名设备"}
            for device in devices]


@app.post("/api/connect")
async def connect(request: ConnectRequest) -> dict[str, Any]:
    """Start a connection to the selected sensor.

    Args:
        request: BLE address, requested rate, and name keyword.

    Returns:
        Current connection state.

    Example:
        POST /api/connect with ``{"address":"...", "rate_hz":200}``
    """
    try:
        await manager.connect(request)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return manager.status()


@app.post("/api/disconnect")
async def disconnect() -> dict[str, Any]:
    """Disconnect the sensor and release its background tasks.

    Args:
        None.

    Returns:
        Final disconnected status.

    Example:
        POST /api/disconnect
    """
    await manager.disconnect()
    return manager.status()


@app.post("/api/rate/{rate_hz}")
async def set_rate(rate_hz: int) -> dict[str, Any]:
    """Set a supported sensor output rate.

    Args:
        rate_hz: Sensor output rate, for example 50, 100, or 200.

    Returns:
        Updated status after the register write.

    Example:
        POST /api/rate/100
    """
    try:
        await manager.set_rate(rate_hz)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"采样率设置失败: {exc}") from exc
    return manager.status()


@app.post("/api/clear")
async def clear_trajectory() -> dict[str, Any]:
    """Clear the current path without disconnecting the sensor.

    Args:
        None.

    Returns:
        Empty-path status payload.

    Example:
        POST /api/clear
    """
    manager.clear_trajectory()
    return manager.status()


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    """Return current live connection and trajectory counters.

    Args:
        None.

    Returns:
        Current status payload.

    Example:
        GET /api/status
    """
    return manager.status()


@app.websocket("/ws")
async def websocket_updates(websocket: WebSocket) -> None:
    """Stream status and newly reconstructed path points to one browser.

    Args:
        websocket: Accepted browser WebSocket connection.

    Returns:
        None; sends status and trajectory JSON messages until disconnected.

    Example:
        const socket = new WebSocket("ws://localhost:8765/ws");
    """
    await websocket.accept()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
    manager.clients.add(queue)
    await websocket.send_json({"type": "status", **manager.status()})
    await websocket.send_json({"type": "clear", "points": manager.points})
    try:
        while True:
            await websocket.send_json(await queue.get())
    except WebSocketDisconnect:
        pass
    finally:
        manager.clients.discard(queue)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the local web server.

    Args:
        None.

    Returns:
        Parsed host and port options.

    Example:
        options = parse_args()
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    uvicorn.run(app, host=args.host, port=args.port)