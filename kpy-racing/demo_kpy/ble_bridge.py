# coding: UTF-8
"""Server-side Bluetooth bridge built on the bundled BWT901BLE5.0 Python SDK.

The browser page normally talks to the sensor through Web Bluetooth. Safari,
Firefox and non-secure contexts do not expose that API, so the page falls back
to this bridge: the Python SDK (``BWT901BLE5.0_python_sdk/device_model.py``,
bleak based) owns the BLE session, parses the official ``0x55 0x61`` stream and
pushes every sample into :class:`server.LiveInferenceEngine`, exactly like the
browser used to do over ``POST /api/live/push``.

Threading model
---------------
* The SDK runs inside one dedicated asyncio loop on a background thread.
* Samples are queued from the BLE callback and consumed by a second thread
  that runs inference, so a slow model never stalls BLE notifications.
* HTTP handlers only touch small locked snapshots (status/poll) and submit
  commands through ``asyncio.run_coroutine_threadsafe``.

Example:
    >>> bridge = BleBridge(engine)
    >>> bridge.start(address=None, name_keyword="WT")
    >>> bridge.poll(cursor=0, since_t=0.0)["detections"]
    []
"""

from __future__ import annotations

import asyncio
import logging
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

LOGGER = logging.getLogger("ble_bridge")

SDK_DIR = Path(__file__).resolve().parent / "BWT901BLE5.0_python_sdk"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

try:  # the bundled SDK needs bleak + BlueZ / CoreBluetooth / WinRT
    import bleak  # noqa: F401
    import device_model
    from ble_config import BleReliabilityConfig

    BLE_SDK_AVAILABLE = True
    BLE_SDK_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on the host environment
    bleak = None
    device_model = None
    BleReliabilityConfig = None
    BLE_SDK_AVAILABLE = False
    BLE_SDK_ERROR = f"{type(exc).__name__}: {exc}"


def _to_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Convert a JSON value to a finite float.

    Parameters:
        value: Raw value from the request payload (int, float, str, None).
        default: Value returned when conversion fails or is non-finite.

    Returns:
        The converted float, or ``default``.

    Example:
        >>> _to_float("0.5", 0.1)
        0.5
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


class BleBridge:
    """Own one BWT901BLE5.0 BLE session for the HTTP demo server.

    A single instance is used by ``server.py``. It exposes a synchronous,
    JSON-friendly API for the browser (``start`` / ``stop`` / ``poll`` /
    ``command`` / ``scan``) and keeps all async/GATT work inside its own
    background event loop.
    """

    def __init__(self, engine, session_prefix: str = "ble"):
        """Create the bridge around an existing live inference engine.

        Parameters:
            engine: ``server.LiveInferenceEngine`` instance; samples are pushed
                into it with an explicit millisecond timeline.
            session_prefix: Prefix of the generated session id.

        Example:
            >>> bridge = BleBridge(LIVE, "ble")
        """
        self.engine = engine
        self.session_prefix = session_prefix
        self.session = ""

        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._main_task: Optional[asyncio.Task] = None
        self._device = None
        self._closing = False

        self._target = ""
        self._name_keyword = "WT"
        self._scan_timeout = 20.0
        self._connect_timeout = 15.0
        self._model_id = "kpy"
        self._rate = 200.0

        self._state = "idle"
        self._message = "尚未连接"
        self._device_name = ""
        self._device_address = ""
        self._mtu = None
        self._frames = 0
        self._samples = 0
        self._t0: Optional[float] = None
        self._t_last = -1.0
        self._paused = False
        self._generation = 0
        self._last_arrival = None

        self._wave: deque[dict] = deque(maxlen=1200)
        self._dets: deque[dict] = deque(maxlen=300)
        self._det_seq = 0
        self._last_engine: Optional[dict] = None

        self._queue: queue.Queue = queue.Queue(maxsize=6000)
        self._consumer_stop = threading.Event()
        self._consumer: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ state
    def _set_state(self, state: str, message: str = "") -> None:
        """Update the coarse session state shown in the browser.

        Parameters:
            state: One of ``idle`` / ``scanning`` / ``connecting`` /
                ``connected`` / ``error``.
            message: Human readable detail.

        Returns:
            None

        Example:
            >>> bridge._set_state("connecting", "正在连接 WT 设备…")
        """
        with self._lock:
            self._state = state
            self._message = message or self._message

    def _fail(self, message: str) -> None:
        """Mark the session as failed (browser stops polling)."""
        with self._lock:
            self._state = "error"
            self._message = message
        LOGGER.error("BLE bridge failure: %s", message)

    @property
    def is_running(self) -> bool:
        """bool: True while the background session thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------ start
    def start(
        self,
        address: Optional[str] = None,
        name_keyword: str = "WT",
        model_id: str = "kpy",
        session: Optional[str] = None,
        step_sec=None,
        threshold=None,
        gravity_by=None,
        scan_timeout=None,
        connect_timeout=None,
        device_rate=100,
    ) -> dict:
        """Start scanning/connecting in the background.

        Parameters:
            address: Optional MAC/CoreBluetooth UUID; when omitted the bridge
                discovers devices and picks the first name matching
                ``name_keyword``.
            name_keyword: Advertisement-name filter (default ``WT``).
            model_id: Model id forwarded to ``engine.push``.
            session: Optional session id; a fresh one is generated when absent.
            step_sec: Optional window hop for the engine.
            threshold: Optional confidence threshold for the engine.
            gravity_by: Optional gravity-removal mode.
            scan_timeout: Advertisement scan duration in seconds.
            connect_timeout: GATT connection timeout in seconds.

        Returns:
            JSON-ready dict with ``ok``, ``session`` and ``state``.

        Example:
            >>> bridge.start(name_keyword="WT")
            {'ok': True, 'session': 'ble-...', 'state': 'scanning'}
        """
        if not BLE_SDK_AVAILABLE:
            return {
                "ok": False,
                "sdk_available": False,
                "sdk_error": BLE_SDK_ERROR,
                "error": f"服务端缺少蓝牙依赖：{BLE_SDK_ERROR}（请安装 bleak）",
            }
        with self._lock:
            if self.is_running:
                return {"ok": False, "error": "服务端蓝牙会话已在进行中，请先断开。", "state": self._state}

            self._closing = False
            stamp = f"{self.session_prefix}-{int(time.time() * 1000)}"
            self.session = session or stamp
            self._target = (address or "").strip().upper()
            self._name_keyword = (name_keyword or "WT").strip() or "WT"
            self._model_id = model_id or "kpy"
            self._scan_timeout = _to_float(scan_timeout, 20.0) or 20.0
            self._connect_timeout = _to_float(connect_timeout, 15.0) or 15.0
            self._rate = 200. if float(device_rate) >= 150 else 100.
            self._last_arrival = None
            self._frames = 0
            self._samples = 0
            self._t0 = None
            self._t_last = -1.0
            self._paused = False
            self._generation += 1
            self._device = None
            self._mtu = None
            self._device_name = ""
            self._device_address = ""
            self._last_engine = None
            self._det_seq = 0
            self._dets.clear()
            self._wave.clear()
            self._set_state("starting", "正在启动服务端蓝牙…")

        # Clear stale samples from a previous browser session before the first
        # server-side push; the session id keeps later polls aligned.
        try:
            self.engine.reset(_to_float(step_sec), _to_float(threshold), self.session)
            if gravity_by:
                self.engine.configure(None, None, gravity_by)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.warning("engine.reset failed: %r", exc)

        self._queue = queue.Queue(maxsize=6000)
        self._consumer_stop = threading.Event()
        self._consumer = threading.Thread(target=self._consumer_loop, name="ble-bridge-infer", daemon=True)
        self._consumer.start()

        self._thread = threading.Thread(target=self._run, name="ble-bridge-sdk", daemon=True)
        self._thread.start()
        return {"ok": True, "session": self.session, "state": self._state, "sdk_available": True}

    # ------------------------------------------------------------- model switch
    def set_model(
        self,
        model_id: str,
        step_sec=None,
        threshold=None,
        gravity_by=None,
    ) -> dict:
        """Switch the classifier of the live session without reconnecting.

        The BLE link, SDK thread and HTTP session id stay untouched; only the
        model id used by the next push and the buffered gesture state are
        reset, so the page can change models while the sensor keeps streaming.

        Parameters:
            model_id: Model registry id, e.g. ``"kpy"`` or ``"lqc_tcnlstm"``.
            step_sec: Optional new window hop for the engine.
            threshold: Optional confidence threshold for the engine.
            gravity_by: Optional gravity-removal mode.

        Returns:
            JSON-ready dict with ``ok`` and the active ``model_id``.

        Example:
            >>> bridge.set_model("lqc_tcnlstm")
            {'ok': True, 'model_id': 'lqc_tcnlstm'}
        """
        with self._lock:
            if not self.is_running:
                return {"ok": False, "error": "服务端蓝牙未连接。"}
            self._model_id = model_id or "kpy"
            # Drop old detections and the half-finished gesture so the next
            # classification always belongs to the newly selected model.
            self._dets.clear()
            self._generation += 1
            self._last_engine = None
            self._drain_queue()
            try:
                self.engine.reset(
                    _to_float(step_sec), _to_float(threshold), self.session
                )
                if gravity_by:
                    self.engine.configure(None, None, gravity_by)
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("engine reset on model switch failed: %r", exc)
            return {"ok": True, "model_id": self._model_id}

    # ------------------------------------------------------------------- stop
    def stop(self) -> dict:
        """Request a clean disconnect and wait for the SDK thread to exit.

        Returns:
            JSON-ready dict.

        Example:
            >>> bridge.stop()
            {'ok': True, 'state': 'idle'}
        """
        self._closing = True
        device = self._device
        if device is not None:
            try:
                device.closeDevice()
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.warning("closeDevice failed: %r", exc)

        loop = self._loop
        task = self._main_task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

        thread = self._thread
        if thread is not None:
            thread.join(timeout=8.0)

        self._consumer_stop.set()
        consumer = self._consumer
        if consumer is not None:
            consumer.join(timeout=3.0)

        self._drain_queue()
        with self._lock:
            self._device = None
            self._state = "idle"
            self._message = "已断开服务端蓝牙"
            self._loop = None
            self._main_task = None
        return {"ok": True, "state": self._state, "message": self._message}

    def _drain_queue(self) -> None:
        """Drop every queued sample (pause / stop / reconnect)."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    # ------------------------------------------------------------------ scan
    def scan(self, timeout: float = 8.0) -> dict:
        """Scan for nearby BLE advertisements without opening a session.

        Parameters:
            timeout: Scan duration in seconds.

        Returns:
            JSON-ready dict with a ``devices`` list.

        Example:
            >>> bridge.scan(5)["devices"]
            [{'name': 'WT9011DCL-BT50', 'address': '...', 'rssi': -52}]
        """
        if not BLE_SDK_AVAILABLE:
            return {"ok": False, "sdk_available": False, "sdk_error": BLE_SDK_ERROR}
        if self.is_running:
            return {"ok": False, "error": "蓝牙会话进行中，请先断开再扫描。"}
        timeout = _to_float(timeout, 8.0) or 8.0
        try:
            devices = asyncio.run(self._scan_async(timeout))
        except Exception as exc:
            return {"ok": False, "error": f"扫描失败：{exc}"}
        return {"ok": True, "devices": devices}

    async def _scan_async(self, timeout: float) -> list[dict]:
        """Run one bleak discovery and return JSON-friendly advertisements."""
        found = await bleak.BleakScanner.discover(timeout=timeout)
        rows = []
        for device in found:
            rows.append(
                {
                    "name": device.name or "",
                    "address": device.address or "",
                    "rssi": getattr(device, "rssi", None),
                }
            )
        rows.sort(key=lambda row: (not row["name"], row["name"]))
        return rows

    # --------------------------------------------------------------- commands
    def set_paused(self, paused: bool) -> dict:
        """Pause/resume feeding samples into the inference engine.

        Parameters:
            paused: True to stop pushing windows, False to resume.

        Returns:
            JSON-ready dict.

        Example:
            >>> bridge.set_paused(True)
            {'ok': True, 'paused': True}
        """
        with self._lock:
            self._paused = bool(paused)
            self._generation += 1
            self._dets.clear()
            self._last_engine = None
            self.engine.reset(session=self.session)
            if self._paused:
                self._drain_queue()
        return {"ok": True, "paused": self._paused}

    def command(self, action: str, value=None) -> dict:
        """Send a WitMotion command through the SDK write characteristic.

        Parameters:
            action: ``rate`` (value = 100 or 200) or ``save``.
            value: Optional numeric argument for ``rate``.

        Returns:
            JSON-ready dict.

        Example:
            >>> bridge.command("rate", 200)
            {'ok': True, 'action': 'rate', 'value': 200}
        """
        loop = self._loop
        if loop is None or not self.is_running:
            return {"ok": False, "error": "服务端蓝牙未连接。"}
        try:
            future = asyncio.run_coroutine_threadsafe(self._async_command(action, value), loop)
            ok = future.result(timeout=6.0)
        except Exception as exc:
            return {"ok": False, "error": f"指令下发失败：{exc}"}
        if not ok:
            return {"ok": False, "error": "指令下发失败（设备未连接或写入特征不存在）。"}
        return {"ok": True, "action": action, "value": value}

    async def _async_command(self, action: str, value=None) -> bool:
        """Execute one command on the SDK event loop.

        Parameters:
            action: ``rate`` or ``save``.
            value: Rate in Hz for ``rate``.

        Returns:
            True when the frame was written.
        """
        device = self._device
        if device is None or not getattr(device, "is_connected", False):
            return False
        if action == "rate":
            rate = 200 if (value is None or float(value) >= 150) else 100
            code = 0x0A if rate == 200 else 0x09
            ok = await device.sendData([0xFF, 0xAA, 0x03, code, 0x00])
            if ok:
                with self._lock:
                    self._rate = float(rate)
            return bool(ok)
        if action == "save":
            return bool(await device.sendData([0xFF, 0xAA, 0x00, 0x00, 0x00]))
        raise ValueError(f"未知指令：{action}")

    # ------------------------------------------------------------------ async
    def _run(self) -> None:
        """Background thread entry: one asyncio loop per BLE session."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            self._main_task = loop.create_task(self._session_main())
            loop.run_until_complete(self._main_task)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("BLE session crashed")
            self._fail(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()
            self._loop = None
            self._main_task = None
            self._device = None
            with self._lock:
                if not self._closing and self._state != "error":
                    self._state = "idle"
                    self._message = "服务端蓝牙会话已结束"

    async def _session_main(self) -> None:
        """Scan, connect and serve until the session is closed."""
        config = BleReliabilityConfig(
            scan_timeout=self._scan_timeout,
            connect_timeout=self._connect_timeout,
        )
        self._set_state("scanning", f"正在扫描蓝牙设备（关键字 {self._name_keyword}）…")
        device = await self._find_device()
        if device is None:
            self._fail("扫描未找到蓝牙设备。请确认传感器已上电，且未被手机 App / 上位机占用。")
            return

        self._device_name = device.name or ""
        self._device_address = device.address or ""
        self._set_state(
            "connecting",
            f"正在连接 {self._device_name or self._device_address}…",
        )

        model = device_model.DeviceModel(
            "WT9011DCL-BT50",
            device,
            self._on_sdk_ready,
            config=config,
            frame_callback=self._on_frame,
        )
        self._device = model
        try:
            await model.openDevice()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail(f"蓝牙连接失败：{exc}")
        finally:
            if not self._closing and self._state != "error":
                self._set_state("idle", "服务端蓝牙链路已关闭")

    async def _find_device(self):
        """Return the BLEDevice to connect to, or None when nothing matches."""
        target = self._target
        if target:
            try:
                device = await bleak.BleakScanner.find_device_by_address(
                    target, timeout=self._scan_timeout
                )
                if device is not None:
                    return device
            except Exception as exc:
                LOGGER.warning("address scan failed: %r", exc)

        try:
            devices = await bleak.BleakScanner.discover(timeout=self._scan_timeout)
        except Exception as exc:
            self._fail(f"蓝牙扫描失败：{exc}")
            return None
        if self._closing:
            return None

        keyword = self._name_keyword.lower()
        matches = [d for d in devices if d.name and keyword in d.name.lower()]
        if not matches and target:
            matches = [d for d in devices if (d.address or "").upper() == target]
        if not matches:
            matches = [d for d in devices if d.name and d.name.upper().startswith("WT")]
        if not matches and not keyword:
            matches = list(devices)
        return matches[0] if matches else None

    # ------------------------------------------------------------------- data
    def _on_sdk_ready(self, device) -> None:
        """SDK ``callback_method`` (called after every parsed 0x61 frame)."""
        # Data delivery happens through ``frame_callback``; nothing to do here.

    def _on_frame(self, device, frame_type: str, values: dict) -> None:
        """Timestamp one SDK frame and queue it for the inference thread.

        Parameters:
            device: The SDK ``DeviceModel`` that produced the frame.
            frame_type: ``acc_gyro_angle`` for the 0x55 0x61 stream.
            values: Scaled ``AccX/AccY/AccZ``, ``AsX...``, ``AngX...``.

        Returns:
            None

        Example:
            >>> bridge._on_frame(device, "acc_gyro_angle", {"AccX": 0.1, ...})
        """
        if frame_type != "acc_gyro_angle":
            return
        now = time.monotonic()
        with self._lock:
            if self._t0 is None:
                self._t0 = now
                self._t_last = -1.0
            t_ms = (now - self._t0) * 1000.0
            if self._last_arrival is not None:
                gap = (now - self._last_arrival) * 1000.
                t_ms = self._t_last + (gap if gap > 500 else 1000.0 / self._rate)
            self._last_arrival = now
            self._t_last = t_ms
            self._frames += 1
            self._samples += 1
            acc = [
                float(values.get("AccX", 0.0)),
                float(values.get("AccY", 0.0)),
                float(values.get("AccZ", 0.0)),
            ]
            gyro = [
                float(values.get("AsX", 0.0)),
                float(values.get("AsY", 0.0)),
                float(values.get("AsZ", 0.0)),
            ]
            angle = [
                float(values.get("AngX", 0.0)),
                float(values.get("AngY", 0.0)),
                float(values.get("AngZ", 0.0)),
            ]
            self._wave.append(
                {
                    "t": round(t_ms, 3),
                    "a": [round(v, 4) for v in acc],
                    "g": [round(v, 3) for v in gyro],
                    "ang": [round(v, 3) for v in angle],
                }
            )
            if self._state != "connected":
                self._state = "connected"
                self._message = f"已连接 {self._device_name or self._device_address}"
            sample = acc + gyro + angle
            generation = self._generation
        item = (t_ms, sample, generation)
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                pass

    def _consumer_loop(self) -> None:
        """Batch queued samples and feed them to the inference engine."""
        while not self._consumer_stop.is_set():
            try:
                first = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            batch = [first]
            deadline = time.monotonic() + 0.05
            while len(batch) < 60:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._queue.get(timeout=remaining))
                except queue.Empty:
                    break
            if self._paused:
                continue
            generation = self._generation
            batch = [item for item in batch if item[2] == generation]
            if not batch:
                continue
            times = [float(item[0]) for item in batch]
            samples = [item[1] for item in batch]
            try:
                result = self.engine.push(
                    samples, times, self._rate, self.session, self._model_id,
                    bridge_generation=(self, generation)
                )
            except Exception as exc:
                LOGGER.exception("engine.push failed")
                with self._lock:
                    self._message = f"推理推送失败：{exc}"
                continue
            detections = result.get("detections") or []
            with self._lock:
                if generation != self._generation:
                    continue
                self._last_engine = result
                for det in detections:
                    self._det_seq += 1
                    self._dets.append({**det, "seq": self._det_seq})

    # ---------------------------------------------------------------- status
    def status(self) -> dict:
        """Return a snapshot for ``GET /api/ble/status``.

        Returns:
            JSON-ready dict with session state and link counters.

        Example:
            >>> bridge.status()["state"]
            'connected'
        """
        device = self._device
        try:
            connected = bool(device is not None and device.is_connected)
        except Exception:
            connected = False
        try:
            stats = device.getStats() if device is not None else None
        except Exception:
            stats = None
        with self._lock:
            engine = self._last_engine or self.engine.status()
            return {
                "ok": True,
                "sdk_available": BLE_SDK_AVAILABLE,
                "sdk_error": BLE_SDK_ERROR,
                "state": self._state,
                "message": self._message,
                "session": self.session,
                "running": self.is_running,
                "connected": connected,
                "name": self._device_name,
                "address": self._device_address,
                "mtu": self._mtu,
                "frames": self._frames,
                "samples": self._samples,
                "device_rate": self._rate,
                "paused": self._paused,
                "stats": stats,
                "engine": engine,
            }

    def poll(self, session: Optional[str] = None, cursor: int = 0, since_t: float = 0.0) -> dict:
        """Return new detections and waveform samples since the last poll.

        Parameters:
            session: Browser session id; mismatches yield no detections.
            cursor: Last detection sequence number seen by the browser.
            since_t: Last waveform timestamp (ms) seen by the browser.

        Returns:
            JSON-ready dict with ``detections``, ``wave`` and ``engine``.

        Example:
            >>> bridge.poll(cursor=0, since_t=0.0)["next_cursor"]
            3
        """
        device = self._device
        try:
            connected = bool(device is not None and device.is_connected)
        except Exception:
            connected = False
        with self._lock:
            same_session = not session or session == self.session
            detections = (
                [det for det in self._dets if int(det.get("seq", 0)) > int(cursor)]
                if same_session
                else []
            )
            wave = (
                [sample for sample in self._wave if float(sample["t"]) > float(since_t)]
                if same_session
                else []
            )
            wave_t = float(wave[-1]["t"]) if wave else float(since_t)
            engine = self._last_engine or self.engine.status()
            return {
                "ok": True,
                "state": self._state,
                "message": self._message,
                "session": self.session,
                "connected": connected,
                "name": self._device_name,
                "address": self._device_address,
                "mtu": self._mtu,
                "frames": self._frames,
                "samples": self._samples,
                "device_rate": self._rate,
                "paused": self._paused,
                "detections": detections,
                "next_cursor": self._det_seq,
                "wave": wave,
                "wave_t": wave_t,
                "engine": engine,
            }
