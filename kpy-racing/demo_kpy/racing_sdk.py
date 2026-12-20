"""Python client SDK for live IMU recognition through the racing demo server.

The SDK uses the HTTP API exposed by ``server.py`` so external processes can
connect to the server-owned BLE device without importing the inference stack.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)
DetectionHandler = Callable[[dict[str, Any]], None]
CommandHandler = Callable[[dict[str, Any]], None]


class RacingSDK:
    """Control BLE recognition sessions and receive detections in Python.

    Parameters:
        base_url: Root URL of the running demo server.
        poll_interval: Seconds between detection polls; values below 0.02 are
            clamped to 0.02 to avoid overwhelming the server.
        request_timeout: HTTP request timeout in seconds.
        on_detection: Optional callback invoked for each new detection.
        on_error: Optional callback invoked for polling or command errors.

    Returns:
        An SDK instance. It does not connect to Bluetooth until ``start``.

    Example:
        sdk = RacingSDK("http://127.0.0.1:8000", on_detection=print)
        sdk.start(name_keyword="WT")
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        poll_interval: float = 0.1,
        request_timeout: float = 5.0,
        on_detection: DetectionHandler | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Initialize an idle client without opening a network or BLE session.

        Parameters:
            base_url: Demo server origin, optionally including a URL path.
            poll_interval: Requested poll delay in seconds.
            request_timeout: Per-request timeout in seconds.
            on_detection: Optional handler for every recognized result.
            on_error: Optional handler for asynchronous polling errors.

        Returns:
            None. The client starts idle.

        Example:
            sdk = RacingSDK("http://localhost:8000", poll_interval=0.08)
        """
        self.base_url = base_url.rstrip("/")
        self.poll_interval = max(0.02, float(poll_interval))
        self.request_timeout = max(0.1, float(request_timeout))
        self.on_error = on_error
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._session: str | None = None
        self._cursor = 0
        self._since_t = 0.0
        self._started = False
        self._paused = False
        self._listeners: list[DetectionHandler] = []
        self._commands: dict[int, CommandHandler | Mapping[str, Any]] = {}
        self._keyboard_controller: Any = None
        if on_detection is not None:
            self._listeners.append(on_detection)

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send one JSON API request and return its decoded object response.

        Parameters:
            method: HTTP verb such as ``GET`` or ``POST``.
            path: API path, including any query string.
            payload: Optional JSON object sent as the request body.

        Returns:
            The decoded JSON object returned by the service.

        Example:
            status = self._request("GET", "/api/ble/status")
        """
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
            method=method.upper(),
        )
        try:
            with urlopen(request, timeout=self.request_timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                detail = {"error": exc.reason}
            raise RuntimeError(detail.get("error", str(exc))) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Cannot reach racing server at {self.base_url}: {exc}") from exc
        if not isinstance(result, dict):
            raise RuntimeError(f"Expected a JSON object from {path}")
        return result

    @staticmethod
    def _normalize_models(payload: Mapping[str, Any]) -> dict[str, str]:
        """Normalize common model-catalog JSON shapes to id/name pairs.

        Parameters:
            payload: JSON object from ``/api/models`` or a model registry.

        Returns:
            A dictionary mapping every discovered model id to its display name.

        Example:
            RacingSDK._normalize_models({"models": {"kpy": {"name": "KPY"}}})
        """
        raw: Any = next(
            (
                payload[key]
                for key in ("models", "model_list", "available_models")
                if key in payload
            ),
            payload,
        )
        if isinstance(raw, Mapping):
            result: dict[str, str] = {}
            for catalog_key, spec in raw.items():
                if isinstance(spec, Mapping):
                    model_id = next(
                        (spec[key] for key in ("id", "model_id", "key") if spec.get(key)),
                        catalog_key,
                    )
                    name = next(
                        (
                            spec[key]
                            for key in ("name", "label", "display_name", "model_name", "title")
                            if spec.get(key)
                        ),
                        model_id or catalog_key,
                    )
                else:
                    model_id, name = catalog_key, spec or catalog_key
                if isinstance(model_id, str) and model_id:
                    result[model_id] = str(name)
            return result
        if isinstance(raw, list):
            result = {}
            for item in raw:
                if not isinstance(item, Mapping):
                    continue
                model_id = next(
                    (item[key] for key in ("id", "model_id", "key") if item.get(key)),
                    None,
                )
                if model_id is None:
                    continue
                name = next(
                    (
                        item[key]
                        for key in ("name", "label", "display_name", "model_name", "title")
                        if item.get(key)
                    ),
                    model_id,
                )
                result[str(model_id)] = str(name)
            return result
        raise RuntimeError("The model catalog JSON must contain a model object or list")

    def models(self) -> dict[str, str]:
        """Fetch available model ids and labels from the server's JSON catalog.

        Parameters:
            None. The catalog is fetched fresh on every call.

        Returns:
            A mapping of model ids to display names, including the default model.

        Example:
            choices = sdk.models()
            print(choices.get("kpy"))
        """
        return self._normalize_models(self._request("GET", "/api/models"))

    def scan(self, timeout: float = 8.0) -> list[dict[str, Any]]:
        """Scan for nearby BLE devices before starting a recognition session.

        Parameters:
            timeout: BLE scan duration in seconds.

        Returns:
            Discovered device records with name, address, and RSSI fields.

        Example:
            devices = sdk.scan(timeout=5)
        """
        response = self._request("POST", "/api/ble/scan", {"timeout": timeout})
        self._require_ok(response)
        return list(response.get("devices", []))

    @staticmethod
    def _require_ok(response: Mapping[str, Any]) -> None:
        """Raise a readable error when an API response reports failure.

        Parameters:
            response: Decoded response object containing an optional ``ok`` flag.

        Returns:
            None when successful; otherwise raises ``RuntimeError``.

        Example:
            self._require_ok({"ok": True})
        """
        if response.get("ok") is False:
            raise RuntimeError(str(response.get("error", "Server request failed")))

    def configure(self, persist: bool = False, **settings: Any) -> dict[str, Any]:
        """Apply recognition settings immediately, temporarily by default.

        Parameters:
            persist: Set true to save supported values across server restarts.
            settings: Any supported live config fields: ``step_sec``,
                ``threshold``, ``gravity_by``, ``active``, ``gate``,
                ``gate_enabled``, ``window_enabled``, ``motion``, and reset flags.

        Returns:
            The server's updated live configuration snapshot.

        Example:
            sdk.configure(gate_enabled=True, window_enabled=False, persist=True)
        """
        if not settings:
            raise ValueError("Provide at least one setting to configure")
        payload = dict(settings)
        payload["persist"] = bool(persist)
        response = self._request("POST", "/api/live/config", payload)
        self._require_ok(response)
        return response

    def start(
        self,
        address: str | None = None,
        name_keyword: str = "WT",
        model_id: str = "kpy",
        device_rate: int = 100,
        scan_timeout: float = 20.0,
        connect_timeout: float = 15.0,
        config: Mapping[str, Any] | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Connect through the server and begin receiving live recognition events.

        Parameters:
            address: Optional BLE address; absent uses the name filter.
            name_keyword: Advertisement substring used to select a device.
            model_id: Any id returned by the server's live model JSON catalog.
            device_rate: Sensor sample rate, normally 100 or 200 Hz.
            scan_timeout: Maximum scan duration in seconds.
            connect_timeout: GATT connection timeout in seconds.
            config: Optional live settings applied just before connecting.
            persist: Whether the optional ``config`` should survive server restart.

        Returns:
            The initial BLE session response; detections arrive through callbacks.

        Example:
            sdk.start(model_id="kpy", config={"window_enabled": True})
        """
        with self._lock:
            if self._started:
                raise RuntimeError("This SDK instance already has a running session")
        choices = self.models()
        if model_id not in choices:
            raise ValueError(f"Unknown model {model_id!r}; available models: {choices}")
        if config:
            self.configure(persist=persist, **dict(config))
        response = self._request(
            "POST",
            "/api/ble/connect",
            {
                "address": address,
                "name_keyword": name_keyword,
                "model_id": model_id,
                "device_rate": device_rate,
                "scan_timeout": scan_timeout,
                "connect_timeout": connect_timeout,
            },
        )
        self._require_ok(response)
        with self._lock:
            self._session = response.get("session")
            self._cursor = 0
            self._since_t = 0.0
            self._paused = False
            self._started = True
            self._stop_event.clear()
            self._poll_thread = threading.Thread(
                target=self._poll_loop,
                name="racing-sdk-poll",
                daemon=True,
            )
            self._poll_thread.start()
        return response

    def _poll_loop(self) -> None:
        """Poll new BLE detections until ``stop`` signals the worker.

        Parameters:
            None. Session and cursor state are read from this client.

        Returns:
            None. New detections are dispatched to listeners and bound commands.

        Example:
            # Started automatically by start().
        """
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                self._report_error(exc)
            self._stop_event.wait(self.poll_interval)

    def poll_once(self) -> dict[str, Any]:
        """Fetch and dispatch one batch of detections from the active session.

        Parameters:
            None. The method uses the current session, detection cursor, and wave
            timestamp.

        Returns:
            The raw poll response, including detections and engine status.

        Example:
            latest = sdk.poll_once()
        """
        with self._lock:
            session = self._session
            cursor = self._cursor
            since_t = self._since_t
        if not session:
            raise RuntimeError("No active BLE session")
        query = urlencode({"session": session, "cursor": cursor, "since_t": since_t})
        response = self._request("GET", f"/api/ble/poll?{query}")
        self._require_ok(response)
        with self._lock:
            self._cursor = max(cursor, int(response.get("next_cursor", cursor)))
            self._since_t = max(since_t, float(response.get("wave_t", since_t)))
        for detection in response.get("detections", []):
            if not isinstance(detection, dict):
                continue
            self._dispatch_detection(detection)
        return response

    def set_model(
        self,
        model_id: str,
        step_sec: float | None = None,
        threshold: float | None = None,
        gravity_by: str | None = None,
    ) -> dict[str, Any]:
        """Switch the live classifier without dropping the BLE connection.

        Parameters:
            model_id: Model id currently returned by the JSON model catalog.
            step_sec: Optional sliding-window step override.
            threshold: Optional recognition confidence threshold.
            gravity_by: Optional gravity mode: ``auto``, ``angle``, or ``lowpass``.

        Returns:
            The active model id from the server response.

        Example:
            sdk.set_model("kpy", threshold=0.6)
        """
        with self._lock:
            if not self._started:
                raise RuntimeError("Start a BLE session before switching models")
        choices = self.models()
        if model_id not in choices:
            raise ValueError(f"Unknown model {model_id!r}; available models: {choices}")
        payload: dict[str, Any] = {"model_id": model_id}
        if step_sec is not None:
            payload["step_sec"] = step_sec
        if threshold is not None:
            payload["threshold"] = threshold
        if gravity_by is not None:
            payload["gravity_by"] = gravity_by
        response = self._request("POST", "/api/ble/model", payload)
        self._require_ok(response)
        return response

    def _dispatch_detection(self, detection: dict[str, Any]) -> None:
        """Send a detection to listeners and execute its mapped command.

        Parameters:
            detection: One detection object from ``/api/ble/poll``.

        Returns:
            None. Listener and command exceptions are reported via ``on_error``.

        Example:
            self._dispatch_detection({"predicted_MovementId": 1})
        """
        with self._lock:
            listeners = tuple(self._listeners)
            command = self._commands.get(self._movement_id(detection))
        for listener in listeners:
            try:
                listener(detection)
            except Exception as exc:
                self._report_error(exc)
        if command is not None:
            try:
                if callable(command):
                    command(detection)
                else:
                    self._execute_command(command)
            except Exception as exc:
                self._report_error(exc)

    @staticmethod
    def _movement_id(detection: Mapping[str, Any]) -> int:
        """Extract a class id from a detection, returning zero if unavailable.

        Parameters:
            detection: Recognition result containing a movement id field.

        Returns:
            Integer movement id, or zero when it cannot be parsed.

        Example:
            RacingSDK._movement_id({"predicted_MovementId": 4})
        """
        value = detection.get("predicted_MovementId", detection.get("movement_id", 0))
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def bind_command(
        self,
        movement_id: int,
        command: CommandHandler | Mapping[str, Any],
    ) -> None:
        """Bind one of the ten recognized classes to a callback or built-in action.

        Parameters:
            movement_id: Class id from 1 through 10.
            command: Callable receiving the detection, or a command mapping such
                as ``{"type": "keyboard", "key": "w"}``.

        Returns:
            None. The mapping takes effect for subsequent detections immediately.

        Example:
            sdk.bind_command(1, {"type": "keyboard", "key": "w"})
        """
        movement_id = int(movement_id)
        if not 1 <= movement_id <= 10:
            raise ValueError("movement_id must be between 1 and 10")
        if not callable(command) and not isinstance(command, Mapping):
            raise TypeError("command must be a callback or a command mapping")
        with self._lock:
            self._commands[movement_id] = command

    def unbind_command(self, movement_id: int) -> bool:
        """Remove a class-to-command mapping without changing other bindings.

        Parameters:
            movement_id: Class id from 1 through 10.

        Returns:
            True if a binding existed, otherwise False.

        Example:
            sdk.unbind_command(1)
        """
        with self._lock:
            return self._commands.pop(int(movement_id), None) is not None

    def _execute_command(self, command: Mapping[str, Any]) -> None:
        """Execute a supported declarative action, currently a keyboard tap.

        Parameters:
            command: Mapping with ``type="keyboard"`` and a ``key`` value.

        Returns:
            None. Unsupported actions raise ``ValueError``.

        Example:
            self._execute_command({"type": "keyboard", "key": "space"})
        """
        action_type = command.get("type")
        if action_type != "keyboard":
            raise ValueError(f"Unsupported command type: {action_type!r}")
        try:
            from pynput.keyboard import Controller, Key
        except ImportError as exc:
            raise RuntimeError(
                "Keyboard actions require the optional 'pynput' package; "
                "install it with: pip install pynput"
            ) from exc
        if self._keyboard_controller is None:
            self._keyboard_controller = Controller()
        key_name = str(command.get("key", ""))
        if not key_name:
            raise ValueError("Keyboard command requires a non-empty key")
        key = getattr(Key, key_name, key_name) if len(key_name) > 1 else key_name
        self._keyboard_controller.tap(key)

    def add_detection_listener(self, listener: DetectionHandler) -> None:
        """Register a callback that receives every new detection.

        Parameters:
            listener: Callable accepting one detection dictionary.

        Returns:
            None. Duplicate listener objects are ignored.

        Example:
            sdk.add_detection_listener(lambda result: print(result["confidence"]))
        """
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_detection_listener(self, listener: DetectionHandler) -> bool:
        """Unregister a previously added detection callback.

        Parameters:
            listener: The exact callback object previously registered.

        Returns:
            True if removed, otherwise False.

        Example:
            sdk.remove_detection_listener(handle_detection)
        """
        with self._lock:
            try:
                self._listeners.remove(listener)
                return True
            except ValueError:
                return False

    def pause(self) -> dict[str, Any]:
        """Pause recognition input while keeping the BLE connection open.

        Parameters:
            None. The current active session is used.

        Returns:
            The server pause response.

        Example:
            sdk.pause()
        """
        return self._set_paused(True)

    def resume(self) -> dict[str, Any]:
        """Resume recognition on the existing BLE connection after a pause.

        Parameters:
            None. The current active session is used.

        Returns:
            The server resume response.

        Example:
            sdk.resume()
        """
        return self._set_paused(False)

    def continue_session(self) -> dict[str, Any]:
        """Alias for ``resume`` for callers that prefer continue terminology.

        Parameters:
            None. The current active session is used.

        Returns:
            The server resume response.

        Example:
            sdk.continue_session()
        """
        return self.resume()

    def _set_paused(self, paused: bool) -> dict[str, Any]:
        """Set pause state without terminating the BLE session.

        Parameters:
            paused: True to pause inference; False to resume it.

        Returns:
            The server pause-state response.

        Example:
            self._set_paused(True)
        """
        with self._lock:
            if not self._started:
                raise RuntimeError("No active BLE session")
        response = self._request("POST", "/api/ble/pause", {"paused": paused})
        self._require_ok(response)
        with self._lock:
            self._paused = paused
        return response

    def status(self) -> dict[str, Any]:
        """Return the server's current BLE and recognition status snapshot.

        Parameters:
            None.

        Returns:
            Server status fields such as connected, paused, and engine state.

        Example:
            print(sdk.status().get("connected"))
        """
        return self._request("GET", "/api/ble/status")

    def stop(self) -> dict[str, Any]:
        """Disconnect BLE and stop polling; this is the only SDK disconnect action.

        Parameters:
            None. The active server session is stopped.

        Returns:
            The server disconnect response, or an idle result if already stopped.

        Example:
            sdk.stop()
        """
        with self._lock:
            if not self._started:
                return {"ok": True, "state": "idle"}
        try:
            response = self._request("POST", "/api/ble/disconnect", {})
        finally:
            self._stop_event.set()
            thread = self._poll_thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=self.request_timeout + 1.0)
            with self._lock:
                self._started = False
                self._paused = False
                self._session = None
                self._poll_thread = None
        return response

    def _report_error(self, error: Exception) -> None:
        """Forward asynchronous errors to the configured callback or logger.

        Parameters:
            error: Error raised during polling or command dispatch.

        Returns:
            None. Errors are logged when no callback was provided.

        Example:
            self._report_error(RuntimeError("poll failed"))
        """
        if self.on_error is not None:
            try:
                self.on_error(error)
                return
            except Exception:
                LOGGER.exception("Racing SDK error callback failed")
        LOGGER.warning("Racing SDK asynchronous error: %s", error)

    def __enter__(self) -> RacingSDK:
        """Return this SDK instance for use as a context manager.

        Parameters:
            None.

        Returns:
            This instance.

        Example:
            with RacingSDK() as sdk:
                sdk.start()
        """
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        """Stop an active BLE session when leaving a context manager.

        Parameters:
            exc_type: Exception class from the with-block, if any.
            exc: Exception instance from the with-block, if any.
            traceback: Traceback from the with-block, if any.

        Returns:
            None. Any active BLE connection is stopped.

        Example:
            with RacingSDK() as sdk:
                sdk.start()
        """
        self.stop()


__all__ = ["RacingSDK", "DetectionHandler", "CommandHandler"]