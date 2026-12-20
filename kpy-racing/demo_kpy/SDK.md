# External Python SDK

`racing_sdk.py` talks to the demo server over HTTP. The server owns the BLE adapter, sensor connection, inference engine, and model registry; an external application only needs to import `RacingSDK`.

## Requirements

1. Start the demo server on a host reachable by the client. BLE scanning and connection happen on the server machine.
2. The client uses only the Python standard library. The optional built-in keyboard action uses `pynput` (`pip install pynput`) and requires an interactive desktop session permitted to synthesize key events.

## Connect and receive results

```python
from racing_sdk import RacingSDK

sdk = RacingSDK(
    "http://127.0.0.1:8000",
    on_detection=lambda result: print(
        result["predicted_MovementId"], result["confidence"]
    ),
)

print(sdk.models())
devices = sdk.scan(timeout=5)
sdk.start(address=devices[0]["address"], model_id="kpy", device_rate=200)
```

If `address` is omitted, `start()` scans and chooses the first device whose name contains `name_keyword` (default `WT`). The default model is `kpy`. Unspecified thresholds and window options stay at the server's configured/default values.

## Configure at any time

Call `configure()` before or after `start()`. Supported fields follow `POST /api/live/config`: `step_sec`, `threshold`, `gravity_by`, `active`, `active_reset`, `gate`, `gate_reset`, `gate_enabled`, `window_enabled`, `motion`, and `motion_reset`. Changes apply immediately. They are temporary unless `persist=True` is passed.

```python
sdk.configure(
    gate_enabled=True,
    window_enabled=False,
    gate={"merge_window_sec": 0.8, "min_gesture_sec": 0.12},
)
sdk.configure(step_sec=0.08, threshold=0.6, persist=True)
```

The server validates/clamps threshold dictionaries using its existing bounds. `gate_enabled` controls start/end detection; `window_enabled` selects gesture-anchored versus slide-vote windows when the gate is enabled. Configuration changes are shared by clients using the same server.

## Change model during a session

`models()` fetches `/api/models` each time, so newly registered models become selectable without an SDK code change. The parser accepts model catalogs shaped as an id-to-name object, an id-to-spec object, or a list of entries with `id`, `model_id`, or `key`. This endpoint is backed by the server's model registry JSON/config.

```python
sdk.set_model("kpy", threshold=0.55)
```

Model changes keep the BLE connection open and clear the previous inference buffer, matching the server behavior.

## Pause and stop

```python
sdk.pause()             # BLE stays connected; inference pauses
sdk.resume()            # continue the same session
# or sdk.continue_session()
sdk.stop()              # stops polling and disconnects BLE
```

`stop()` is the SDK operation that disconnects Bluetooth. A context manager also stops the session when its block exits.

## Bind the ten result classes

Class ids 1 through 10 can each map to an application callback or a built-in keyboard tap. Bindings can be changed while recognition is running.

```python
sdk.bind_command(1, {"type": "keyboard", "key": "w"})
sdk.bind_command(2, {"type": "keyboard", "key": "space"})
sdk.bind_command(3, lambda result: game_controller.brake())
sdk.unbind_command(2)
```

The SDK also accepts `on_detection` in the constructor or listeners registered with `add_detection_listener()`. Detection callbacks and bound commands run on the SDK polling thread; keep handlers short and queue longer application work elsewhere.