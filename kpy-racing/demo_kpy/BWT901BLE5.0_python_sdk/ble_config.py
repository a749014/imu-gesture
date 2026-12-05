# coding:UTF-8
"""Central place for every tunable of the WT9011DCL-BT50 BLE link.

All values below are either passed straight into a bleak API (``timeout``,
``response``, ``disconnected_callback``) or used by the supervision layer built
on top of bleak (reconnect backoff, silent-link watchdog, write retries).

Reference (bleak 3.x API actually installed in the ``guanganzhiyi`` env):

==========================================  ===================================
``BleakClient(device, timeout=...)``        连接建立超时 connection timeout (s)
``BleakClient(device, disconnected_callback=fn)``  断线回调 disconnect hook
``BleakScanner.discover(timeout=...)``      广播扫描时长 scan duration (s)
``BleakScanner.find_device_by_address(address, timeout=...)``  定向按地址扫描
``BleakClient.write_gatt_char(uuid, data, response=...)``  写特征值（有无应答）
``BleakClient.start_notify(uuid, cb)``      订阅通知（比轮询读特征值稳定）
``BleakClient.is_connected``                主动检测断线
``BleakClient.mtu_size``                    协商后的 MTU（属性，不是方法）
==========================================  ===================================

Note on MTU: bleak 3.x does not expose a "request MTU" API. The OS negotiates
it during connection establishment, and the BlueZ backend always reports 23.
The WT901 packets used here are 20 bytes, so they always fit and MTU tuning is
not required for this device; the value is only read and logged for diagnosis.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class BleReliabilityConfig:
    """Reliability tunables for one BLE session.

    Attributes:
        scan_timeout (float): Scan duration in seconds for both
            ``BleakScanner.discover`` and ``find_device_by_address``.
            Weak signal: 20-60 s. Default 20 s.
        scan_retries (int): How many times the address-based scan is repeated
            before giving up. Default 3.

        connect_timeout (float): ``BleakClient(..., timeout=...)`` in seconds.
            Weak signal: raise to 20-30 s to avoid failed connections.
            Default 15 s (official SDK value).
        auto_reconnect (bool): Keep reconnecting after an unexpected drop.
        reconnect_delay_initial (float): Wait before the first retry (s).
        reconnect_delay_max (float): Upper bound of the exponential backoff (s).
        reconnect_delay_multiplier (float): Backoff growth factor.
        max_reconnect_attempts (int): Consecutive failed attempts allowed.
            ``0`` means unlimited (run until ``closeDevice()`` is called).

        data_watchdog_timeout (float): If no notification arrives for this many
            seconds the link is considered dead (connected but silent) and is
            force-closed so the supervisor reconnects. ``0`` disables it.
            Default 5 s (the sensor streams at ~10 Hz).
        watchdog_poll_interval (float): Resolution of the watchdog check (s).

        write_with_response (Optional[bool]): ``True`` forces acknowledged
            writes (slower, more reliable), ``False`` forces unacknowledged
            writes (faster, may drop), ``None`` lets bleak pick according to
            the characteristic properties (safest default).
        write_retries (int): Extra attempts after a failed GATT write.

        register_polling (bool): Keep reading register 0x3A/0x51 in a loop to
            get magnetic field and quaternion values (official demo behaviour).
            The 0x55 0x61 stream is delivered by notifications regardless.
        register_poll_interval (float): Delay between two register reads (s).
        register_poll_start_delay (float): Grace period after subscribing
            before the first register read (s).

    Example:
        >>> cfg = BleReliabilityConfig(connect_timeout=25.0,
        ...                            data_watchdog_timeout=8.0,
        ...                            write_with_response=True)
        >>> device = DeviceModel("MyBle5.0", ble_device, on_data, config=cfg)
    """

    # ---------- scanning 扫描 ----------
    scan_timeout: float = 20.0
    scan_retries: int = 3

    # ---------- connection 连接 ----------
    connect_timeout: float = 15.0
    auto_reconnect: bool = True
    reconnect_delay_initial: float = 1.0
    reconnect_delay_max: float = 30.0
    reconnect_delay_multiplier: float = 2.0
    max_reconnect_attempts: int = 0

    # ---------- link supervision 链路监督 ----------
    data_watchdog_timeout: float = 5.0
    watchdog_poll_interval: float = 1.0

    # ---------- GATT data path 数据通道 ----------
    write_with_response: Optional[bool] = None
    write_retries: int = 2
    register_polling: bool = True
    register_poll_interval: float = 0.2
    register_poll_start_delay: float = 0.5
